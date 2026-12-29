import gc
import json
import os
import shutil

from . import _accumulation, _chat, _checkpointing, _continue, _data, _device, _early_stopping, _models, _provenance, _seed
from ._errors import BackendError, stage

# What on_progress returns to end the run early.
STOP = "stop"
ALL_LINEAR = "all-linear"
HISTORY_KEYS = ("loss", "eval_loss", "learning_rate")


def train_lora(config, on_progress=None):
    lora = config.get("lora", {})
    resolved = _device.resolve_device(config.get("device"))
    device = resolved["device"]
    dtype = resolved["dtype"]
    output_dir = config["output_dir"]

    model = None
    try:
        source = None
        if config.get("adapter_path"):
            source = _continue.read_config(config["adapter_path"])
            with stage("training"):
                lora, source_rows = _continue.settings(source, config["base_model"], _lora_config)
            config = dict(config, lora=lora)
        # Loading draws the weights a checkpoint lacks, such as an output layer it was saved without.
        _seed.settle(_seed.of(config))
        revision = _models.commit(config["base_model"])
        tokenizer, model = _models.load_tokenizer_and_model(
            config["base_model"],
            dtype=dtype,
            device=device,
            trust_remote_code=config.get("trust_remote_code", False),
            quantization=config.get("quantization"),
            revision=revision,
        )
        # As the model was loaded, which is what generation with the adapter must load it as again. A checkpoint saved
        # quantized loads so without quantization:, and is prepared and recorded as if it had been asked for.
        quantization = _models.loaded_quantization(model)
        if quantization not in (None, "nf4"):
            raise BackendError(
                "training",
                "the base model is saved quantized (%s), which RPEFT does not train or generate with; "
                "train on a base model in full precision, or one saved in 4-bit NF4" % quantization,
            )
        dataset, skipped = _load_dataset(config, tokenizer, "dataset")
        eval_dataset = None
        eval_skipped = None
        if config.get("eval_dataset_path"):
            eval_dataset, eval_skipped = _load_dataset(config, tokenizer, "eval_dataset")
        elif config.get("eval_split") is not None:
            dataset, eval_dataset = _data.hold_out(dataset, config["eval_split"])

        with stage("training"):
            token_rows = _token_rows(config, tokenizer, model, lora.get("target_modules"))
            if source is not None:
                _continue.check_end_of_turn(token_rows, source_rows, _input_embeddings_name(model))
                token_rows = source_rows
            checkpointing = config.get("gradient_checkpointing")
            if quantization:
                from peft import prepare_model_for_kbit_training

                # Makes the frozen quantized model trainable through LoRA and turns on gradient checkpointing,
                # which trades recomputation for the activation memory a quantized model is chosen to save.
                model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=checkpointing is not False)
            # A model's config may have turned checkpointing on as it loaded, which neither of the above turns off.
            if checkpointing is False and _checkpointing.enabled(model):
                _checkpointing.disable(model)
            # Again, so that LoRA's weights do not depend on what loading drew. The Trainer seeds only after they are drawn.
            _seed.settle(_seed.of(config))
            # Transformers names the weights of some models otherwise than it did as an adapter was saved.
            key_mapping = getattr(model, "_checkpoint_conversion_mapping", None)
            model, target_modules, param_counts = _apply_lora(model, lora, token_rows)
            if source is not None:
                _continue.check_orientation(model, source)
                _continue.load_weights(model, config["adapter_path"], device, key_mapping)
            trainer = _build_trainer(model, tokenizer, dataset, eval_dataset, config, device, dtype, quantization)
            accumulation = config.get("gradient_accumulation_steps", 1)
            if accumulation > 1 and not _accumulation.passes_num_items(type(model.get_base_model())):
                # The switch the Trainer documents for a model that ignores num_items_in_batch: the Trainer then divides
                # by the number of batches itself, and the model's own loss stays as it is.
                trainer.model_accepts_loss_kwargs = False
            progress = _progress_callback(on_progress) if on_progress is not None else None
            if progress is not None:
                trainer.add_callback(progress)
            patience = config.get("early_stopping_patience")
            stopping = _early_stopping.early_stopping(model, patience) if patience is not None else None
            if stopping is not None:
                trainer.add_callback(stopping)
            resume = _resume_point(config)
            _seed.refuse_other(resume, _seed.of(config))
            _refuse_other_layers(resume, model)
            provenance = dict(config.get("provenance") or {}, base_model_revision=revision)
            unknown = _provenance.unknown(resume, provenance)
            if config.get("save_strategy", "no") != "no":
                trainer.add_callback(_seed.record(_seed.of(config)))
                trainer.add_callback(_provenance.record(provenance, unknown))
            metrics = trainer.train(resume_from_checkpoint=resume).metrics
            if progress is not None and progress.stopped:
                # Nothing is saved: an adapter cut short is not the one that was asked for.
                raise BackendError("training", "training was stopped by the progress callback")
            steps = trainer.state.global_step
            completed_epochs = round(trainer.state.epoch)
            if stopping is not None:
                # Before the evaluation below, which then measures the weights that are saved.
                stopping.restore()
                trainer.remove_callback(stopping)
            # Taken before the evaluation below, which would log the last epoch's eval_loss a second time.
            history = _history(trainer.state.log_history)
            if progress is not None:
                trainer.remove_callback(progress)
            if eval_dataset is not None:
                metrics = dict(metrics, **trainer.evaluate())
                if stopping is not None:
                    _early_stopping.require_finite(metrics["eval_loss"], "for the adapter of the best epoch")

        with stage("adapter_save"):
            model.save_pretrained(output_dir)
            # Checkpoints only serve resuming an interrupted run. Once the adapter is saved they would
            # just travel with it wherever the adapter directory is saved or shared.
            shutil.rmtree(_trainer_dir(output_dir), ignore_errors=True)

        result = _result(
            config, device, dtype, target_modules, param_counts, metrics, steps, len(dataset), skipped, eval_skipped
        )
        result["history"] = history
        result["quantization"] = quantization
        result["base_model_revision"] = revision
        result["unknown_provenance"] = unknown
        result["eval_examples"] = len(eval_dataset) if eval_dataset is not None else None
        result["completed_epochs"] = completed_epochs
        result["gradient_accumulation_steps"] = accumulation
        result["gradient_checkpointing"] = _checkpointing.enabled(model.get_base_model())
        result["eval_batch_size"] = trainer.args.per_device_eval_batch_size if eval_dataset is not None else None
        result["best_epoch"] = stopping.best_epoch if stopping is not None else None
        # Patience running out at the last epoch cut nothing short.
        result["stopped_early"] = stopping.stopped and steps < trainer.state.max_steps if stopping is not None else None
        return result
    finally:
        model = None
        gc.collect()
        _device.empty_cache(device)


def _progress_callback(on_progress):
    import json

    from transformers import TrainerCallback

    from . import _finite

    class Progress(TrainerCallback):
        stopped = False

        def on_log(self, args, state, control, logs=None, **kwargs):
            entry = _history_entry(dict(logs or {}, step=state.global_step))
            if entry is None:
                return

            entry["total_steps"] = state.max_steps
            # Only a JSON string crosses to the caller, as everywhere else at this boundary.
            if on_progress(json.dumps(_finite(entry), allow_nan=False)) == STOP:
                self.stopped = True
                control.should_training_stop = True

    return Progress()


def _history(log_history):
    entries = (_history_entry(log) for log in log_history)
    return [entry for entry in entries if entry is not None]


def _history_entry(log):
    # The Trainer also logs a summary of the whole run, which holds neither a loss of a step nor an eval_loss.
    values = {key: log[key] for key in HISTORY_KEYS if key in log}
    if "loss" not in values and "eval_loss" not in values:
        return None

    return dict({"step": log.get("step"), "epoch": log.get("epoch")}, **values)


def _load_dataset(config, tokenizer, name):
    return _data.load_tokenized_dataset(
        config[name + "_path"],
        tokenizer,
        text_field=config.get("text_field", "text"),
        max_length=config.get("max_length", 512),
        dataset_format=config.get(name + "_format") or config.get("dataset_format", "text"),
        train_on_prompt=bool(config.get("train_on_prompt", False)),
        name=name,
    )


def _token_rows(config, tokenizer, model, target_modules):
    # A base model trained on messages must learn to write the chat template's end-of-turn token, which it may
    # never have produced. Qwen2.5-Coder-0.5B trained with LoRA alone still never wrote it, so the token's embedding
    # rows are trained alongside: the input row and the output row, which PEFT covers on its own when tied.
    if config.get("dataset_format") != "messages":
        return None

    token = _chat.missing_end_of_turn(tokenizer, model.generation_config)
    if token is None:
        return None

    embeddings = model.get_input_embeddings()
    output = model.get_output_embeddings()
    names = {module: name for name, module in model.named_modules()}
    modules = [module for module in (embeddings, output) if module is not None]
    # PEFT puts either LoRA or token rows on a module, not both, and a module given to LoRA is adapted already.
    free = [module for module in modules if not _lora_targets(names[module], target_modules)]
    if output is None or output.weight is embeddings.weight:
        # A list puts the rows on the input embeddings and the output layer tied to them alike. With LoRA on either,
        # the rows are left out: on top of LoRA on a tied output layer, they made the merged model drift further
        # from the adapter than LoRA alone did.
        return [token] if len(free) == len(modules) else None
    return {names[module]: [token] for module in free} or None


def _input_embeddings_name(model):
    embeddings = model.get_input_embeddings()
    return next(name for name, module in model.named_modules() if module is embeddings)


def _lora_targets(name, target_modules):
    # As PEFT matches a list of target modules: the whole name, or its last dotted parts. None leaves the choice
    # to PEFT, whose defaults never include the embeddings or the output layer, and neither does all-linear.
    if target_modules == ALL_LINEAR:
        return False
    return any(name == target or name.endswith("." + target) for target in target_modules or [])


def _lora_config(lora, token_rows=None):
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=lora.get("r", 8),
        lora_alpha=lora.get("alpha", 16),
        lora_dropout=lora.get("dropout", 0.05),
        # None lets PEFT pick per-architecture defaults (e.g. q_proj/v_proj).
        target_modules=lora.get("target_modules"),
        trainable_token_indices=token_rows,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )


def _apply_lora(model, lora, token_rows=None):
    from peft import get_peft_model
    from peft.utils import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING

    model_type = getattr(model.config, "model_type", None)
    if lora.get("target_modules") is None and model_type not in TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING:
        raise BackendError(
            "training",
            "PEFT has no default target modules for %s models; leave target_modules: out to train every linear layer, "
            "or give the names of those to train" % model_type,
        )

    try:
        model = get_peft_model(model, _lora_config(lora, token_rows))
    except (ValueError, NotImplementedError) as error:
        if lora.get("target_modules") not in (None, ALL_LINEAR):
            raise
        # Left to PEFT, so what stands in the way is not something that was asked for.
        raise BackendError(
            "training",
            "PEFT cannot tell by itself which layers of %s models to train with these options: %s. Give target_modules: "
            "(--target-modules in the CLI) the names of some, such as q_proj and v_proj" % (model_type, error),
        ) from error
    model.print_trainable_parameters()

    target_modules = model.peft_config["default"].target_modules
    if isinstance(target_modules, (set, frozenset)):
        target_modules = sorted(target_modules)
    elif isinstance(target_modules, str):
        target_modules = [target_modules]
    else:
        target_modules = list(target_modules)

    return model, target_modules, model.get_nb_trainable_parameters()


def _saves_memory(config):
    return config.get("gradient_accumulation_steps", 1) > 1 or config.get("gradient_checkpointing") is True


def _build_trainer(model, tokenizer, dataset, eval_dataset, config, device, dtype, quantization=None):
    from transformers import Trainer, TrainingArguments

    batch_size = config.get("batch_size", 4)
    # A 4-bit model has checkpointing from prepare_model_for_kbit_training, so the Trainer is not to turn it on again.
    checkpointing = config.get("gradient_checkpointing") is True and not quantization
    # Transformers' default for evaluation is 8 whatever the training batch is, and the loss it reports is a mean over
    # batches, so it depends on their size: only runs asking to save memory evaluate at their own batch size.
    eval_batch_size = min(8, batch_size) if _saves_memory(config) else 8
    args = TrainingArguments(
        output_dir=_trainer_dir(config["output_dir"]),
        num_train_epochs=config.get("epochs", 3),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 1),
        learning_rate=config.get("learning_rate", 2e-4),
        logging_steps=config.get("logging_steps", 5),
        logging_strategy="steps",
        eval_strategy="epoch" if eval_dataset is not None else "no",
        save_strategy=config.get("save_strategy", "no"),
        report_to=[],
        seed=_seed.of(config),
        bf16=(dtype == "bfloat16"),
        fp16=False,
        dataloader_pin_memory=(device == "cuda"),
        use_cpu=(device == "cpu"),
        optim="adamw_torch",
        **_checkpointing.training_arguments(checkpointing),
    )
    return Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        data_collator=_collator(tokenizer),
    )


def _result(config, device, dtype, target_modules, param_counts, metrics, steps, num_examples, skipped, eval_skipped):
    trainable_params, total_params = param_counts
    effective = dict(config)
    effective["device"] = device
    effective["lora"] = dict(config.get("lora", {}))
    effective["lora"]["target_modules"] = target_modules

    return {
        "adapter_path": config["output_dir"],
        "base_model": config["base_model"],
        "device": device,
        "dtype": dtype,
        "train_runtime_seconds": float(metrics.get("train_runtime", 0.0)),
        "final_loss": float(metrics.get("train_loss", 0.0)),
        "eval_loss": float(metrics["eval_loss"]) if "eval_loss" in metrics else None,
        "num_examples": int(num_examples),
        "skipped_examples": int(skipped),
        "eval_skipped_examples": int(eval_skipped) if eval_skipped is not None else None,
        "steps": int(steps),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "effective_config": effective,
    }


def _trainer_dir(output_dir):
    return os.path.join(output_dir, ".trainer")


def _resume_point(config):
    if not config.get("resume_from_checkpoint"):
        return None

    from transformers.trainer_utils import get_last_checkpoint

    # A finished run removes its checkpoints, so there may be nothing to resume; train from the start then.
    trainer_dir = _trainer_dir(config["output_dir"])
    return get_last_checkpoint(trainer_dir) if os.path.isdir(trainer_dir) else None


def _refuse_other_layers(checkpoint, model):
    """Raises unless the checkpoint to resume, if any, holds the weights that this model trains.

    The Trainer loads those whose names match and leaves the rest as they were drawn. It fails only later, for the number of
    parameters its optimizer has, which may even be the same. The weights are compared rather than the configs, which name
    the same layers in several ways.
    """
    weights = os.path.join(checkpoint, "adapter_model.safetensors") if checkpoint is not None else None
    if weights is None or not os.path.isfile(weights):
        return

    from peft import get_peft_model_state_dict
    from safetensors import safe_open

    with safe_open(weights, framework="pt") as saved:
        begun = {name: tuple(saved.get_slice(name).get_shape()) for name in saved.keys() if _trained(name)}
    state = get_peft_model_state_dict(model, save_embedding_layers=False)
    asked = {name: tuple(tensor.shape) for name, tensor in state.items() if _trained(name)}
    # Of trained token rows, the weights have neither the names nor the numbers of the tokens.
    if begun != asked or _token_indices(checkpoint) != _plain(model.peft_config["default"].trainable_token_indices):
        raise BackendError(
            "training",
            "the checkpoint to resume trains other layers or tokens, or another rank, than this run would; resume with the target_modules: "
            "and rank: it began with. Before RPEFT 0.21, a run that gave no target_modules: had what is now target_modules: nil "
            "(--target-modules peft-defaults in the CLI)",
        )


def _token_indices(checkpoint):
    with open(os.path.join(checkpoint, "adapter_config.json"), encoding="utf-8") as f:
        return json.load(f).get("trainable_token_indices")


def _plain(value):
    """As it reads from a config that was saved."""
    return json.loads(json.dumps(value))


def _trained(name):
    return "lora_" in name or "trainable_tokens" in name


def _collator(tokenizer):
    # Labels come with each example rather than from the pad token id, as DataCollatorForLanguageModeling
    # derives them. Tokenizers without a pad token of their own pad with EOS (see _models.load_tokenizer),
    # and many that have one reuse EOS too, so the EOS that ends each example would never be learned.
    def collate(features):
        import torch

        labels = [list(feature["labels"]) for feature in features]
        batch = tokenizer.pad(
            [{key: value for key, value in feature.items() if key != "labels"} for feature in features],
            return_tensors="pt",
        )
        width = batch["input_ids"].shape[1]
        padded = []
        for example in labels:
            padding = [_data.IGNORED] * (width - len(example))
            padded.append(padding + example if tokenizer.padding_side == "left" else example + padding)
        batch["labels"] = torch.tensor(padded, dtype=torch.long)
        return batch

    return collate
