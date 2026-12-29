import gc
import json

from . import _chat, _data, _device, _generate, _models
from ._errors import BackendError, stage

# What on_example returns to end the evaluation early.
STOP = "stop"


def evaluate(config, on_example):
    """Answers each example with the adapter, then with the adapter disabled, and passes both to on_example.

    The base model is the same one loaded, with PEFT's disable_adapter, so it costs no second copy in memory and is
    loaded exactly as the adapter's base. Both answers are generated with the same options.
    """
    resolved = _device.resolve_device(config.get("device"))
    device = resolved["device"]

    model = None
    try:
        _check_base_weights_untouched(config["adapter_path"])
        config = dict(config, revision=_models.commit(config["model"]))
        tokenizer, model = _generate.load(config, device, resolved["dtype"])
        examples = _examples(tokenizer, model, config)
        generation_options = _generate.options(tokenizer, {"max_new_tokens": config["max_new_tokens"]})

        evaluated = 0
        for number, example in enumerate(examples, 1):
            with stage("generation"):
                fine_tuned = _generate.complete(tokenizer, model, device, example["prompt"], generation_options)
                with model.disable_adapter():
                    baseline = _generate.complete(tokenizer, model, device, example["prompt"], generation_options)

            evaluated = number
            entry = {
                "number": number,
                "total": len(examples),
                "prompt": example["prompt"]["text"],
                "expected": example["expected"],
                "fine_tuned": fine_tuned,
                "baseline": baseline,
            }
            if on_example(json.dumps(entry)) == STOP:
                break

        return {"examples": evaluated, "device": device, "base_model_revision": config["revision"]}
    finally:
        model = None
        gc.collect()
        _device.empty_cache(device)


def _check_base_weights_untouched(adapter_path):
    """Refuses an adapter that saves weights of the base model itself, such as resized embeddings.

    Loading it overwrites those weights, and disable_adapter leaves them so, which would score a changed model as the
    base model. LoRA weights, trained token rows, and modules_to_save are kept apart from the base weights and
    disabled with the adapter; whatever else the adapter holds is a base weight, as is anything it saves for the base
    weights a wrapped module keeps.
    """
    with stage("model_load"):
        from peft import PeftConfig

        kept = PeftConfig.from_pretrained(adapter_path).modules_to_save or ()
        if isinstance(kept, str):
            kept = (kept,)
        for key in _saved_weight_names(adapter_path):
            if _apart_from_base_weights(key, kept):
                continue
            raise BackendError(
                "model_load",
                "the adapter saves the base model's own %s, which stays when the adapter is disabled, "
                "so its base model cannot be evaluated alongside it" % key,
            )


def _apart_from_base_weights(key, kept):
    parts = key.split(".")
    # A LoRA layer and a modules_to_save wrapper keep the module they wrap under these names.
    if "base_layer" in parts or "original_module" in parts:
        return False
    if any(part.startswith("lora_") for part in parts) or key.endswith(".token_adapter.trainable_tokens_delta"):
        return True
    # modules_to_save names a module whose whole copy is saved, its children's weights included.
    modules = [".".join(parts[:end]) for end in range(1, len(parts))]
    return any(module == name or module.endswith("." + name) for module in modules for name in kept)


def _saved_weight_names(adapter_path):
    # Read from the safetensors header alone where there is one: an adapter holding modules_to_save, such as a whole
    # output layer, would otherwise be read into memory once for this check and again to be loaded.
    import os

    from peft.utils import SAFETENSORS_WEIGHTS_NAME, load_peft_weights

    weights_file = os.path.join(adapter_path, SAFETENSORS_WEIGHTS_NAME)
    if os.path.isfile(weights_file):
        from safetensors import safe_open

        with safe_open(weights_file, framework="pt") as weights:
            return list(weights.keys())
    return list(load_peft_weights(adapter_path, device="cpu"))


def _examples(tokenizer, model, config):
    """Each example's prepared prompt and the answer expected to it, all checked before anything is generated."""
    with stage("dataset"):
        records = _data.read_jsonl(config["dataset_path"], limit=config.get("limit"))
        if not records:
            raise BackendError("dataset", "the evaluation dataset has no examples")

        examples = []
        for number, record in enumerate(records, 1):
            # JSON lets a lone surrogate such as \ud800 through as text, which the tokenizer refuses and the Ruby side
            # refuses once the answers come back, so the example is refused before anything reads it.
            try:
                json.dumps(record, ensure_ascii=False).encode("utf-8")
            except UnicodeEncodeError:
                raise BackendError("dataset", "example %d holds a lone surrogate, such as \\ud800, which is not text" % number)

            # The expected answer is what generating the trained answer would give back, decoded the same way.
            if config["dataset_format"] == "messages":
                messages = _transcript(record, number)
                prompt = _generate.prepare(tokenizer, model, messages=messages[:-1])
                expected = _chat.trained_reply(tokenizer, messages, _stop_ids(prompt, model))
                if expected is None:
                    raise BackendError(
                        "dataset",
                        "example %d: the chat template renders the earlier turns differently once the reply follows, "
                        "so the reply the model learns cannot be located" % number,
                    )
            else:
                prompt_text, completion = _completion(record, number)
                prompt = _generate.prepare(tokenizer, model, prompt=prompt_text)
                expected = _chat.as_generated(tokenizer, completion, _stop_ids(prompt, model))

            examples.append({"prompt": prompt, "expected": expected})
        return examples


def _stop_ids(prompt, model):
    return prompt["eos_token_ids"] or _chat.stop_token_ids(model.generation_config)


def _transcript(record, number):
    messages = record.get("messages") if isinstance(record, dict) else None
    well_formed = isinstance(messages, list) and all(
        isinstance(message, dict) and isinstance(message.get("content"), str) for message in messages
    )
    if not well_formed or len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise BackendError(
            "dataset",
            "example %d: an evaluation transcript must end with the assistant's reply, after at least one other message, "
            "and every message needs a string content" % number,
        )
    return messages


def _completion(record, number):
    prompt = record.get("prompt") if isinstance(record, dict) else None
    completion = record.get("completion") if isinstance(record, dict) else None
    if not isinstance(prompt, str) or not isinstance(completion, str):
        raise BackendError("dataset", "example %d: an evaluation example needs a prompt and its expected answer" % number)
    return prompt, completion
