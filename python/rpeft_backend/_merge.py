import gc

from . import _chat, _models, _printable
from ._errors import BackendError, stage


def merge_lora(config):
    with stage("merge"):
        from peft import PeftConfig, PeftModel
        from peft.tuners.tuners_utils import BaseTunerLayer
        from transformers import AutoModelForCausalLM

        _printable.cover_transformers()
        adapter_path = config["adapter_path"]
        output_dir = config["output_dir"]
        base_model = config.get("base_model") or PeftConfig.from_pretrained(
            adapter_path
        ).base_model_name_or_path

        merged = None
        try:
            # A base checkpoint saved quantized loads quantized, and Transformers cannot save a model loaded so: it has
            # no reverse of the conversion it loaded the weights with. Refused before anything is loaded.
            if _models.saved_quantized(base_model):
                raise BackendError(
                    "merge",
                    "the base model %s is saved quantized, and a merge onto it cannot be saved; merge onto the same model "
                    "in full precision, given as base_model: to Adapter.load (--model in the CLI)" % base_model,
                )
            # Merging is elementwise weight math; CPU is
            # the memory-safest place for it and speed is irrelevant.
            # Said outright: left out, Transformers asks on stdin whether to run code a base model brings.
            base = AutoModelForCausalLM.from_pretrained(base_model, dtype="auto", trust_remote_code=False)
            model = PeftModel.from_pretrained(base, adapter_path)
            # From the base model, the same tokenizer generation with the adapter uses. The adapter
            # directory may carry a tokenizer and chat template of its own, which would otherwise
            # make the merged model behave differently from the adapter it was merged from.
            tokenizer = _models.load_tokenizer(base_model)
            # Only LoRA configs have trainable_token_indices; other PEFT adapters, such as LoHa, merge as before.
            peft_config = model.peft_config[model.active_adapter]
            trained_rows = _trained_rows(getattr(peft_config, "trainable_token_indices", None))
            # Embeddings given to LoRA through target_modules carry no token rows, as training leaves them to LoRA,
            # so only the dataset format recorded with the adapter tells that it learned the end of a turn there.
            lora_embeddings = any(
                isinstance(module, BaseTunerLayer)
                for module in (model.get_input_embeddings(), model.get_output_embeddings())
            )
            learned_by_lora = lora_embeddings and config.get("dataset_format") == "messages"
            merged = model.merge_and_unload()
            eos_token_ids = _chat.eos_token_ids_with_end_of_turn(tokenizer, merged.generation_config)
            if eos_token_ids is not None and (eos_token_ids[0] in trained_rows or learned_by_lora):
                # As instruction-tuned models ship it, so any tool that reads the generation config stops there.
                merged.generation_config.eos_token_id = eos_token_ids
            merged.save_pretrained(output_dir, safe_serialization=True)
            tokenizer.save_pretrained(output_dir)

            dtype = str(next(merged.parameters()).dtype).replace("torch.", "")
            return {"model_path": output_dir, "base_model": base_model, "dtype": dtype}
        finally:
            merged = None
            gc.collect()


def _trained_rows(token_indices):
    if isinstance(token_indices, dict):
        return {index for indices in token_indices.values() for index in indices}
    return set(token_indices or [])
