import gc

from . import _chat, _device, _models, _streaming
from ._errors import stage


def generate(config, on_text=None):
    resolved = _device.resolve_device(config.get("device"))
    device = resolved["device"]
    dtype = resolved["dtype"]

    model = None
    try:
        tokenizer, model = load(config, device, dtype)

        with stage("generation"):
            import torch

            if config.get("seed") is not None:
                torch.manual_seed(config["seed"])

            messages = config.get("messages")
            prompt = prepare(tokenizer, model, messages=messages) if messages else prepare(tokenizer, model, prompt=config["prompt"])
            answer = complete(tokenizer, model, device, prompt, options(tokenizer, config), on_text)

        return {
            "completion": answer["text"],
            "model": config["model"],
            "device": device,
            "new_tokens": answer["new_tokens"],
        }
    finally:
        model = None
        gc.collect()
        _device.empty_cache(device)


def load(config, device, dtype):
    """The tokenizer and the model, with the adapter at adapter_path, if given, applied on top of its base weights."""
    tokenizer, model = _models.load_tokenizer_and_model(
        config["model"],
        dtype=dtype,
        device=device,
        trust_remote_code=config.get("trust_remote_code", False),
        quantization=config.get("quantization"),
        revision=config.get("revision"),
    )

    adapter_path = config.get("adapter_path")
    if adapter_path:
        with stage("model_load"):
            from peft import PeftModel

            # PEFT places a model anew when its hf_device_map names the CPU, and by default it picks the largest device
            # it finds, the GPU over the one asked for. Given the device, it leaves the model there.
            model = PeftModel.from_pretrained(model, adapter_path, device_map={"": device})

    return tokenizer, model


def options(tokenizer, config):
    # Greedy decoding by default keeps the output deterministic for a given model and prompt, which demo scripts
    # rely on; temperature or top_p switches sampling on. A generation config asking for beam search keeps it, which
    # is deterministic too.
    generation_options = {
        "max_new_tokens": config.get("max_new_tokens", 64),
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if config.get("temperature") is not None:
        generation_options["temperature"] = float(config["temperature"])
        generation_options["do_sample"] = True
    if config.get("top_p") is not None:
        generation_options["top_p"] = float(config["top_p"])
        generation_options["do_sample"] = True
    return generation_options


def prepare(tokenizer, model, prompt=None, messages=None):
    """The text to complete, whether the tokenizer adds its special tokens to it, and the EOS ids to stop on.

    A transcript is rendered with its generation prompt, as the model was trained to answer it.
    """
    if messages is not None:
        return {
            "text": _chat.render(tokenizer, messages, add_generation_prompt=True),
            "add_special_tokens": not _chat.writes_special_tokens(tokenizer),
            "eos_token_ids": _chat.eos_token_ids_with_end_of_turn(tokenizer, model.generation_config),
        }

    return {
        "text": prompt,
        "add_special_tokens": True,
        "eos_token_ids": eos_token_ids_with_tokenizer_eos(tokenizer, model.generation_config),
    }


def complete(tokenizer, model, device, prompt, generation_options, on_text=None):
    """The completion of a prepared prompt, how many tokens it took, and whether max_new_tokens cut it off.

    on_text is called at every step, with a JSON string holding the text written since, and may return "stop".
    """
    import torch

    generation_options = dict(generation_options)
    if prompt["eos_token_ids"] is not None:
        generation_options["eos_token_id"] = prompt["eos_token_ids"]

    input_ids = torch.tensor([_models.encode(tokenizer, prompt["text"], prompt["add_special_tokens"])], device=device)
    inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    stops = prompt["eos_token_ids"] or _chat.stop_token_ids(model.generation_config)

    def cut(ids):
        # The answer ends at its first stop token. A generation returning several sequences pads a shorter one after it
        # to the length of the longest, which is not part of the answer.
        stop = next((index for index, token in enumerate(ids) if token in stops), None)
        return ids if stop is None else ids[: stop + 1]

    criteria = {}
    if on_text is not None:
        from transformers import StoppingCriteriaList

        pieces = _streaming.pieces(tokenizer, model, input_ids.shape[1], cut, generation_options, on_text)
        criteria["stopping_criteria"] = StoppingCriteriaList([pieces])
    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_options, **criteria)
    completion_ids = cut(output_ids[0][input_ids.shape[1]:].tolist())
    stopped = bool(completion_ids) and completion_ids[-1] in stops
    reached = len(completion_ids) >= generation_options["max_new_tokens"]
    # A generation config may force an EOS as the last token the limit allows, which ends an answer the model had not
    # finished. An answer at the limit then counts as cut off, even the rare one the model would have ended there.
    forced = getattr(model.generation_config, "forced_eos_token_id", None) is not None
    finished = stopped and not (reached and forced)
    text = str(tokenizer.decode(completion_ids, skip_special_tokens=True))
    if on_text is not None:
        pieces.finish(text)
    return {
        "text": text,
        "new_tokens": len(completion_ids),
        "cut_off": reached and not finished,
    }


def eos_token_ids_with_tokenizer_eos(tokenizer, generation_config):
    """The generation config's EOS ids with the tokenizer's EOS added, or None when it is there already.

    Text and instruction examples end with the tokenizer's EOS, which is what a fine-tuned model learns to stop with,
    but generate() stops on the generation config's EOS ids alone, and some models list another token there.
    """
    eos = getattr(tokenizer, "eos_token_id", None)
    configured = _chat.stop_token_ids(generation_config)
    if eos is None or eos in configured:
        return None
    return configured + [eos]
