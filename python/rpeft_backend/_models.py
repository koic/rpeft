import importlib.util
import os
import re

from . import _printable
from ._errors import BackendError, stage

QUANTIZATIONS = ("nf4",)


def commit(base_model):
    """The commit that the name of a model on the Hub stands for now, or None for a directory or where it cannot be told.

    Given to load_tokenizer_and_model as the revision, it is the one loaded. Asking the model afterwards tells nothing
    since Transformers 5.27, and the cache tells what the name stands for by then, which another process may have changed.
    """
    if os.path.isdir(base_model):
        return None
    try:
        from transformers.utils import cached_file

        name = os.path.basename(os.path.dirname(cached_file(base_model, "config.json")))
    except Exception:
        # Whatever is wrong with the model, loading it is what tells.
        return None
    return name if re.fullmatch(r"[0-9a-f]{40}", name) else None


def load_tokenizer_and_model(base_model, dtype, device, trust_remote_code=False, quantization=None, revision=None):
    with stage("model_load"):
        import torch
        from transformers import AutoModelForCausalLM

        _printable.cover_transformers()
        options = _quantization_options(quantization, dtype, device)
        pinned = {"revision": revision} if revision else {}
        if not options and saved_quantized(base_model, trust_remote_code, **pinned):
            # Transformers loads a checkpoint saved quantized as it was saved, onto CUDA where there is one unless told
            # otherwise, so it is told the device it would otherwise be moved to.
            options = {"device_map": {"": device}}
        tokenizer = load_tokenizer(base_model, trust_remote_code=trust_remote_code, **pinned)
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=getattr(torch, dtype),
            trust_remote_code=trust_remote_code,
            **pinned,
            **options,
        )
        # A quantized model is placed on the device as it loads, and cannot be moved afterwards.
        if not options:
            model = model.to(device)
        model.config.pad_token_id = tokenizer.pad_token_id

        return tokenizer, model


def saved_quantized(base_model, trust_remote_code=False, **pinned):
    """Whether the checkpoint's config holds a quantization_config, read without loading any weights."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(base_model, trust_remote_code=trust_remote_code, **pinned)
    # Where Transformers looks too (get_hf_quantizer): a composite model such as Gemma 3 may hold it in its text config.
    return (
        getattr(config, "quantization_config", None) or getattr(config.get_text_config(decoder=True), "quantization_config", None)
    ) is not None


def loaded_quantization(model):
    """How a loaded model is quantized: None in full precision, "nf4" in 4-bit NF4, or a description of anything else."""
    config = getattr(model.config, "quantization_config", None)
    if config is None and getattr(model, "hf_quantizer", None) is None:
        return None
    if getattr(model, "is_loaded_in_4bit", False):
        quant_type = config.get("bnb_4bit_quant_type") if isinstance(config, dict) else getattr(config, "bnb_4bit_quant_type", None)
        return "nf4" if quant_type == "nf4" else "4-bit %s" % quant_type
    if getattr(model, "is_loaded_in_8bit", False):
        return "8-bit"
    method = config.get("quant_method") if isinstance(config, dict) else getattr(config, "quant_method", None)
    return str(getattr(method, "value", method) or "quantized")


def _quantization_options(quantization, dtype, device):
    if quantization is None:
        return {}
    if quantization not in QUANTIZATIONS:
        raise BackendError("model_load", "unknown quantization: %s" % quantization)
    # Only quantized loading needs bitsandbytes, so it is not among the packages every user installs.
    if importlib.util.find_spec("bitsandbytes") is None:
        raise BackendError(
            "dependency", "quantization %s needs the bitsandbytes package: pip install bitsandbytes" % quantization
        )

    import torch
    from transformers import BitsAndBytesConfig

    # NF4 with nested quantization of its scales, as QLoRA trains it; the matrix products run in the device's dtype.
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=getattr(torch, dtype),
    )
    return {"quantization_config": config, "device_map": {"": device}}


def load_tokenizer(base_model, trust_remote_code=False, **pinned):
    from transformers import AutoTokenizer

    _printable.cover_transformers()
    tokenizer = AutoTokenizer.from_pretrained(
        base_model, use_fast=True, trust_remote_code=trust_remote_code, **pinned
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def encode(tokenizer, text, add_special_tokens=True, max_length=None):
    """Tokenizes text, with the special tokens the tokenizer puts in front, such as BOS, when asked.

    Those it puts at the end are left out. A tokenizer set to append EOS would otherwise end every prompt,
    which the model then continues from a finished text, and double the EOS placed after an answer.
    """
    options = {"truncation": True, "max_length": max_length} if max_length else {}
    leading = _leading_special_tokens(tokenizer) if add_special_tokens else []
    if leading is None:
        ids = tokenizer(text, add_special_tokens=True, **options)["input_ids"]
    else:
        ids = leading + tokenizer(text, add_special_tokens=False, **options)["input_ids"]
    return list(ids[:max_length] if max_length else ids)


def _leading_special_tokens(tokenizer):
    # Found by comparing a probe tokenized with and without special tokens. Looked up on every call rather
    # than cached, since a tokenizer's special token settings can change after it is loaded.
    probe = "a"
    plain = tokenizer(probe, add_special_tokens=False)["input_ids"]
    special = tokenizer(probe, add_special_tokens=True)["input_ids"]
    if plain:
        for start in range(len(special) - len(plain) + 1):
            if special[start : start + len(plain)] == plain:
                return list(special[:start])

    # The probe cannot be located among the special tokens, so they are left to the tokenizer.
    return None
