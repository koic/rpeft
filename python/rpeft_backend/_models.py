from ._errors import stage


def load_tokenizer_and_model(base_model, dtype, device, trust_remote_code=False):
    with stage("model_load"):
        import torch
        from transformers import AutoModelForCausalLM

        tokenizer = load_tokenizer(base_model, trust_remote_code=trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=getattr(torch, dtype),
            trust_remote_code=trust_remote_code,
        )
        model = model.to(device)
        model.config.pad_token_id = tokenizer.pad_token_id

        return tokenizer, model


def load_tokenizer(base_model, trust_remote_code=False):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        base_model, use_fast=True, trust_remote_code=trust_remote_code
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
