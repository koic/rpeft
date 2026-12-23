"""Goes on training an adapter that was saved, from its weights and the settings it was trained with.

The adapter may be anyone's, so nothing of its config is taken over as it is. The settings LoRA.train makes an adapter
from are read and checked, a new config is built from them as for a new adapter, and whatever else the old one holds
must be what the new one holds as well. Its weights file must hold exactly the weights PEFT will save again.
"""

import json
import math
import os
import re

from ._errors import BackendError, stage

CONFIG = "adapter_config.json"
WEIGHTS = ("adapter_model.safetensors", "adapter_model.bin")
# The settings a new config is built from.
SETTINGS = ("r", "lora_alpha", "lora_dropout", "target_modules", "trainable_token_indices")
# What does not say how the adapter works. fan_in_fan_out does, but PEFT sets it itself as it wraps the layers of some
# models, so it is compared once it has; see check_orientation.
UNCOMPARED = ("auto_mapping", "base_model_name_or_path", "inference_mode", "peft_version", "revision", "init_lora_weights", "fan_in_fan_out")
_NAME = re.compile(r"[\w.-]+", re.ASCII)


def read_config(adapter_path):
    # As JSON, and not with PeftConfig.from_pretrained, which drops the fields this version of PEFT does not know and
    # quotes a value it finds wrong in its error.
    with stage("training"), open(os.path.join(adapter_path, CONFIG), encoding="utf-8") as f:
        return json.load(f)


def settings(source, base_model, new_config):
    """The settings of a saved adapter as train_lora takes them, once its config is found to hold nothing else.

    new_config makes the config of a new adapter from them, which is what the rest is compared with.
    """
    lora = {
        "r": _checked(source, "r", _positive_integer),
        "alpha": _checked(source, "lora_alpha", _positive_number),
        "dropout": _checked(source, "lora_dropout", _share),
        "target_modules": _checked(source, "target_modules", _names),
    }
    token_rows = _checked(source, "trainable_token_indices", _token_rows)
    _check_the_rest(source, base_model, new_config(lora, token_rows))
    return lora, token_rows


def check_orientation(model, source):
    if bool(model.peft_config["default"].fan_in_fan_out) != bool(source.get("fan_in_fan_out")):
        raise _refused("fan_in_fan_out")


def check_end_of_turn(needed, configured, input_embeddings):
    """Raises unless the adapter trains the token rows a new one would be given for this dataset and base model."""
    if needed is None:
        return
    if isinstance(needed, list):
        # The input embeddings and the output layer are tied, and PEFT then trains the rows of both as one.
        covered = set(needed) <= set(_rows_of(configured, input_embeddings, input_embeddings))
    else:
        covered = all(set(tokens) <= set(_rows_of(configured, name, input_embeddings)) for name, tokens in needed.items())
    if not covered:
        raise BackendError(
            "training",
            "the base model never learned the token that ends a turn, and this adapter does not train it, so its replies would "
            "not stop; train a new adapter on the messages instead",
        )


def load_weights(model, adapter_path, device, key_mapping):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from peft.utils import load_peft_weights

    # PEFT would look for a file that is not here on the Hub, taking the path for the id of a repository.
    if not any(os.path.isfile(os.path.join(adapter_path, name)) for name in WEIGHTS):
        raise BackendError("training", "the adapter holds no weights (%s)" % " or ".join(WEIGHTS))

    weights = load_peft_weights(adapter_path, device=device, key_mapping=key_mapping)
    expected = get_peft_model_state_dict(model).keys()
    missing = len(expected - weights.keys())
    unexpected = len(weights.keys() - expected)
    if missing or unexpected:
        # One missing would keep the value it was made with. One of the base model's would change the base model for this
        # run alone, as it is not saved with the adapter.
        raise BackendError(
            "training",
            "the adapter's weights are not those its config describes: %d missing, %d unexpected" % (missing, unexpected),
        )
    set_peft_model_state_dict(model, weights)


def _checked(source, field, valid):
    value = source.get(field)
    if not valid(value):
        raise _refused(field)
    return value


def _positive_integer(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _positive_number(value):
    return _number(value) and value > 0


def _share(value):
    return _number(value) and 0 <= value < 1


def _name(value):
    return isinstance(value, str) and _NAME.fullmatch(value) is not None


def _names(value):
    # Not a regular expression, which PEFT takes as a string. The names go into the metadata and the model card.
    return isinstance(value, list) and len(value) > 0 and all(_name(name) for name in value)


def _tokens(value):
    return isinstance(value, list) and all(isinstance(token, int) and not isinstance(token, bool) and token >= 0 for token in value)


def _token_rows(value):
    if isinstance(value, dict):
        return all(_name(name) and _tokens(tokens) for name, tokens in value.items())
    return value is None or _tokens(value)


def _rows_of(configured, name, input_embeddings):
    if isinstance(configured, list):
        return configured if name == input_embeddings else []
    for key, tokens in (configured or {}).items():
        if name == key or name.endswith("." + key):
            return tokens
    return []


def _check_the_rest(source, base_model, config):
    # As PEFT writes it, so that the two are compared in the same form.
    new = json.loads(json.dumps(config.to_dict(), default=list))
    for field, value in source.items():
        if field in SETTINGS or field in UNCOMPARED:
            continue
        if field not in new:
            # A newer PEFT writes null, false, or nothing at all for what the adapter does not use.
            if value:
                raise BackendError(
                    "training",
                    "the adapter's config sets %s, which the installed PEFT does not know; upgrade it with "
                    "pip install --upgrade peft" % json.dumps(field[:80]),
                )
        elif value != new[field] and (value or new[field]):
            raise _refused(field)

    # The weights are loaded over what these set. Others change the base weights, or what is trained.
    if source.get("init_lora_weights", True) not in (True, False, "gaussian"):
        raise _refused("init_lora_weights")
    if source.get("revision") not in (None, "main") and source.get("base_model_name_or_path") == base_model:
        raise BackendError(
            "training",
            "the adapter was trained on a revision of its base model other than the default one, which is the one RPEFT loads; "
            "download that revision and give its directory as base_model: to Adapter.load (--model in the CLI)",
        )


def _refused(field):
    return BackendError(
        "training", "the adapter's config sets %s to something RPEFT does not train with, so it cannot go on with this adapter" % field
    )
