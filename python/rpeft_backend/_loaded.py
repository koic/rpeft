"""Models kept loaded between calls, each under a handle that the Ruby side holds.

Failures leave here as data rather than as exceptions (see returning_errors): Ruby would keep a Python exception as
the cause of its own, and the exception's traceback would keep the model, its tensors, and the request alive.
"""

import gc
import itertools
import json
import sys
import traceback

from . import _device, _generate
from ._errors import BackendError, stage

_models = {}
_handles = itertools.count(1)


def open_model(config):
    resolved = _device.resolve_device(config.get("device"))
    device = resolved["device"]
    tokenizer, model = _generate.load(config, device, resolved["dtype"])

    # Registered last, so that a failure registers nothing.
    handle = next(_handles)
    _models[handle] = (tokenizer, model, device)
    return {"handle": handle, "device": device}


def generate_loaded(config, on_text=None):
    if config["handle"] not in _models:
        raise BackendError("generation", "the model is not loaded")
    tokenizer, model, device = _models[config["handle"]]

    with stage("generation"):
        import torch

        if config.get("seed") is not None:
            torch.manual_seed(config["seed"])

        messages = config.get("messages")
        if messages:
            prompt = _generate.prepare(tokenizer, model, messages=messages)
        else:
            prompt = _generate.prepare(tokenizer, model, prompt=config["prompt"])
        answer = _generate.complete(tokenizer, model, device, prompt, _generate.options(tokenizer, config), on_text)

    return {"completion": answer["text"], "new_tokens": answer["new_tokens"]}


def close_model(config):
    # Removing the entry comes first and cannot fail, so the model is closed whatever happens after.
    _models.pop(config["handle"], None)
    gc.collect()
    return {}


def returning_errors(function, config_json, dumps, collect=False):
    """function's result as JSON, or its failure as {"error": ...}, with what either kept in memory given back.

    collect is for a function that can leave reference cycles behind when it succeeds, as training does with callbacks.
    """
    error = None
    result = None
    try:
        result = function(json.loads(config_json))
    except Exception as failure:
        error = _as_data(failure)

    # Only now that the exception is gone does nothing refer to the failed call's tensors; inside the handler its
    # traceback still would, and emptying the cache would free nothing.
    if error is not None or collect:
        gc.collect()
    try:
        _empty_caches()
    except Exception as failure:
        # The call is done: a generation keeps its answer, and only closing, which did nothing else, reports this.
        if error is None and function is close_model:
            error = _as_data(failure)
    return dumps({"error": error} if error is not None else result)


def _as_data(failure):
    # A BackendError wraps what a library raised, which is what the Ruby error's cause shows.
    original = failure.__cause__ if isinstance(failure, BackendError) and failure.__cause__ is not None else failure
    return {
        "stage": getattr(failure, "stage", None),
        "message": str(failure),
        "type": type(original).__name__,
        "detail": str(original),
        "traceback": "".join(traceback.format_exception(type(failure), failure, failure.__traceback__)),
    }


def _empty_caches():
    # Which device a failed open meant to use may be unknown, so every one that is in use is emptied.
    torch = sys.modules.get("torch")
    if torch is None:
        return
    if torch.cuda.is_available():
        _device.empty_cache("cuda")
    if torch.backends.mps.is_available():
        _device.empty_cache("mps")
