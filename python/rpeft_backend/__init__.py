"""Private Python backend for the RPEFT Ruby gem.

Imported through PyCall; not a public API. Every facade function takes
a JSON string and returns a JSON string, so only plain strings cross
the PyCall boundary. The one callable that crosses, train_lora's
on_progress, is itself handed JSON strings only.

This module must stay importable without torch installed: all heavy
imports live inside function bodies, and diagnostics() reports what is
missing instead of failing.
"""

import json
import math
import os
import sys

from . import _printable

__version__ = "0.16.0"


def _dumps(value):
    # json.dumps writes NaN and Infinity, which are not JSON and which the Ruby side cannot parse.
    # A diverged run reports such losses, so they cross as null rather than failing the whole call.
    return json.dumps(_finite(value), allow_nan=False)


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _repair_sys_executable():
    # PyCall embeds Python inside the Ruby process, so sys.executable
    # points at the Ruby binary. multiprocessing (used by datasets for
    # its resource tracker) would then spawn Ruby instead of Python.
    # Repair it from the PYTHON environment variable that PyCall honors.
    python = os.environ.get("PYTHON")
    if not python or not os.path.isfile(python):
        return
    if "python" in os.path.basename(sys.executable):
        return

    import multiprocessing

    sys.executable = python
    multiprocessing.set_executable(python)


_repair_sys_executable()
_printable.install()


def train_lora(config_json, on_progress=None):
    """on_progress, if given, is called with a JSON string per logged step and may return "stop"."""
    from . import _training, _versions

    _versions.require_minimums()

    return _dumps(_training.train_lora(json.loads(config_json), on_progress))


def train_lora_detached(config_json, on_progress=None):
    """train_lora for one of several runs: failures are data, and what the run held is free once it returns."""
    from . import _loaded, _training, _versions

    def train_checked(config):
        _versions.require_minimums()
        return _training.train_lora(config, on_progress)

    return _loaded.returning_errors(train_checked, config_json, _dumps, collect=True)


def merge_lora(config_json):
    from . import _merge, _versions

    _versions.require_minimums()

    return _dumps(_merge.merge_lora(json.loads(config_json)))


def generate(config_json, on_text=None):
    """on_text, if given, is called with a JSON string per step, holding the text written since, and may return "stop"."""
    from . import _generate, _versions

    _versions.require_minimums()

    return _dumps(_generate.generate(json.loads(config_json), on_text))


def open_model(config_json):
    """Loads a model that stays loaded under the handle returned, for generate_loaded, until close_model."""
    from . import _loaded, _versions

    def open_checked(config):
        _versions.require_minimums()
        return _loaded.open_model(config)

    return _loaded.returning_errors(open_checked, config_json, _dumps)


def generate_loaded(config_json, on_text=None):
    """on_text as for generate."""
    from . import _loaded, _versions

    def generate_checked(config):
        _versions.require_minimums()
        return _loaded.generate_loaded(config, on_text)

    return _loaded.returning_errors(generate_checked, config_json, _dumps)


def close_model(config_json):
    """Without the version check, so that nothing can fail before the model is let go."""
    from . import _loaded

    return _loaded.returning_errors(_loaded.close_model, config_json, _dumps)


def check_dataset(config_json):
    from . import _check, _versions

    _versions.require_minimums()

    return _dumps(_check.check_dataset(json.loads(config_json)))


def evaluate(config_json, on_example):
    """on_example is called with a JSON string per example evaluated and may return "stop"."""
    from . import _evaluate, _versions

    _versions.require_minimums()

    return _dumps(_evaluate.evaluate(json.loads(config_json), on_example))


def download_adapter(config_json):
    from . import _hub

    return _dumps(_hub.download_adapter(json.loads(config_json)))


def push_to_hub(config_json):
    from . import _hub

    return _dumps(_hub.push_to_hub(json.loads(config_json)))


def detect_device(config_json="{}"):
    from . import _device

    config = json.loads(config_json)
    return _dumps(_device.resolve_device(config.get("device")))


def chat_format(config_json):
    from . import _chat, _versions

    _versions.require_minimums()

    return _dumps(_chat.chat_format(json.loads(config_json)))


def diagnostics():
    from . import _diagnostics

    return _dumps(_diagnostics.diagnostics())
