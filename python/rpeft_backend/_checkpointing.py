"""Gradient checkpointing under the name the installed Transformers has for it.

Transformers 5.23 renamed it activation checkpointing. The old names warn on every use and go in version 6, where
asking a model for one with a default would silently answer that checkpointing is off.
"""


def enabled(model):
    if hasattr(type(model), "is_activation_checkpointing"):
        return bool(model.is_activation_checkpointing)
    return bool(getattr(model, "is_gradient_checkpointing", False))


def disable(model):
    if hasattr(model, "activation_checkpointing_disable"):
        model.activation_checkpointing_disable()
    else:
        model.gradient_checkpointing_disable()


def training_arguments(value):
    """The keyword argument that turns checkpointing on or off in TrainingArguments."""
    from transformers import TrainingArguments

    if "activation_checkpointing" in TrainingArguments.__dataclass_fields__:
        return {"activation_checkpointing": value}
    return {"gradient_checkpointing": value}
