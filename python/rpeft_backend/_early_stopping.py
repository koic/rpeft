"""Stops training once the validation loss no longer improves, and gives the adapter of the best epoch back.

Transformers' own EarlyStoppingCallback gets the best weights back by loading a checkpoint, which needs the disk for
several of them and can move a quantized model to another device. An adapter is small enough to keep in memory instead.
"""

import math

from ._errors import BackendError


def early_stopping(model, patience):
    from transformers import TrainerCallback

    class EarlyStopping(TrainerCallback):
        best_loss = None
        best_epoch = None
        best_weights = None
        stopped = False
        without_improvement = 0

        def on_evaluate(self, args, state, control, metrics, **kwargs):
            epoch = round(state.epoch)
            loss = require_finite(metrics["eval_loss"], "at epoch %d" % epoch)
            if self.best_loss is None or loss < self.best_loss:
                self.best_loss = loss
                self.best_epoch = epoch
                self.best_weights = _copy_weights(model)
                self.without_improvement = 0
                return

            self.without_improvement += 1
            if self.without_improvement >= patience:
                self.stopped = True
                control.should_training_stop = True

        def restore(self):
            _restore_weights(model, self.best_weights)

    return EarlyStopping()


def require_finite(loss, when):
    """A diverged run has no loss to choose an epoch by, and every comparison with NaN is false."""
    if not math.isfinite(loss):
        raise BackendError("training", "the validation loss became %s %s, so no best epoch can be told" % (loss, when))
    return loss


def _copy_weights(model):
    from peft import get_peft_model_state_dict

    # The tensors returned are the live parameters, which training goes on to change. The embeddings are left out, as
    # they are frozen and the default looks the base model up on the Hub to decide; trained token rows are included.
    weights = get_peft_model_state_dict(model, save_embedding_layers=False)
    return {name: tensor.detach().to("cpu", copy=True) for name, tensor in weights.items()}


def _restore_weights(model, weights):
    from peft import set_peft_model_state_dict

    result = set_peft_model_state_dict(model, weights)

    # PEFT loads what matches and only reports the rest. The base model's weights are always reported missing, but
    # a trained one left out would keep its value of the last epoch. A tied parameter goes by several names.
    missing = set(result.missing_keys)
    names = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        if parameter.requires_grad:
            names.setdefault(id(parameter), []).append(name)
    left = [aliases[0] for aliases in names.values() if missing.issuperset(aliases)]
    if left or result.unexpected_keys:
        raise BackendError(
            "training",
            "the adapter of the best epoch could not be restored (missing: %s; unexpected: %s)"
            % (", ".join(left) or "none", ", ".join(result.unexpected_keys) or "none"),
        )
