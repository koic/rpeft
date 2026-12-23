"""The seed of a training run, and its record in the checkpoints."""

import json
import os

from ._errors import BackendError, stage

# What the Trainer was given before the seed could be chosen, and so what a checkpoint without a record was trained with.
DEFAULT = 42


def of(config):
    return config.get("seed", DEFAULT)


def settle(seed):
    # In a stage, as this is where a missing Transformers comes to light.
    with stage("model_load"):
        from transformers import set_seed

        set_seed(seed)


def record(seed):
    """A callback that has the Trainer write the seed into the trainer_state.json of every checkpoint."""
    from transformers import TrainerCallback
    from transformers.trainer_callback import ExportableState

    class TrainingSeed(TrainerCallback, ExportableState):
        def state(self):
            return {"args": {"seed": seed}, "attributes": {}}

        def on_train_begin(self, args, state, control, **kwargs):
            # The state resumed from a checkpoint without the record lacks this entry, which the Trainer looks up as it saves.
            state.stateful_callbacks["TrainingSeed"] = self.state()

    return TrainingSeed()


def refuse_other(checkpoint, seed):
    """Raises unless the checkpoint to resume, if any, was trained with this seed.

    The Trainer would go on in the order of the seed given, from weights and generators of the other.
    """
    if checkpoint is None:
        return
    with open(os.path.join(checkpoint, "trainer_state.json"), encoding="utf-8") as f:
        recorded = json.load(f).get("stateful_callbacks", {}).get("TrainingSeed")
    saved = recorded["args"]["seed"] if recorded else DEFAULT
    if saved != seed:
        raise BackendError(
            "training", "the checkpoint to resume was trained with seed: %s, not %s; resume with the same seed:" % (saved, seed)
        )
