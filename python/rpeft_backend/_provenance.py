"""What a training run came from, and its record in the checkpoints.

A run resumed from a checkpoint may have been given other data than the run that left it, or go on from another adapter
or another version of the base model. What the two do not agree on is unknown for the adapter that comes of them.
"""

import json
import os

CALLBACK = "TrainingProvenance"


def unknown(checkpoint, values):
    """The names of the values that do not hold for the whole run, sorted."""
    if checkpoint is None:
        return []
    with open(os.path.join(checkpoint, "trainer_state.json"), encoding="utf-8") as f:
        recorded = json.load(f).get("stateful_callbacks", {}).get(CALLBACK)
    if recorded is None:
        return sorted(values)
    saved = recorded["args"]
    return sorted(
        name for name, value in values.items() if name in saved["unknown"] or name not in saved["values"] or saved["values"][name] != value
    )


def record(values, unknown):
    """A callback that has the Trainer write both into the trainer_state.json of every checkpoint."""
    from transformers import TrainerCallback
    from transformers.trainer_callback import ExportableState

    class TrainingProvenance(TrainerCallback, ExportableState):
        def state(self):
            return {"args": {"values": values, "unknown": unknown}, "attributes": {}}

        def on_train_begin(self, args, state, control, **kwargs):
            # In place of that of the checkpoint resumed; see _seed.record.
            state.stateful_callbacks[CALLBACK] = self.state()

    return TrainingProvenance()
