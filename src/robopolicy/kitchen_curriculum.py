"""Training-only mug acquisition labels from the recorded Panda mobile controls."""

import numpy as np


def mug_acquisition_mask(actions, *, grip_index=10, base_mode_index=11):
    """Mark pre-carry actions when a demonstrated grasp is followed by sustained driving."""
    controls = np.asarray(actions)
    if controls.ndim != 2 or controls.shape[1] != 12:
        raise ValueError("The mug curriculum requires the recorded 12-control Panda mobile contract")
    carrying = (controls[:, grip_index] > 0.5) & (controls[:, base_mode_index] > 0.5)
    sustained = np.flatnonzero(carrying[:-2] & carrying[1:-1] & carrying[2:])
    return np.arange(len(controls)) < sustained[0] if len(sustained) else np.zeros(len(controls), dtype=bool)
