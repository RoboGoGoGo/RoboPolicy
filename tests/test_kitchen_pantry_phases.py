import numpy as np
import pytest

from robopolicy.kitchen_pantry_phases import PHASES, aligned_pantry_phases


def test_action_aligned_pantry_phase_labels():
    rows = [{"stage":stage,"first_action":i*2,"stop_action":i*2+2} for i,stage in enumerate(
        ("approach","grasp","lift","bring-to-station","above-package-target","load-target-worktop","retreat"),
    )]
    np.testing.assert_array_equal(aligned_pantry_phases(rows,14),np.arange(len(PHASES)).repeat(2))
    with pytest.raises(ValueError,match="cover all"):
        aligned_pantry_phases(rows,15)
    with pytest.raises(ValueError,match="known action-phase timeline"):
        aligned_pantry_phases([*rows[:2],{**rows[2],"stage":"unexpected"},*rows[3:]],14)
