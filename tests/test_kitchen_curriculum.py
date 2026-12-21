import numpy as np
import pytest

from robopolicy.kitchen_curriculum import mug_acquisition_mask


def test_acquisition_ends_at_first_sustained_carry_not_base_motion_or_a_transient():
    control = np.zeros((15, 12))
    control[1:4, 11] = 1
    control[4, [10, 11]] = 1
    control[7:11, [10, 11]] = 1
    assert mug_acquisition_mask(control).tolist() == [True] * 7 + [False] * 8
    control[:, 10] = -1
    assert not mug_acquisition_mask(control).any()


def test_curriculum_rejects_another_body_contract():
    with pytest.raises(ValueError, match="12-control"):
        mug_acquisition_mask(np.zeros((19, 34)))
