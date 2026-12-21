import numpy as np
import pytest
import torch

from robopolicy.transactional_replan import GuardedRefresh, compatible_prefix, preview


def test_a_rejected_proposal_leaves_fallback_bit_exact():
    torch.manual_seed(11)
    expected = torch.randn(3)
    torch.manual_seed(11)
    preview(lambda: torch.randn((4, 3)).numpy())
    assert torch.equal(torch.randn(3), expected)


def test_a_committed_proposal_consumes_exactly_one_draw():
    torch.manual_seed(15)
    proposal = preview(lambda: torch.randn((2, 3)).numpy())
    sent = proposal.commit()
    next_draw = torch.randn(2)
    torch.manual_seed(15)
    assert np.array_equal(sent, torch.randn((2, 3)).numpy())
    assert torch.equal(next_draw, torch.randn(2))
    with pytest.raises(RuntimeError, match="already"):
        proposal.commit()


def test_reject_mode_reversal_or_opposite_motion():
    a = np.zeros((8, 12), np.float32)
    a[:, 0] = .6
    cfg = dict(binary=(6, 11), position=(0, 1, 2))
    assert compatible_prefix(a, a.copy(), **cfg)
    b = a.copy()
    b[1, 6] = 1.0
    assert not compatible_prefix(a, b, **cfg)
    b = a.copy()
    b[:, 0] = -.6
    assert not compatible_prefix(a, b, **cfg)


def test_refresh_preserves_the_boundary_and_regular_sampling_stream():
    gate = GuardedRefresh(binary=(6, 11), position=(0, 1, 2))
    original = np.zeros((7, 12), np.float32)

    def predict():
        proposal = np.zeros((16, 12), np.float32)
        proposal[:, 2] = torch.rand(1).item()
        return proposal

    torch.manual_seed(31)
    expected_next_regular_draw = torch.rand(1)
    torch.manual_seed(31)
    accepted = gate.consider(original, predict)
    assert (gate.queries, gate.accepted) == (1, 1)
    assert accepted.shape == original.shape
    assert np.all(accepted[:, 2] > 0) and not original.any()
    assert torch.equal(torch.rand(1), expected_next_regular_draw)


def test_refresh_skips_short_suffix_and_leaves_incompatible_motion_untouched():
    gate = GuardedRefresh(binary=(6, 11), position=(0, 1, 2))
    original = np.zeros((7, 12), np.float32)
    reversal = original.copy()
    reversal[:, 11] = 1
    assert gate.consider(original[:3], lambda: reversal) is None
    assert gate.consider(original, lambda: reversal) is None
    assert (gate.queries, gate.accepted) == (1, 0)
    assert not original.any()
