import numpy as np
import pytest
import torch

from robopolicy.action_response import ActionResponse, ResponseGate, adverse_response


def test_forecast_consumes_proposed_actions_and_supports_training():
    torch.manual_seed(4)
    for vision in (False, True):
        model = ActionResponse(vision=vision)
        images = torch.zeros((2, 3, 32, 32, 3), dtype=torch.uint8) if vision else None
        hand = torch.zeros((2, 5))
        commands = torch.zeros((2, 8, 7))
        commands[1, :4, 0] = .4
        result = model(images, hand, commands)
        assert result.shape == (2, 3)
        assert not torch.allclose(result[0], result[1])
        result.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_deficit_is_directional():
    expected = [[.03, 0, 0]] * 4
    actual = [[0, 0, 0], [.02, 0, 0], [.04, 0, 0], [-.02, 0, 0]]
    assert adverse_response(expected, actual) == pytest.approx([.03, .01, 0, .05])
    with pytest.raises(ValueError, match="finite"):
        adverse_response([np.nan, 0, 0], [0, 0, 0])


def test_gate_is_bounded_and_passes_normal_responses():
    gate = ResponseGate(.01, cooldown=32)
    assert not gate.check(8, [.03, 0, 0], [.045, 0, 0])
    assert gate.check(24, [.03, 0, 0], [0, 0, 0])
    assert not gate.check(40, [.03, 0, 0], [0, 0, 0])
    assert gate.check(56, [.03, 0, 0], [0, 0, 0])
    assert gate.checked == 3
    assert gate.interruptions == 2
