import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def recovery_script(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("kitchen_drawer_recovery")


def recovery(recovery_script):
    probe = object.__new__(recovery_script.DrawerRecovery)
    probe.size = 32
    probe.cameras = {"left": object(), "right": object()}
    probe.net = lambda rgb: (
        torch.zeros(2, 8, 8),
        torch.tensor([4.0, 4.0]),
        torch.ones(2),
    )
    probe.reset()
    samples = {camera: np.zeros((32, 32, 3), dtype=np.uint8) for camera in probe.cameras}
    return probe, samples


def test_recovery_hands_off_only_after_repeated_centered_stereo(monkeypatch, recovery_script):
    probe, samples = recovery(recovery_script)
    monkeypatch.setattr(
        recovery_script, "triangulate", lambda *args, **kwargs: SimpleNamespace(
            point=np.array([0.03, 0.4, 0.07])
        )
    )
    assert all(probe.action(samples) is not None for _ in range(4))
    assert probe.action(samples) is None
    assert probe.action(samples) is None
    probe.reset()
    assert probe.action(samples) is not None


def test_recovery_has_a_fixed_native_action_budget(monkeypatch, recovery_script):
    probe, samples = recovery(recovery_script)
    monkeypatch.setattr(
        recovery_script, "triangulate", lambda *args, **kwargs: SimpleNamespace(
            point=np.array([0.17, 0.66, 0.07])
        )
    )
    for _ in range(65):
        action = probe.action(samples)
        assert action[:7] == [0.0] * 7
        assert 0 < action[7] < 0.27 and 0 < action[8] < 0.27
        assert action[9] == 0
        assert action[10:] == [1.0, 1.0]
    assert probe.action(samples) is None


def test_unseen_handle_falls_back_without_searching_blindly(recovery_script):
    probe, samples = recovery(recovery_script)
    probe.net = lambda rgb: (torch.zeros(2, 8, 8), torch.full((2,), -4.0), torch.ones(2))
    for _ in range(8):
        assert probe.action(samples)[:10] == [0.0] * 10
    assert probe.action(samples) is None
