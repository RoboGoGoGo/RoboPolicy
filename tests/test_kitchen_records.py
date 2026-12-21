"""Archived episode checks must work without any RoboScenario installation."""

import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def records(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("kitchen_records")


def test_teacher_stage_alignment(records):
    payload = {
        "schema": "roboscenario-teacher-stages-v1",
        "task": "drawer",
        "archive_sha256": "a" * 64,
        "action_steps": 4,
        "segments": [{"stage": "turn", "first_action": 0, "stop_action": 4}],
    }
    args = dict(task="drawer", archive_sha256="a" * 64, steps=4)
    assert records.verify_stages(payload, **args) == payload["segments"]
    payload["segments"][0]["first_action"] = 1
    with pytest.raises(ValueError, match="ordered partition"):
        records.verify_stages(payload, **args)


def test_checkpoint_requires_intact_weights_and_disjoint_layouts(records, tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"example")
    model = {
        "schema": "robopolicy-kitchen-bc-v1",
        "weights_sha256": records.sha256(weights),
        "provenance": {
            "kept": [
                dict(sha256="a", layout=1, seed=1, style=1),
                dict(sha256="b", layout=2, seed=2, style=1),
            ]
        },
        "split": {"train": ["a"], "offline_layout_holdout": ["b"]},
        "validation_layouts": [2],
    }
    path = tmp_path / "checkpoint.json"
    path.write_text(json.dumps(model))
    assert records.checkpoint_identity(tmp_path)["seen_layouts"] == {1, 2}
    model["provenance"]["kept"][0]["layout"] = 2
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="floor plans"):
        records.checkpoint_identity(tmp_path)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights changed"):
        records.checkpoint_identity(tmp_path)
