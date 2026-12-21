"""Check path learning without importing a simulator or task metadata."""

import json

import numpy as np
import pytest

from robopolicy.path_bc import Factory, PathPolicy, learn


class Episodes(list):
    def summary(self):
        return {"control_hz": 25, "cameras": [{"mount": {"name": "front"}}]}


def sample(word, x, offset, count=12):
    rgb = np.zeros((count, 20, 20, 3), dtype=np.uint8)
    rgb[0, 6:10, x : x + 4] = [220, 50, 20]
    tcp = np.tile([0.3, 0.1, 0.42], (count, 1))
    action = np.tile([0.3 + offset, 0.1, 0.42, 0.0], (count, 1))
    return {"inputs": {"rgb": {"front": rgb}, "instruction": word, "tcp": tcp}, "action": action}


def frame(word, x):
    example = sample(word, x, 0)["inputs"]
    return {
        "instruction": word,
        "rgb": {"front": example["rgb"]["front"][0]},
        "tcp": example["tcp"][0],
    }


def test_learn_location_from_first_frame_only_and_repeatable_checkpoint(tmp_path):
    data = Episodes(sample("Move to A", i, 0.005 * i) for i in range(1, 15, 2))
    model = learn(data, ["front"])
    for row in data:
        row["inputs"]["rgb"]["front"][1:] = 255
        row["inputs"]["tcp"][1:] = 1000
    assert learn(data, ["front"]) == model
    path = tmp_path / "path.json"
    path.write_text(json.dumps(model))
    factory = Factory(path)
    action = factory()(frame("Move to A", 8))
    assert action.shape == (92, 4)
    np.testing.assert_allclose(action[:, 0], 0.34, atol=0.0002)
    assert factory()(frame("Move to A", 12))[0, 0] > 0.35
    path.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        factory()


def test_compose_words_without_goal_names_and_reject_unknown_requests():
    data = Episodes(
        [
            sample("Take A to X", 1, 0.01),
            sample("Take B to X", 1, 0.05),
            sample("Take A to Y", 1, 0.02),
            sample("Do nothing", 1, 0),
        ]
    )
    policy = PathPolicy(learn(data, ["front"]))
    np.testing.assert_allclose(policy(frame("Take B to Y", 7))[:, 0], 0.36)
    np.testing.assert_allclose(policy(frame("Do nothing", 7))[:, 0], 0.3)
    with pytest.raises(ValueError, match="outside"):
        policy(frame("Take C to X", 1))
    with pytest.raises(ValueError, match="outside"):
        policy(frame("Take X to B", 1))


def test_mean_of_repeated_paths_and_empty_camera_control():
    data = Episodes([sample("Push", 2, 0.01, count=9), sample("Push", 2, 0.03, count=15)])
    visible = PathPolicy(learn(data, ["front"]))
    np.testing.assert_allclose(visible(frame("Push", 2))[:, 0], 0.32)
    control = PathPolicy(learn(data, []))
    obs = frame("Push", 4)
    del obs["rgb"]
    obs["tcp"] += 0.1
    np.testing.assert_allclose(control(obs)[:, 0], 0.42)
    with pytest.raises(ValueError, match="successful"):
        learn(Episodes(), ["front"])
    with pytest.raises(ValueError, match="cameras"):
        learn(data, ["wrist"])


def test_file_operations_explain_missing_archive(monkeypatch, tmp_path):
    import sys

    from robopolicy.path_bc import evaluate, fit

    monkeypatch.setitem(sys.modules, "roboscenario_legacy", None)
    with pytest.raises(ValueError, match="docs/path-bc.md"):
        fit([tmp_path], tmp_path / "policy.json")
    with pytest.raises(ValueError, match="docs/path-bc.md"):
        evaluate(tmp_path / "policy.json", tmp_path, tmp_path / "rollout")
    assert not list(tmp_path.iterdir())
