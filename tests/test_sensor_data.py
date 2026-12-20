import json

import numpy as np
import pytest
import torch

from robopolicy.sensor_data import SensorRun, sensor_splits

pytest.importorskip("roboscenario.sensor_capture")
from roboscenario.mobile_trials import collect
from roboscenario.sensor_capture import capture


@pytest.fixture
def run(tmp_path):
    source = tmp_path / "raw"
    frames = tmp_path / "capture"
    collect(source, room="vacuum_apartment", steps=5)
    capture(source, frames, rate=10, control_hz=20, effects={"lidar_dropout": 0.2})
    return SensorRun(source, frames)


def test_training_pair_and_read_integrity(run):
    data = sensor_splits({"train": [run]}, channels=["lidar_range_m"])["train"]
    assert len(data) == 9  # three passing trials, three chunks per trial
    last = data[2]
    assert last["action_valid"].tolist() == [True, False]
    assert set(last["observations"]) == {"lidar_range_m"}
    assert not last["valid"]["lidar_range_m"].all()
    assert torch.isfinite(last["observations"]["lidar_range_m"]).all()
    expert = json.loads((run.source / "attempts.json").read_bytes())["attempts"][0]
    actual = torch.cat([data[i]["action"][data[i]["action_valid"]] for i in range(3)])
    np.testing.assert_allclose(actual, expert["wheel_radians"])
    batch = next(iter(torch.utils.data.DataLoader(data, batch_size=3)))
    model = torch.nn.Linear(360, 4)
    before = model.weight.detach().clone()
    opt = torch.optim.Adam(model.parameters())
    pred = model(batch["observations"]["lidar_range_m"]).reshape(3, 2, 2)
    loss = (pred - batch["action"])[batch["action_valid"]].square().mean()
    loss.backward()
    opt.step()
    assert torch.isfinite(loss) and not torch.equal(before, model.weight)
    (run.capture / "observations/000/000002.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="after verification"):
        data[0]


def test_split_leakage_and_privileged_labels(run, tmp_path):
    other = tmp_path / "other"
    capture(run.source, other, control_hz=20, seed=5, extra=[{"kind": "imu", "part": "scanner"}])
    with pytest.raises(ValueError, match="multiple splits"):
        sensor_splits(
            {"train": [run], "test": [SensorRun(run.source, other)]}, channels=["lidar_range_m"]
        )
    with pytest.raises(ValueError, match="Missing observation"):
        sensor_splits({"train": [run]}, channels=["lidar_shape"])
    with pytest.raises(ValueError, match="unique sensor"):
        sensor_splits({"train": [run]}, channels=["previous_action"])
    path = run.capture / "manifest.json"
    data = json.loads(path.read_bytes())
    data["trials"][-1]["outcome"]["passed"] = True
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="differs from replay"):
        sensor_splits({"train": [run]}, channels=["lidar_range_m"])


def test_distinct_room_split(run, tmp_path):
    src = tmp_path / "other_raw"
    dest = tmp_path / "other_frames"
    collect(src, room="robot_cafe", steps=4)
    capture(src, dest, control_hz=20, rate=10, select=["lidar"])
    parts = sensor_splits(
        {"train": [run], "test": [SensorRun(src, dest)]}, channels=["lidar_range_m"]
    )
    assert len(parts["train"]) == 9 and len(parts["test"]) == 6
    assert parts["train"][0]["action"].shape == parts["test"][0]["action"].shape


def test_camera_contract(tmp_path):
    from types import SimpleNamespace

    channels = ["wrist_rgb", "wrist_depth_m"]
    frames = []
    from hashlib import sha256

    folder = tmp_path / "observations"
    folder.mkdir()
    for i in range(2):
        path = folder / f"{i}.npz"
        np.savez(
            path,
            wrist_rgb=np.zeros((48, 64, 3), np.uint8),
            wrist_depth_m=np.ones((48, 64)),
            previous_action=np.zeros((i, 2)),
        )
        frames.append(
            dict(file=path.name, tick=i, observation_sha256=sha256(path.read_bytes()).hexdigest())
        )
    trial = dict(
        frames=frames,
        start_group="a",
        outcome={"passed": True},
        instruction="lift",
        action="position",
        control_hz=20,
    )
    runs = {"train": [SimpleNamespace(capture=tmp_path, verified_trials=lambda: [trial])]}
    dataset = sensor_splits(runs, channels=channels, camera_sizes={"wrist": [64, 48]})["train"]
    assert dataset[0]["observations"]["wrist_rgb"].shape == (3, 48, 64)
    for sizes in ({"wrist": [48, 64]}, {"room": [64, 48]}, {"wrist": [True, 48]}):
        with pytest.raises(ValueError):
            sensor_splits(runs, channels=channels, camera_sizes=sizes)


def test_fixture_effort_is_never_a_robot_demonstration():
    from types import SimpleNamespace

    probe = dict(action="fixture_effort", outcome={"passed": True}, start_group="fixture")
    run = SimpleNamespace(verified_trials=lambda: [probe])
    with pytest.raises(ValueError, match="Empty split"):
        sensor_splits({"train": [run]}, channels=["room_rgb"])
