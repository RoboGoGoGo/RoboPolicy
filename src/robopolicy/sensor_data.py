"""Verified, instruction-conditioned imitation pairs from RoboScenario sensors/2."""

import json
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SensorRun:
    source: Path
    capture: Path
    archive: Path | None = None

    def verified_trials(self):
        from roboscenario.room_rgbd_capture import local_file
        from roboscenario.sensor_capture import audit

        path = local_file(self.capture, "manifest.json")
        payload = path.read_bytes()
        doc = json.loads(payload)
        if doc["format"] != "roboscenario.sensors/2":
            raise ValueError("Recapture with sensors/2 for matching start groups")
        audit(self.source, self.capture, archive=self.archive)
        if local_file(self.capture, "manifest.json").read_bytes() != payload:
            raise ValueError("Sensor manifest changed during replay")
        return doc["trials"]


@dataclass(frozen=True)
class _Sample:
    path: Path
    digest: str
    tick: int

    def read(self):
        raw = self.path.read_bytes()
        if sha256(raw).hexdigest() != self.digest:
            raise ValueError(f"Observation changed after verification: {self.path}")
        return np.load(BytesIO(raw), allow_pickle=False)


class SensorDataset(Dataset):
    """One split of a shared control and observation contract. Use sensor_splits to build."""

    def __init__(self, pairs, channels, horizon):
        self.pairs = tuple(pairs)
        self.channels = channels
        self.horizon = horizon

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        instruction, before, after = self.pairs[index]
        inputs, valid = {}, {}
        with before.read() as obs:
            for name in self.channels:
                x = torch.from_numpy(obs[name])
                if x.dtype == torch.uint8:
                    x = x.permute(2, 0, 1).float() / 255
                else:
                    x = x.float()
                mask = torch.isfinite(x)
                inputs[name] = x.masked_fill(~mask, 0)
                valid[name] = mask
        with after.read() as following:
            target = torch.from_numpy(following["previous_action"]).float()
        n = after.tick - before.tick
        if len(target) != n or not torch.isfinite(target).all():
            raise ValueError("Invalid next action interval")
        action = torch.zeros(self.horizon, target.shape[1], dtype=torch.float32)
        action[:n] = target
        return {
            "instruction": instruction,
            "observations": inputs,
            "valid": valid,
            "action": action,
            "action_valid": torch.arange(self.horizon) < n,
        }


def _camera_contract(channels, sizes):
    expected = {}
    if sizes is None:
        return expected
    cameras = {}
    for key in channels:
        for suffix in ("_rgb", "_depth_m"):
            if key.endswith(suffix):
                cameras[key] = key.removesuffix(suffix)
    if not isinstance(sizes, dict) or set(sizes) != set(cameras.values()):
        raise ValueError("Declare dimensions for exactly the selected cameras")
    for key, camera in cameras.items():
        size = sizes[camera]
        if (
            not isinstance(size, (tuple, list))
            or len(size) != 2
            or any(type(d) is not int or not 1 <= d <= 4096 for d in size)
        ):
            raise ValueError(f"Invalid [width, height] for {camera}")
        w, h = size
        expected[key] = (h, w, 3) if key.endswith("_rgb") else (h, w)
    return expected


def sensor_splits(runs, *, channels, robot=None, camera_sizes=None):
    """Replay every input and enforce disjoint starts before producing training pairs.

    Provide a mapping from train, validation or test to lists of SensorRun.
    All requested splits must contain a successful matching demonstration.
    """
    from roboscenario.room_rgbd_capture import local_file

    if not runs or set(runs) - {"train", "validation", "test"}:
        raise ValueError("Choose train, validation or test")
    channels = tuple(channels)
    if not channels or len(set(channels)) != len(channels) or "previous_action" in channels:
        raise ValueError("Select unique sensor or proprioception channels")
    expected = _camera_contract(channels, camera_sizes)
    groups = {}
    pairs = {split: [] for split in runs}
    contract = None
    horizon = 0
    for split, inputs in runs.items():
        for run in inputs:
            for trial in run.verified_trials():
                # Direct fixture probes have observations but no robot commands.
                if trial["action"] == "fixture_effort":
                    continue
                group = trial["start_group"]
                if groups.setdefault(group, split) != split:
                    raise ValueError("Matched physical start appears in multiple splits")
                if robot is not None and trial["robot"] != robot:
                    continue
                if not trial["outcome"]["passed"]:
                    continue
                frames = [
                    _Sample(
                        local_file(run.capture, "observations/" + f["file"]),
                        f["observation_sha256"],
                        f["tick"],
                    )
                    for f in trial["frames"]
                ]
                with frames[0].read() as obs:
                    if set(channels) - set(obs.files):
                        raise ValueError(f"Missing observation channels for {trial['robot']}")
                    for key, shape in expected.items():
                        if obs[key].shape != shape:
                            raise ValueError(f"Expected {key} shape {shape}, got {obs[key].shape}")
                    spec = (
                        trial["action"],
                        trial["control_hz"],
                        trial.get("joints"),
                        obs["previous_action"].shape[1],
                        [(obs[k].shape, obs[k].dtype) for k in channels],
                    )
                if contract is not None and contract != spec:
                    raise ValueError("Incompatible control or sensor shapes. Select one robot.")
                contract = spec
                for before, after in zip(frames, frames[1:]):
                    pairs[split].append((trial["instruction"], before, after))
                    horizon = max(horizon, after.tick - before.tick)
    if not all(pairs.values()):
        raise ValueError("Empty split after selecting successful demonstrations")
    return {key: SensorDataset(rows, channels, horizon) for key, rows in pairs.items()}
