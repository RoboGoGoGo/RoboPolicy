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


def sensor_splits(runs, *, channels, robot=None):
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
    groups = {}
    pairs = {split: [] for split in runs}
    contract = None
    horizon = 0
    for split, inputs in runs.items():
        for run in inputs:
            for trial in run.verified_trials():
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
