"""Evaluate a new robot chunk without disturbing the fallback's RNG stream."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class Proposal:
    actions: np.ndarray
    torch_state: torch.Tensor = field(repr=False)
    cuda_state: torch.Tensor | None = field(repr=False)
    cuda_device: int | None = None
    committed: bool = False

    def commit(self):
        """Use the proposed continuation and advance the isolated sampling stream once."""
        if self.committed:
            raise RuntimeError("Proposal was already committed")
        self.committed = True
        torch.random.set_rng_state(self.torch_state)
        if self.cuda_device is not None:
            torch.cuda.set_rng_state(self.cuda_state, self.cuda_device)
        return self.actions


def preview(predict, *, cuda_device: int | None = None):
    """The caller must choose immediately, before anything else draws from these RNGs."""
    devices = [] if cuda_device is None else [cuda_device]
    with torch.random.fork_rng(devices=devices):
        actions = np.asarray(predict(), dtype=np.float32).copy()
        if actions.ndim != 2 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError("Expected a finite proposed action sequence")
        return Proposal(actions, torch.random.get_rng_state(),
                        (torch.cuda.get_rng_state(cuda_device) if devices else None), cuda_device)


def compatible_prefix(previous, proposed, *, binary, position, comparisons=4):
    """Reject discrete command reversals or strongly opposed translations.

    Channel identities come from the body adapter. This gate makes no claim
    of task completion, correctness, or collision free motion.
    """
    old, new = (np.asarray(x, dtype=np.float32) for x in (previous, proposed))
    if (old.ndim != 2 or new.ndim != 2 or old.shape[1] != new.shape[1]
            or not (np.isfinite(old).all() and np.isfinite(new).all()) or comparisons < 1):
        raise ValueError("Expected finite chunks from the same action interface")
    n = min(comparisons, len(old), len(new))
    if not n:
        return False
    if np.any((old[:n, binary] >= .5) != (new[:n, binary] >= .5)):
        return False
    old_delta = old[:n, position].mean(axis=0)
    new_delta = new[:n, position].mean(axis=0)
    strength = float(np.linalg.norm(old_delta)*np.linalg.norm(new_delta))
    return strength < .04 or float(old_delta @ new_delta) >= -.35*strength


class GuardedRefresh:
    """Replace a chunk suffix without moving the established next query boundary.

    The caller triggers once from fresh sensor evidence. Rejected refreshes do
    not change motion, and even accepted refreshes leave the regular sampling
    schedule's random stream unchanged. Keep the original robot action units.
    """

    def __init__(self, *, binary, position, minimum_remaining=4):
        if type(minimum_remaining) is not int or minimum_remaining < 1:
            raise ValueError("A refresh needs at least one remaining tick")
        self.binary = tuple(binary)
        self.position = tuple(position)
        self.minimum_remaining = minimum_remaining
        self.queries = 0
        self.accepted = 0

    def consider(self, remaining, predict, *, cuda_device=None):
        """Return a replacement of the same length, or None for unchanged motion."""
        if len(remaining) < self.minimum_remaining:
            return None
        self.queries += 1
        fresh = preview(predict, cuda_device=cuda_device).actions
        if len(fresh) < len(remaining) or not compatible_prefix(
                remaining, fresh, binary=self.binary, position=self.position):
            return None
        self.accepted += 1
        return fresh[:len(remaining)]
