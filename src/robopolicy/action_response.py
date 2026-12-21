"""Learned short-horizon action response for observation-only execution."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

RESPONSE_SCHEMA = "robopolicy-action-response-v1"
RESPONSE_TICKS = 8
RESPONSE_SIDE = 32


class ActionResponse(nn.Module):
    """Forecast relative hand displacement given camera input and proposed arm ticks.

    The canonical input has three RGB views, hand XYZ and two gripper positions,
    and seven arm channels per tick (translation, rotation, gripper). It does not
    depend on the base policy's model or any simulator state.
    """

    def __init__(self, *, vision=True):
        super().__init__()
        self.vision = vision
        if vision:
            self.encode_views = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.SiLU(),
                nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
                nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
                nn.AdaptiveAvgPool2d(2), nn.Flatten(),
            )
        self.forecast = nn.Sequential(
            nn.Linear(5 + RESPONSE_TICKS * 7 + (384 if vision else 0), 128),
            nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 3),
        )

    def forward(self, images, hand, arm):
        n = len(hand)
        if hand.shape != (n, 5) or arm.shape != (n, RESPONSE_TICKS, 7):
            raise ValueError("Expected hand [batch,5] and arm [batch,8,7]")
        fields = [hand * 4, arm.reshape(n, -1)]
        if self.vision:
            if images.shape != (n, 3, RESPONSE_SIDE, RESPONSE_SIDE, 3):
                raise ValueError("Expected three 32x32 RGB views")
            views = images.reshape(n * 3, RESPONSE_SIDE, RESPONSE_SIDE, 3).permute(0, 3, 1, 2)
            fields.append(self.encode_views(views.float() / 127.5 - 1).reshape(n, -1))
        # Compute with normalized displacement internally, return world-scale metres.
        return self.forecast(torch.cat(fields, dim=-1)) * .04


def adverse_response(forecast, actual):
    """Unrealized motion along the predicted direction, in metres.

    Faster motion in the right direction should not shorten a chunk. Lateral
    drift with correct progress is outside this detector's claim.
    """
    expected = np.asarray(forecast, dtype=np.float32)
    observed = np.asarray(actual, dtype=np.float32)
    if expected.shape != observed.shape or expected.shape[-1:] != (3,):
        raise ValueError("Expected matched three-axis displacements")
    if not np.isfinite(expected).all() or not np.isfinite(observed).all():
        raise ValueError("Displacements must be finite")
    norm = np.linalg.norm(expected, axis=-1)
    return np.maximum(0, norm - np.sum(expected * observed, axis=-1) / np.maximum(norm, 1e-6))


class ResponseGate:
    """Allow at most one early observation-only replan per cooldown interval."""

    def __init__(self, threshold, *, cooldown=32):
        if not np.isfinite(threshold) or threshold <= 0 or cooldown < RESPONSE_TICKS:
            raise ValueError("Expected a positive threshold and a valid cooldown")
        self.threshold = threshold
        self.cooldown = cooldown
        self.next_eligible = 0
        self.checked = 0
        self.interruptions = 0

    def available(self, step):
        return step >= self.next_eligible

    def check(self, step, forecast, actual):
        if not self.available(step):
            return False
        self.checked += 1
        if adverse_response(forecast, actual) <= self.threshold:
            return False
        self.next_eligible = step + self.cooldown
        self.interruptions += 1
        return True
