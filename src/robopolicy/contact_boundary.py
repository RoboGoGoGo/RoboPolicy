"""Replan on a real, settled change of grasp rather than a predicted tick alone."""

from __future__ import annotations

from collections import deque

import numpy as np


class ContactBoundary:
    """Track aperture at the native control rate using only commands and readback."""

    # Stable aperture in metres. A stable closed grip can be wider than an
    # empty one, so count a directional change rather than requiring zero width.
    minimum_motion = .015
    settle_spread = .003
    min_prefix = 8

    def __init__(self):
        self.triggers = 0
        self.widths = deque(maxlen=3)
        self.initial = 0.
        self.mode = None
        self.command_streak = 0

    def start(self, aperture):
        self.widths.clear()
        self.initial = float(aperture)
        self.mode = None
        self.command_streak = 0

    def observe(self, index, aperture, close):
        """Return whether it is time to get a fresh action chunk."""
        if self.mode != close:
            self.widths.clear()
            self.command_streak = 0
            self.mode = close
        self.command_streak += 1
        self.widths.append(float(aperture))
        if index < self.min_prefix or self.command_streak < 4 or len(self.widths) < 3:
            return False
        if max(self.widths) - min(self.widths) > self.settle_spread:
            return False
        change = self.initial - float(np.median(self.widths))
        if (change if close else -change) < self.minimum_motion:
            return False
        self.triggers += 1
        return True
