"""Causal proprioceptive deltas with identical archive and streaming semantics."""

from collections import deque

import numpy as np

PROPRIO_LAGS = (4, 12)


def trajectory_features(sequence, lags=PROPRIO_LAGS):
    states = np.asarray(sequence, dtype=np.float32)
    if states.ndim != 2 or not len(states):
        raise ValueError("A proprio trajectory must contain at least one state vector")
    t = np.arange(len(states))
    return np.concatenate([states, *(states - states[np.maximum(t - lag, 0)] for lag in lags)], axis=1)


class ProprioHistory:
    def __init__(self, dimensions, lags=PROPRIO_LAGS):
        self.dimensions = dimensions
        self.lags = tuple(lags)
        if self.lags not in ((), PROPRIO_LAGS):
            raise ValueError("Unexpected checkpoint proprioceptive history contract")
        self.frames = deque(maxlen=max(self.lags, default=0) + 1)

    def reset(self):
        self.frames.clear()

    def append(self, frame):
        current = np.asarray(frame, dtype=np.float32)
        if current.shape != (self.dimensions,) or not np.isfinite(current).all():
            raise ValueError("Invalid public proprioceptive state")
        self.frames.append(current.copy())
        return np.concatenate([current, *(current - self.frames[max(0, len(self.frames) - 1 - lag)]
                                          for lag in self.lags)])
