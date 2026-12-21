"""Observation-only execution sessions for chunked robot policies."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class ObservationWindow:
    """Time-aligned policy inputs. The simulator and its task score stay outside."""

    step: int
    instruction: str
    state: np.ndarray
    images: Mapping[str, np.ndarray]

    def __post_init__(self):
        if (
            type(self.step) is not int
            or self.step < 0
            or not isinstance(self.instruction, str)
            or not self.instruction.strip()
        ):
            raise ValueError("An observation needs a nonnegative step and an instruction")
        state = np.asarray(self.state)
        if state.ndim != 2 or not len(state) or state.dtype.kind != "f":
            raise ValueError("Robot state must be a floating-point history [time, channels]")
        if not np.isfinite(state).all():
            raise ValueError("Robot state contains nonfinite values")
        state = state.view()
        state.setflags(write=False)
        images = {}
        for camera, frames in self.images.items():
            frames = np.asarray(frames)
            if (
                not isinstance(camera, str)
                or not camera
                or frames.dtype != np.uint8
                or frames.ndim != 4
                or len(frames) != len(state)
                or frames.shape[-1] != 3
                or not min(frames.shape[1:3])
            ):
                raise ValueError(
                    "Camera histories must be named RGB uint8 [time, height, width, 3]"
                )
            frames = frames.view()
            frames.setflags(write=False)
            images[camera] = frames
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "images", MappingProxyType(images))

    def fingerprint(self) -> str:
        """Hash the actual policy inputs, in a stable order and without simulator state."""
        digest = hashlib.sha256()

        def field(payload):
            digest.update(len(payload).to_bytes(8, "little"))
            digest.update(payload)

        field(json.dumps([self.step, self.instruction], ensure_ascii=False).encode())
        for name, data in [("state", self.state), *sorted(self.images.items())]:
            field(json.dumps([name, data.dtype.str, data.shape]).encode())
            field(data.tobytes(order="C"))
        return digest.hexdigest()


Evidence = Callable[[ObservationWindow], float | None]
Predictor = Callable[[ObservationWindow, str], np.ndarray]


class EffectCadence:
    """Temporarily replan more often when an observed action effect misses its forecast."""

    def __init__(self, *, forecast_steps=8, short_steps=2, recovery_steps=24, tolerance=0.045):
        if not (0 < short_steps < forecast_steps <= recovery_steps) or (
            not np.isfinite(tolerance) or tolerance <= 0
        ):
            raise ValueError("Invalid cadence durations or effect tolerance")
        self.forecast_steps = forecast_steps
        self.short_steps = short_steps
        self.recovery_steps = recovery_steps
        self.tolerance = tolerance
        self.recovery_left = 0
        self.trigger_count = 0
        self.short_chunks = 0

    def choose(self, remaining):
        """Return the next chunk length without mutating the episode state."""
        if remaining < 1:
            raise ValueError("An executable chunk needs at least one remaining step")
        if self.recovery_left:
            return min(remaining, self.short_steps, self.recovery_left)
        return min(remaining, self.forecast_steps)

    def observe(self, executed, forecast, movement):
        """Compare only an entire forecast with public motion in the same coordinate frame."""
        if not 0 < executed <= self.forecast_steps:
            raise ValueError("Unexpected executed chunk duration")
        if self.recovery_left:
            self.short_chunks += 1
            self.recovery_left = max(0, self.recovery_left - executed)
            return
        if executed < self.forecast_steps:
            return
        expected = np.asarray(forecast, dtype=np.float32)
        actual = np.asarray(movement, dtype=np.float32)
        if expected.ndim != 1 or not expected.size or expected.shape != actual.shape:
            raise ValueError("Forecast and public observed effect need matching position vectors")
        if not np.isfinite(expected).all() or not np.isfinite(actual).all():
            raise ValueError("The action effect was nonfinite")
        deviation = np.linalg.norm(actual - expected)
        tolerance = max(self.tolerance, 0.25 * np.linalg.norm(expected))
        if deviation > tolerance:
            self.trigger_count += 1
            self.recovery_left = self.recovery_steps


class ContactRefiner:
    """Refine an imminent closure toward a recent policy-predicted hand position."""

    def __init__(self, motion_matrix):
        matrix = np.asarray(motion_matrix, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 4.0:
            raise ValueError("Expected a stable three-axis hand-motion calibration")
        self.inverse = np.linalg.inv(matrix)
        self.target = None
        self.expires = -1
        self.start = None
        self.closed = False
        self.edited = 0

    def observe_forecast(self, step, position, delta, probability):
        """Use model probabilities and public position only, never object-pose metadata."""
        if self.closed or self.start is not None or probability < 0.8:
            return
        position, delta = np.asarray(position), np.asarray(delta)
        if position.shape != (3,) or delta.shape != (3,) or not np.isfinite(position + delta).all():
            raise ValueError("Expected finite public position and learned displacement")
        if np.linalg.norm(delta) <= 0.20:
            target = position + delta
            if self.target is not None and step < self.expires and np.linalg.norm(target - self.target) < .10:
                target = self.target * .65 + target * .35
            self.target = target
            self.expires = step + 24

    def adjust(self, step, position, motion, close, *, arm_only=True):
        """Make a bounded pre-close correction or pass the policy command through."""
        if not close:
            self.closed = False
            return motion, close
        already_closed = self.closed
        if not already_closed and arm_only and self.target is not None:
            delta = self.target - np.asarray(position)
            if np.isfinite(delta).all() and .035 < np.linalg.norm(delta) < .15:
                if self.start is None and step < self.expires:
                    self.start = step
                if self.start is not None and step - self.start < 18:
                    steer = self.inverse @ (delta * 0.30)
                    self.edited += 1
                    return np.clip(steer, -.58, .58).astype(np.float32), False
        self.closed = True
        self.start = None
        self.target = None
        return motion, close


@dataclass(frozen=True)
class Milestone:
    """Require sustained visual/proprio evidence before adopting the next instruction.

    The evidence function returns a confidence in [0, 1], or None when it
    cannot observe the required state. An absent or weak observation clears
    pending evidence. A completed milestone remains latched for the episode.
    """

    name: str
    next_instruction: str
    evidence: Evidence
    threshold: float = 0.5
    confirmations: int = 2
    dwell_steps: int = 0
    next_predictor: Predictor | None = None

    def __post_init__(self):
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or not isinstance(self.next_instruction, str)
            or not self.next_instruction.strip()
            or not callable(self.evidence)
            or not 0 <= self.threshold <= 1
            or type(self.confirmations) is not int
            or self.confirmations < 1
            or type(self.dwell_steps) is not int
            or self.dwell_steps < 0
            or (self.next_predictor is not None and not callable(self.next_predictor))
        ):
            raise ValueError("Invalid observable milestone")


@dataclass(frozen=True)
class ChunkDecision:
    actions: np.ndarray
    effective_instruction: str
    pending_milestone: str | None
    confidence: float | None
    streak: int
    transition: str | None
    executor: str


class ChunkSession:
    """One episode of inference. Recreate the session and detectors after reset."""

    def __init__(
        self,
        predictor: Predictor,
        *,
        action_dim: int,
        execute_steps: int,
        milestones: tuple[Milestone, ...] = (),
    ):
        if type(action_dim) is not int or action_dim < 1:
            raise ValueError("action_dim must be a positive integer")
        if type(execute_steps) is not int or execute_steps < 1:
            raise ValueError("execute_steps must be a positive integer")
        if not callable(predictor):
            raise ValueError("Provide a callable chunk predictor")
        self.predictor = predictor
        self._active_predictor = predictor
        self._executor = "base"
        self.action_dim = action_dim
        self.execute_steps = execute_steps
        self.milestones = tuple(milestones)
        if len({m.name for m in self.milestones}) != len(self.milestones):
            raise ValueError("Milestone names must be distinct")
        self._index = 0
        self._streak = 0
        self._first_confirmed = None
        self._goal = None
        self._effective = None
        self._last_step = -1

    def decide(self, observation: ObservationWindow, *, remaining_steps: int) -> ChunkDecision:
        if type(remaining_steps) is not int or remaining_steps < 1:
            raise ValueError("remaining_steps must be a positive integer")
        if observation.step <= self._last_step:
            raise ValueError("Observations must advance within an episode")
        if self._goal is None:
            self._goal = self._effective = observation.instruction
        elif self._goal != observation.instruction:
            raise ValueError("Start a new session when the requested instruction changes")
        self._last_step = observation.step
        stage = self.milestones[self._index] if self._index < len(self.milestones) else None
        confidence = None
        transition = None
        streak = 0
        if stage:
            evidence = stage.evidence(observation)
            if evidence is not None:
                confidence = float(evidence)
                if not 0.0 <= confidence <= 1.0:
                    raise ValueError("Milestone evidence must be in [0, 1] or None")
            if confidence is None or confidence < stage.threshold:
                self._streak = 0
                self._first_confirmed = None
            else:
                if self._first_confirmed is None:
                    self._first_confirmed = observation.step
                self._streak += 1
                streak = self._streak
                if (
                    streak >= stage.confirmations
                    and observation.step - self._first_confirmed >= stage.dwell_steps
                ):
                    self._effective = stage.next_instruction
                    self._active_predictor = (
                        self.predictor if stage.next_predictor is None else stage.next_predictor
                    )
                    self._executor = "base" if stage.next_predictor is None else stage.name
                    transition = stage.name
                    self._index += 1
                    self._streak = 0
                    self._first_confirmed = None
        actions = np.asarray(self._active_predictor(observation, self._effective))
        take = min(self.execute_steps, remaining_steps)
        if (
            actions.ndim != 2
            or actions.shape[1] != self.action_dim
            or len(actions) < take
            or actions.dtype.kind != "f"
            or not np.isfinite(actions).all()
        ):
            raise ValueError(
                f"Predictor returned an invalid action chunk with shape {actions.shape}"
            )
        return ChunkDecision(
            actions[:take].copy(),
            self._effective,
            stage.name if stage else None,
            confidence,
            streak,
            transition,
            self._executor,
        )
