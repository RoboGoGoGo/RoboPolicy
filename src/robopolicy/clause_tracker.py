"""Conservative, observation-grounded progress memory for explicit task sequences."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

_CONNECTOR = re.compile(r"(?:[.!?;,]\s*then\b|\band then\b)\s*", re.IGNORECASE)


def explicit_clauses(instruction: str) -> tuple[str, ...]:
    """Preserve semantic clauses verbatim. Never supply a model-generated action."""
    parts = tuple(x.strip() for x in _CONNECTOR.split(instruction.strip()) if x.strip())
    return parts if 2 <= len(parts) <= 5 else ()


@dataclass(frozen=True)
class VisibleFact:
    label: str
    confidence: float

    def __post_init__(self):
        if self.label not in ("yes", "no", "unknown") or not 0 <= self.confidence <= 1:
            raise ValueError("Expected a constrained visual answer and a probability")


class ClauseTracker:
    """Advance one clause after two separately sampled positive observations.

    The tracker is episode-local. It never gets the native success flag, task
    ID, simulator state, seeded geometry, or a list of benchmark subtasks.
    """

    def __init__(self, instruction: str, *, interval=64, first_check=96, threshold=.90):
        if interval < 1 or first_check < 1 or not .5 < threshold < 1:
            raise ValueError("Invalid visual verification cadence")
        self.instruction = instruction
        self.clauses = explicit_clauses(instruction)
        self.index = 0
        self.poll_after = first_check
        self.interval = interval
        self.threshold = threshold
        self.streak = 0
        self.last_step = -1
        self.events = []

    def condition(self, step: int, verify: Callable[[str], VisibleFact]) -> str:
        if step <= self.last_step:
            raise ValueError("Clause progress requires fresh, ordered observations")
        self.last_step = step
        if not self.clauses:
            return self.instruction
        if step >= self.poll_after and self.index + 1 < len(self.clauses):
            clause = self.clauses[self.index]
            self.poll_after = step + self.interval
            result = verify(clause)
            yes = result.label == "yes" and result.confidence >= self.threshold
            self.streak = self.streak + 1 if yes else 0
            self.events.append({"step": step, "clause_index": self.index, "label": result.label,
                                "confidence": result.confidence, "transition": self.streak == 2})
            if self.streak == 2:
                self.index += 1
                self.streak = 0
        # Before verification, let the pretrained policy act on its full goal.
        if self.index == 0:
            return self.instruction
        rest = self.clauses[self.index:]
        return ". Then ".join(x.rstrip(".!?;,") for x in rest)+"."
