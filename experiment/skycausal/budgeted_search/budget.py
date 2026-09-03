"""Deterministic work budgets for Phase 5C search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SearchBudget:
    max_rollouts: int | None = None
    max_transition_calls: int | None = None
    max_simulated_steps: int | None = None
    wall_clock_ms: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "max_rollouts",
            "max_transition_calls",
            "max_simulated_steps",
        ):
            value = getattr(self, name)
            if value is not None:
                normalized = int(value)
                if normalized <= 0:
                    raise ValueError(f"{name} must be positive when set")
                object.__setattr__(self, name, normalized)
        if self.wall_clock_ms is not None:
            runtime = float(self.wall_clock_ms)
            if runtime <= 0:
                raise ValueError(
                    "wall_clock_ms must be positive when set"
                )
            object.__setattr__(self, "wall_clock_ms", runtime)
        if all(
            value is None
            for value in (
                self.max_rollouts,
                self.max_transition_calls,
                self.max_simulated_steps,
                self.wall_clock_ms,
            )
        ):
            raise ValueError("at least one search budget must be specified")

    def permits(
        self,
        *,
        rollout_count: int,
        transition_count: int,
        simulated_steps: int,
        next_transition_count: int,
        next_simulated_steps: int,
    ) -> bool:
        if (
            self.max_rollouts is not None
            and rollout_count + 1 > self.max_rollouts
        ):
            return False
        if (
            self.max_transition_calls is not None
            and transition_count + next_transition_count
            > self.max_transition_calls
        ):
            return False
        if (
            self.max_simulated_steps is not None
            and simulated_steps + next_simulated_steps
            > self.max_simulated_steps
        ):
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_rollouts": self.max_rollouts,
            "max_transition_calls": self.max_transition_calls,
            "max_simulated_steps": self.max_simulated_steps,
            "wall_clock_ms": self.wall_clock_ms,
        }
