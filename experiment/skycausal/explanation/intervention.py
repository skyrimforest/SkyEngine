"""Explicit local scheduling interventions used by explanations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from experiment.skycausal.solver_recipe import canonical_hash


ASSIGNMENT_INTERVENTION_SCHEMA_VERSION = (
    "skycausal.assignment-intervention.v1"
)
ROUTE_INTERVENTION_SCHEMA_VERSION = "skycausal.route-intervention.v1"


def _cell(value: tuple[int, int] | list[int]) -> tuple[int, int]:
    if len(value) != 2:
        raise ValueError("grid cell must have two coordinates")
    return int(value[0]), int(value[1])


@dataclass(frozen=True)
class AssignmentIntervention:
    task_id: int
    actual_agv_id: int
    alternative_agv_id: int
    schema_version: str = ASSIGNMENT_INTERVENTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != ASSIGNMENT_INTERVENTION_SCHEMA_VERSION:
            raise ValueError("unsupported assignment intervention schema")
        for name in ("task_id", "actual_agv_id", "alternative_agv_id"):
            value = int(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must not be negative")
            object.__setattr__(self, name, value)
        if self.actual_agv_id == self.alternative_agv_id:
            raise ValueError("assignment alternative must change AGV")

    @property
    def intervention_id(self) -> str:
        return (
            f"assignment:task-{self.task_id}:"
            f"agv-{self.actual_agv_id}->agv-{self.alternative_agv_id}"
        )

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "intervention_id": self.intervention_id,
            "task_id": self.task_id,
            "actual_agv_id": self.actual_agv_id,
            "alternative_agv_id": self.alternative_agv_id,
        }


@dataclass(frozen=True)
class RouteIntervention:
    agent_id: int
    task_id: int
    path: tuple[tuple[int, int], ...]
    max_override_steps: int
    label: str = "feasible_alternative"
    schema_version: str = ROUTE_INTERVENTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != ROUTE_INTERVENTION_SCHEMA_VERSION:
            raise ValueError("unsupported route intervention schema")
        object.__setattr__(self, "agent_id", int(self.agent_id))
        object.__setattr__(self, "task_id", int(self.task_id))
        object.__setattr__(
            self,
            "path",
            tuple(_cell(cell) for cell in self.path),
        )
        object.__setattr__(
            self,
            "max_override_steps",
            int(self.max_override_steps),
        )
        if self.agent_id < 0 or self.task_id < 0:
            raise ValueError("agent_id and task_id must not be negative")
        if len(self.path) < 2:
            raise ValueError("route intervention requires a nontrivial path")
        if self.max_override_steps <= 0:
            raise ValueError("max_override_steps must be positive")
        for origin, destination in zip(self.path, self.path[1:]):
            distance = (
                abs(origin[0] - destination[0])
                + abs(origin[1] - destination[1])
            )
            if distance != 1:
                raise ValueError(
                    "route path must contain adjacent non-wait cells"
                )

    @property
    def intervention_id(self) -> str:
        return (
            f"route:agv-{self.agent_id}:task-{self.task_id}:"
            f"{self.label}:{self.digest[:12]}"
        )

    @property
    def digest(self) -> str:
        return canonical_hash(
            {
                "schema_version": self.schema_version,
                "agent_id": self.agent_id,
                "task_id": self.task_id,
                "path": [list(cell) for cell in self.path],
                "max_override_steps": self.max_override_steps,
                "label": self.label,
            }
        )

    @property
    def geometric_length(self) -> int:
        return len(self.path) - 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "intervention_id": self.intervention_id,
            "agent_id": self.agent_id,
            "task_id": self.task_id,
            "path": [list(cell) for cell in self.path],
            "geometric_length": self.geometric_length,
            "max_override_steps": self.max_override_steps,
            "label": self.label,
        }
