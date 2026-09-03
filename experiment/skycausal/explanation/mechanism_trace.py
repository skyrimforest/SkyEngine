"""Stable artifacts for paired counterfactual explanation evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from experiment.skycausal.solver_recipe import canonical_hash


BRANCH_OUTCOME_SCHEMA_VERSION = "skycausal.explanation-branch.v1"
MECHANISM_TRACE_SCHEMA_VERSION = "skycausal.mechanism-trace.v1"
TEMPORAL_DIFFERENCE_SCHEMA_VERSION = (
    "skycausal.temporal-difference.v1"
)
EXPLANATION_RESULT_SCHEMA_VERSION = (
    "skycausal.counterfactual-explanation.v1"
)


def _stable_cost(cost: Mapping[str, float]) -> dict[str, float]:
    return {
        str(key): float(value)
        for key, value in sorted(cost.items())
        if not str(key).endswith("_runtime_ms")
        and str(key) not in {"runtime_ms", "wall_clock_ms"}
    }


def _stable_mapping(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _stable_mapping(item)
            for key, item in sorted(
                value.items(),
                key=lambda pair: str(pair[0]),
            )
            if not str(key).endswith("_runtime_ms")
            and str(key) not in {"runtime_ms", "wall_clock_ms"}
        }
    if isinstance(value, (list, tuple)):
        return [_stable_mapping(item) for item in value]
    return value


@dataclass(frozen=True)
class BranchOutcome:
    action_id: str
    status: str
    terminal_outcome: float | None
    terminal_metrics: Mapping[str, Any]
    trajectory: tuple[Mapping[str, Any], ...]
    mechanism_checkpoints: tuple[Mapping[str, Any], ...]
    cost: Mapping[str, float]
    root_unchanged: bool
    failure_reason: str | None = None
    schema_version: str = BRANCH_OUTCOME_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != BRANCH_OUTCOME_SCHEMA_VERSION:
            raise ValueError("unsupported explanation branch schema")
        object.__setattr__(self, "action_id", str(self.action_id))
        object.__setattr__(self, "status", str(self.status))
        object.__setattr__(
            self,
            "terminal_outcome",
            (
                None
                if self.terminal_outcome is None
                else float(self.terminal_outcome)
            ),
        )
        object.__setattr__(
            self,
            "terminal_metrics",
            deepcopy(dict(self.terminal_metrics)),
        )
        object.__setattr__(
            self,
            "trajectory",
            tuple(deepcopy(dict(item)) for item in self.trajectory),
        )
        object.__setattr__(
            self,
            "mechanism_checkpoints",
            tuple(
                deepcopy(dict(item))
                for item in self.mechanism_checkpoints
            ),
        )
        object.__setattr__(
            self,
            "cost",
            {
                str(key): float(value)
                for key, value in sorted(self.cost.items())
            },
        )

    @property
    def digest(self) -> str:
        return canonical_hash(self.deterministic_payload())

    def deterministic_payload(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload["cost"] = _stable_cost(self.cost)
        return payload

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "action_id": self.action_id,
            "status": self.status,
            "terminal_outcome": self.terminal_outcome,
            "terminal_metrics": deepcopy(dict(self.terminal_metrics)),
            "trajectory": [
                deepcopy(dict(item)) for item in self.trajectory
            ],
            "mechanism_checkpoints": [
                deepcopy(dict(item))
                for item in self.mechanism_checkpoints
            ],
            "cost": dict(self.cost),
            "root_unchanged": self.root_unchanged,
            "failure_reason": self.failure_reason,
        }


@dataclass(frozen=True)
class MechanismTrace:
    metric_name: str
    actual_value: float
    counterfactual_value: float
    delta: float
    first_divergence_step: int | None
    comparison_step: int | None = None
    schema_version: str = MECHANISM_TRACE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MECHANISM_TRACE_SCHEMA_VERSION:
            raise ValueError("unsupported mechanism trace schema")
        for name in ("actual_value", "counterfactual_value", "delta"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if abs(
            self.delta
            - (self.counterfactual_value - self.actual_value)
        ) > 1e-9:
            raise ValueError("mechanism delta is inconsistent")
        if self.first_divergence_step is not None:
            object.__setattr__(
                self,
                "first_divergence_step",
                int(self.first_divergence_step),
            )
        if self.comparison_step is not None:
            object.__setattr__(
                self,
                "comparison_step",
                int(self.comparison_step),
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "metric_name": self.metric_name,
            "actual_value": self.actual_value,
            "counterfactual_value": self.counterfactual_value,
            "delta": self.delta,
            "first_divergence_step": self.first_divergence_step,
            "comparison_step": self.comparison_step,
        }


@dataclass(frozen=True)
class TemporalDifference:
    relative_step: int
    values: Mapping[str, float]
    schema_version: str = TEMPORAL_DIFFERENCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TEMPORAL_DIFFERENCE_SCHEMA_VERSION:
            raise ValueError("unsupported temporal difference schema")
        object.__setattr__(self, "relative_step", int(self.relative_step))
        object.__setattr__(
            self,
            "values",
            {
                str(key): float(value)
                for key, value in sorted(self.values.items())
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "relative_step": self.relative_step,
            "values": dict(self.values),
        }


@dataclass(frozen=True)
class CounterfactualExplanationResult:
    explanation_id: str
    explanation_type: str
    context_id: str
    snapshot_hash: str
    tape_hash: str
    actual_action: Mapping[str, Any]
    alternatives: tuple[Mapping[str, Any], ...]
    actual_outcome: float | None
    alternative_outcomes: Mapping[str, float | None]
    best_alternative_id: str | None
    actual_advantage: float | None
    decision_regret: float | None
    mechanism_traces: tuple[MechanismTrace, ...]
    temporal_differences: tuple[TemporalDifference, ...]
    first_divergence_step: int | None
    actual_branch: BranchOutcome
    alternative_branches: Mapping[str, BranchOutcome]
    provenance: Mapping[str, Any]
    schema_version: str = EXPLANATION_RESULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != EXPLANATION_RESULT_SCHEMA_VERSION:
            raise ValueError("unsupported explanation result schema")
        alternatives = tuple(
            deepcopy(dict(item)) for item in self.alternatives
        )
        object.__setattr__(self, "alternatives", alternatives)
        object.__setattr__(
            self,
            "actual_action",
            deepcopy(dict(self.actual_action)),
        )
        object.__setattr__(
            self,
            "alternative_outcomes",
            {
                str(key): (
                    None if value is None else float(value)
                )
                for key, value in sorted(
                    self.alternative_outcomes.items()
                )
            },
        )
        object.__setattr__(
            self,
            "alternative_branches",
            {
                str(key): value
                for key, value in sorted(
                    self.alternative_branches.items()
                )
            },
        )
        object.__setattr__(
            self,
            "provenance",
            deepcopy(dict(self.provenance)),
        )
        if self.actual_outcome is not None:
            object.__setattr__(
                self,
                "actual_outcome",
                float(self.actual_outcome),
            )
        for name in ("actual_advantage", "decision_regret"):
            if getattr(self, name) is not None:
                object.__setattr__(
                    self,
                    name,
                    float(getattr(self, name)),
                )
        self._validate_fidelity()

    def _validate_fidelity(self) -> None:
        if self.best_alternative_id is None:
            return
        alternative = self.alternative_outcomes.get(
            self.best_alternative_id
        )
        if alternative is None or self.actual_outcome is None:
            return
        expected_advantage = alternative - self.actual_outcome
        if (
            self.actual_advantage is None
            or abs(self.actual_advantage - expected_advantage) > 1e-9
        ):
            raise ValueError("actual advantage violates outcome fidelity")
        expected_regret = max(0.0, -expected_advantage)
        if (
            self.decision_regret is None
            or abs(self.decision_regret - expected_regret) > 1e-9
        ):
            raise ValueError("decision regret violates outcome fidelity")

    @property
    def digest(self) -> str:
        return canonical_hash(self.deterministic_payload())

    def deterministic_payload(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload["actual_branch"] = (
            self.actual_branch.deterministic_payload()
        )
        payload["alternative_branches"] = {
            key: value.deterministic_payload()
            for key, value in self.alternative_branches.items()
        }
        payload["provenance"] = _stable_mapping(self.provenance)
        return payload

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "explanation_id": self.explanation_id,
            "explanation_type": self.explanation_type,
            "context_id": self.context_id,
            "snapshot_hash": self.snapshot_hash,
            "tape_hash": self.tape_hash,
            "actual_action": deepcopy(dict(self.actual_action)),
            "alternatives": [
                deepcopy(dict(item)) for item in self.alternatives
            ],
            "actual_outcome": self.actual_outcome,
            "alternative_outcomes": dict(self.alternative_outcomes),
            "best_alternative_id": self.best_alternative_id,
            "actual_advantage": self.actual_advantage,
            "decision_regret": self.decision_regret,
            "mechanism_traces": [
                item.to_dict() for item in self.mechanism_traces
            ],
            "temporal_differences": [
                item.to_dict() for item in self.temporal_differences
            ],
            "first_divergence_step": self.first_divergence_step,
            "actual_branch": self.actual_branch.to_dict(),
            "alternative_branches": {
                key: value.to_dict()
                for key, value in self.alternative_branches.items()
            },
            "provenance": deepcopy(dict(self.provenance)),
        }


def first_trajectory_divergence(
    actual: Sequence[Mapping[str, Any]],
    counterfactual: Sequence[Mapping[str, Any]],
) -> int | None:
    for actual_row, counterfactual_row in zip(actual, counterfactual):
        if (
            actual_row.get("actions")
            != counterfactual_row.get("actions")
            or actual_row.get("snapshot_hash")
            != counterfactual_row.get("snapshot_hash")
        ):
            return int(actual_row["relative_step"])
    if len(actual) != len(counterfactual):
        shorter = min(len(actual), len(counterfactual))
        return shorter + 1
    return None
