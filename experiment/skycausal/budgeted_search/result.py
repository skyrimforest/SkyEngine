"""Stable schemas for budgeted search outcomes."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any

from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.solver_recipe import canonical_hash


BUDGETED_SEARCH_RESULT_SCHEMA_VERSION = (
    "skycausal.budgeted-search-result.v1"
)


@dataclass(frozen=True)
class BudgetedSearchResult:
    method: str
    selected_action: OrchestrationAction
    selected_path: tuple[OrchestrationAction, ...]
    selected_path_id: str
    predicted_terminal_cost: float
    selected_terminal_cost: float
    rollout_count: int
    transition_count: int
    simulated_steps: int
    solver_calls: int
    visited_nodes: int
    expanded_nodes: int
    search_tree_digest: str
    runtime_ms: float
    diagnostics: Mapping[str, Any]
    schema_version: str = BUDGETED_SEARCH_RESULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != BUDGETED_SEARCH_RESULT_SCHEMA_VERSION:
            raise ValueError("unsupported budgeted search result schema")
        path = tuple(self.selected_path)
        if not path or path[0].action_id != self.selected_action.action_id:
            raise ValueError(
                "selected action must be the first selected path action"
            )
        object.__setattr__(self, "selected_path", path)
        for name in (
            "predicted_terminal_cost",
            "selected_terminal_cost",
            "runtime_ms",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name == "runtime_ms":
                value = max(0.0, value)
            object.__setattr__(self, name, value)
        for name in (
            "rollout_count",
            "transition_count",
            "simulated_steps",
            "solver_calls",
            "visited_nodes",
            "expanded_nodes",
        ):
            value = int(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must not be negative")
            object.__setattr__(self, name, value)
        if self.rollout_count <= 0:
            raise ValueError("budgeted search must evaluate one path")
        object.__setattr__(
            self,
            "diagnostics",
            deepcopy(dict(self.diagnostics)),
        )

    def deterministic_signature(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "method": self.method,
            "selected_action": self.selected_action.to_dict(),
            "selected_path": [
                action.to_dict() for action in self.selected_path
            ],
            "selected_path_id": self.selected_path_id,
            "predicted_terminal_cost": self.predicted_terminal_cost,
            "selected_terminal_cost": self.selected_terminal_cost,
            "rollout_count": self.rollout_count,
            "transition_count": self.transition_count,
            "simulated_steps": self.simulated_steps,
            "solver_calls": self.solver_calls,
            "visited_nodes": self.visited_nodes,
            "expanded_nodes": self.expanded_nodes,
            "search_tree_digest": self.search_tree_digest,
            "diagnostics": deepcopy(dict(self.diagnostics)),
        }

    @property
    def digest(self) -> str:
        return canonical_hash(self.deterministic_signature())

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.deterministic_signature(),
            "result_digest": self.digest,
            "runtime_ms": self.runtime_ms,
        }
