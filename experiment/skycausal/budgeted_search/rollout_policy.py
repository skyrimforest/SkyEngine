"""Depth-2 evaluation backends for live and frozen search."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Protocol

from experiment.skycausal.counterfactual_evaluation import (
    RolloutConfig,
    _truncated_score,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
    TransitionType,
)
from experiment.skycausal.solver_recipe import SolverRecipe, canonical_hash


@dataclass(frozen=True)
class Depth2Path:
    path_id: str
    actions: tuple[OrchestrationAction, ...]
    terminal_cost: float
    evaluation_cost: float
    terminal_status: str
    switch_count: int
    transition_count: int
    simulated_steps: int
    solver_calls: int
    first_child_state_hash: str
    leaf_state_hash: str

    @property
    def first_action(self) -> OrchestrationAction:
        return self.actions[0]

    @property
    def first_action_id(self) -> str:
        return self.first_action.action_id

    def deterministic_signature(self) -> dict[str, Any]:
        return {
            "path_id": self.path_id,
            "actions": [item.to_dict() for item in self.actions],
            "terminal_cost": self.terminal_cost,
            "evaluation_cost": self.evaluation_cost,
            "terminal_status": self.terminal_status,
            "switch_count": self.switch_count,
            "transition_count": self.transition_count,
            "simulated_steps": self.simulated_steps,
            "solver_calls": self.solver_calls,
            "first_child_state_hash": self.first_child_state_hash,
            "leaf_state_hash": self.leaf_state_hash,
        }


class Depth2EvaluationBackend(Protocol):
    root_state_hash: str

    @property
    def path_count(self) -> int: ...

    def paths(self) -> tuple[Depth2Path, ...]: ...

    def root_action_ids(self) -> tuple[str, ...]: ...

    def paths_for_first_action(
        self,
        action_id: str,
    ) -> tuple[Depth2Path, ...]: ...

    def evaluate(self, path_id: str) -> Depth2Path: ...


def _action_from_dict(payload: Mapping[str, Any]) -> OrchestrationAction:
    action_type = TransitionType(payload["action_type"])
    if action_type is TransitionType.KEEP:
        return OrchestrationAction.keep()
    recipe_payload = payload.get("target_recipe")
    if not isinstance(recipe_payload, Mapping):
        raise ValueError("non-KEEP action lacks target recipe")
    recipe = SolverRecipe.from_dict(recipe_payload)
    if action_type is TransitionType.SWITCH:
        return OrchestrationAction.switch(recipe)
    return OrchestrationAction.initialize(recipe)


def _transition_values(path: Mapping[str, Any]):
    return tuple(
        value
        for value in (
            path.get("first"),
            path.get("second"),
            path.get("terminal"),
        )
        if isinstance(value, Mapping)
    )


def _h50_cost(path: Mapping[str, Any], failure_cap: float) -> float:
    if path.get("score") is None:
        return failure_cap
    leaf = path.get("second") or path.get("first")
    if not isinstance(leaf, Mapping):
        return failure_cap
    metrics = leaf.get("metrics") or {}
    if leaf.get("status") == "TERMINAL":
        value = metrics.get(
            "completed_makespan",
            metrics.get("timeline"),
        )
        return float(value)
    required = {
        "unfinished_jobs",
        "unfinished_operations",
        "pending_transfers",
        "active_transfers",
        "critical_remaining_job_work",
        "remaining_transport_distance",
    }
    if not required.issubset(metrics):
        return failure_cap
    value, _components = _truncated_score(
        metrics,
        RolloutConfig.truncated(50),
    )
    return float(value)


class FrozenDepth2Backend:
    """Immutable allocation benchmark reconstructed from Exact artifacts."""

    def __init__(
        self,
        payload: Mapping[str, Any],
        *,
        leaf_mode: str = "terminal",
        switch_penalty: float = 0.0,
        source_id: str = "frozen-exact-depth2",
    ):
        if leaf_mode not in {"terminal", "h50"}:
            raise ValueError("leaf_mode must be terminal or h50")
        penalty = float(switch_penalty)
        if penalty < 0 or not math.isfinite(penalty):
            raise ValueError("switch_penalty must be non-negative")
        raw_paths = tuple(payload.get("paths") or ())
        if not raw_paths:
            raise ValueError("frozen Exact artifact has no paths")
        terminal_scores = [
            float(item["score"])
            for item in raw_paths
            if item.get("score") is not None
        ]
        if not terminal_scores:
            raise ValueError("frozen Exact artifact has no terminal path")
        failure_cap = max(terminal_scores) + 1000.0
        paths = []
        for raw in raw_paths:
            actions = tuple(
                _action_from_dict(raw[name]["action"])
                for name in ("first", "second")
                if isinstance(raw.get(name), Mapping)
            )
            if not actions:
                raise ValueError("Exact path lacks orchestration actions")
            transitions = _transition_values(raw)
            accounted_transitions = (
                transitions
                if leaf_mode == "terminal"
                else tuple(
                    value
                    for value in (
                        raw.get("first"),
                        raw.get("second"),
                    )
                    if isinstance(value, Mapping)
                )
            )
            terminal_cost = (
                float(raw["score"])
                if raw.get("score") is not None
                else failure_cap
            )
            switch_count = int(raw.get("switch_count", 0))
            adjusted_terminal = terminal_cost + penalty * switch_count
            leaf_cost = (
                terminal_cost
                if leaf_mode == "terminal"
                else _h50_cost(raw, failure_cap)
            )
            adjusted_leaf = leaf_cost + penalty * switch_count
            first = raw["first"]
            leaf = raw.get("second") or raw.get("first")
            leaf_transition = raw.get("terminal") or leaf
            paths.append(
                Depth2Path(
                    path_id=str(raw["path_id"]),
                    actions=actions,
                    terminal_cost=float(adjusted_terminal),
                    evaluation_cost=float(adjusted_leaf),
                    terminal_status=str(raw["terminal_status"]),
                    switch_count=switch_count,
                    transition_count=len(accounted_transitions),
                    simulated_steps=sum(
                        int(item.get("executed_steps", 0))
                        for item in accounted_transitions
                    ),
                    solver_calls=sum(
                        int(item.get("executed_steps", 0))
                        for item in accounted_transitions
                    ),
                    first_child_state_hash=str(
                        first.get("child_state_hash")
                        or canonical_hash(
                            {
                                "root": payload["root_state_hash"],
                                "first": actions[0].action_id,
                            }
                        )
                    ),
                    leaf_state_hash=str(
                        leaf_transition.get("child_state_hash")
                        or canonical_hash(
                            {
                                "root": payload["root_state_hash"],
                                "path": raw["path_id"],
                            }
                        )
                    ),
                )
            )
        ordered = tuple(sorted(paths, key=lambda item: item.path_id))
        if len({item.path_id for item in ordered}) != len(ordered):
            raise ValueError("frozen Exact artifact has duplicate paths")
        self.root_state_hash = str(payload["root_state_hash"])
        self.tape_hash = str(payload["tape_hash"])
        self.decision_interval_steps = int(
            payload["decision_interval_steps"]
        )
        self.leaf_mode = leaf_mode
        self.switch_penalty = penalty
        self.source_id = str(source_id)
        self._paths = ordered
        self._by_id = {item.path_id: item for item in ordered}
        grouped: dict[str, list[Depth2Path]] = defaultdict(list)
        for path in ordered:
            grouped[path.first_action_id].append(path)
        self._by_first = {
            key: tuple(sorted(values, key=lambda item: item.path_id))
            for key, values in sorted(grouped.items())
        }
        self.identity_hash = canonical_hash(
            {
                "source_id": self.source_id,
                "root_state_hash": self.root_state_hash,
                "tape_hash": self.tape_hash,
                "decision_interval_steps": self.decision_interval_steps,
                "leaf_mode": self.leaf_mode,
                "switch_penalty": self.switch_penalty,
                "paths": [
                    item.deterministic_signature() for item in ordered
                ],
            }
        )

    @classmethod
    def from_file(
        cls,
        path: Path,
        **kwargs,
    ) -> "FrozenDepth2Backend":
        return cls(
            json.loads(path.read_text(encoding="utf-8")),
            source_id=str(path),
            **kwargs,
        )

    @property
    def path_count(self) -> int:
        return len(self._paths)

    def paths(self) -> tuple[Depth2Path, ...]:
        return self._paths

    def root_action_ids(self) -> tuple[str, ...]:
        return tuple(self._by_first)

    def paths_for_first_action(
        self,
        action_id: str,
    ) -> tuple[Depth2Path, ...]:
        return self._by_first[str(action_id)]

    def evaluate(self, path_id: str) -> Depth2Path:
        return self._by_id[str(path_id)]

    @property
    def optimal_cost(self) -> float:
        return min(item.terminal_cost for item in self._paths)

    @property
    def optimal_path_ids(self) -> tuple[str, ...]:
        optimum = self.optimal_cost
        return tuple(
            item.path_id
            for item in self._paths
            if math.isclose(
                item.terminal_cost,
                optimum,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
        )

    @property
    def optimal_first_action_ids(self) -> tuple[str, ...]:
        optimal_paths = set(self.optimal_path_ids)
        return tuple(
            sorted(
                {
                    item.first_action_id
                    for item in self._paths
                    if item.path_id in optimal_paths
                }
            )
        )
