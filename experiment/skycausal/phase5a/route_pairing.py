"""Same-state executed-route comparison for solver-specific preferences."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from experiment.skycausal.explanation.counterfactual_explainer import (
    CounterfactualExplainer,
)
from experiment.skycausal.explanation.mechanism_trace import BranchOutcome
from experiment.skycausal.explanation.paired_execution import (
    PairedBranchExecutor,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_recipe import SolverRecipe, canonical_hash
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


ROUTE_PAIR_SCHEMA_VERSION = "skycausal.same-state-route-pair.v1"


def _distribution(counts: dict[str, int]) -> dict[str, float]:
    total = float(sum(counts.values()))
    if total <= 0:
        return {}
    return {
        key: float(value) / total
        for key, value in sorted(counts.items())
        if value > 0
    }


def _edge_distances(
    actual: dict[str, int],
    counterfactual: dict[str, int],
) -> dict[str, float]:
    left = _distribution(actual)
    right = _distribution(counterfactual)
    keys = sorted(set(left) | set(right))
    if not keys:
        return {
            "edge_l1": 0.0,
            "edge_jensen_shannon": 0.0,
            "edge_cosine_distance": 0.0,
        }
    left_values = [left.get(key, 0.0) for key in keys]
    right_values = [right.get(key, 0.0) for key in keys]
    midpoint = [
        (left_value + right_value) / 2.0
        for left_value, right_value in zip(left_values, right_values)
    ]

    def kl(values, reference):
        return sum(
            value * math.log(value / target)
            for value, target in zip(values, reference)
            if value > 0 and target > 0
        )

    dot = sum(
        left_value * right_value
        for left_value, right_value in zip(left_values, right_values)
    )
    left_norm = math.sqrt(sum(value * value for value in left_values))
    right_norm = math.sqrt(
        sum(value * value for value in right_values)
    )
    cosine = (
        dot / (left_norm * right_norm)
        if left_norm > 0 and right_norm > 0
        else 0.0
    )
    return {
        "edge_l1": sum(
            abs(left_value - right_value)
            for left_value, right_value in zip(
                left_values,
                right_values,
            )
        ),
        "edge_jensen_shannon": (
            kl(left_values, midpoint) + kl(right_values, midpoint)
        )
        / 2.0,
        "edge_cosine_distance": 1.0 - cosine,
    }


def _checkpoint(
    branch: BranchOutcome,
    horizon: int,
) -> dict[str, Any]:
    eligible = [
        item
        for item in branch.mechanism_checkpoints
        if int(item["relative_step"]) <= int(horizon)
    ]
    if not eligible:
        raise ValueError("route branch lacks requested checkpoint")
    return dict(max(eligible, key=lambda item: item["relative_step"]))


@dataclass(frozen=True)
class SameStateRoutePairResult:
    context_id: str
    tape_hash: str
    snapshot_hash: str
    route_horizon: int
    actual_recipe_id: str
    alternative_recipe_id: str
    actual_checkpoint: dict[str, Any]
    alternative_checkpoint: dict[str, Any]
    heatmap_distances: dict[str, float]
    terminal_outcomes: dict[str, float | None]
    explanation_hash: str
    root_unchanged: bool
    schema_version: str = ROUTE_PAIR_SCHEMA_VERSION

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "context_id": self.context_id,
            "tape_hash": self.tape_hash,
            "snapshot_hash": self.snapshot_hash,
            "route_horizon": self.route_horizon,
            "actual_recipe_id": self.actual_recipe_id,
            "alternative_recipe_id": self.alternative_recipe_id,
            "actual_checkpoint": self.actual_checkpoint,
            "alternative_checkpoint": self.alternative_checkpoint,
            "heatmap_distances": self.heatmap_distances,
            "terminal_outcomes": self.terminal_outcomes,
            "explanation_hash": self.explanation_hash,
            "root_unchanged": self.root_unchanged,
        }


def run_route_pair(
    *,
    context_id: str,
    node_state: SearchNodeState,
    exogenous_tape: ExogenousTape,
    executor: PairedBranchExecutor,
    actual_recipe: SolverRecipe,
    alternative_recipe: SolverRecipe,
    route_horizon: int = 20,
    terminal_max_steps: int | None = None,
) -> SameStateRoutePairResult:
    if node_state.active_recipe is not None:
        raise ValueError(
            "same-state route comparison requires cold root initialization"
        )
    for name in (
        "fjsp_solver_id",
        "assigner_solver_id",
        "fjsp_config",
        "assigner_config",
    ):
        if getattr(actual_recipe, name) != getattr(
            alternative_recipe,
            name,
        ):
            raise ValueError(
                "route pair recipes must differ only at MAPF layer"
            )
    actual_action = OrchestrationAction.initialize(actual_recipe)
    alternative_action = OrchestrationAction.initialize(
        alternative_recipe
    )
    explanation = CounterfactualExplainer(
        executor=executor
    ).explain_solver(
        context_id=context_id,
        node_state=node_state,
        exogenous_tape=exogenous_tape,
        actual_action=actual_action,
        alternatives=(alternative_action,),
        max_steps=terminal_max_steps,
    )
    alternative_branch = explanation.alternative_branches[
        alternative_action.action_id
    ]
    actual_checkpoint = _checkpoint(
        explanation.actual_branch,
        route_horizon,
    )
    alternative_checkpoint = _checkpoint(
        alternative_branch,
        route_horizon,
    )
    actual_heatmap = actual_checkpoint["heatmap"]
    alternative_heatmap = alternative_checkpoint["heatmap"]
    return SameStateRoutePairResult(
        context_id=context_id,
        tape_hash=exogenous_tape.digest,
        snapshot_hash=node_state.env_snapshot_hash,
        route_horizon=int(route_horizon),
        actual_recipe_id=actual_recipe.recipe_id,
        alternative_recipe_id=alternative_recipe.recipe_id,
        actual_checkpoint=actual_checkpoint,
        alternative_checkpoint=alternative_checkpoint,
        heatmap_distances=_edge_distances(
            actual_heatmap["edge_count"],
            alternative_heatmap["edge_count"],
        ),
        terminal_outcomes={
            actual_recipe.recipe_id: explanation.actual_outcome,
            alternative_recipe.recipe_id: (
                explanation.alternative_outcomes[
                    alternative_action.action_id
                ]
            ),
        },
        explanation_hash=explanation.digest,
        root_unchanged=bool(
            explanation.provenance["root_unchanged"]
        ),
    )
