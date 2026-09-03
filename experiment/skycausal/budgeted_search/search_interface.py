"""Common interfaces and accounting for budgeted Depth-2 search."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Protocol

from experiment.skycausal.budgeted_search.budget import SearchBudget
from experiment.skycausal.budgeted_search.result import (
    BudgetedSearchResult,
)
from experiment.skycausal.budgeted_search.rollout_policy import (
    Depth2EvaluationBackend,
    Depth2Path,
)
from experiment.skycausal.budgeted_search.search_tree_artifact import (
    SearchTreeArtifact,
    SearchTreeNodeArtifact,
    node_id,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.sequential.transition import TransitionEngine
from experiment.skycausal.solver_recipe import SolverRecipe
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


class BudgetedSearch(Protocol):
    def search(
        self,
        root_state: SearchNodeState,
        *,
        transition_engine: TransitionEngine,
        candidate_policy: SequentialAdmissionPolicy,
        candidate_recipes: Sequence[SolverRecipe],
        exogenous_tape: ExogenousTape,
        budget: SearchBudget,
        seed: int,
        decision_interval_steps: int = 50,
        terminal_max_steps: int = 200,
    ) -> BudgetedSearchResult: ...

    def search_backend(
        self,
        backend: Depth2EvaluationBackend,
        *,
        budget: SearchBudget,
        seed: int,
    ) -> tuple[BudgetedSearchResult, SearchTreeArtifact]: ...


@dataclass
class SearchAccumulator:
    evaluated: list[Depth2Path] = field(default_factory=list)
    transition_count: int = 0
    simulated_steps: int = 0
    solver_calls: int = 0

    @property
    def rollout_count(self) -> int:
        return len(self.evaluated)

    def evaluate(
        self,
        backend: Depth2EvaluationBackend,
        path: Depth2Path,
        *,
        budget: SearchBudget,
    ) -> bool:
        if not budget.permits(
            rollout_count=self.rollout_count,
            transition_count=self.transition_count,
            simulated_steps=self.simulated_steps,
            next_transition_count=path.transition_count,
            next_simulated_steps=path.simulated_steps,
        ):
            return False
        result = backend.evaluate(path.path_id)
        self.evaluated.append(result)
        self.transition_count += result.transition_count
        self.simulated_steps += result.simulated_steps
        self.solver_calls += result.solver_calls
        return True


def wall_clock_exhausted(
    budget: SearchBudget,
    started: float,
) -> bool:
    return (
        budget.wall_clock_ms is not None
        and (perf_counter() - started) * 1000.0 >= budget.wall_clock_ms
    )


def best_evaluation(
    values: Sequence[Depth2Path],
) -> Depth2Path:
    if not values:
        raise ValueError("search produced no path evaluation")
    return min(
        values,
        key=lambda item: (
            item.evaluation_cost,
            item.switch_count,
            item.path_id,
        ),
    )


def flat_tree_artifact(
    *,
    method: str,
    backend: Depth2EvaluationBackend,
    seed: int,
    evaluations: Sequence[Depth2Path],
) -> SearchTreeArtifact:
    root_id = node_id(
        root_state_hash=backend.root_state_hash,
        parent_id=None,
        action_id=None,
    )
    grouped: dict[str, list[Depth2Path]] = defaultdict(list)
    for item in evaluations:
        grouped[item.first_action_id].append(item)
    nodes = [
        SearchTreeNodeArtifact(
            node_id=root_id,
            state_hash=backend.root_state_hash,
            parent_id=None,
            incoming_action_id=None,
            depth=0,
            visit_count=len(evaluations),
            value_sum=sum(-item.evaluation_cost for item in evaluations),
            mean_value=(
                sum(-item.evaluation_cost for item in evaluations)
                / len(evaluations)
                if evaluations
                else None
            ),
        )
    ]
    for action_id, paths in sorted(grouped.items()):
        first = paths[0]
        first_id = node_id(
            root_state_hash=backend.root_state_hash,
            parent_id=root_id,
            action_id=action_id,
        )
        value_sum = sum(-item.evaluation_cost for item in paths)
        nodes.append(
            SearchTreeNodeArtifact(
                node_id=first_id,
                state_hash=first.first_child_state_hash,
                parent_id=root_id,
                incoming_action_id=action_id,
                depth=1,
                visit_count=len(paths),
                value_sum=value_sum,
                mean_value=value_sum / len(paths),
            )
        )
        for path in paths:
            leaf_id = node_id(
                root_state_hash=backend.root_state_hash,
                parent_id=first_id,
                action_id=(
                    path.actions[1].action_id
                    if len(path.actions) > 1
                    else None
                ),
                path_id=path.path_id,
            )
            nodes.append(
                SearchTreeNodeArtifact(
                    node_id=leaf_id,
                    state_hash=path.leaf_state_hash,
                    parent_id=first_id,
                    incoming_action_id=(
                        path.actions[1].action_id
                        if len(path.actions) > 1
                        else None
                    ),
                    depth=2,
                    visit_count=1,
                    value_sum=-path.evaluation_cost,
                    mean_value=-path.evaluation_cost,
                    terminal_evaluations=(
                        {
                            "path_id": path.path_id,
                            "terminal_status": path.terminal_status,
                            "predicted_cost": path.evaluation_cost,
                            "terminal_cost": path.terminal_cost,
                        },
                    ),
                )
            )
    return SearchTreeArtifact(
        method=method,
        root_state_hash=backend.root_state_hash,
        seed=seed,
        exploration_constant=None,
        nodes=tuple(nodes),
        evaluated_path_ids=tuple(
            item.path_id for item in evaluations
        ),
    )


def make_result(
    *,
    method: str,
    backend: Depth2EvaluationBackend,
    accumulator: SearchAccumulator,
    artifact: SearchTreeArtifact,
    started: float,
    selected_first_action_id: str | None = None,
    diagnostics: Mapping[str, Any] | None = None,
) -> BudgetedSearchResult:
    candidates = accumulator.evaluated
    if selected_first_action_id is not None:
        candidates = [
            item
            for item in candidates
            if item.first_action_id == selected_first_action_id
        ]
    selected = best_evaluation(candidates)
    return BudgetedSearchResult(
        method=method,
        selected_action=selected.first_action,
        selected_path=selected.actions,
        selected_path_id=selected.path_id,
        predicted_terminal_cost=selected.evaluation_cost,
        selected_terminal_cost=selected.terminal_cost,
        rollout_count=accumulator.rollout_count,
        transition_count=accumulator.transition_count,
        simulated_steps=accumulator.simulated_steps,
        solver_calls=accumulator.solver_calls,
        visited_nodes=len(artifact.nodes),
        expanded_nodes=max(0, len(artifact.nodes) - 1),
        search_tree_digest=artifact.digest,
        runtime_ms=(perf_counter() - started) * 1000.0,
        diagnostics={
            "backend_path_count": backend.path_count,
            "evaluated_path_count": accumulator.rollout_count,
            "exact_converged": (
                accumulator.rollout_count == backend.path_count
            ),
            **dict(diagnostics or {}),
        },
    )


class BackendSearchMixin:
    """Fail closed until a live TransitionEngine backend is supplied."""

    def search(
        self,
        root_state: SearchNodeState,
        *,
        transition_engine: TransitionEngine,
        candidate_policy: SequentialAdmissionPolicy,
        candidate_recipes: Sequence[SolverRecipe],
        exogenous_tape: ExogenousTape,
        budget: SearchBudget,
        seed: int,
        decision_interval_steps: int = 50,
        terminal_max_steps: int = 200,
    ) -> BudgetedSearchResult:
        from experiment.skycausal.budgeted_search.transition_backend import (
            TransitionDepth2Backend,
        )

        backend = TransitionDepth2Backend(
            root_state=root_state,
            transition_engine=transition_engine,
            candidate_policy=candidate_policy,
            candidate_recipes=candidate_recipes,
            exogenous_tape=exogenous_tape,
            decision_interval_steps=decision_interval_steps,
            terminal_max_steps=terminal_max_steps,
        )
        result, _artifact = self.search_backend(
            backend,
            budget=budget,
            seed=seed,
        )
        return result
