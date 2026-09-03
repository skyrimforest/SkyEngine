"""Exhaustive depth-2 oracle for sequential solver orchestration."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from experiment.skycausal.counterfactual_evaluation import RolloutConfig
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
    TransitionType,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.sequential.transition import (
    TransitionEngine,
    TransitionResult,
    TransitionStatus,
)
from experiment.skycausal.solver_recipe import SolverRecipe, canonical_hash
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


EXACT_DEPTH2_SCHEMA_VERSION = "skycausal.exact-depth2-search.v1"


@dataclass
class Depth2PathEvaluation:
    first_action: OrchestrationAction
    second_action: OrchestrationAction | None
    first_transition: TransitionResult
    second_transition: TransitionResult | None
    terminal_transition: TransitionResult | None
    terminal_status: str
    score: float | None
    switch_count: int
    switch_runtime_ms: float
    fallback_used: bool
    failure_reason: str | None

    @property
    def path_id(self) -> str:
        return " -> ".join(
            action.action_id
            for action in (self.first_action, self.second_action)
            if action is not None
        )

    def deterministic_signature(self) -> dict[str, Any]:
        return {
            "path_id": self.path_id,
            "first": self.first_transition.deterministic_signature(),
            "second": (
                self.second_transition.deterministic_signature()
                if self.second_transition is not None
                else None
            ),
            "terminal": (
                self.terminal_transition.deterministic_signature()
                if self.terminal_transition is not None
                else None
            ),
            "terminal_status": self.terminal_status,
            "score": self.score,
            "switch_count": self.switch_count,
            "fallback_used": self.fallback_used,
            "failure_reason": self.failure_reason,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.deterministic_signature(),
            "switch_runtime_ms": self.switch_runtime_ms,
        }


@dataclass
class ExactDepth2Result:
    root_state_hash: str
    root_env_hash_after: str
    decision_interval_steps: int
    tape_hash: str
    paths: tuple[Depth2PathEvaluation, ...]
    winner_path_id: str | None
    fixed_baselines: dict[str, float | None]
    best_fixed_recipe_id: str | None
    depth1_baseline: Depth2PathEvaluation | None
    diagnostics: dict[str, Any]

    @property
    def root_unchanged(self) -> bool:
        return (
            self.diagnostics["root_env_hash_before"]
            == self.root_env_hash_after
        )

    @property
    def winner(self) -> Depth2PathEvaluation | None:
        return next(
            (
                path
                for path in self.paths
                if path.path_id == self.winner_path_id
            ),
            None,
        )

    def deterministic_signature(self) -> dict[str, Any]:
        return {
            "root_state_hash": self.root_state_hash,
            "decision_interval_steps": self.decision_interval_steps,
            "tape_hash": self.tape_hash,
            "paths": [
                path.deterministic_signature()
                for path in self.paths
            ],
            "winner_path_id": self.winner_path_id,
            "fixed_baselines": deepcopy(self.fixed_baselines),
            "best_fixed_recipe_id": self.best_fixed_recipe_id,
            "depth1_baseline": (
                self.depth1_baseline.path_id
                if self.depth1_baseline is not None
                else None
            ),
            "root_unchanged": self.root_unchanged,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": EXACT_DEPTH2_SCHEMA_VERSION,
            **self.deterministic_signature(),
            "root_env_hash_after": self.root_env_hash_after,
            "diagnostics": deepcopy(self.diagnostics),
        }


class ExactDepth2Search:
    """Enumerate every admitted two-decision path before any MCTS work."""

    def __init__(
        self,
        *,
        env_template,
        catalog,
        admission_policy: SequentialAdmissionPolicy,
        transition_engine: TransitionEngine | None = None,
        terminal_max_steps: int = 256,
    ):
        self.env_template = env_template
        self.catalog = catalog
        self.admission_policy = admission_policy
        self.transition_engine = transition_engine or TransitionEngine(
            env_template=env_template,
            catalog=catalog,
        )
        self.terminal_max_steps = int(terminal_max_steps)

    def search(
        self,
        root_state: SearchNodeState,
        *,
        candidate_recipes: Sequence[SolverRecipe],
        exogenous_tape: ExogenousTape,
        decision_interval_steps: int,
        depth1_selected_recipe_id: str | None = None,
    ) -> ExactDepth2Result:
        if int(decision_interval_steps) <= 0:
            raise ValueError("decision_interval_steps must be positive")
        root_env_hash_before = self.env_template.snapshot_hash()
        search_started = perf_counter()
        paths: list[Depth2PathEvaluation] = []
        transition_call_count = 0
        simulated_step_count = 0
        solver_runtime_ms = 0.0
        switch_runtime_ms = 0.0
        fallback_transition_count = 0
        admission_check_count = 0
        rejected_action_count = 0

        def run_transition(state, action, steps):
            nonlocal transition_call_count
            nonlocal simulated_step_count
            nonlocal solver_runtime_ms
            nonlocal switch_runtime_ms
            nonlocal fallback_transition_count
            result = self.transition_engine.transition(
                state,
                action,
                execution_steps=steps,
                exogenous_tape=exogenous_tape,
            )
            transition_call_count += 1
            simulated_step_count += result.executed_steps
            solver_runtime_ms += result.solver_runtime_ms
            switch_runtime_ms += result.switch_runtime_ms
            fallback_transition_count += int(result.fallback_used)
            return result

        def record_admission():
            nonlocal admission_check_count
            nonlocal rejected_action_count
            admission_check_count += len(
                self.admission_policy.last_results
            )
            rejected_action_count += sum(
                not item.admitted
                for item in self.admission_policy.last_results
            )

        first_config = RolloutConfig.truncated(decision_interval_steps)
        first_actions = self._ordered_actions(
            self.admission_policy.actions(
                root_state,
                candidate_recipes,
                rollout_config=first_config,
            )
        )
        record_admission()

        try:
            for first_action in first_actions:
                first = run_transition(
                    root_state,
                    first_action,
                    decision_interval_steps,
                )
                if (
                    first.child_state is None
                    or first.status
                    not in {
                        TransitionStatus.SUCCESS,
                        TransitionStatus.TERMINAL,
                    }
                ):
                    paths.append(
                        self._failed_path(first_action, first)
                    )
                    continue
                if first.status is TransitionStatus.TERMINAL:
                    paths.append(
                        self._terminal_path(
                            first_action,
                            None,
                            first,
                            None,
                            None,
                        )
                    )
                    continue

                second_actions = self._ordered_actions(
                    self.admission_policy.actions(
                        first.child_state,
                        candidate_recipes,
                        rollout_config=first_config,
                    )
                )
                record_admission()
                for second_action in second_actions:
                    second = run_transition(
                        first.child_state,
                        second_action,
                        decision_interval_steps,
                    )
                    if (
                        second.child_state is None
                        or second.status
                        not in {
                            TransitionStatus.SUCCESS,
                            TransitionStatus.TERMINAL,
                        }
                    ):
                        paths.append(
                            self._failed_path(
                                first_action,
                                first,
                                second_action=second_action,
                                second=second,
                            )
                        )
                        continue
                    terminal = None
                    if second.status is not TransitionStatus.TERMINAL:
                        terminal = run_transition(
                            second.child_state,
                            OrchestrationAction.keep(),
                            self.terminal_max_steps,
                        )
                    paths.append(
                        self._terminal_path(
                            first_action,
                            second_action,
                            first,
                            second,
                            terminal,
                        )
                    )
        finally:
            root_env_hash_after = self.env_template.snapshot_hash()
            if root_env_hash_after != root_env_hash_before:
                raise RuntimeError(
                    "ExactDepth2Search mutated root environment"
                )

        ordered_paths = tuple(sorted(paths, key=lambda item: item.path_id))
        eligible = [
            path
            for path in ordered_paths
            if path.score is not None
            and path.terminal_status == TransitionStatus.TERMINAL.value
        ]
        winner = min(
            eligible,
            key=lambda path: (
                float(path.score),
                path.switch_count,
                path.path_id,
            ),
            default=None,
        )
        fixed = self._fixed_baselines(ordered_paths)
        best_fixed_recipe_id = min(
            (
                recipe_id
                for recipe_id, score in fixed.items()
                if score is not None
            ),
            key=lambda recipe_id: (
                float(fixed[recipe_id]),
                recipe_id,
            ),
            default=None,
        )
        depth1 = self._depth1_baseline(
            ordered_paths,
            selected_recipe_id=depth1_selected_recipe_id,
        )
        search_runtime_ms = (perf_counter() - search_started) * 1000.0
        return ExactDepth2Result(
            root_state_hash=root_state.search_state_hash,
            root_env_hash_after=root_env_hash_after,
            decision_interval_steps=int(decision_interval_steps),
            tape_hash=exogenous_tape.digest,
            paths=ordered_paths,
            winner_path_id=winner.path_id if winner is not None else None,
            fixed_baselines=fixed,
            best_fixed_recipe_id=best_fixed_recipe_id,
            depth1_baseline=depth1,
            diagnostics={
                "root_env_hash_before": root_env_hash_before,
                "first_action_count": len(first_actions),
                "path_count": len(ordered_paths),
                "search_depth": 2,
                "terminal_continuation": "KEEP",
                "switch_penalty": 0.0,
                "depth1_selected_recipe_id": depth1_selected_recipe_id,
                "candidate_recipe_hashes": sorted(
                    recipe.recipe_hash for recipe in candidate_recipes
                ),
                "admission_check_count": admission_check_count,
                "rejected_action_count": rejected_action_count,
                "transition_call_count": transition_call_count,
                "simulated_step_count": simulated_step_count,
                "solver_runtime_ms": solver_runtime_ms,
                "switch_runtime_ms": switch_runtime_ms,
                "fallback_transition_count": fallback_transition_count,
                "search_runtime_ms": search_runtime_ms,
            },
        )

    @staticmethod
    def _ordered_actions(actions):
        return tuple(sorted(actions, key=lambda action: action.action_id))

    @staticmethod
    def _switch_count(*actions: OrchestrationAction | None) -> int:
        return sum(
            action is not None
            and action.action_type is TransitionType.SWITCH
            for action in actions
        )

    def _terminal_path(
        self,
        first_action,
        second_action,
        first,
        second,
        terminal,
    ) -> Depth2PathEvaluation:
        final = terminal or second or first
        terminal_success = final.status is TransitionStatus.TERMINAL
        score = (
            float(
                final.metrics.get(
                    "completed_makespan",
                    final.metrics.get("timeline"),
                )
            )
            if terminal_success
            else None
        )
        transitions = [
            item for item in (first, second, terminal) if item is not None
        ]
        return Depth2PathEvaluation(
            first_action=first_action,
            second_action=second_action,
            first_transition=first,
            second_transition=second,
            terminal_transition=terminal,
            terminal_status=(
                TransitionStatus.TERMINAL.value
                if terminal_success
                else (
                    "MAX_STEPS"
                    if final.status is TransitionStatus.SUCCESS
                    else final.status.value
                )
            ),
            score=score,
            switch_count=self._switch_count(
                first_action,
                second_action,
            ),
            switch_runtime_ms=sum(
                item.switch_runtime_ms for item in transitions
            ),
            fallback_used=any(
                item.fallback_used for item in transitions
            ),
            failure_reason=(
                None
                if terminal_success
                else (
                    final.failure_reason
                    or "terminal continuation reached max steps"
                )
            ),
        )

    def _failed_path(
        self,
        first_action,
        first,
        *,
        second_action=None,
        second=None,
    ) -> Depth2PathEvaluation:
        failed = second or first
        return Depth2PathEvaluation(
            first_action=first_action,
            second_action=second_action,
            first_transition=first,
            second_transition=second,
            terminal_transition=None,
            terminal_status=failed.status.value,
            score=None,
            switch_count=self._switch_count(
                first_action,
                second_action,
            ),
            switch_runtime_ms=sum(
                item.switch_runtime_ms
                for item in (first, second)
                if item is not None
            ),
            fallback_used=any(
                item.fallback_used
                for item in (first, second)
                if item is not None
            ),
            failure_reason=failed.failure_reason,
        )

    @staticmethod
    def _fixed_baselines(paths) -> dict[str, float | None]:
        fixed = {}
        for path in paths:
            if (
                path.first_action.action_type
                is TransitionType.INITIALIZE
                and path.second_action is not None
                and path.second_action.action_type is TransitionType.KEEP
            ):
                recipe = path.first_action.target_recipe
                assert recipe is not None
                fixed[recipe.recipe_id] = path.score
        return dict(sorted(fixed.items()))

    @staticmethod
    def _depth1_baseline(
        paths,
        *,
        selected_recipe_id: str | None,
    ) -> Depth2PathEvaluation | None:
        fixed = [
            path
            for path in paths
            if (
                path.first_action.action_type
                is TransitionType.INITIALIZE
                and path.second_action is not None
                and path.second_action.action_type is TransitionType.KEEP
                and path.score is not None
            )
        ]
        if selected_recipe_id is not None:
            return next(
                (
                    path
                    for path in fixed
                    if (
                        path.first_action.target_recipe is not None
                        and path.first_action.target_recipe.recipe_id
                        == selected_recipe_id
                    )
                ),
                None,
            )
        return min(
            fixed,
            key=lambda path: (float(path.score), path.path_id),
            default=None,
        )
