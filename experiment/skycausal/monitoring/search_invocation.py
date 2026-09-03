"""Terminal Depth-1 search used to label and invoke Phase 4E triggers."""

from __future__ import annotations

from collections.abc import Sequence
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
from experiment.skycausal.solver_recipe import SolverRecipe
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


@dataclass(frozen=True)
class SearchBudget:
    max_rollouts: int | None = None
    max_transition_calls: int | None = None
    wall_clock_ms: float | None = None

    def __post_init__(self) -> None:
        for name in ("max_rollouts", "max_transition_calls"):
            value = getattr(self, name)
            if value is not None and int(value) <= 0:
                raise ValueError(f"{name} must be positive when set")
            if value is not None:
                object.__setattr__(self, name, int(value))
        if self.wall_clock_ms is not None:
            value = float(self.wall_clock_ms)
            if value <= 0:
                raise ValueError("wall_clock_ms must be positive when set")
            object.__setattr__(self, "wall_clock_ms", value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_rollouts": self.max_rollouts,
            "max_transition_calls": self.max_transition_calls,
            "wall_clock_ms": self.wall_clock_ms,
        }


@dataclass(frozen=True)
class Depth1ActionEvaluation:
    action: OrchestrationAction
    transition: TransitionResult
    terminal_score: float | None

    @property
    def terminal_status(self) -> str:
        if self.transition.status is TransitionStatus.TERMINAL:
            return TransitionStatus.TERMINAL.value
        if self.transition.status is TransitionStatus.SUCCESS:
            return "MAX_STEPS"
        return self.transition.status.value

    @property
    def action_id(self) -> str:
        return self.action.action_id

    @property
    def switch_count(self) -> int:
        return int(self.action.action_type is TransitionType.SWITCH)

    def deterministic_signature(self) -> dict[str, Any]:
        return {
            "action": self.action.to_dict(),
            "transition": self.transition.deterministic_signature(),
            "terminal_status": self.terminal_status,
            "terminal_score": self.terminal_score,
            "switch_count": self.switch_count,
        }


@dataclass(frozen=True)
class SequentialDepth1Result:
    root_state_hash: str
    evaluations: tuple[Depth1ActionEvaluation, ...]
    best_action_id: str | None
    keep_action_id: str | None
    diagnostics: dict[str, Any]

    @property
    def winner(self) -> Depth1ActionEvaluation | None:
        return next(
            (
                item
                for item in self.evaluations
                if item.action_id == self.best_action_id
            ),
            None,
        )

    @property
    def keep(self) -> Depth1ActionEvaluation | None:
        return next(
            (
                item
                for item in self.evaluations
                if item.action_id == self.keep_action_id
            ),
            None,
        )

    @property
    def oracle_gain(self) -> float | None:
        if (
            self.keep is None
            or self.keep.terminal_score is None
            or self.winner is None
            or self.winner.terminal_score is None
        ):
            return None
        return (
            float(self.keep.terminal_score)
            - float(self.winner.terminal_score)
        )

    def deterministic_signature(self) -> dict[str, Any]:
        return {
            "root_state_hash": self.root_state_hash,
            "evaluations": [
                item.deterministic_signature()
                for item in self.evaluations
            ],
            "best_action_id": self.best_action_id,
            "keep_action_id": self.keep_action_id,
            "oracle_gain": self.oracle_gain,
        }


class SequentialDepth1Search:
    """Compare KEEP and cold SWITCH actions to terminal under one Tape."""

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
        if self.terminal_max_steps <= 0:
            raise ValueError("terminal_max_steps must be positive")

    def search(
        self,
        root_state: SearchNodeState,
        *,
        candidate_recipes: Sequence[SolverRecipe],
        exogenous_tape: ExogenousTape,
        budget: SearchBudget | None = None,
    ) -> SequentialDepth1Result:
        if root_state.active_recipe is None:
            raise ValueError("trigger search requires an active runtime")
        budget = budget or SearchBudget()
        root_hash_before = self.env_template.snapshot_hash()
        actions = tuple(
            sorted(
                self.admission_policy.actions(
                    root_state,
                    candidate_recipes,
                    rollout_config=RolloutConfig.terminal(
                        max_steps=self.terminal_max_steps
                    ),
                ),
                key=lambda action: action.action_id,
            )
        )
        action_count = len(actions)
        if (
            budget.max_rollouts is not None
            and action_count > budget.max_rollouts
        ):
            raise ValueError(
                "exact Depth-1 action count exceeds max_rollouts; "
                "Phase 4E does not allocate partial search budgets"
            )
        if (
            budget.max_transition_calls is not None
            and action_count > budget.max_transition_calls
        ):
            raise ValueError(
                "exact Depth-1 action count exceeds max_transition_calls"
            )

        started = perf_counter()
        evaluations = []
        try:
            for action in actions:
                transition = self.transition_engine.transition(
                    root_state,
                    action,
                    execution_steps=self.terminal_max_steps,
                    exogenous_tape=exogenous_tape,
                )
                terminal_score = (
                    float(
                        transition.metrics.get(
                            "completed_makespan",
                            transition.metrics.get("timeline"),
                        )
                    )
                    if transition.status is TransitionStatus.TERMINAL
                    else None
                )
                evaluations.append(
                    Depth1ActionEvaluation(
                        action=action,
                        transition=transition,
                        terminal_score=terminal_score,
                    )
                )
        finally:
            root_hash_after = self.env_template.snapshot_hash()
            if root_hash_after != root_hash_before:
                raise RuntimeError(
                    "SequentialDepth1Search mutated root environment"
                )

        ordered = tuple(
            sorted(evaluations, key=lambda item: item.action_id)
        )
        eligible = [
            item for item in ordered if item.terminal_score is not None
        ]
        winner = min(
            eligible,
            key=lambda item: (
                float(item.terminal_score),
                item.switch_count,
                item.action_id,
            ),
            default=None,
        )
        keep = next(
            (
                item
                for item in ordered
                if item.action.action_type is TransitionType.KEEP
            ),
            None,
        )
        search_runtime_ms = (perf_counter() - started) * 1000.0
        solver_runtime_ms = sum(
            item.transition.solver_runtime_ms for item in ordered
        )
        simulated_steps = sum(
            item.transition.executed_steps for item in ordered
        )
        return SequentialDepth1Result(
            root_state_hash=root_state.search_state_hash,
            evaluations=ordered,
            best_action_id=winner.action_id if winner is not None else None,
            keep_action_id=keep.action_id if keep is not None else None,
            diagnostics={
                "root_unchanged": True,
                "search_runtime_ms": search_runtime_ms,
                "solver_runtime_ms": solver_runtime_ms,
                "rollout_count": len(ordered),
                "transition_count": len(ordered),
                "simulated_physical_steps": simulated_steps,
                "fallback_count": sum(
                    item.transition.fallback_used for item in ordered
                ),
                "budget": budget.to_dict(),
                "budget_wall_clock_exceeded": (
                    budget.wall_clock_ms is not None
                    and search_runtime_ms > budget.wall_clock_ms
                ),
            },
        )
