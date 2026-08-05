"""Deadline-safe stratified Monte Carlo selection at the root."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from experiment.skycausal.decision_backend import (
    Decision,
    DecisionAction,
    DecisionBackend,
    DecisionBudget,
    DecisionState,
    SolverPortfolio,
)


ROOT_SIMULATION_SCHEMA_VERSION = "skycausal.root-simulation.v1"
_COMPLETED = "completed"
_RESULT_STATUSES = {
    _COMPLETED,
    "cancelled",
    "hard_deadline",
    "failed",
}


@dataclass(frozen=True)
class Deadline:
    started_at_ns: int
    soft_deadline_ns: int
    hard_deadline_ns: int
    cancellation_grace_ms: int = 0

    def __post_init__(self) -> None:
        if self.started_at_ns < 0:
            raise ValueError("started_at_ns must not be negative")
        if self.soft_deadline_ns < self.started_at_ns:
            raise ValueError("soft deadline must not precede start")
        if self.hard_deadline_ns < self.soft_deadline_ns:
            raise ValueError("hard deadline must not precede soft deadline")
        if self.cancellation_grace_ms < 0:
            raise ValueError(
                "cancellation_grace_ms must not be negative"
            )

    @classmethod
    def from_budget(
        cls,
        budget: DecisionBudget,
        *,
        started_at_ns: int,
    ) -> "Deadline":
        hard_deadline_ns = (
            int(started_at_ns)
            + (
                budget.wall_time_ms - budget.commit_reserve_ms
            )
            * 1_000_000
        )
        return cls(
            started_at_ns=int(started_at_ns),
            soft_deadline_ns=(
                hard_deadline_ns
                - budget.cancellation_grace_ms * 1_000_000
            ),
            hard_deadline_ns=hard_deadline_ns,
            cancellation_grace_ms=budget.cancellation_grace_ms,
        )

    def remaining_ms(self, now_ns: int) -> float:
        return max(
            0.0,
            (self.hard_deadline_ns - int(now_ns)) / 1_000_000.0,
        )

    def can_admit(
        self,
        runtime_upper_bound_ms: float,
        *,
        now_ns: int,
    ) -> bool:
        if runtime_upper_bound_ms < 0:
            raise ValueError(
                "runtime_upper_bound_ms must not be negative"
            )
        required_ns = math.ceil(
            float(runtime_upper_bound_ms) * 1_000_000.0
        )
        return int(now_ns) + required_ns <= self.soft_deadline_ns

    def child(
        self,
        *,
        started_at_ns: int,
        runtime_cap_ms: int,
    ) -> "Deadline":
        if runtime_cap_ms <= self.cancellation_grace_ms:
            raise ValueError(
                "runtime_cap_ms must exceed cancellation grace"
            )
        child_hard_ns = min(
            self.hard_deadline_ns,
            int(started_at_ns) + int(runtime_cap_ms) * 1_000_000,
        )
        child_soft_ns = min(
            self.soft_deadline_ns,
            child_hard_ns
            - self.cancellation_grace_ms * 1_000_000,
        )
        return Deadline(
            started_at_ns=int(started_at_ns),
            soft_deadline_ns=max(
                int(started_at_ns),
                child_soft_ns,
            ),
            hard_deadline_ns=child_hard_ns,
            cancellation_grace_ms=self.cancellation_grace_ms,
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RootSimulationResult:
    status: str
    cumulative_cost: float | None = None
    horizon_completed: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in _RESULT_STATUSES:
            raise ValueError(
                f"unsupported root simulation status: {self.status!r}"
            )
        if self.status == _COMPLETED:
            if not self.horizon_completed:
                raise ValueError(
                    "completed simulation must complete its horizon"
                )
            if (
                self.cumulative_cost is None
                or not math.isfinite(float(self.cumulative_cost))
            ):
                raise ValueError(
                    "completed simulation requires a finite cost"
                )
        elif self.cumulative_cost is not None:
            raise ValueError(
                "incomplete simulation cost must not be exposed for backup"
            )

    @classmethod
    def completed(
        cls,
        cumulative_cost: float,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> "RootSimulationResult":
        return cls(
            status=_COMPLETED,
            cumulative_cost=float(cumulative_cost),
            horizon_completed=True,
            metadata=metadata or {},
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": ROOT_SIMULATION_SCHEMA_VERSION,
            "status": self.status,
            "cumulative_cost": self.cumulative_cost,
            "horizon_completed": self.horizon_completed,
            "metadata": dict(self.metadata),
        }


class RootSimulationEvaluator(Protocol):
    def __call__(
        self,
        decision_state: DecisionState,
        action: DecisionAction,
        planning_seed: int,
        deadline: Deadline,
    ) -> RootSimulationResult:
        """Evaluate one complete root action simulation."""


class RootStratumEvaluator(Protocol):
    def evaluate_stratum(
        self,
        decision_state: DecisionState,
        actions: Sequence[DecisionAction],
        planning_seed: int,
        deadlines: Sequence[Deadline],
    ) -> Sequence[RootSimulationResult]:
        """Evaluate all actions for one paired seed concurrently."""


class StratifiedRootMonteCarloBackend(DecisionBackend):
    """Compare root actions only through complete paired seed strata."""

    backend_type = "stratified_root_monte_carlo"

    def __init__(
        self,
        evaluator: RootSimulationEvaluator,
        fallback_backend: DecisionBackend,
        *,
        planning_seed_base: int = 0,
        default_per_simulation_cap_ms: int = 100,
        minimum_paired_rounds: int = 1,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ):
        if isinstance(
            fallback_backend,
            StratifiedRootMonteCarloBackend,
        ):
            raise ValueError(
                "root Monte Carlo fallback cannot be another root "
                "Monte Carlo backend"
            )
        if default_per_simulation_cap_ms <= 0:
            raise ValueError(
                "default_per_simulation_cap_ms must be positive"
            )
        if minimum_paired_rounds <= 0:
            raise ValueError("minimum_paired_rounds must be positive")
        self.evaluator = evaluator
        self.fallback_backend = fallback_backend
        self.planning_seed_base = int(planning_seed_base)
        self.default_per_simulation_cap_ms = int(
            default_per_simulation_cap_ms
        )
        self.minimum_paired_rounds = int(minimum_paired_rounds)
        self._clock_ns = clock_ns

    def to_config(self) -> dict:
        return {
            "type": self.backend_type,
            "planning_seed_base": self.planning_seed_base,
            "default_per_simulation_cap_ms": (
                self.default_per_simulation_cap_ms
            ),
            "minimum_paired_rounds": self.minimum_paired_rounds,
            "stratum_evaluation_mode": (
                "parallel"
                if callable(
                    getattr(
                        self.evaluator,
                        "evaluate_stratum",
                        None,
                    )
                )
                else "sequential"
            ),
            "fallback_backend": self.fallback_backend.to_config(),
        }

    @staticmethod
    def _aggregate_evaluations(
        actions: Sequence[DecisionAction],
        accepted_costs: Mapping[str, list[tuple[int, float]]],
        attempts: Sequence[dict],
        *,
        selected_action_id: str,
        search_status: str,
        paired_round_count: int,
    ) -> tuple[dict, ...]:
        evaluations = []
        for action in actions:
            accepted = accepted_costs[action.action_id]
            costs = [cost for _seed, cost in accepted]
            action_attempts = [
                attempt
                for attempt in attempts
                if attempt["action_id"] == action.action_id
            ]
            evaluations.append(
                {
                    "action_id": action.action_id,
                    "selected": (
                        action.action_id == selected_action_id
                    ),
                    "completed_simulations": len(costs),
                    "mean_cost": (
                        sum(costs) / len(costs) if costs else None
                    ),
                    "planning_seeds": [
                        seed for seed, _cost in accepted
                    ],
                    "costs": costs,
                    "simulation_attempts": action_attempts,
                    "search_status": search_status,
                    "paired_round_count": paired_round_count,
                    "partial_backup_count": 0,
                }
            )
        return tuple(evaluations)

    def _fallback_decision(
        self,
        decision_state: DecisionState,
        actions: Sequence[DecisionAction],
        solver_portfolio: SolverPortfolio,
        budget: DecisionBudget,
        *,
        accepted_costs: Mapping[str, list[tuple[int, float]]],
        attempts: Sequence[dict],
        search_status: str,
        paired_round_count: int,
    ) -> Decision:
        fallback = self.fallback_backend.decide(
            decision_state,
            actions,
            solver_portfolio,
            budget,
        )
        evaluations = self._aggregate_evaluations(
            actions,
            accepted_costs,
            attempts,
            selected_action_id=fallback.selected_action.action_id,
            search_status=search_status,
            paired_round_count=paired_round_count,
        )
        return Decision(
            backend_type=self.backend_type,
            selected_action=fallback.selected_action,
            score=fallback.score,
            reason=(
                f"search_status={search_status};"
                f"fallback={fallback.backend_type};"
                f"fallback_reason={fallback.reason}"
            ),
            backend_config=self.to_config(),
            evaluations=evaluations,
        )

    def decide(
        self,
        decision_state: DecisionState,
        legal_actions: Sequence[DecisionAction],
        solver_portfolio: SolverPortfolio,
        budget: DecisionBudget,
    ) -> Decision:
        actions = tuple(
            sorted(
                self._validate_actions(
                    decision_state,
                    legal_actions,
                    solver_portfolio,
                    budget,
                ),
                key=lambda action: (action.rank, action.action_id),
            )
        )
        simulation_cap_ms = (
            budget.per_simulation_cap_ms
            or self.default_per_simulation_cap_ms
        )
        if simulation_cap_ms <= budget.cancellation_grace_ms:
            raise ValueError(
                "per-simulation cap must exceed cancellation grace"
            )
        search_deadline = Deadline.from_budget(
            budget,
            started_at_ns=self._clock_ns(),
        )
        accepted_costs = {
            action.action_id: [] for action in actions
        }
        attempts: list[dict] = []
        paired_round_count = 0
        attempted_simulations = 0
        search_status = "not_started"
        stratum_evaluator = getattr(
            self.evaluator,
            "evaluate_stratum",
            None,
        )
        parallel_strata = callable(stratum_evaluator)

        while True:
            remaining_limit = (
                None
                if budget.simulation_limit is None
                else budget.simulation_limit - attempted_simulations
            )
            if (
                remaining_limit is not None
                and remaining_limit < len(actions)
            ):
                search_status = "simulation_limit_before_next_stratum"
                break
            now_ns = self._clock_ns()
            stratum_upper_bound_ms = simulation_cap_ms * (
                1 if parallel_strata else len(actions)
            )
            if not search_deadline.can_admit(
                stratum_upper_bound_ms,
                now_ns=now_ns,
            ):
                search_status = "deadline_before_next_stratum"
                break

            planning_seed = (
                self.planning_seed_base + paired_round_count
            )
            staged: list[tuple[DecisionAction, float, dict]] = []
            stratum_complete = True
            if parallel_strata:
                simulation_started_ns = self._clock_ns()
                simulation_deadlines = tuple(
                    search_deadline.child(
                        started_at_ns=simulation_started_ns,
                        runtime_cap_ms=simulation_cap_ms,
                    )
                    for _action in actions
                )
                evaluator_error = None
                try:
                    results = tuple(
                        stratum_evaluator(
                            decision_state,
                            actions,
                            planning_seed,
                            simulation_deadlines,
                        )
                    )
                    if (
                        len(results) != len(actions)
                        or not all(
                            isinstance(
                                result,
                                RootSimulationResult,
                            )
                            for result in results
                        )
                    ):
                        raise TypeError(
                            "root stratum evaluator must return one "
                            "RootSimulationResult per action"
                        )
                except Exception as exc:
                    results = tuple(
                        RootSimulationResult(status="failed")
                        for _action in actions
                    )
                    evaluator_error = {
                        "type": type(exc).__name__,
                        "message": str(exc),
                    }
                simulation_completed_ns = self._clock_ns()
                attempted_simulations += len(actions)
                action_results = zip(
                    actions,
                    results,
                    simulation_deadlines,
                )
            else:
                action_results = []
                for action in actions:
                    simulation_started_ns = self._clock_ns()
                    simulation_deadline = search_deadline.child(
                        started_at_ns=simulation_started_ns,
                        runtime_cap_ms=simulation_cap_ms,
                    )
                    evaluator_error = None
                    try:
                        result = self.evaluator(
                            decision_state,
                            action,
                            planning_seed,
                            simulation_deadline,
                        )
                        if not isinstance(
                            result,
                            RootSimulationResult,
                        ):
                            raise TypeError(
                                "root evaluator must return "
                                "RootSimulationResult"
                            )
                    except Exception as exc:
                        result = RootSimulationResult(
                            status="failed"
                        )
                        evaluator_error = {
                            "type": type(exc).__name__,
                            "message": str(exc),
                        }
                    simulation_completed_ns = self._clock_ns()
                    attempted_simulations += 1
                    accepted = (
                        result.status == _COMPLETED
                        and result.horizon_completed
                        and simulation_completed_ns
                        <= simulation_deadline.hard_deadline_ns
                    )
                    attempt = {
                        "planning_seed": planning_seed,
                        "action_id": action.action_id,
                        "status": result.status,
                        "horizon_completed": (
                            result.horizon_completed
                        ),
                        "cumulative_cost": result.cumulative_cost,
                        "started_at_ns": simulation_started_ns,
                        "completed_at_ns": simulation_completed_ns,
                        "elapsed_ms": (
                            simulation_completed_ns
                            - simulation_started_ns
                        )
                        / 1_000_000.0,
                        "deadline": simulation_deadline.to_dict(),
                        "accepted_for_backup": False,
                        "evaluator_error": evaluator_error,
                        "metadata": dict(result.metadata),
                    }
                    attempts.append(attempt)
                    if not accepted:
                        stratum_complete = False
                        search_status = (
                            "incomplete_simulation_before_"
                            "stratum_commit"
                        )
                        break
                    staged.append(
                        (
                            action,
                            float(result.cumulative_cost),
                            attempt,
                        )
                    )
                action_results = ()

            for action, result, simulation_deadline in action_results:
                simulation_started_ns = (
                    simulation_deadline.started_at_ns
                )
                simulation_completed_ns = self._clock_ns()
                accepted = (
                    result.status == _COMPLETED
                    and result.horizon_completed
                    and simulation_completed_ns
                    <= simulation_deadline.hard_deadline_ns
                )
                attempt = {
                    "planning_seed": planning_seed,
                    "action_id": action.action_id,
                    "status": result.status,
                    "horizon_completed": result.horizon_completed,
                    "cumulative_cost": result.cumulative_cost,
                    "started_at_ns": simulation_started_ns,
                    "completed_at_ns": simulation_completed_ns,
                    "elapsed_ms": (
                        simulation_completed_ns
                        - simulation_started_ns
                    )
                    / 1_000_000.0,
                    "deadline": simulation_deadline.to_dict(),
                    "accepted_for_backup": False,
                    "evaluator_error": evaluator_error,
                    "metadata": dict(result.metadata),
                }
                attempts.append(attempt)
                if not accepted:
                    stratum_complete = False
                    search_status = (
                        "incomplete_simulation_before_stratum_commit"
                    )
                else:
                    staged.append(
                        (
                            action,
                            float(result.cumulative_cost),
                            attempt,
                        )
                    )

            if not stratum_complete or len(staged) != len(actions):
                break
            for action, cost, attempt in staged:
                attempt["accepted_for_backup"] = True
                accepted_costs[action.action_id].append(
                    (planning_seed, cost)
                )
            paired_round_count += 1
            search_status = "paired_stratum_completed"

        if paired_round_count < self.minimum_paired_rounds:
            return self._fallback_decision(
                decision_state,
                actions,
                solver_portfolio,
                budget,
                accepted_costs=accepted_costs,
                attempts=attempts,
                search_status=(
                    "insufficient_budget_for_root_coverage"
                    if not attempts
                    else "insufficient_complete_root_coverage"
                ),
                paired_round_count=paired_round_count,
            )

        means = {
            action.action_id: (
                sum(
                    cost
                    for _seed, cost in accepted_costs[action.action_id]
                )
                / len(accepted_costs[action.action_id])
            )
            for action in actions
        }
        selected = min(
            actions,
            key=lambda action: (
                means[action.action_id],
                action.rank,
                action.action_id,
            ),
        )
        evaluations = self._aggregate_evaluations(
            actions,
            accepted_costs,
            attempts,
            selected_action_id=selected.action_id,
            search_status=search_status,
            paired_round_count=paired_round_count,
        )
        return Decision(
            backend_type=self.backend_type,
            selected_action=selected,
            score=-means[selected.action_id],
            reason=(
                f"search_status={search_status};"
                f"paired_rounds={paired_round_count};"
                f"mean_cost={means[selected.action_id]}"
            ),
            backend_config=self.to_config(),
            evaluations=evaluations,
        )
