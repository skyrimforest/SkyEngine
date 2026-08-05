"""Deadline-safe open-loop UCT over event-action sequences."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from experiment.skycausal.decision_backend import (
    Decision,
    DecisionAction,
    DecisionBackend,
    DecisionBudget,
    DecisionState,
    SolverPortfolio,
)
from experiment.skycausal.root_monte_carlo import (
    Deadline,
    RootSimulationResult,
)


class OpenLoopSimulationEvaluator(Protocol):
    def __call__(
        self,
        decision_state: DecisionState,
        action_sequence: Sequence[DecisionAction],
        planning_seed: int,
        deadline: Deadline,
    ) -> RootSimulationResult:
        """Evaluate a complete rollout controlled by an action sequence."""


class OpenLoopRootStratumEvaluator(Protocol):
    def evaluate_root_stratum(
        self,
        decision_state: DecisionState,
        actions: Sequence[DecisionAction],
        planning_seed: int,
        deadlines: Sequence[Deadline],
    ) -> Sequence[RootSimulationResult]:
        """Evaluate one paired root-coverage stratum concurrently."""


@dataclass
class OpenLoopNode:
    action_sequence: tuple[str, ...]
    visits: int = 0
    total_cost: float = 0.0
    children: dict[str, "OpenLoopNode"] = field(
        default_factory=dict
    )

    @property
    def mean_cost(self) -> float | None:
        if self.visits <= 0:
            return None
        return self.total_cost / self.visits

    def to_dict(self) -> dict:
        return {
            "action_sequence": list(self.action_sequence),
            "visits": self.visits,
            "total_cost": self.total_cost,
            "mean_cost": self.mean_cost,
            "children": [
                self.children[key].to_dict()
                for key in sorted(self.children)
            ],
        }


class OpenLoopUCTBackend(DecisionBackend):
    """Anytime UCT with mandatory paired root coverage."""

    backend_type = "open_loop_uct"

    def __init__(
        self,
        evaluator: OpenLoopSimulationEvaluator,
        fallback_backend: DecisionBackend,
        *,
        planning_seed_base: int = 0,
        max_depth: int = 2,
        exploration_constant: float = math.sqrt(2.0),
        progressive_widening_constant: float = 1.0,
        progressive_widening_exponent: float = 0.5,
        minimum_root_coverage_rounds: int = 1,
        default_per_simulation_cap_ms: int = 100,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ):
        if isinstance(fallback_backend, OpenLoopUCTBackend):
            raise ValueError(
                "UCT fallback cannot be another UCT backend"
            )
        if max_depth <= 0:
            raise ValueError("max_depth must be positive")
        if exploration_constant < 0:
            raise ValueError(
                "exploration_constant must not be negative"
            )
        if progressive_widening_constant <= 0:
            raise ValueError(
                "progressive_widening_constant must be positive"
            )
        if not 0 < progressive_widening_exponent <= 1:
            raise ValueError(
                "progressive_widening_exponent must be in (0, 1]"
            )
        if minimum_root_coverage_rounds <= 0:
            raise ValueError(
                "minimum_root_coverage_rounds must be positive"
            )
        if default_per_simulation_cap_ms <= 0:
            raise ValueError(
                "default_per_simulation_cap_ms must be positive"
            )
        self.evaluator = evaluator
        self.fallback_backend = fallback_backend
        self.planning_seed_base = int(planning_seed_base)
        self.max_depth = int(max_depth)
        self.exploration_constant = float(exploration_constant)
        self.progressive_widening_constant = float(
            progressive_widening_constant
        )
        self.progressive_widening_exponent = float(
            progressive_widening_exponent
        )
        self.minimum_root_coverage_rounds = int(
            minimum_root_coverage_rounds
        )
        self.default_per_simulation_cap_ms = int(
            default_per_simulation_cap_ms
        )
        self._clock_ns = clock_ns

    def to_config(self) -> dict:
        return {
            "type": self.backend_type,
            "planning_seed_base": self.planning_seed_base,
            "max_depth": self.max_depth,
            "exploration_constant": self.exploration_constant,
            "exploitation_normalization": (
                "sibling_mean_cost_min_max"
            ),
            "progressive_widening_constant": (
                self.progressive_widening_constant
            ),
            "progressive_widening_exponent": (
                self.progressive_widening_exponent
            ),
            "minimum_root_coverage_rounds": (
                self.minimum_root_coverage_rounds
            ),
            "default_per_simulation_cap_ms": (
                self.default_per_simulation_cap_ms
            ),
            "root_evaluation_mode": (
                "parallel"
                if callable(
                    getattr(
                        self.evaluator,
                        "evaluate_root_stratum",
                        None,
                    )
                )
                else "sequential"
            ),
            "fallback_backend": self.fallback_backend.to_config(),
        }

    @staticmethod
    def _backup(
        root: OpenLoopNode,
        path: Sequence[OpenLoopNode],
        cost: float,
    ) -> None:
        root.visits += 1
        root.total_cost += cost
        for node in path:
            node.visits += 1
            node.total_cost += cost

    def _allowed_children(
        self,
        node: OpenLoopNode,
        action_count: int,
    ) -> int:
        widened = math.ceil(
            self.progressive_widening_constant
            * max(1, node.visits)
            ** self.progressive_widening_exponent
        )
        return min(action_count, max(1, widened))

    def _ucb_score(
        self,
        parent: OpenLoopNode,
        child: OpenLoopNode,
    ) -> float:
        if child.visits <= 0:
            return math.inf
        sibling_costs = [
            float(sibling.mean_cost)
            for sibling in parent.children.values()
            if sibling.visits > 0
        ]
        minimum = min(sibling_costs)
        maximum = max(sibling_costs)
        if math.isclose(minimum, maximum):
            exploitation = 0.5
        else:
            exploitation = (
                maximum - float(child.mean_cost)
            ) / (maximum - minimum)
        exploration = self.exploration_constant * math.sqrt(
            math.log(max(1, parent.visits)) / child.visits
        )
        return exploitation + exploration

    def _select_sequence(
        self,
        root: OpenLoopNode,
        actions: Sequence[DecisionAction],
    ) -> tuple[tuple[DecisionAction, ...], list[OpenLoopNode]]:
        action_by_id = {
            action.action_id: action for action in actions
        }
        node = root
        path = []
        selected_actions = []
        while len(selected_actions) < self.max_depth:
            allowed = self._allowed_children(node, len(actions))
            if len(node.children) < allowed:
                action = next(
                    action
                    for action in actions
                    if action.action_id not in node.children
                )
                child = OpenLoopNode(
                    action_sequence=(
                        *node.action_sequence,
                        action.action_id,
                    )
                )
                node.children[action.action_id] = child
            else:
                child = max(
                    node.children.values(),
                    key=lambda candidate: (
                        self._ucb_score(node, candidate),
                        -action_by_id[
                            candidate.action_sequence[-1]
                        ].rank,
                        candidate.action_sequence[-1],
                    ),
                )
                action = action_by_id[
                    child.action_sequence[-1]
                ]
            selected_actions.append(action)
            path.append(child)
            node = child
        return tuple(selected_actions), path

    def _attempt(
        self,
        decision_state: DecisionState,
        action_sequence: Sequence[DecisionAction],
        planning_seed: int,
        search_deadline: Deadline,
        simulation_cap_ms: int,
    ) -> tuple[RootSimulationResult, dict]:
        started_at_ns = self._clock_ns()
        deadline = search_deadline.child(
            started_at_ns=started_at_ns,
            runtime_cap_ms=simulation_cap_ms,
        )
        evaluator_error = None
        try:
            result = self.evaluator(
                decision_state,
                action_sequence,
                planning_seed,
                deadline,
            )
            if not isinstance(result, RootSimulationResult):
                raise TypeError(
                    "UCT evaluator must return RootSimulationResult"
                )
        except Exception as exc:
            result = RootSimulationResult(status="failed")
            evaluator_error = {
                "type": type(exc).__name__,
                "message": str(exc),
            }
        completed_at_ns = self._clock_ns()
        accepted = (
            result.status == "completed"
            and result.horizon_completed
            and completed_at_ns <= deadline.hard_deadline_ns
        )
        attempt = {
            "planning_seed": planning_seed,
            "action_sequence": [
                action.action_id for action in action_sequence
            ],
            "status": result.status,
            "horizon_completed": result.horizon_completed,
            "cumulative_cost": result.cumulative_cost,
            "started_at_ns": started_at_ns,
            "completed_at_ns": completed_at_ns,
            "elapsed_ms": (
                completed_at_ns - started_at_ns
            )
            / 1_000_000.0,
            "deadline": deadline.to_dict(),
            "accepted_for_backup": accepted,
            "evaluator_error": evaluator_error,
            "metadata": dict(result.metadata),
        }
        return result, attempt

    def _attempt_root_stratum(
        self,
        decision_state: DecisionState,
        actions: Sequence[DecisionAction],
        planning_seed: int,
        search_deadline: Deadline,
        simulation_cap_ms: int,
    ) -> list[tuple[RootSimulationResult, dict]]:
        started_at_ns = self._clock_ns()
        deadlines = tuple(
            search_deadline.child(
                started_at_ns=started_at_ns,
                runtime_cap_ms=simulation_cap_ms,
            )
            for _ in actions
        )
        evaluator_error = None
        try:
            results = tuple(
                self.evaluator.evaluate_root_stratum(
                    decision_state,
                    actions,
                    planning_seed,
                    deadlines,
                )
            )
            if len(results) != len(actions):
                raise ValueError(
                    "root stratum evaluator returned the wrong "
                    "result count"
                )
            if not all(
                isinstance(result, RootSimulationResult)
                for result in results
            ):
                raise TypeError(
                    "root stratum evaluator must return "
                    "RootSimulationResult values"
                )
        except Exception as exc:
            results = tuple(
                RootSimulationResult(status="failed")
                for _ in actions
            )
            evaluator_error = {
                "type": type(exc).__name__,
                "message": str(exc),
            }
        completed_at_ns = self._clock_ns()
        attempts = []
        for action, result, deadline in zip(
            actions,
            results,
            deadlines,
        ):
            accepted = (
                result.status == "completed"
                and result.horizon_completed
                and completed_at_ns <= deadline.hard_deadline_ns
            )
            attempts.append(
                (
                    result,
                    {
                        "planning_seed": planning_seed,
                        "action_sequence": [action.action_id],
                        "status": result.status,
                        "horizon_completed": (
                            result.horizon_completed
                        ),
                        "cumulative_cost": result.cumulative_cost,
                        "started_at_ns": started_at_ns,
                        "completed_at_ns": completed_at_ns,
                        "elapsed_ms": (
                            completed_at_ns - started_at_ns
                        )
                        / 1_000_000.0,
                        "deadline": deadline.to_dict(),
                        "accepted_for_backup": accepted,
                        "evaluator_error": evaluator_error,
                        "metadata": dict(result.metadata),
                    },
                )
            )
        return attempts

    @staticmethod
    def _root_evaluations(
        actions: Sequence[DecisionAction],
        root: OpenLoopNode,
        attempts: Sequence[dict],
        *,
        selected_action_id: str,
        root_coverage_rounds: int,
        search_status: str,
    ) -> tuple[dict, ...]:
        evaluations = []
        for action in actions:
            child = root.children.get(action.action_id)
            action_attempts = [
                attempt
                for attempt in attempts
                if attempt["action_sequence"]
                and attempt["action_sequence"][0]
                == action.action_id
            ]
            evaluations.append(
                {
                    "action_id": action.action_id,
                    "selected": (
                        action.action_id == selected_action_id
                    ),
                    "visits": child.visits if child else 0,
                    "mean_cost": child.mean_cost if child else None,
                    "completed_simulations": (
                        child.visits if child else 0
                    ),
                    "planning_seeds": [
                        attempt["planning_seed"]
                        for attempt in action_attempts
                        if attempt["accepted_for_backup"]
                    ],
                    "simulation_attempts": action_attempts,
                    "root_coverage_rounds": root_coverage_rounds,
                    "partial_backup_count": 0,
                    "search_status": search_status,
                }
            )
        return tuple(evaluations)

    def _fallback(
        self,
        decision_state: DecisionState,
        actions: Sequence[DecisionAction],
        solver_portfolio: SolverPortfolio,
        budget: DecisionBudget,
        *,
        root: OpenLoopNode,
        attempts: Sequence[dict],
        root_coverage_rounds: int,
        search_status: str,
    ) -> Decision:
        fallback = self.fallback_backend.decide(
            decision_state,
            actions,
            solver_portfolio,
            budget,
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
            evaluations=self._root_evaluations(
                actions,
                root,
                attempts,
                selected_action_id=(
                    fallback.selected_action.action_id
                ),
                root_coverage_rounds=root_coverage_rounds,
                search_status=search_status,
            ),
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
        root = OpenLoopNode(action_sequence=())
        attempts = []
        attempted_simulations = 0
        root_coverage_rounds = 0
        search_status = "not_started"

        for coverage_round in range(
            self.minimum_root_coverage_rounds
        ):
            root_stratum_evaluator = getattr(
                self.evaluator,
                "evaluate_root_stratum",
                None,
            )
            parallel_root_stratum = callable(
                root_stratum_evaluator
            )
            remaining_limit = (
                None
                if budget.simulation_limit is None
                else budget.simulation_limit - attempted_simulations
            )
            if (
                remaining_limit is not None
                and remaining_limit < len(actions)
            ):
                search_status = (
                    "simulation_limit_before_root_coverage"
                )
                break
            if not search_deadline.can_admit(
                simulation_cap_ms
                * (1 if parallel_root_stratum else len(actions)),
                now_ns=self._clock_ns(),
            ):
                search_status = "deadline_before_root_coverage"
                break
            planning_seed = (
                self.planning_seed_base + coverage_round
            )
            staged = []
            stratum_complete = True
            if parallel_root_stratum:
                root_attempts = self._attempt_root_stratum(
                    decision_state,
                    actions,
                    planning_seed,
                    search_deadline,
                    simulation_cap_ms,
                )
            else:
                root_attempts = []
                for action in actions:
                    item = self._attempt(
                        decision_state,
                        (action,),
                        planning_seed,
                        search_deadline,
                        simulation_cap_ms,
                    )
                    root_attempts.append(item)
                    if not item[1]["accepted_for_backup"]:
                        break
            for action, (result, attempt) in zip(
                actions,
                root_attempts,
            ):
                attempts.append(attempt)
                attempted_simulations += 1
                if not attempt["accepted_for_backup"]:
                    stratum_complete = False
                    search_status = (
                        "incomplete_root_coverage_stratum"
                    )
                    if not parallel_root_stratum:
                        break
                    continue
                staged.append(
                    (
                        action,
                        float(result.cumulative_cost),
                        attempt,
                    )
                )
            if not stratum_complete or len(staged) != len(actions):
                for _, _, attempt in staged:
                    attempt["accepted_for_backup"] = False
                break
            for action, cost, attempt in staged:
                child = root.children.setdefault(
                    action.action_id,
                    OpenLoopNode((action.action_id,)),
                )
                self._backup(root, (child,), cost)
                attempt["accepted_for_backup"] = True
            root_coverage_rounds += 1
            search_status = "root_coverage_completed"

        if (
            root_coverage_rounds
            < self.minimum_root_coverage_rounds
        ):
            return self._fallback(
                decision_state,
                actions,
                solver_portfolio,
                budget,
                root=root,
                attempts=attempts,
                root_coverage_rounds=root_coverage_rounds,
                search_status="insufficient_complete_root_coverage",
            )

        while True:
            if (
                budget.simulation_limit is not None
                and attempted_simulations
                >= budget.simulation_limit
            ):
                search_status = "simulation_limit_reached"
                break
            if not search_deadline.can_admit(
                simulation_cap_ms,
                now_ns=self._clock_ns(),
            ):
                search_status = "deadline_before_next_simulation"
                break
            action_sequence, path = self._select_sequence(
                root,
                actions,
            )
            planning_seed = (
                self.planning_seed_base + attempted_simulations
            )
            result, attempt = self._attempt(
                decision_state,
                action_sequence,
                planning_seed,
                search_deadline,
                simulation_cap_ms,
            )
            attempts.append(attempt)
            attempted_simulations += 1
            if not attempt["accepted_for_backup"]:
                search_status = "incomplete_simulation_not_backed_up"
                break
            self._backup(
                root,
                path,
                float(result.cumulative_cost),
            )
            search_status = "simulation_completed"

        selected = max(
            actions,
            key=lambda action: (
                root.children[action.action_id].visits,
                -float(
                    root.children[action.action_id].mean_cost
                ),
                -action.rank,
                action.action_id,
            ),
        )
        selected_node = root.children[selected.action_id]
        return Decision(
            backend_type=self.backend_type,
            selected_action=selected,
            score=-float(selected_node.mean_cost),
            reason=(
                f"search_status={search_status};"
                f"root_coverage_rounds={root_coverage_rounds};"
                f"root_visits={root.visits};"
                f"selected_visits={selected_node.visits};"
                f"selected_mean_cost={selected_node.mean_cost}"
            ),
            backend_config={
                **self.to_config(),
                "tree": root.to_dict(),
            },
            evaluations=self._root_evaluations(
                actions,
                root,
                attempts,
                selected_action_id=selected.action_id,
                root_coverage_rounds=root_coverage_rounds,
                search_status=search_status,
            ),
        )
