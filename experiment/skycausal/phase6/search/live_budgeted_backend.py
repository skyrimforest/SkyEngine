"""Lazy TransitionEngine-backed Depth-2 search for Phase 6."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
import random
from time import perf_counter
from typing import Any

from experiment.skycausal.budgeted_search.budget import SearchBudget
from experiment.skycausal.budgeted_search.mcts_node import MCTSNode
from experiment.skycausal.budgeted_search.result import BudgetedSearchResult
from experiment.skycausal.budgeted_search.rollout_policy import Depth2Path
from experiment.skycausal.budgeted_search.search_tree_artifact import (
    SearchTreeArtifact,
    SearchTreeNodeArtifact,
    node_id,
)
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


@dataclass(frozen=True)
class LiveSearchOutcome:
    result: BudgetedSearchResult
    tree: SearchTreeArtifact
    evaluations: tuple[Depth2Path, ...]
    telemetry: dict[str, float] = field(default_factory=dict)


@dataclass
class _FirstExpansion:
    action: OrchestrationAction
    transition: TransitionResult
    second_actions: tuple[OrchestrationAction, ...]
    pending_second_ids: list[str]
    single_path_pending: bool


class LiveDepth2Tree:
    """Expand only the branches selected by the allocation policy."""

    def __init__(
        self,
        *,
        root_state: SearchNodeState,
        transition_engine: TransitionEngine,
        candidate_policy: SequentialAdmissionPolicy,
        candidate_recipes: Sequence[SolverRecipe],
        exogenous_tape: ExogenousTape,
        decision_interval_steps: int = 50,
        terminal_max_steps: int = 256,
    ):
        horizon = int(decision_interval_steps)
        terminal_steps = int(terminal_max_steps)
        if horizon <= 0 or terminal_steps <= 0:
            raise ValueError("live search horizons must be positive")
        if root_state.tape_hash != exogenous_tape.digest:
            raise ValueError("live search root and ExogenousTape differ")
        self.root_state = root_state
        self.transition_engine = transition_engine
        self.candidate_policy = candidate_policy
        self.candidate_recipes = tuple(candidate_recipes)
        self.exogenous_tape = exogenous_tape
        self.decision_interval_steps = horizon
        self.terminal_max_steps = terminal_steps
        self.root_state_hash = root_state.search_state_hash
        self.root_env_hash_before = (
            transition_engine.env_template.snapshot_hash()
        )
        rollout = RolloutConfig.truncated(horizon)
        actions = candidate_policy.actions(
            root_state,
            self.candidate_recipes,
            rollout_config=rollout,
        )
        self._root_actions = {
            action.action_id: action
            for action in sorted(actions, key=lambda item: item.action_id)
        }
        if not self._root_actions:
            raise ValueError("live search root has no admitted actions")
        self._first: dict[str, _FirstExpansion] = {}
        self._evaluations: dict[str, Depth2Path] = {}
        self.transition_count = 0
        self.simulated_steps = 0
        self.solver_calls = 0
        self.solver_runtime_ms = 0.0
        self.switch_runtime_ms = 0.0
        self.fallback_count = 0

    @property
    def root_unchanged(self) -> bool:
        return (
            self.transition_engine.env_template.snapshot_hash()
            == self.root_env_hash_before
        )

    @property
    def evaluations(self) -> tuple[Depth2Path, ...]:
        return tuple(self._evaluations.values())

    def root_action_ids(self) -> tuple[str, ...]:
        return tuple(self._root_actions)

    def _record(self, result: TransitionResult) -> TransitionResult:
        self.transition_count += 1
        self.simulated_steps += int(result.executed_steps)
        self.solver_calls += int(result.executed_steps)
        self.solver_runtime_ms += float(result.solver_runtime_ms)
        self.switch_runtime_ms += float(result.switch_runtime_ms)
        self.fallback_count += int(result.fallback_used)
        return result

    def _transition(
        self,
        state: SearchNodeState,
        action: OrchestrationAction,
        steps: int,
    ) -> TransitionResult:
        result = self._record(
            self.transition_engine.transition(
                state,
                action,
                execution_steps=steps,
                exogenous_tape=self.exogenous_tape,
            )
        )
        if not self.root_unchanged:
            raise RuntimeError("live search mutated the real root environment")
        return result

    def expand_first(self, action_id: str) -> _FirstExpansion:
        key = str(action_id)
        existing = self._first.get(key)
        if existing is not None:
            return existing
        action = self._root_actions[key]
        first = self._transition(
            self.root_state,
            action,
            self.decision_interval_steps,
        )
        second_actions: tuple[OrchestrationAction, ...] = ()
        if (
            first.status is TransitionStatus.SUCCESS
            and first.child_state is not None
        ):
            second_actions = tuple(
                sorted(
                    self.candidate_policy.actions(
                        first.child_state,
                        self.candidate_recipes,
                        rollout_config=RolloutConfig.truncated(
                            self.decision_interval_steps
                        ),
                    ),
                    key=lambda item: item.action_id,
                )
            )
        expansion = _FirstExpansion(
            action=action,
            transition=first,
            second_actions=second_actions,
            pending_second_ids=[
                item.action_id for item in second_actions
            ],
            single_path_pending=(
                first.status is not TransitionStatus.SUCCESS
                or first.child_state is None
                or not second_actions
            ),
        )
        self._first[key] = expansion
        return expansion

    def has_available(self, action_id: str) -> bool:
        expansion = self._first.get(str(action_id))
        if expansion is None:
            return True
        return bool(
            expansion.single_path_pending
            or expansion.pending_second_ids
        )

    def any_available(self) -> bool:
        return any(
            self.has_available(action_id)
            for action_id in self.root_action_ids()
        )

    def _failure_cost(self) -> float:
        return float(
            self.root_state.physical_step
            + 2 * self.decision_interval_steps
            + self.terminal_max_steps
            + 1000
        )

    @staticmethod
    def _switch_count(
        *actions: OrchestrationAction | None,
    ) -> int:
        return sum(
            action is not None
            and action.action_type in {
                TransitionType.SWITCH,
                TransitionType.RESTART,
            }
            for action in actions
        )

    def _path(
        self,
        expansion: _FirstExpansion,
        *,
        second_action: OrchestrationAction | None,
        second: TransitionResult | None,
        terminal: TransitionResult | None,
    ) -> Depth2Path:
        transitions = tuple(
            item
            for item in (expansion.transition, second, terminal)
            if item is not None
        )
        final = transitions[-1]
        success = final.status is TransitionStatus.TERMINAL
        terminal_cost = (
            float(
                final.metrics.get(
                    "completed_makespan",
                    final.metrics.get("timeline"),
                )
            )
            if success
            else self._failure_cost()
        )
        actions = tuple(
            item
            for item in (expansion.action, second_action)
            if item is not None
        )
        path_id = " -> ".join(action.action_id for action in actions)
        first_child_hash = (
            expansion.transition.child_state.search_state_hash
            if expansion.transition.child_state is not None
            else canonical_hash(
                {
                    "root": self.root_state_hash,
                    "action": expansion.action.action_id,
                    "status": expansion.transition.status.value,
                }
            )
        )
        leaf_state = (
            final.child_state.search_state_hash
            if final.child_state is not None
            else canonical_hash(
                {
                    "root": self.root_state_hash,
                    "path": path_id,
                    "status": final.status.value,
                }
            )
        )
        return Depth2Path(
            path_id=path_id,
            actions=actions,
            terminal_cost=terminal_cost,
            evaluation_cost=terminal_cost,
            terminal_status=(
                TransitionStatus.TERMINAL.value
                if success
                else final.status.value
            ),
            switch_count=self._switch_count(
                expansion.action,
                second_action,
            ),
            transition_count=len(transitions),
            simulated_steps=sum(
                int(item.executed_steps) for item in transitions
            ),
            solver_calls=sum(
                int(item.executed_steps) for item in transitions
            ),
            first_child_state_hash=first_child_hash,
            leaf_state_hash=leaf_state,
        )

    def evaluate_next(
        self,
        action_id: str,
        *,
        rng: random.Random | None,
    ) -> Depth2Path:
        expansion = self.expand_first(action_id)
        if expansion.single_path_pending:
            expansion.single_path_pending = False
            path = self._path(
                expansion,
                second_action=None,
                second=None,
                terminal=None,
            )
        else:
            if not expansion.pending_second_ids:
                raise ValueError(f"first action is exhausted: {action_id}")
            if rng is None:
                second_id = min(expansion.pending_second_ids)
            else:
                ordered = sorted(expansion.pending_second_ids)
                second_id = ordered[rng.randrange(len(ordered))]
            expansion.pending_second_ids.remove(second_id)
            second_action = next(
                item
                for item in expansion.second_actions
                if item.action_id == second_id
            )
            assert expansion.transition.child_state is not None
            second = self._transition(
                expansion.transition.child_state,
                second_action,
                self.decision_interval_steps,
            )
            terminal = None
            if (
                second.status is TransitionStatus.SUCCESS
                and second.child_state is not None
            ):
                terminal = self._transition(
                    second.child_state,
                    OrchestrationAction.keep(),
                    self.terminal_max_steps,
                )
            path = self._path(
                expansion,
                second_action=second_action,
                second=second,
                terminal=terminal,
            )
        if path.path_id in self._evaluations:
            raise RuntimeError(f"live path evaluated twice: {path.path_id}")
        self._evaluations[path.path_id] = path
        return path

    def first_state_hash(self, action_id: str) -> str:
        expansion = self._first[str(action_id)]
        if expansion.transition.child_state is not None:
            return expansion.transition.child_state.search_state_hash
        return canonical_hash(
            {
                "root": self.root_state_hash,
                "action": action_id,
                "status": expansion.transition.status.value,
            }
        )


class _LiveSearchBase:
    method = "live"

    def _backend(
        self,
        root_state,
        *,
        transition_engine,
        candidate_policy,
        candidate_recipes,
        exogenous_tape,
        decision_interval_steps,
        terminal_max_steps,
    ) -> LiveDepth2Tree:
        return LiveDepth2Tree(
            root_state=root_state,
            transition_engine=transition_engine,
            candidate_policy=candidate_policy,
            candidate_recipes=candidate_recipes,
            exogenous_tape=exogenous_tape,
            decision_interval_steps=decision_interval_steps,
            terminal_max_steps=terminal_max_steps,
        )

    @staticmethod
    def _budget_open(
        budget: SearchBudget,
        *,
        rollouts: int,
        started: float,
    ) -> bool:
        if (
            budget.max_rollouts is not None
            and rollouts >= budget.max_rollouts
        ):
            return False
        if (
            budget.wall_clock_ms is not None
            and (perf_counter() - started) * 1000.0
            >= budget.wall_clock_ms
        ):
            return False
        return True

    @staticmethod
    def _validate_budget(budget: SearchBudget) -> None:
        if budget.max_rollouts is None:
            raise ValueError("live search requires max_rollouts")
        if (
            budget.max_transition_calls is not None
            or budget.max_simulated_steps is not None
        ):
            raise ValueError(
                "live search supports hard rollout limits; transition and "
                "simulated-step counts are measured outcomes"
            )

    def _artifact(
        self,
        *,
        backend: LiveDepth2Tree,
        seed: int,
        first_nodes: dict[str, MCTSNode],
        leaf_nodes: dict[str, MCTSNode],
        evaluations: dict[str, Depth2Path],
        root: MCTSNode,
        exploration_constant: float | None,
    ) -> SearchTreeArtifact:
        nodes = [
            SearchTreeNodeArtifact(
                node_id=root.node_id,
                state_hash=root.state_hash,
                parent_id=None,
                incoming_action_id=None,
                depth=0,
                visit_count=root.visits,
                value_sum=root.value_sum,
                mean_value=root.mean_value,
            )
        ]
        for action_id, first in sorted(first_nodes.items()):
            nodes.append(
                SearchTreeNodeArtifact(
                    node_id=first.node_id,
                    state_hash=first.state_hash,
                    parent_id=first.parent_id,
                    incoming_action_id=action_id,
                    depth=1,
                    visit_count=first.visits,
                    value_sum=first.value_sum,
                    mean_value=first.mean_value,
                )
            )
        for path_id, leaf in sorted(leaf_nodes.items()):
            path = evaluations[path_id]
            nodes.append(
                SearchTreeNodeArtifact(
                    node_id=leaf.node_id,
                    state_hash=leaf.state_hash,
                    parent_id=leaf.parent_id,
                    incoming_action_id=leaf.incoming_action_id,
                    depth=2,
                    visit_count=leaf.visits,
                    value_sum=leaf.value_sum,
                    mean_value=leaf.mean_value,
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
            method=self.method,
            root_state_hash=backend.root_state_hash,
            seed=int(seed),
            exploration_constant=exploration_constant,
            nodes=tuple(nodes),
            evaluated_path_ids=tuple(evaluations),
        )

    def _outcome(
        self,
        *,
        backend: LiveDepth2Tree,
        artifact: SearchTreeArtifact,
        started: float,
        selected_first_action_id: str | None,
        diagnostics: dict[str, Any],
    ) -> LiveSearchOutcome:
        values = list(backend.evaluations)
        candidates = (
            [
                item
                for item in values
                if item.first_action_id == selected_first_action_id
            ]
            if selected_first_action_id is not None
            else values
        )
        selected = min(
            candidates,
            key=lambda item: (
                item.evaluation_cost,
                item.switch_count,
                item.path_id,
            ),
        )
        result = BudgetedSearchResult(
            method=self.method,
            selected_action=selected.first_action,
            selected_path=selected.actions,
            selected_path_id=selected.path_id,
            predicted_terminal_cost=selected.evaluation_cost,
            selected_terminal_cost=selected.terminal_cost,
            rollout_count=len(values),
            transition_count=backend.transition_count,
            simulated_steps=backend.simulated_steps,
            solver_calls=backend.solver_calls,
            visited_nodes=len(artifact.nodes),
            expanded_nodes=max(0, len(artifact.nodes) - 1),
            search_tree_digest=artifact.digest,
            runtime_ms=(perf_counter() - started) * 1000.0,
            diagnostics={
                "live_transition_backend": True,
                "frozen_outcomes_used": False,
                "root_unchanged": backend.root_unchanged,
                "exact_converged": not backend.any_available(),
                "fallback_count": backend.fallback_count,
                **diagnostics,
            },
        )
        return LiveSearchOutcome(
            result=result,
            tree=artifact,
            evaluations=backend.evaluations,
            telemetry={
                "solver_runtime_ms": backend.solver_runtime_ms,
                "switch_runtime_ms": backend.switch_runtime_ms,
            },
        )


class LiveUniformSearch(_LiveSearchBase):
    method = "uniform"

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
        terminal_max_steps: int = 256,
    ) -> LiveSearchOutcome:
        self._validate_budget(budget)
        started = perf_counter()
        backend = self._backend(
            root_state,
            transition_engine=transition_engine,
            candidate_policy=candidate_policy,
            candidate_recipes=candidate_recipes,
            exogenous_tape=exogenous_tape,
            decision_interval_steps=decision_interval_steps,
            terminal_max_steps=terminal_max_steps,
        )
        root_id = node_id(
            root_state_hash=backend.root_state_hash,
            parent_id=None,
            action_id=None,
        )
        root = MCTSNode(root_id, backend.root_state_hash, None, None, 0)
        first_nodes: dict[str, MCTSNode] = {}
        leaf_nodes: dict[str, MCTSNode] = {}
        evaluations: dict[str, Depth2Path] = {}
        while backend.any_available() and self._budget_open(
            budget,
            rollouts=len(evaluations),
            started=started,
        ):
            progressed = False
            for action_id in backend.root_action_ids():
                if not backend.has_available(action_id):
                    continue
                path = backend.evaluate_next(action_id, rng=None)
                self._backup(
                    backend=backend,
                    root=root,
                    first_nodes=first_nodes,
                    leaf_nodes=leaf_nodes,
                    evaluations=evaluations,
                    path=path,
                )
                progressed = True
                if not self._budget_open(
                    budget,
                    rollouts=len(evaluations),
                    started=started,
                ):
                    break
            if not progressed:
                break
        artifact = self._artifact(
            backend=backend,
            seed=0,
            first_nodes=first_nodes,
            leaf_nodes=leaf_nodes,
            evaluations=evaluations,
            root=root,
            exploration_constant=None,
        )
        return self._outcome(
            backend=backend,
            artifact=artifact,
            started=started,
            selected_first_action_id=None,
            diagnostics={
                "allocation": "round_robin_first_action",
                "canonical_action_order": True,
            },
        )

    @staticmethod
    def _backup(
        *,
        backend,
        root,
        first_nodes,
        leaf_nodes,
        evaluations,
        path,
    ):
        action_id = path.first_action_id
        first = first_nodes.get(action_id)
        if first is None:
            first_id = node_id(
                root_state_hash=backend.root_state_hash,
                parent_id=root.node_id,
                action_id=action_id,
            )
            first = MCTSNode(
                first_id,
                backend.first_state_hash(action_id),
                root.node_id,
                action_id,
                1,
            )
            first_nodes[action_id] = first
        second_id = (
            path.actions[1].action_id if len(path.actions) > 1 else None
        )
        leaf_id = node_id(
            root_state_hash=backend.root_state_hash,
            parent_id=first.node_id,
            action_id=second_id,
            path_id=path.path_id,
        )
        leaf = MCTSNode(
            leaf_id,
            path.leaf_state_hash,
            first.node_id,
            second_id,
            2,
        )
        reward = -float(path.evaluation_cost)
        root.backup(reward)
        first.backup(reward)
        leaf.backup(reward)
        leaf_nodes[path.path_id] = leaf
        evaluations[path.path_id] = path


class LiveMCTSSearch(LiveUniformSearch):
    method = "mcts"

    def __init__(
        self,
        *,
        exploration_constant: float = 4.0,
        root_selection_policy: str = "mean_value",
    ):
        constant = float(exploration_constant)
        if constant < 0 or not math.isfinite(constant):
            raise ValueError("exploration_constant must be non-negative")
        if root_selection_policy not in {"visit_count", "mean_value"}:
            raise ValueError("unsupported root selection policy")
        self.exploration_constant = constant
        self.root_selection_policy = root_selection_policy

    def _uct(self, parent_visits: int, child: MCTSNode) -> float:
        if child.visits <= 0:
            return math.inf
        return float(child.mean_value) + self.exploration_constant * math.sqrt(
            math.log(max(1, parent_visits)) / child.visits
        )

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
        terminal_max_steps: int = 256,
    ) -> LiveSearchOutcome:
        self._validate_budget(budget)
        started = perf_counter()
        rng = random.Random(int(seed))
        backend = self._backend(
            root_state,
            transition_engine=transition_engine,
            candidate_policy=candidate_policy,
            candidate_recipes=candidate_recipes,
            exogenous_tape=exogenous_tape,
            decision_interval_steps=decision_interval_steps,
            terminal_max_steps=terminal_max_steps,
        )
        root_id = node_id(
            root_state_hash=backend.root_state_hash,
            parent_id=None,
            action_id=None,
        )
        root = MCTSNode(root_id, backend.root_state_hash, None, None, 0)
        first_nodes: dict[str, MCTSNode] = {}
        leaf_nodes: dict[str, MCTSNode] = {}
        evaluations: dict[str, Depth2Path] = {}
        while backend.any_available() and self._budget_open(
            budget,
            rollouts=len(evaluations),
            started=started,
        ):
            available = [
                action_id
                for action_id in backend.root_action_ids()
                if backend.has_available(action_id)
            ]
            unvisited = [
                action_id
                for action_id in available
                if action_id not in first_nodes
                or first_nodes[action_id].visits == 0
            ]
            if unvisited:
                ordered = sorted(unvisited)
                action_id = ordered[rng.randrange(len(ordered))]
            else:
                action_id = max(
                    available,
                    key=lambda item: (
                        self._uct(root.visits, first_nodes[item]),
                        item,
                    ),
                )
            path = backend.evaluate_next(action_id, rng=rng)
            self._backup(
                backend=backend,
                root=root,
                first_nodes=first_nodes,
                leaf_nodes=leaf_nodes,
                evaluations=evaluations,
                path=path,
            )
        exact_converged = not backend.any_available()
        if exact_converged:
            selected_first = None
        elif self.root_selection_policy == "visit_count":
            selected_first = max(
                first_nodes,
                key=lambda item: (
                    first_nodes[item].visits,
                    float(first_nodes[item].mean_value),
                    item,
                ),
            )
        else:
            selected_first = max(
                first_nodes,
                key=lambda item: (
                    float(first_nodes[item].mean_value),
                    first_nodes[item].visits,
                    item,
                ),
            )
        artifact = self._artifact(
            backend=backend,
            seed=seed,
            first_nodes=first_nodes,
            leaf_nodes=leaf_nodes,
            evaluations=evaluations,
            root=root,
            exploration_constant=self.exploration_constant,
        )
        return self._outcome(
            backend=backend,
            artifact=artifact,
            started=started,
            selected_first_action_id=selected_first,
            diagnostics={
                "reward_convention": "reward=-cost",
                "root_selection_policy": self.root_selection_policy,
                "exploration_constant": self.exploration_constant,
                "search_rng": "random.Random",
                "exact_winner_on_full_expansion": exact_converged,
            },
        )


class LiveExactSearch(LiveUniformSearch):
    method = "exact"

    def search(
        self,
        root_state: SearchNodeState,
        *,
        transition_engine: TransitionEngine,
        candidate_policy: SequentialAdmissionPolicy,
        candidate_recipes: Sequence[SolverRecipe],
        exogenous_tape: ExogenousTape,
        budget: SearchBudget | None = None,
        seed: int = 0,
        decision_interval_steps: int = 50,
        terminal_max_steps: int = 256,
    ) -> LiveSearchOutcome:
        effective = budget or SearchBudget(max_rollouts=1000000)
        outcome = super().search(
            root_state,
            transition_engine=transition_engine,
            candidate_policy=candidate_policy,
            candidate_recipes=candidate_recipes,
            exogenous_tape=exogenous_tape,
            budget=effective,
            seed=0,
            decision_interval_steps=decision_interval_steps,
            terminal_max_steps=terminal_max_steps,
        )
        if not outcome.result.diagnostics["exact_converged"]:
            raise ValueError("live Exact budget did not exhaust the tree")
        return outcome
