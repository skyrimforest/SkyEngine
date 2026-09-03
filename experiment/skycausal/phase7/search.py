"""Phase 7-only Depth-1 and random-allocation search baselines."""

from __future__ import annotations

from collections.abc import Sequence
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
from experiment.skycausal.phase6.search.live_budgeted_backend import (
    LiveDepth2Tree,
    LiveSearchOutcome,
    LiveUniformSearch,
)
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


class LiveDepth1Tree:
    """Evaluate one admitted intervention followed by KEEP to terminal."""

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
            raise ValueError("Depth-1 horizons must be positive")
        if root_state.tape_hash != exogenous_tape.digest:
            raise ValueError("Depth-1 root and ExogenousTape differ")
        self.root_state = root_state
        self.transition_engine = transition_engine
        self.exogenous_tape = exogenous_tape
        self.decision_interval_steps = horizon
        self.terminal_max_steps = terminal_steps
        self.root_state_hash = root_state.search_state_hash
        self.root_env_hash_before = (
            transition_engine.env_template.snapshot_hash()
        )
        actions = candidate_policy.actions(
            root_state,
            tuple(candidate_recipes),
            rollout_config=RolloutConfig.truncated(horizon),
        )
        self._actions = {
            action.action_id: action
            for action in sorted(actions, key=lambda item: item.action_id)
        }
        if not self._actions:
            raise ValueError("Depth-1 root has no admitted actions")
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

    def action_ids(self) -> tuple[str, ...]:
        return tuple(self._actions)

    def available_action_ids(self) -> tuple[str, ...]:
        return tuple(
            action_id
            for action_id in self._actions
            if action_id not in self._evaluations
        )

    def any_available(self) -> bool:
        return bool(self.available_action_ids())

    def _record(self, result: TransitionResult) -> TransitionResult:
        self.transition_count += 1
        self.simulated_steps += int(result.executed_steps)
        self.solver_calls += int(result.executed_steps)
        self.solver_runtime_ms += float(result.solver_runtime_ms)
        self.switch_runtime_ms += float(result.switch_runtime_ms)
        self.fallback_count += int(result.fallback_used)
        if not self.root_unchanged:
            raise RuntimeError("Depth-1 search mutated the root environment")
        return result

    def _transition(
        self,
        state: SearchNodeState,
        action: OrchestrationAction,
        steps: int,
    ) -> TransitionResult:
        return self._record(
            self.transition_engine.transition(
                state,
                action,
                execution_steps=steps,
                exogenous_tape=self.exogenous_tape,
            )
        )

    def _failure_cost(self) -> float:
        return float(
            self.root_state.physical_step
            + self.decision_interval_steps
            + self.terminal_max_steps
            + 1000
        )

    def evaluate(self, action_id: str) -> Depth2Path:
        key = str(action_id)
        if key in self._evaluations:
            raise ValueError(f"Depth-1 action evaluated twice: {key}")
        action = self._actions[key]
        first = self._transition(
            self.root_state,
            action,
            self.decision_interval_steps,
        )
        terminal = None
        if (
            first.status is TransitionStatus.SUCCESS
            and first.child_state is not None
        ):
            terminal = self._transition(
                first.child_state,
                OrchestrationAction.keep(),
                self.terminal_max_steps,
            )
        final = terminal or first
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
        first_child_hash = (
            first.child_state.search_state_hash
            if first.child_state is not None
            else canonical_hash(
                {
                    "root": self.root_state_hash,
                    "action": action.action_id,
                    "status": first.status.value,
                }
            )
        )
        leaf_state_hash = (
            final.child_state.search_state_hash
            if final.child_state is not None
            else canonical_hash(
                {
                    "root": self.root_state_hash,
                    "action": action.action_id,
                    "status": final.status.value,
                }
            )
        )
        transitions = (first,) if terminal is None else (first, terminal)
        path = Depth2Path(
            path_id=action.action_id,
            actions=(action,),
            terminal_cost=terminal_cost,
            evaluation_cost=terminal_cost,
            terminal_status=final.status.value,
            switch_count=int(
                action.action_type
                in {TransitionType.SWITCH, TransitionType.RESTART}
            ),
            transition_count=len(transitions),
            simulated_steps=sum(
                int(item.executed_steps) for item in transitions
            ),
            solver_calls=sum(
                int(item.executed_steps) for item in transitions
            ),
            first_child_state_hash=first_child_hash,
            leaf_state_hash=leaf_state_hash,
        )
        self._evaluations[key] = path
        return path


class LiveDepth1Search:
    """Budget-capped Depth-1 intervention evaluation."""

    method = "mcts_depth1"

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
        if budget.max_rollouts is None:
            raise ValueError("Depth-1 search requires max_rollouts")
        if (
            budget.max_transition_calls is not None
            or budget.max_simulated_steps is not None
        ):
            raise ValueError("Depth-1 uses rollout-count budgets")
        started = perf_counter()
        rng = random.Random(int(seed))
        backend = LiveDepth1Tree(
            root_state=root_state,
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
        children: dict[str, MCTSNode] = {}
        while backend.any_available() and self._budget_open(
            budget,
            rollouts=len(backend.evaluations),
            started=started,
        ):
            available = sorted(backend.available_action_ids())
            action_id = available[rng.randrange(len(available))]
            path = backend.evaluate(action_id)
            child_id = node_id(
                root_state_hash=backend.root_state_hash,
                parent_id=root.node_id,
                action_id=action_id,
                path_id=path.path_id,
            )
            child = MCTSNode(
                child_id,
                path.leaf_state_hash,
                root.node_id,
                action_id,
                1,
            )
            reward = -float(path.evaluation_cost)
            root.backup(reward)
            child.backup(reward)
            children[action_id] = child
        evaluations = backend.evaluations
        if not evaluations:
            raise RuntimeError("Depth-1 search evaluated no action")
        selected = min(
            evaluations,
            key=lambda item: (
                item.evaluation_cost,
                item.switch_count,
                item.path_id,
            ),
        )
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
        for action_id, child in sorted(children.items()):
            path = next(
                item
                for item in evaluations
                if item.first_action_id == action_id
            )
            nodes.append(
                SearchTreeNodeArtifact(
                    node_id=child.node_id,
                    state_hash=child.state_hash,
                    parent_id=child.parent_id,
                    incoming_action_id=action_id,
                    depth=1,
                    visit_count=child.visits,
                    value_sum=child.value_sum,
                    mean_value=child.mean_value,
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
        artifact = SearchTreeArtifact(
            method=self.method,
            root_state_hash=backend.root_state_hash,
            seed=int(seed),
            exploration_constant=4.0,
            nodes=tuple(nodes),
            evaluated_path_ids=tuple(
                item.path_id for item in evaluations
            ),
        )
        result = BudgetedSearchResult(
            method=self.method,
            selected_action=selected.first_action,
            selected_path=selected.actions,
            selected_path_id=selected.path_id,
            predicted_terminal_cost=selected.evaluation_cost,
            selected_terminal_cost=selected.terminal_cost,
            rollout_count=len(evaluations),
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
                "search_depth": 1,
                "depth1_semantics": (
                    "first_action_horizon_then_keep_to_terminal"
                ),
                "terminal_leaf_evaluation": True,
                "allocation": "seeded_unvisited_action_order",
                "search_rng": "random.Random",
                "exact_converged": not backend.any_available(),
                "fallback_count": backend.fallback_count,
            },
        )
        return LiveSearchOutcome(
            result=result,
            tree=artifact,
            evaluations=evaluations,
            telemetry={
                "solver_runtime_ms": backend.solver_runtime_ms,
                "switch_runtime_ms": backend.switch_runtime_ms,
            },
        )


class LiveRandomSearch(LiveUniformSearch):
    """Sample distinct Depth-2 paths uniformly, then keep the best sample."""

    method = "random"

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
        backend = LiveDepth2Tree(
            root_state=root_state,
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
            available = sorted(
                action_id
                for action_id in backend.root_action_ids()
                if backend.has_available(action_id)
            )
            action_id = available[rng.randrange(len(available))]
            path = backend.evaluate_next(action_id, rng=rng)
            self._backup(
                backend=backend,
                root=root,
                first_nodes=first_nodes,
                leaf_nodes=leaf_nodes,
                evaluations=evaluations,
                path=path,
            )
        artifact = self._artifact(
            backend=backend,
            seed=seed,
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
                "allocation": "uniform_random_available_depth2_path",
                "search_rng": "random.Random",
                "sample_without_replacement": True,
            },
        )
