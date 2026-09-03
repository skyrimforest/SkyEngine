"""Phase 7 controller adapters for frozen ablation semantics."""

from __future__ import annotations

from collections.abc import Sequence

from experiment.skycausal.budgeted_search.budget import SearchBudget
from experiment.skycausal.phase6.controller.online_controller import (
    OnlineOrchestrationController,
)
from experiment.skycausal.phase6.search.live_budgeted_backend import (
    LiveMCTSSearch,
    LiveUniformSearch,
)
from experiment.skycausal.phase7.protocol import (
    PHASE7_MCTS_EXPLORATION_CONSTANT,
    PHASE7_MCTS_ROOT_SELECTION,
    Phase7PolicyConfig,
)
from experiment.skycausal.phase7.search import (
    LiveDepth1Search,
    LiveRandomSearch,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
    TransitionType,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.solver_recipe import SolverRecipe
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


class StatelessAdmissionPolicy:
    """Replace admitted KEEP with a same-recipe cold RESTART."""

    def __init__(self, base: SequentialAdmissionPolicy):
        self.base = base

    def actions(
        self,
        node_state: SearchNodeState,
        candidate_recipes: Sequence[SolverRecipe],
        *,
        rollout_config,
    ) -> tuple[OrchestrationAction, ...]:
        actions = self.base.actions(
            node_state,
            candidate_recipes,
            rollout_config=rollout_config,
        )
        transformed = []
        for action in actions:
            if action.action_type is TransitionType.KEEP:
                if node_state.active_recipe is None:
                    raise ValueError(
                        "stateless reselection requires an active recipe"
                    )
                action = OrchestrationAction.restart(
                    node_state.active_recipe
                )
            transformed.append(action)
        unique = {action.action_id: action for action in transformed}
        return tuple(unique[key] for key in sorted(unique))


class Phase7OnlineOrchestrationController(
    OnlineOrchestrationController
):
    """Use Phase 7-only search baselines without modifying Phase 6 MCTS."""

    @staticmethod
    def _phase7_searcher(config: Phase7PolicyConfig):
        if config.search_depth == 1:
            if config.search_method != "mcts":
                raise ValueError(
                    "the frozen Depth-1 ablation uses the MCTS policy slot"
                )
            return LiveDepth1Search()
        if config.search_method == "uniform":
            return LiveUniformSearch()
        if config.search_method == "random":
            return LiveRandomSearch()
        if config.search_method == "mcts":
            return LiveMCTSSearch(
                exploration_constant=(
                    PHASE7_MCTS_EXPLORATION_CONSTANT
                ),
                root_selection_policy=PHASE7_MCTS_ROOT_SELECTION,
            )
        raise ValueError(
            f"unsupported Phase 7 search method: {config.search_method}"
        )

    def _run_search(
        self,
        config: Phase7PolicyConfig,
        node: SearchNodeState,
        tape: ExogenousTape,
        *,
        episode_id: str,
        step: int,
        invocation_index: int,
    ):
        if config.search_method is None or config.rollout_budget is None:
            raise ValueError("Phase 7 search policy is incomplete")
        candidate_policy = self.admission_policy
        if config.runtime_semantics == "cold_reselection_at_search":
            candidate_policy = StatelessAdmissionPolicy(candidate_policy)
        return self._phase7_searcher(config).search(
            node,
            transition_engine=self.transition_engine,
            candidate_policy=candidate_policy,
            candidate_recipes=self.optimization_recipes,
            exogenous_tape=tape,
            budget=SearchBudget(max_rollouts=config.rollout_budget),
            seed=self._search_seed(
                config,
                episode_id=episode_id,
                step=step,
                invocation_index=invocation_index,
            ),
            decision_interval_steps=self.search_horizon_steps,
            terminal_max_steps=self.terminal_max_steps,
        )
