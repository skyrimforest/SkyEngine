"""Safety intervention kept separate from optimization invocation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from experiment.skycausal.counterfactual_evaluation import RolloutConfig
from experiment.skycausal.monitoring.feature_schema import StateFeatureVector
from experiment.skycausal.monitoring.search_opportunity import (
    SafetyTrigger,
    SearchTriggerDecision,
    TriggerContext,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.solver_recipe import SolverRecipe


@dataclass(frozen=True)
class SafetyDecision:
    intervene: bool
    action: OrchestrationAction | None
    trigger: SearchTriggerDecision
    admitted_action_ids: tuple[str, ...]

    def to_dict(self):
        return {
            "intervene": self.intervene,
            "action": (
                self.action.to_dict()
                if self.action is not None
                else None
            ),
            "trigger": self.trigger.to_dict(),
            "admitted_action_ids": list(self.admitted_action_ids),
        }


class SafetyController:
    def __init__(
        self,
        *,
        admission_policy: SequentialAdmissionPolicy,
        safety_recipes: Sequence[SolverRecipe],
    ):
        self.admission_policy = admission_policy
        self.safety_recipes = tuple(safety_recipes)
        self.trigger = SafetyTrigger()

    def evaluate(
        self,
        node_state: SearchNodeState,
        features: StateFeatureVector,
    ) -> tuple[SafetyDecision, TriggerContext]:
        actions = tuple(
            sorted(
                self.admission_policy.actions(
                    node_state,
                    self.safety_recipes,
                    rollout_config=RolloutConfig.truncated(1),
                ),
                key=lambda item: item.action_id,
            )
        )
        keep = next(
            (item for item in actions if item.action_id == "KEEP"),
            None,
        )
        context = TriggerContext(
            active_recipe_id=(
                node_state.active_recipe.recipe_id
                if node_state.active_recipe is not None
                else None
            ),
            keep_admitted=keep is not None,
            runtime_valid=node_state.runtime_snapshot is not None,
            hard_safety_event=keep is None,
            safety_reasons=(
                ("active_recipe_not_safely_admissible",)
                if keep is None
                else ()
            ),
        )
        trigger = self.trigger.evaluate(features, context=context)
        if not trigger.trigger:
            return (
                SafetyDecision(
                    False,
                    None,
                    trigger,
                    tuple(item.action_id for item in actions),
                ),
                context,
            )
        alternatives = [
            item for item in actions if item.action_id != "KEEP"
        ]
        action = alternatives[0] if alternatives else keep
        return (
            SafetyDecision(
                True,
                action,
                trigger,
                tuple(item.action_id for item in actions),
            ),
            context,
        )
