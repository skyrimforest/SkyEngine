"""Scheduled exact Depth-1 controls for the Phase 7.5 pilot."""

from __future__ import annotations

from experiment.skycausal.monitoring.feature_schema import StateFeatureVector
from experiment.skycausal.monitoring.search_opportunity import TriggerContext
from experiment.skycausal.phase6.controller.invocation_policy import (
    InvocationDecision,
)
from experiment.skycausal.phase7.controller import (
    Phase7OnlineOrchestrationController,
)
from experiment.skycausal.phase75.protocol import Phase75PolicyConfig


class ScheduledInvocationPolicy:
    """Invoke at the exact pre-registered control-factorial times."""

    def __init__(self, config: Phase75PolicyConfig):
        self.config = config
        self._invoked_steps: set[int] = set()

    def reset(self) -> None:
        self._invoked_steps.clear()

    def _scheduled(self, elapsed: int) -> bool:
        schedule = self.config.schedule
        if schedule == "never":
            return False
        if schedule == "root_once":
            return elapsed == 0
        if schedule == "step30_once":
            return elapsed == 30
        if schedule == "root_plus_p30":
            return elapsed == 0 or (
                elapsed >= 30 and elapsed % 30 == 0
            )
        if schedule == "p30":
            return elapsed >= 30 and elapsed % 30 == 0
        raise ValueError(f"unknown schedule: {schedule}")

    def decide(
        self,
        *,
        elapsed_steps: int,
        features: StateFeatureVector,
        safe_context: TriggerContext,
    ) -> InvocationDecision:
        del features, safe_context
        elapsed = int(elapsed_steps)
        invoke = (
            self._scheduled(elapsed)
            and elapsed not in self._invoked_steps
        )
        if invoke:
            self._invoked_steps.add(elapsed)
        return InvocationDecision(
            invoke=invoke,
            policy=self.config.invocation,
            reasons=(
                (
                    f"phase75_{self.config.schedule}_{elapsed}"
                    if invoke
                    else "phase75_not_scheduled"
                ),
            ),
        )


class Phase75OnlineOrchestrationController(
    Phase7OnlineOrchestrationController
):
    """Phase 7 controller with only the invocation schedule replaced."""

    @staticmethod
    def _make_invocation_policy(
        policy: Phase75PolicyConfig,
    ) -> ScheduledInvocationPolicy:
        return ScheduledInvocationPolicy(policy)
