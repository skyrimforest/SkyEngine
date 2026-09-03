"""Frozen optimization-search invocation policies for Phase 6."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from experiment.skycausal.monitoring.feature_schema import StateFeatureVector
from experiment.skycausal.monitoring.search_opportunity import (
    SearchOpportunityDetector,
    SearchTriggerDecision,
    TriggerContext,
    TriggerKind,
    TriggerThresholds,
)
from experiment.skycausal.monitoring.trigger_policy import TriggerPolicy


class InvocationKind(str, Enum):
    NEVER = "never"
    ONCE = "once"
    PERIODIC = "periodic"
    RULE_TRIGGER_V1 = "rule_trigger_v1"
    ALWAYS = "always"


@dataclass(frozen=True)
class InvocationDecision:
    invoke: bool
    policy: InvocationKind
    reasons: tuple[str, ...]
    trigger: SearchTriggerDecision | None = None

    def to_dict(self):
        return {
            "invoke": self.invoke,
            "policy": self.policy.value,
            "reasons": list(self.reasons),
            "trigger": (
                self.trigger.to_dict()
                if self.trigger is not None
                else None
            ),
        }


class OptimizationInvocationPolicy:
    def __init__(
        self,
        kind: InvocationKind,
        *,
        periodic_steps: int = 20,
    ):
        self.kind = InvocationKind(kind)
        self.periodic_steps = int(periodic_steps)
        if self.periodic_steps <= 0:
            raise ValueError("periodic_steps must be positive")
        self._rule = TriggerPolicy(
            detector=SearchOpportunityDetector(
                TriggerThresholds(
                    opportunity_threshold=0.4,
                    release_threshold=0.24,
                )
            ),
            cooldown_steps=20,
        )
        self._once_invoked = False

    def reset(self) -> None:
        self._rule.reset()
        self._once_invoked = False

    def decide(
        self,
        *,
        elapsed_steps: int,
        features: StateFeatureVector,
        safe_context: TriggerContext,
    ) -> InvocationDecision:
        elapsed = int(elapsed_steps)
        if self.kind is InvocationKind.NEVER:
            return InvocationDecision(False, self.kind, ("never",))
        if self.kind is InvocationKind.ONCE:
            invoke = not self._once_invoked
            self._once_invoked = True
            return InvocationDecision(
                invoke,
                self.kind,
                ("initial_once" if invoke else "already_invoked",),
            )
        if self.kind is InvocationKind.ALWAYS:
            return InvocationDecision(True, self.kind, ("always",))
        if self.kind is InvocationKind.PERIODIC:
            invoke = elapsed % self.periodic_steps == 0
            reason = (
                f"periodic_{self.periodic_steps}"
                if invoke
                else "period_not_due"
            )
            return InvocationDecision(
                invoke,
                self.kind,
                (reason,),
            )
        decision = self._rule.evaluate(
            features,
            context=safe_context,
        )
        if decision.trigger_kind is TriggerKind.SAFETY:
            raise RuntimeError(
                "optimization policy received an unsafe context"
            )
        return InvocationDecision(
            decision.trigger,
            self.kind,
            tuple(decision.reasons),
            decision,
        )
