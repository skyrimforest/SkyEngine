"""Cooldown and hysteresis state around pure trigger detectors."""

from __future__ import annotations

from dataclasses import replace

from experiment.skycausal.monitoring.feature_schema import StateFeatureVector
from experiment.skycausal.monitoring.search_opportunity import (
    SafetyTrigger,
    SearchOpportunityDetector,
    SearchTriggerDecision,
    TriggerContext,
    TriggerKind,
)


class TriggerPolicy:
    def __init__(
        self,
        *,
        detector: SearchOpportunityDetector | None = None,
        safety_trigger: SafetyTrigger | None = None,
        cooldown_steps: int = 20,
    ):
        cooldown = int(cooldown_steps)
        if cooldown < 0:
            raise ValueError("cooldown_steps must not be negative")
        self.detector = detector or SearchOpportunityDetector()
        self.safety_trigger = safety_trigger or SafetyTrigger()
        self.cooldown_steps = cooldown
        self._last_trigger_step: int | None = None
        self._optimization_latched = False

    def reset(self) -> None:
        self._last_trigger_step = None
        self._optimization_latched = False

    def cooldown_remaining(self, step: int) -> int:
        if self._last_trigger_step is None:
            return 0
        elapsed = int(step) - self._last_trigger_step
        return max(0, self.cooldown_steps - elapsed)

    def evaluate(
        self,
        features: StateFeatureVector,
        *,
        context: TriggerContext,
    ) -> SearchTriggerDecision:
        remaining = self.cooldown_remaining(features.step)
        policy_context = replace(
            context,
            cooldown_remaining=remaining,
            optimization_latched=self._optimization_latched,
        )
        safety = self.safety_trigger.evaluate(
            features,
            context=policy_context,
        )
        if safety.trigger:
            self._last_trigger_step = features.step
            self._optimization_latched = False
            return safety

        opportunity = self.detector.evaluate(
            features,
            context=policy_context,
        )
        if remaining > 0:
            return SearchTriggerDecision(
                trigger=False,
                trigger_kind=TriggerKind.NONE,
                score=opportunity.score,
                reasons=("cooldown_active",),
                feature_snapshot=features,
                signals=opportunity.signals,
                runtime_ms=opportunity.runtime_ms + safety.runtime_ms,
            )

        if opportunity.trigger:
            self._last_trigger_step = features.step
            self._optimization_latched = True
            return opportunity

        if (
            opportunity.score
            < self.detector.thresholds.release_threshold
        ):
            self._optimization_latched = False
        return opportunity
