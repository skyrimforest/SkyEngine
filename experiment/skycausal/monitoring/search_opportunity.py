"""Explainable safety and optimization search-trigger decisions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
import math
from time import perf_counter
from typing import Any

from experiment.skycausal.monitoring.feature_schema import StateFeatureVector
from experiment.skycausal.solver_recipe import canonical_hash


SEARCH_TRIGGER_SCHEMA_VERSION = "skycausal.search-trigger-decision.v1"


class TriggerKind(str, Enum):
    NONE = "NONE"
    SAFETY = "SAFETY"
    OPTIMIZATION = "OPTIMIZATION"


@dataclass(frozen=True)
class TriggerContext:
    active_recipe_id: str | None
    keep_admitted: bool = True
    runtime_valid: bool = True
    hard_safety_event: bool = False
    safety_reasons: tuple[str, ...] = ()
    cooldown_remaining: int = 0
    optimization_latched: bool = False

    def __post_init__(self) -> None:
        cooldown = int(self.cooldown_remaining)
        if cooldown < 0:
            raise ValueError("cooldown_remaining must not be negative")
        object.__setattr__(self, "cooldown_remaining", cooldown)
        object.__setattr__(
            self,
            "safety_reasons",
            tuple(sorted(str(item) for item in self.safety_reasons)),
        )


@dataclass(frozen=True)
class TriggerThresholds:
    opportunity_threshold: float = 0.55
    release_threshold: float = 0.35
    reason_signal_threshold: float = 0.50
    wait_ratio_scale: float = 0.25
    backlog_growth_scale: float = 0.10
    transfer_latency_scale: float = 20.0
    route_concentration_scale: float = 0.35
    queue_cv_scale: float = 1.0
    starvation_scale: float = 0.60
    progress_drop_scale: float = 0.50
    fallback_rate_scale: float = 0.10
    replan_rate_scale: float = 0.20
    weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "congestion": 0.22,
            "transport_delay": 0.16,
            "route_concentration": 0.14,
            "production_imbalance": 0.16,
            "progress_drop": 0.22,
            "solver_instability": 0.10,
        }
    )

    def __post_init__(self) -> None:
        numeric = (
            "opportunity_threshold",
            "release_threshold",
            "reason_signal_threshold",
            "wait_ratio_scale",
            "backlog_growth_scale",
            "transfer_latency_scale",
            "route_concentration_scale",
            "queue_cv_scale",
            "starvation_scale",
            "progress_drop_scale",
            "fallback_rate_scale",
            "replan_rate_scale",
        )
        for name in numeric:
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if self.release_threshold > self.opportunity_threshold:
            raise ValueError(
                "release_threshold must not exceed opportunity_threshold"
            )
        weights = {
            str(key): float(value)
            for key, value in sorted(self.weights.items())
        }
        if any(value < 0 or not math.isfinite(value) for value in weights.values()):
            raise ValueError("trigger weights must be finite and non-negative")
        if sum(weights.values()) <= 0:
            raise ValueError("at least one trigger weight must be positive")
        object.__setattr__(self, "weights", weights)

    def to_dict(self) -> dict[str, Any]:
        return {
            key: (
                dict(value)
                if key == "weights"
                else value
            )
            for key, value in vars(self).items()
        }


@dataclass(frozen=True)
class SearchTriggerDecision:
    trigger: bool
    trigger_kind: TriggerKind
    score: float
    reasons: tuple[str, ...]
    feature_snapshot: StateFeatureVector
    signals: Mapping[str, float]
    cooldown_bypassed: bool = False
    runtime_ms: float = 0.0
    schema_version: str = SEARCH_TRIGGER_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SEARCH_TRIGGER_SCHEMA_VERSION:
            raise ValueError("unsupported search trigger schema")
        score = float(self.score)
        runtime_ms = float(self.runtime_ms)
        if not math.isfinite(score) or not math.isfinite(runtime_ms):
            raise ValueError("trigger score/runtime must be finite")
        object.__setattr__(self, "score", score)
        object.__setattr__(self, "runtime_ms", max(0.0, runtime_ms))
        object.__setattr__(
            self,
            "trigger_kind",
            TriggerKind(self.trigger_kind),
        )
        object.__setattr__(
            self,
            "reasons",
            tuple(sorted(set(str(item) for item in self.reasons))),
        )
        object.__setattr__(
            self,
            "signals",
            {
                str(key): float(value)
                for key, value in sorted(self.signals.items())
            },
        )

    @property
    def digest(self) -> str:
        return canonical_hash(self.deterministic_signature())

    def deterministic_signature(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "trigger": self.trigger,
            "trigger_kind": self.trigger_kind.value,
            "score": self.score,
            "reasons": list(self.reasons),
            "feature_snapshot": self.feature_snapshot.to_dict(),
            "signals": dict(self.signals),
            "cooldown_bypassed": self.cooldown_bypassed,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.deterministic_signature(),
            "runtime_ms": self.runtime_ms,
        }


def _scaled(value: float, scale: float) -> float:
    if scale <= 0:
        return float(value > 0)
    return min(1.0, max(0.0, float(value)) / scale)


class SafetyTrigger:
    """Mandatory trigger for invalid continuation, separate from opportunity."""

    def evaluate(
        self,
        features: StateFeatureVector,
        *,
        context: TriggerContext,
    ) -> SearchTriggerDecision:
        started = perf_counter()
        reasons = list(context.safety_reasons)
        if context.active_recipe_id is None:
            reasons.append("no_active_recipe")
        if not context.keep_admitted:
            reasons.append("keep_not_admitted")
        if not context.runtime_valid:
            reasons.append("runtime_invalid")
        if context.hard_safety_event:
            reasons.append("hard_safety_event")
        trigger = bool(reasons)
        return SearchTriggerDecision(
            trigger=trigger,
            trigger_kind=(
                TriggerKind.SAFETY if trigger else TriggerKind.NONE
            ),
            score=1.0 if trigger else 0.0,
            reasons=tuple(reasons),
            feature_snapshot=features,
            signals={},
            cooldown_bypassed=trigger and context.cooldown_remaining > 0,
            runtime_ms=(perf_counter() - started) * 1000.0,
        )


class SearchOpportunityDetector:
    """Rule-based optimization trigger with explicit, ablatable signals."""

    def __init__(self, thresholds: TriggerThresholds | None = None):
        self.thresholds = thresholds or TriggerThresholds()

    def signals(self, features: StateFeatureVector) -> dict[str, float]:
        thresholds = self.thresholds
        wait = features.value("transport", "agv_wait_ratio")
        repeated_wait = features.value("traffic", "repeated_wait_streak")
        local_density = features.value("traffic", "agv_local_density")
        backlog = features.value("transport", "transfer_backlog_growth")
        latency = features.value("transport", "p95_transfer_latency")
        completion = features.value(
            "transport",
            "recent_transport_completion_rate",
        )
        concentration = features.value("traffic", "maximum_edge_share")
        transport_drop = features.value(
            "progress",
            "transport_progress_drop",
        )
        queue_cv = features.value("production", "machine_queue_cv")
        starvation = features.value(
            "production",
            "machine_starvation_ratio",
        )
        utilization_std = features.value(
            "production",
            "machine_utilization_std",
        )
        operation_drop = features.value(
            "progress",
            "operation_progress_drop",
        )
        job_drop = features.value("progress", "job_progress_drop")
        fallback_rate = features.value("solver", "fallback_rate")
        replan_rate = features.value("solver", "replan_rate")
        planning_failures = features.value(
            "solver",
            "planning_failure_count",
        )

        congestion = max(
            _scaled(wait, thresholds.wait_ratio_scale),
            _scaled(repeated_wait, 5.0),
            _scaled(local_density, 0.75),
        )
        transport_delay = max(
            _scaled(backlog, thresholds.backlog_growth_scale),
            _scaled(latency, thresholds.transfer_latency_scale),
            transport_drop,
            min(1.0, wait + (0.1 if completion == 0 else 0.0)),
        )
        # Concentration matters only with an execution-impact signal.
        route_impact = max(wait, transport_drop, min(1.0, repeated_wait / 5.0))
        route_concentration = (
            _scaled(
                concentration,
                thresholds.route_concentration_scale,
            )
            * route_impact
        )
        production_imbalance = max(
            _scaled(queue_cv, thresholds.queue_cv_scale),
            _scaled(starvation, thresholds.starvation_scale),
            _scaled(utilization_std, 0.5),
        )
        progress_drop = max(
            _scaled(operation_drop, thresholds.progress_drop_scale),
            _scaled(job_drop, thresholds.progress_drop_scale),
            _scaled(transport_drop, thresholds.progress_drop_scale),
        )
        solver_instability = max(
            _scaled(fallback_rate, thresholds.fallback_rate_scale),
            _scaled(replan_rate, thresholds.replan_rate_scale),
            min(1.0, planning_failures),
        )
        return {
            "congestion_signal": congestion,
            "production_imbalance_signal": production_imbalance,
            "progress_drop_signal": progress_drop,
            "route_concentration_signal": route_concentration,
            "solver_instability_signal": solver_instability,
            "transport_delay_signal": transport_delay,
        }

    def evaluate(
        self,
        features: StateFeatureVector,
        *,
        context: TriggerContext,
    ) -> SearchTriggerDecision:
        started = perf_counter()
        signals = self.signals(features)
        weighted = 0.0
        total_weight = 0.0
        for base_name, weight in self.thresholds.weights.items():
            key = f"{base_name}_signal"
            weighted += float(weight) * signals.get(key, 0.0)
            total_weight += float(weight)
        score = weighted / max(total_weight, 1e-12)
        threshold = (
            self.thresholds.release_threshold
            if context.optimization_latched
            else self.thresholds.opportunity_threshold
        )
        trigger = score >= threshold
        reasons = tuple(
            key
            for key, value in signals.items()
            if value >= self.thresholds.reason_signal_threshold
        )
        return SearchTriggerDecision(
            trigger=trigger,
            trigger_kind=(
                TriggerKind.OPTIMIZATION if trigger else TriggerKind.NONE
            ),
            score=score,
            reasons=reasons,
            feature_snapshot=features,
            signals=signals,
            cooldown_bypassed=False,
            runtime_ms=(perf_counter() - started) * 1000.0,
        )
