"""Read-only extraction of solver instability and replanning counters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from experiment.skycausal.monitoring.feature_schema import StateObservation


_COUNTER_SUFFIXES = {
    "fallback_activation_count",
    "fallback_step_count",
    "forced_down_wait_count",
    "pibt_fallback_count",
    "pibt_step_count",
    "planning_failure_count",
    "plan_revision_count",
    "repair_failure_count",
    "reservation_planning_failure_count",
    "reservation_replan_count",
}


def _flatten_numeric(
    value: Any,
    *,
    prefix: str,
    counters: dict[str, float],
    availability: dict[str, bool],
) -> None:
    if isinstance(value, Mapping):
        for key, item in sorted(value.items(), key=lambda pair: str(pair[0])):
            child = f"{prefix}.{key}" if prefix else str(key)
            _flatten_numeric(
                item,
                prefix=child,
                counters=counters,
                availability=availability,
            )
        return
    if isinstance(value, bool):
        counters[prefix] = float(value)
        availability[prefix] = True
        return
    if isinstance(value, (int, float)):
        counters[prefix] = float(value)
        availability[prefix] = True


def capture_runtime_counters(runtime) -> tuple[dict[str, float], dict[str, bool]]:
    counters: dict[str, float] = {}
    availability: dict[str, bool] = {}
    if runtime is None:
        return counters, availability
    for domain in ("fjsp", "assigner", "mapf"):
        adapter = getattr(runtime, domain, None)
        solver = getattr(adapter, "solver", None)
        if solver is None:
            continue
        diagnostics: dict[str, Any] = {}
        method = getattr(solver, "get_diagnostics", None)
        if callable(method):
            value = method()
            if isinstance(value, Mapping):
                diagnostics = deepcopy(dict(value))
        _flatten_numeric(
            diagnostics,
            prefix=domain,
            counters=counters,
            availability=availability,
        )
    return dict(sorted(counters.items())), dict(sorted(availability.items()))


def _counter_delta(
    samples: Sequence[StateObservation],
    suffix: str,
) -> tuple[float, bool]:
    matching = sorted(
        {
            key
            for sample in samples
            for key in sample.runtime_counters
            if key.endswith(suffix)
        }
    )
    if len(samples) < 2 or not matching:
        return 0.0, False
    total = 0.0
    available = False
    for key in matching:
        first = samples[0].runtime_counters.get(key)
        last = samples[-1].runtime_counters.get(key)
        if first is None or last is None:
            continue
        total += max(0.0, float(last) - float(first))
        available = True
    return total, available


def solver_behavior_features(
    samples: Sequence[StateObservation],
) -> tuple[dict[str, float], dict[str, bool]]:
    elapsed = (
        samples[-1].step - samples[0].step
        if len(samples) >= 2
        else 0
    )
    deltas = {}
    available = {}
    for suffix in sorted(_COUNTER_SUFFIXES):
        value, present = _counter_delta(samples, suffix)
        deltas[suffix] = value
        available[suffix] = present

    # Samples include both interval endpoints. Per-decision observations
    # belong to (start, end], so excluding the shared start prevents adjacent
    # windows from double-counting one decision and keeps rates <= 1.
    decision_samples = samples[1:] if len(samples) >= 2 else samples
    replan_count = deltas["reservation_replan_count"]
    fallback_count = (
        deltas["fallback_activation_count"]
        + deltas["pibt_fallback_count"]
    )
    no_path_count = sum(
        sample.decision_status == "NO_PATH" for sample in decision_samples
    )
    fallback_decisions = sum(
        sample.decision_fallback_used for sample in decision_samples
    )
    values = {
        "replan_count_window": replan_count,
        "replan_rate": replan_count / max(elapsed, 1),
        "fallback_count_window": fallback_count + fallback_decisions,
        "fallback_rate": (
            (fallback_count + fallback_decisions) / max(elapsed, 1)
        ),
        "no_path_count": float(no_path_count),
        "plan_revision_count": deltas["plan_revision_count"],
        "goal_reassignment_count": 0.0,
        "reservation_rebuild_count": replan_count,
        # Wall-clock latency is retained in StateObservation and policy cost
        # telemetry, but cannot be a deterministic counterfactual feature.
        "decision_latency_mean": 0.0,
        "decision_latency_p95": 0.0,
        "planning_failure_count": (
            deltas["planning_failure_count"]
            + deltas["reservation_planning_failure_count"]
        ),
    }
    output_availability = {
        "solver.replan_count_window": available[
            "reservation_replan_count"
        ],
        "solver.replan_rate": available["reservation_replan_count"],
        "solver.fallback_count_window": (
            available["fallback_activation_count"]
            or available["pibt_fallback_count"]
            or bool(samples)
        ),
        "solver.fallback_rate": bool(samples),
        "solver.no_path_count": bool(samples),
        "solver.plan_revision_count": available["plan_revision_count"],
        "solver.goal_reassignment_count": False,
        "solver.reservation_rebuild_count": available[
            "reservation_replan_count"
        ],
        "solver.decision_latency_mean": False,
        "solver.decision_latency_p95": False,
        "solver.planning_failure_count": (
            available["planning_failure_count"]
            or available["reservation_planning_failure_count"]
        ),
    }
    return values, output_availability
