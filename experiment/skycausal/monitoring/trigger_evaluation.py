"""Trigger classification, policy aggregation and Pareto utilities."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import mean, median, pstdev
from typing import Any

from experiment.skycausal.monitoring.search_opportunity import (
    SearchOpportunityDetector,
    TriggerContext,
    TriggerThresholds,
)
from experiment.skycausal.monitoring.trigger_dataset import (
    SearchTriggerRecord,
)
from experiment.skycausal.monitoring.trigger_policy import TriggerPolicy


@dataclass(frozen=True)
class TriggerMetrics:
    record_count: int
    labelled_count: int
    positive_count: int
    triggered_count: int
    true_positive_count: int
    search_recall: float
    search_precision: float
    avoided_search_ratio: float
    missed_oracle_gain: float
    retained_oracle_gain_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return vars(self).copy()


def evaluate_trigger_decisions(
    records: Sequence[SearchTriggerRecord],
    decisions: Mapping[str, bool],
    *,
    delta: float,
) -> TriggerMetrics:
    labelled = [
        record
        for record in records
        if record.search_worthwhile(delta) is not None
    ]
    positives = [
        record
        for record in labelled
        if record.search_worthwhile(delta)
    ]
    triggered = [
        record
        for record in labelled
        if bool(decisions.get(record.record_id, False))
    ]
    true_positives = [
        record
        for record in triggered
        if record.search_worthwhile(delta)
    ]
    total_gain = sum(max(0.0, record.oracle_gain or 0.0) for record in positives)
    retained_gain = sum(
        max(0.0, record.oracle_gain or 0.0)
        for record in true_positives
    )
    return TriggerMetrics(
        record_count=len(records),
        labelled_count=len(labelled),
        positive_count=len(positives),
        triggered_count=len(triggered),
        true_positive_count=len(true_positives),
        search_recall=len(true_positives) / max(len(positives), 1),
        search_precision=len(true_positives) / max(len(triggered), 1),
        avoided_search_ratio=1.0 - len(triggered) / max(len(labelled), 1),
        missed_oracle_gain=total_gain - retained_gain,
        retained_oracle_gain_ratio=retained_gain / max(total_gain, 1e-12),
    )


def evaluate_threshold(
    records: Sequence[SearchTriggerRecord],
    *,
    opportunity_threshold: float,
    release_threshold: float,
    cooldown_steps: int,
    delta: float,
    base_thresholds: TriggerThresholds | None = None,
) -> dict[str, Any]:
    base = base_thresholds or TriggerThresholds()
    thresholds = TriggerThresholds(
        **{
            **base.to_dict(),
            "opportunity_threshold": float(opportunity_threshold),
            "release_threshold": float(release_threshold),
        }
    )
    grouped: dict[tuple[str, str], list[SearchTriggerRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.context_id, record.tape_id)].append(record)
    decisions = {}
    scores = {}
    for key in sorted(grouped):
        policy = TriggerPolicy(
            detector=SearchOpportunityDetector(thresholds),
            cooldown_steps=cooldown_steps,
        )
        for record in sorted(grouped[key], key=lambda item: item.step):
            decision = policy.evaluate(
                record.feature_vector,
                context=TriggerContext(
                    active_recipe_id=record.active_recipe_id,
                ),
            )
            decisions[record.record_id] = decision.trigger
            scores[record.record_id] = decision.score
    metrics = evaluate_trigger_decisions(
        records,
        decisions,
        delta=delta,
    )
    return {
        "opportunity_threshold": float(opportunity_threshold),
        "release_threshold": float(release_threshold),
        "cooldown_steps": int(cooldown_steps),
        **metrics.to_dict(),
        "decisions": decisions,
        "scores": scores,
    }


def threshold_sweep(
    records: Sequence[SearchTriggerRecord],
    *,
    thresholds: Sequence[float],
    cooldown_steps: int,
    delta: float,
    release_ratio: float = 0.6,
) -> list[dict[str, Any]]:
    rows = []
    for threshold in sorted(set(float(item) for item in thresholds)):
        rows.append(
            evaluate_threshold(
                records,
                opportunity_threshold=threshold,
                release_threshold=min(
                    threshold,
                    threshold * float(release_ratio),
                ),
                cooldown_steps=cooldown_steps,
                delta=delta,
            )
        )
    return rows


def trigger_pareto_frontier(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Minimize trigger count and missed oracle gain."""
    frontier = []
    for candidate in rows:
        dominated = any(
            other is not candidate
            and float(other["triggered_count"])
            <= float(candidate["triggered_count"])
            and float(other["missed_oracle_gain"])
            <= float(candidate["missed_oracle_gain"])
            and (
                float(other["triggered_count"])
                < float(candidate["triggered_count"])
                or float(other["missed_oracle_gain"])
                < float(candidate["missed_oracle_gain"])
            )
            for other in rows
        )
        if not dominated:
            frontier.append(dict(candidate))
    return sorted(
        frontier,
        key=lambda item: (
            item["triggered_count"],
            item["missed_oracle_gain"],
        ),
    )


def select_threshold(
    rows: Sequence[Mapping[str, Any]],
    *,
    minimum_recall: float = 0.8,
) -> dict[str, Any]:
    eligible = [
        row for row in rows if float(row["search_recall"]) >= minimum_recall
    ]
    if eligible:
        return dict(
            min(
                eligible,
                key=lambda row: (
                    row["triggered_count"],
                    row["missed_oracle_gain"],
                    -row["search_precision"],
                    row["opportunity_threshold"],
                ),
            )
        )
    return dict(
        min(
            rows,
            key=lambda row: (
                row["missed_oracle_gain"],
                row["triggered_count"],
                row["opportunity_threshold"],
            ),
        )
    )


def aggregate_policy_results(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    by_method: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_pair: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        method = str(row["method"])
        by_method[method].append(row)
        by_pair[(str(row["context_id"]), str(row["tape_id"]))][method] = row

    always_calls = {
        key: float(value["always_search"]["search_invocations"])
        for key, value in by_pair.items()
        if "always_search" in value
    }
    output = {}
    for method, method_rows in sorted(by_method.items()):
        makespans = [
            float(row["terminal_makespan"])
            for row in method_rows
            if row.get("terminal_makespan") is not None
        ]
        calls = [float(row["search_invocations"]) for row in method_rows]
        runtime = [float(row["search_runtime_ms"]) for row in method_rows]
        monitoring = [
            float(row["monitor_runtime_ms"])
            + float(row["feature_runtime_ms"])
            + float(row["trigger_runtime_ms"])
            for row in method_rows
        ]
        avoided = []
        regret = []
        for row in method_rows:
            key = str(row["context_id"]), str(row["tape_id"])
            if key in always_calls:
                avoided.append(
                    1.0
                    - float(row["search_invocations"])
                    / max(always_calls[key], 1.0)
                )
            pair = by_pair[key]
            if (
                row.get("terminal_makespan") is not None
                and "always_search" in pair
                and pair["always_search"].get("terminal_makespan")
                is not None
            ):
                regret.append(
                    float(row["terminal_makespan"])
                    - float(pair["always_search"]["terminal_makespan"])
                )
        output[method] = {
            "episode_count": len(method_rows),
            "terminal_success_count": len(makespans),
            "makespan_mean": mean(makespans) if makespans else None,
            "makespan_median": median(makespans) if makespans else None,
            "makespan_std": (
                pstdev(makespans) if len(makespans) > 1 else 0.0
            ),
            "search_invocations_total": int(sum(calls)),
            "search_invocations_mean": mean(calls) if calls else 0.0,
            "avoided_search_ratio_mean": mean(avoided) if avoided else None,
            "search_runtime_ms_total": sum(runtime),
            "monitoring_runtime_ms_total": sum(monitoring),
            "regret_to_always_search_mean": (
                mean(regret) if regret else None
            ),
            "regret_to_always_search_median": (
                median(regret) if regret else None
            ),
        }
    return output


def method_pareto_frontier(
    aggregate: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    methods = [
        method
        for method, row in aggregate.items()
        if row.get("makespan_mean") is not None
    ]
    frontier = []
    for method in methods:
        row = aggregate[method]
        dominated = any(
            other != method
            and aggregate[other]["makespan_mean"] <= row["makespan_mean"]
            and aggregate[other]["search_runtime_ms_total"]
            <= row["search_runtime_ms_total"]
            and (
                aggregate[other]["makespan_mean"] < row["makespan_mean"]
                or aggregate[other]["search_runtime_ms_total"]
                < row["search_runtime_ms_total"]
            )
            for other in methods
        )
        if not dominated:
            frontier.append(method)
    return sorted(
        frontier,
        key=lambda method: (
            aggregate[method]["search_runtime_ms_total"],
            aggregate[method]["makespan_mean"],
        ),
    )
