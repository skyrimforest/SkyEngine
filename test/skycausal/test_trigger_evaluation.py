import pytest

from experiment.skycausal.monitoring.trigger_dataset import (
    SearchTriggerRecord,
)
from experiment.skycausal.monitoring.trigger_evaluation import (
    aggregate_policy_results,
    evaluate_trigger_decisions,
    method_pareto_frontier,
    select_threshold,
    trigger_pareto_frontier,
)
from test.skycausal.phase4e_helpers import feature_vector


def _record(step: int, gain: float) -> SearchTriggerRecord:
    return SearchTriggerRecord(
        context_id="context-a",
        snapshot_id=f"context-a@{step}",
        snapshot_hash=f"{step:064x}",
        tape_id="no_failure",
        tape_hash="b" * 64,
        step=step,
        state_category="normal",
        active_recipe_id="recipe.current",
        active_recipe_hash="c" * 64,
        active_runtime_hash=f"{step + 100:064x}",
        window_size=10,
        feature_vector=feature_vector(step),
        keep_terminal_outcome=100.0,
        keep_status="TERMINAL",
        oracle_best_outcome=100.0 - gain,
        oracle_status="TERMINAL",
        oracle_best_action=(
            "SWITCH:recipe.other" if gain > 0 else "KEEP"
        ),
        oracle_gain=gain,
        search_cost={"search_runtime_ms": 10.0},
        oracle_switch_count=int(gain > 0),
        fallback_used=False,
    )


def test_trigger_metrics_preserve_continuous_oracle_gain():
    positive_kept = _record(10, 10.0)
    positive_missed = _record(20, 4.0)
    negative_triggered = _record(30, 0.0)
    records = (positive_kept, positive_missed, negative_triggered)
    decisions = {
        positive_kept.record_id: True,
        positive_missed.record_id: False,
        negative_triggered.record_id: True,
    }

    metrics = evaluate_trigger_decisions(
        records,
        decisions,
        delta=2.0,
    )

    assert metrics.search_recall == pytest.approx(0.5)
    assert metrics.search_precision == pytest.approx(0.5)
    assert metrics.avoided_search_ratio == pytest.approx(1 / 3)
    assert metrics.missed_oracle_gain == pytest.approx(4.0)
    assert metrics.retained_oracle_gain_ratio == pytest.approx(10 / 14)


def test_threshold_selection_and_trigger_pareto_are_deterministic():
    rows = [
        {
            "opportunity_threshold": 0.3,
            "search_recall": 1.0,
            "search_precision": 0.4,
            "triggered_count": 8,
            "missed_oracle_gain": 0.0,
        },
        {
            "opportunity_threshold": 0.5,
            "search_recall": 0.8,
            "search_precision": 0.8,
            "triggered_count": 4,
            "missed_oracle_gain": 2.0,
        },
        {
            "opportunity_threshold": 0.7,
            "search_recall": 0.5,
            "search_precision": 1.0,
            "triggered_count": 2,
            "missed_oracle_gain": 8.0,
        },
        {
            "opportunity_threshold": 0.6,
            "search_recall": 0.6,
            "search_precision": 0.5,
            "triggered_count": 6,
            "missed_oracle_gain": 9.0,
        },
    ]

    selected = select_threshold(rows, minimum_recall=0.8)
    frontier = trigger_pareto_frontier(rows)

    assert selected["opportunity_threshold"] == 0.5
    assert [row["opportunity_threshold"] for row in frontier] == [
        0.7,
        0.5,
        0.3,
    ]
    fallback = select_threshold(
        [replace_row | {"search_recall": 0.1} for replace_row in rows],
        minimum_recall=0.8,
    )
    assert fallback["opportunity_threshold"] == 0.3


def test_policy_aggregation_separates_monitoring_search_and_regret():
    common = {
        "context_id": "context-a",
        "tape_id": "no_failure",
        "monitor_runtime_ms": 1.0,
        "feature_runtime_ms": 2.0,
        "trigger_runtime_ms": 3.0,
    }
    rows = [
        {
            **common,
            "method": "always_search",
            "terminal_makespan": 90.0,
            "search_invocations": 10,
            "search_runtime_ms": 100.0,
        },
        {
            **common,
            "method": "state_triggered",
            "terminal_makespan": 90.0,
            "search_invocations": 4,
            "search_runtime_ms": 40.0,
        },
        {
            **common,
            "method": "never_search",
            "terminal_makespan": 100.0,
            "search_invocations": 0,
            "search_runtime_ms": 0.0,
        },
    ]

    aggregate = aggregate_policy_results(rows)

    triggered = aggregate["state_triggered"]
    assert triggered["avoided_search_ratio_mean"] == pytest.approx(0.6)
    assert triggered["regret_to_always_search_mean"] == 0.0
    assert triggered["monitoring_runtime_ms_total"] == 6.0
    assert method_pareto_frontier(aggregate) == [
        "never_search",
        "state_triggered",
    ]
