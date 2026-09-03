from experiment.skycausal.monitoring.search_opportunity import (
    SearchOpportunityDetector,
    TriggerContext,
    TriggerKind,
)
from test.skycausal.phase4e_helpers import feature_vector


def test_nonfailure_congestion_can_trigger_optimization_search():
    features = feature_vector(
        40,
        production={
            "machine_queue_cv": 1.5,
            "machine_starvation_ratio": 0.8,
            "machine_utilization_std": 0.6,
        },
        transport={
            "agv_wait_ratio": 0.8,
            "transfer_backlog_growth": 0.2,
            "p95_transfer_latency": 30.0,
            "recent_transport_completion_rate": 0.0,
        },
        traffic={
            "repeated_wait_streak": 8.0,
            "agv_local_density": 0.9,
            "maximum_edge_share": 0.8,
        },
        progress={
            "operation_progress_drop": 0.8,
            "job_progress_drop": 0.0,
            "transport_progress_drop": 0.9,
        },
        solver={
            "fallback_rate": 0.0,
            "replan_rate": 0.0,
            "planning_failure_count": 0.0,
        },
    )

    decision = SearchOpportunityDetector().evaluate(
        features,
        context=TriggerContext(
            active_recipe_id="recipe.current",
            hard_safety_event=False,
        ),
    )

    assert decision.trigger
    assert decision.trigger_kind is TriggerKind.OPTIMIZATION
    assert "congestion_signal" in decision.reasons
    assert "route_concentration_signal" in decision.reasons
