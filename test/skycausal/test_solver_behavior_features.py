from experiment.skycausal.monitoring.solver_behavior_metrics import (
    solver_behavior_features,
)
from test.skycausal.phase4e_helpers import state_sample


def test_solver_behavior_uses_counter_deltas_and_availability():
    samples = (
        state_sample(
            0,
            runtime_counters={
                "mapf.reservation_replan_count": 2,
                "mapf.pibt_fallback_count": 1,
            },
        ),
        state_sample(
            10,
            runtime_counters={
                "mapf.reservation_replan_count": 5,
                "mapf.pibt_fallback_count": 2,
            },
            fallback=True,
        ),
    )

    values, availability = solver_behavior_features(samples)

    assert values["replan_count_window"] == 3
    assert values["reservation_rebuild_count"] == 3
    assert values["fallback_count_window"] == 2
    assert availability["solver.replan_rate"]
    assert not availability["solver.goal_reassignment_count"]
    assert values["decision_latency_mean"] == 0.0
    assert values["decision_latency_p95"] == 0.0
    assert not availability["solver.decision_latency_mean"]
    assert not availability["solver.decision_latency_p95"]
