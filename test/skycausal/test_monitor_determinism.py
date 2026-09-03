from experiment.skycausal.counterfactual_evaluation import RecipeRuntime
from experiment.skycausal.monitoring.feature_schema import MonitoringWindow
from experiment.skycausal.monitoring.state_monitor import OnlineStateMonitor
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import ResearchCandidateAllowlist
from test.skycausal.phase3_helpers import make_phase3_env
from test.skycausal.phase4e_helpers import monitoring_window, state_sample


def test_same_state_and_runtime_produce_same_monitor_artifact():
    env = make_phase3_env()
    catalog = SolverCatalog.from_runtime_factories()
    recipe = ResearchCandidateAllowlist.phase3_default().recipes[-1]
    runtime = RecipeRuntime(recipe, catalog=catalog)
    first = OnlineStateMonitor(window_size=5)
    second = OnlineStateMonitor(window_size=5)

    first_sample = first.observe(env, runtime)
    second_sample = second.observe(env, runtime)

    assert first_sample.digest == second_sample.digest
    assert first.current_window().digest == second.current_window().digest
    restored = MonitoringWindow.from_dict(
        first.current_window().to_dict()
    )
    assert restored.digest == first.current_window().digest


def test_wall_clock_latency_is_telemetry_not_monitor_identity():
    fast = state_sample(10, decision_runtime_ms=0.1)
    slow = state_sample(10, decision_runtime_ms=99.0)
    fast_window = monitoring_window(
        (state_sample(0), fast),
    )
    slow_window = monitoring_window(
        (state_sample(0), slow),
    )

    assert fast.to_dict()["decision_runtime_ms"] == 0.1
    assert slow.to_dict()["decision_runtime_ms"] == 99.0
    assert fast.digest == slow.digest
    assert fast_window.digest == slow_window.digest
