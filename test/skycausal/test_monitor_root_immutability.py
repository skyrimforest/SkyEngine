import random

import numpy as np

from experiment.skycausal.counterfactual_evaluation import RecipeRuntime
from experiment.skycausal.monitoring.state_monitor import OnlineStateMonitor
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import ResearchCandidateAllowlist
from test.skycausal.phase3_helpers import make_phase3_env


def test_monitor_does_not_mutate_root_runtime_or_process_rng():
    env = make_phase3_env()
    catalog = SolverCatalog.from_runtime_factories()
    recipe = ResearchCandidateAllowlist.phase3_default().recipes[0]
    runtime = RecipeRuntime(recipe, catalog=catalog)
    monitor = OnlineStateMonitor(window_size=5)
    env_hash = env.snapshot_hash()
    runtime_hash = runtime.export_snapshot().digest
    python_state = random.getstate()
    numpy_state = np.random.get_state()

    sample = monitor.observe(env, runtime)

    assert sample.step == 0
    assert env.snapshot_hash() == env_hash
    assert runtime.export_snapshot().digest == runtime_hash
    assert random.getstate() == python_state
    restored_numpy = np.random.get_state()
    assert restored_numpy[0] == numpy_state[0]
    assert np.array_equal(restored_numpy[1], numpy_state[1])
    assert restored_numpy[2:] == numpy_state[2:]
