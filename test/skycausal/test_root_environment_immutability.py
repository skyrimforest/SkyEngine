import pickle
import random

import numpy as np

from experiment.skycausal.candidate_admission import CandidateGenerator
from experiment.skycausal.counterfactual_evaluation import (
    RecipeRuntime,
    RolloutConfig,
)
from experiment.skycausal.root_search import RootSearch
from experiment.skycausal.solver_catalog import SolverCatalog
from test.skycausal.phase3_helpers import (
    make_tiny_online_env,
    processing_tape,
    three_recipe_allowlist,
)


def test_root_search_restores_global_rng_and_leaves_root_snapshot_unchanged():
    env = make_tiny_online_env()
    root_snapshot = env.export_snapshot()
    root_hash = env.snapshot_hash(root_snapshot)
    python_rng = pickle.dumps(random.getstate())
    numpy_rng = pickle.dumps(np.random.get_state())

    result = RootSearch(
        catalog=SolverCatalog.from_runtime_factories()
    ).search(
        env,
        candidate_generator=CandidateGenerator(
            three_recipe_allowlist()
        ),
        exogenous_tape=processing_tape(env),
        rollout_config=RolloutConfig.truncated(8),
    )

    assert result.root_unchanged
    assert env.snapshot_hash() == root_hash
    assert pickle.dumps(random.getstate()) == python_rng
    assert pickle.dumps(np.random.get_state()) == numpy_rng


def test_recipe_runtimes_do_not_share_solver_or_rng_instances():
    catalog = SolverCatalog.from_runtime_factories()
    recipe = three_recipe_allowlist().recipes[0]

    first = RecipeRuntime(recipe, catalog=catalog)
    second = RecipeRuntime(recipe, catalog=catalog)

    for first_adapter, second_adapter in zip(
        first.adapters,
        second.adapters,
    ):
        assert first_adapter is not second_adapter
        assert first_adapter.solver is not second_adapter.solver
    assert first.mapf.solver._probe_rng is not second.mapf.solver._probe_rng
