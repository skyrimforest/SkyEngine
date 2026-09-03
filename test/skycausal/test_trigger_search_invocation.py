from experiment.skycausal.counterfactual_evaluation import RecipeRuntime
from experiment.skycausal.monitoring.search_invocation import (
    SequentialDepth1Search,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from test.skycausal.phase3_helpers import (
    make_phase3_protocol_env,
    processing_tape,
    three_recipe_allowlist,
)


def test_terminal_depth1_label_includes_keep_and_preserves_root():
    env = make_phase3_protocol_env()
    tape = processing_tape(env)
    catalog = SolverCatalog.from_runtime_factories()
    recipes = three_recipe_allowlist().recipes
    active = recipes[0]
    runtime = RecipeRuntime(active, catalog=catalog)
    root = SearchNodeState(
        env_snapshot=env.export_snapshot(),
        active_recipe=active,
        runtime_snapshot=runtime.export_snapshot(),
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=0,
        search_depth=0,
    )
    root_hash = env.snapshot_hash()
    search = SequentialDepth1Search(
        env_template=env,
        catalog=catalog,
        admission_policy=SequentialAdmissionPolicy(
            catalog=catalog,
            env_template=env,
        ),
        terminal_max_steps=180,
    )

    result = search.search(
        root,
        candidate_recipes=recipes,
        exogenous_tape=tape,
    )
    reversed_result = search.search(
        root,
        candidate_recipes=tuple(reversed(recipes)),
        exogenous_tape=tape,
    )

    assert len(result.evaluations) == 3
    assert result.keep is not None
    assert result.winner is not None
    assert result.oracle_gain is not None
    assert result.oracle_gain >= 0
    assert (
        result.deterministic_signature()
        == reversed_result.deterministic_signature()
    )
    assert result.diagnostics["root_unchanged"]
    assert env.snapshot_hash() == root_hash
