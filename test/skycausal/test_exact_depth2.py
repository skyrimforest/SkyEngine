from experiment.skycausal.counterfactual_evaluation import RolloutConfig
from experiment.skycausal.sequential.exact_depth2 import ExactDepth2Search
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.sequential.transition import (
    TransitionResult,
    TransitionStatus,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from test.skycausal.phase3_helpers import (
    make_phase3_protocol_env,
    processing_tape,
    three_recipe_allowlist,
)


def _setup():
    env = make_phase3_protocol_env()
    tape = processing_tape(env)
    catalog = SolverCatalog.from_runtime_factories()
    root = SearchNodeState(
        env_snapshot=env.export_snapshot(),
        active_recipe=None,
        runtime_snapshot=None,
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=0,
        search_depth=0,
    )
    return env, tape, catalog, root


def _run(
    env,
    tape,
    catalog,
    root,
    recipes,
    *,
    depth1_selected_recipe_id=None,
):
    policy = SequentialAdmissionPolicy(
        catalog=catalog,
        env_template=env,
    )
    result = ExactDepth2Search(
        env_template=env,
        catalog=catalog,
        admission_policy=policy,
        terminal_max_steps=180,
    ).search(
        root,
        candidate_recipes=recipes,
        exogenous_tape=tape,
        decision_interval_steps=10,
        depth1_selected_recipe_id=depth1_selected_recipe_id,
    )
    return result


def test_depth2_enumeration_is_complete_and_root_is_immutable():
    recipes = three_recipe_allowlist().recipes
    env, tape, catalog, root = _setup()
    result = _run(env, tape, catalog, root, recipes)

    assert len(result.paths) == 9
    assert result.diagnostics["first_action_count"] == 3
    assert set(result.fixed_baselines) == {
        recipe.recipe_id for recipe in recipes
    }
    assert result.winner is not None
    assert result.depth1_baseline is not None
    assert result.best_fixed_recipe_id in result.fixed_baselines
    assert result.root_unchanged
    assert env.snapshot_hash() == result.diagnostics["root_env_hash_before"]


def test_depth2_candidate_order_is_invariant():
    recipes = three_recipe_allowlist().recipes
    env, tape, catalog, root = _setup()

    forward = _run(env, tape, catalog, root, recipes)
    reverse = _run(env, tape, catalog, root, tuple(reversed(recipes)))

    assert forward.deterministic_signature() == (
        reverse.deterministic_signature()
    )


def test_exact_depth2_repetition_is_deterministic():
    recipes = three_recipe_allowlist().recipes
    env, tape, catalog, root = _setup()

    first = _run(env, tape, catalog, root, recipes)
    second = _run(env, tape, catalog, root, recipes)

    assert first.deterministic_signature() == second.deterministic_signature()


def test_depth1_baseline_uses_frozen_short_horizon_selection():
    recipes = three_recipe_allowlist().recipes
    selected = recipes[-1].recipe_id
    env, tape, catalog, root = _setup()

    result = _run(
        env,
        tape,
        catalog,
        root,
        recipes,
        depth1_selected_recipe_id=selected,
    )

    assert result.depth1_baseline is not None
    assert (
        result.depth1_baseline.first_action.target_recipe.recipe_id
        == selected
    )


def test_depth2_branch_failure_is_isolated():
    recipes = three_recipe_allowlist().recipes[:2]
    env, tape, catalog, root = _setup()
    policy = SequentialAdmissionPolicy(
        catalog=catalog,
        env_template=env,
    )
    real_search = ExactDepth2Search(
        env_template=env,
        catalog=catalog,
        admission_policy=policy,
        terminal_max_steps=180,
    )
    real_engine = real_search.transition_engine
    failed_recipe_id = recipes[-1].recipe_id

    class InjectedFailureEngine:
        def transition(
            self,
            node_state,
            action,
            *,
            execution_steps,
            exogenous_tape,
        ):
            if (
                node_state.search_depth == 0
                and action.target_recipe is not None
                and action.target_recipe.recipe_id == failed_recipe_id
            ):
                return TransitionResult(
                    status=TransitionStatus.ERROR,
                    action=action,
                    child_state=None,
                    metrics={},
                    runtime_ms=0.0,
                    solver_runtime_ms=0.0,
                    switch_runtime_ms=0.0,
                    executed_steps=0,
                    fallback_used=False,
                    failure_reason="injected branch failure",
                    diagnostics={"trajectory_hash": "injected"},
                )
            return real_engine.transition(
                node_state,
                action,
                execution_steps=execution_steps,
                exogenous_tape=exogenous_tape,
            )

    result = ExactDepth2Search(
        env_template=env,
        catalog=catalog,
        admission_policy=policy,
        transition_engine=InjectedFailureEngine(),
        terminal_max_steps=180,
    ).search(
        root,
        candidate_recipes=recipes,
        exogenous_tape=tape,
        decision_interval_steps=10,
    )

    assert any(
        path.failure_reason == "injected branch failure"
        for path in result.paths
    )
    assert result.winner is not None
    assert result.root_unchanged
