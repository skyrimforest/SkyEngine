from experiment.skycausal.counterfactual_evaluation import RecipeRuntime
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
    TransitionType,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.search_state import (
    semantic_snapshot_hash,
)
from experiment.skycausal.sequential.transition import (
    TransitionEngine,
    TransitionStatus,
    slice_exogenous_tape,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import ResearchCandidateAllowlist
from test.skycausal.phase3_helpers import make_phase3_env, processing_tape


def _root_state(env, recipe, tape, catalog):
    return SearchNodeState(
        env_snapshot=env.export_snapshot(),
        active_recipe=recipe,
        runtime_snapshot=RecipeRuntime(
            recipe,
            catalog=catalog,
        ).export_snapshot(),
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=int(env.env_timeline),
        search_depth=0,
    )


def _trace_without_local_step(trace):
    return [
        {
            key: value
            for key, value in row.items()
            if key != "local_step"
        }
        for row in trace
    ]


def test_switch_to_same_recipe_is_canonicalized_to_keep():
    recipe = ResearchCandidateAllowlist.phase3_default().recipes[0]

    action = OrchestrationAction.switch(recipe).canonicalize(recipe)

    assert action.action_type is TransitionType.KEEP
    assert action.target_recipe is None


def test_keep_keep_equals_continuous_run_and_preserves_tape_offset():
    env = make_phase3_env()
    tape = processing_tape(
        env,
        exception_events=(
            {
                "step_offset": 6,
                "type": "agv_breakdown",
                "agv_id": 0,
                "duration_steps": 2,
                "reason": "phase4-continuity",
            },
        ),
    )
    catalog = SolverCatalog.from_runtime_factories()
    recipe = ResearchCandidateAllowlist.phase3_default().recipes[-1]
    root = _root_state(env, recipe, tape, catalog)
    root_artifact_hash = env.snapshot_hash()
    engine = TransitionEngine(env_template=env, catalog=catalog)

    first = engine.transition(
        root,
        OrchestrationAction.keep(),
        execution_steps=4,
        exogenous_tape=tape,
    )
    second = engine.transition(
        first.child_state,
        OrchestrationAction.keep(),
        execution_steps=4,
        exogenous_tape=tape,
    )
    continuous = engine.transition(
        root,
        OrchestrationAction.keep(),
        execution_steps=8,
        exogenous_tape=tape,
    )

    assert first.status is TransitionStatus.SUCCESS
    assert second.status is TransitionStatus.SUCCESS
    assert continuous.status is TransitionStatus.SUCCESS
    assert second.child_state.env_snapshot_hash == (
        continuous.child_state.env_snapshot_hash
    )
    assert second.child_state.runtime_snapshot.digest == (
        continuous.child_state.runtime_snapshot.digest
    )
    assert second.child_state.search_state_hash == (
        continuous.child_state.search_state_hash
    )
    assert second.child_state.tape_offset == continuous.child_state.tape_offset == 8
    split_trace = (
        first.diagnostics["trajectory"]
        + second.diagnostics["trajectory"]
    )
    assert _trace_without_local_step(split_trace) == (
        _trace_without_local_step(continuous.diagnostics["trajectory"])
    )
    assert semantic_snapshot_hash(env.export_snapshot()) == (
        root.env_snapshot_hash
    )
    assert env.snapshot_hash() == root_artifact_hash


def test_cold_switch_equals_manual_physical_capture_then_initialize():
    env = make_phase3_env()
    tape = processing_tape(env)
    catalog = SolverCatalog.from_runtime_factories()
    recipes = ResearchCandidateAllowlist.phase3_default().recipes
    baseline = recipes[0]
    target = recipes[-1]
    engine = TransitionEngine(env_template=env, catalog=catalog)
    root = _root_state(env, baseline, tape, catalog)
    prefix = engine.transition(
        root,
        OrchestrationAction.keep(),
        execution_steps=3,
        exogenous_tape=tape,
    )

    switched = engine.transition(
        prefix.child_state,
        OrchestrationAction.switch(target),
        execution_steps=4,
        exogenous_tape=tape,
    )
    physical_only = SearchNodeState(
        env_snapshot=prefix.child_state.env_snapshot,
        active_recipe=None,
        runtime_snapshot=None,
        tape_hash=tape.digest,
        tape_offset=3,
        physical_step=3,
        search_depth=1,
    )
    initialized = engine.transition(
        physical_only,
        OrchestrationAction.initialize(target),
        execution_steps=4,
        exogenous_tape=tape,
    )

    assert switched.status is initialized.status is TransitionStatus.SUCCESS
    assert switched.child_state.search_state_hash == (
        initialized.child_state.search_state_hash
    )
    assert switched.diagnostics["cold_initialization"]
    assert switched.switch_runtime_ms >= 0


def test_transition_repetition_is_deterministic():
    env = make_phase3_env()
    tape = processing_tape(env)
    catalog = SolverCatalog.from_runtime_factories()
    recipe = ResearchCandidateAllowlist.phase3_default().recipes[0]
    root = _root_state(env, recipe, tape, catalog)
    engine = TransitionEngine(env_template=env, catalog=catalog)

    first = engine.transition(
        root,
        OrchestrationAction.keep(),
        execution_steps=5,
        exogenous_tape=tape,
    )
    second = engine.transition(
        root,
        OrchestrationAction.keep(),
        execution_steps=5,
        exogenous_tape=tape,
    )

    assert first.deterministic_signature() == second.deterministic_signature()


def test_tape_slice_uses_root_relative_offset():
    env = make_phase3_env()
    tape = processing_tape(
        env,
        exception_events=(
            {
                "step_offset": 3,
                "type": "agv_breakdown",
                "agv_id": 0,
                "duration_steps": 1,
            },
            {
                "step_offset": 9,
                "type": "machine_breakdown",
                "machine_id": 0,
                "duration_steps": 2,
            },
        ),
    )

    remaining = slice_exogenous_tape(tape, 5)

    assert [event["step_offset"] for event in remaining.exception_events] == [4]
    assert remaining.processing_times == tape.processing_times
