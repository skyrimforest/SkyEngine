from copy import deepcopy
from pathlib import Path
import pickle

import pytest

from experiment.skycausal.counterfactual_evaluation import RecipeRuntime
from experiment.skycausal.phase6.benchmark.protocol import (
    formal_episodes,
    materialize_episode,
    optimization_recipes,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import (
    SearchNodeState,
    semantic_snapshot_hash,
)
from experiment.skycausal.sequential.transition import TransitionEngine
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import ResearchCandidateAllowlist
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask
from test.skycausal.phase3_helpers import (
    advance_to_midstate,
    make_phase3_env,
    processing_tape,
)


def _root_state(env, recipe, tape, catalog):
    runtime = RecipeRuntime(recipe, catalog=catalog)
    return SearchNodeState(
        env_snapshot=env.export_snapshot(),
        active_recipe=recipe,
        runtime_snapshot=runtime.export_snapshot(),
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=int(env.env_timeline),
        search_depth=0,
    )


def test_search_state_roundtrip_is_exact():
    env = make_phase3_env()
    tape = processing_tape(env)
    catalog = SolverCatalog.from_runtime_factories()
    recipe = ResearchCandidateAllowlist.phase3_default().recipes[0]
    state = _root_state(env, recipe, tape, catalog)

    restored = SearchNodeState.from_artifact(state.to_artifact())

    assert restored.search_state_hash == state.search_state_hash
    assert restored.env_snapshot_hash == state.env_snapshot_hash
    assert restored.env_artifact_hash == state.env_artifact_hash
    assert restored.runtime_snapshot.digest == state.runtime_snapshot.digest
    assert restored.active_recipe == state.active_recipe


def test_search_state_hash_includes_runtime_state():
    env = make_phase3_env()
    tape = processing_tape(env)
    catalog = SolverCatalog.from_runtime_factories()
    recipe = ResearchCandidateAllowlist.phase3_default().recipes[0]
    first = _root_state(env, recipe, tape, catalog)

    changed_artifact = first.runtime_snapshot.to_artifact()
    changed_artifact["fjsp_state"] = deepcopy(
        changed_artifact["fjsp_state"]
    )
    changed_artifact["fjsp_state"]["solver_state"]["time_stamp"] = 19
    second_artifact = first.to_artifact()
    second_artifact.pop("search_state_hash")
    second_artifact.pop("runtime_artifact_hash")
    second_artifact["runtime_snapshot"] = changed_artifact
    second = SearchNodeState.from_artifact(second_artifact)

    assert second.env_snapshot_hash == first.env_snapshot_hash
    assert second.runtime_snapshot.digest != first.runtime_snapshot.digest
    assert second.search_state_hash != first.search_state_hash


def test_semantic_env_hash_ignores_unordered_pydantic_field_set_order():
    env = make_phase3_env()
    tape = processing_tape(env)
    catalog = SolverCatalog.from_runtime_factories()
    recipe = ResearchCandidateAllowlist.phase3_default().recipes[0]
    first = _root_state(env, recipe, tape, catalog)
    changed_snapshot = deepcopy(dict(first.env_snapshot))
    task = RoutingTask(
        task_id=999,
        job_id=0,
        op_id=0,
        source=(1, 1),
        destination=(5, 5),
        candidate_machines=[1],
        ready_time=0,
    )
    changed_snapshot["pogema_env"]["buffered_tasks"].append(task)
    first_with_task = SearchNodeState(
        env_snapshot=changed_snapshot,
        active_recipe=first.active_recipe,
        runtime_snapshot=first.runtime_snapshot,
        tape_hash=first.tape_hash,
        tape_offset=first.tape_offset,
        physical_step=first.physical_step,
        search_depth=first.search_depth,
    )
    changed_snapshot = deepcopy(dict(first_with_task.env_snapshot))
    task = changed_snapshot["pogema_env"]["buffered_tasks"][-1]
    fields = tuple(task.__fields_set__)
    task.__fields_set__.clear()
    task.__fields_set__.update(reversed(fields))
    second = SearchNodeState(
        env_snapshot=changed_snapshot,
        active_recipe=first_with_task.active_recipe,
        runtime_snapshot=first_with_task.runtime_snapshot,
        tape_hash=first_with_task.tape_hash,
        tape_offset=first_with_task.tape_offset,
        physical_step=first_with_task.physical_step,
        search_depth=first_with_task.search_depth,
    )

    assert second.env_snapshot_hash == first_with_task.env_snapshot_hash
    assert second.search_state_hash == first_with_task.search_state_hash


def test_midstate_semantic_hash_survives_snapshot_pickle_roundtrip():
    env = make_phase3_env()
    advance_to_midstate(env, steps=2)
    snapshot = env.export_snapshot()

    restored = pickle.loads(pickle.dumps(snapshot, protocol=4))

    assert semantic_snapshot_hash(restored) == semantic_snapshot_hash(
        snapshot
    )


def test_large_liveness_state_artifact_survives_pickle_roundtrip():
    repo_root = Path(__file__).resolve().parents[2]
    spec = next(
        item
        for item in formal_episodes(repo_root)
        if item.episode_id == "phase6-large_pilot-failure_agv_early"
    )
    catalog = SolverCatalog.from_runtime_factories()
    recipe = next(
        item
        for item in optimization_recipes()
        if item.recipe_id == "recipe.greedy_nearest_liveness"
    )
    env, tape, node, _identity = materialize_episode(
        spec,
        catalog=catalog,
        active_recipe=recipe,
    )
    engine = TransitionEngine(env_template=env, catalog=catalog)
    for _ in range(20):
        transition = engine.transition(
            node,
            OrchestrationAction.keep(),
            execution_steps=1,
            exogenous_tape=tape,
        )
        assert transition.child_state is not None
        node = transition.child_state

    artifact = node.to_artifact()
    restored_artifact = pickle.loads(
        pickle.dumps(artifact, protocol=4)
    )
    restored = SearchNodeState.from_artifact(restored_artifact)

    assert restored.search_state_hash == node.search_state_hash
    assert restored.env_snapshot_hash == node.env_snapshot_hash
    assert restored.env_artifact_hash == node.env_artifact_hash
    assert restored.runtime_snapshot.digest == node.runtime_snapshot.digest
    assert (
        restored.runtime_snapshot.artifact_digest
        == node.runtime_snapshot.artifact_digest
    )


def test_active_recipe_and_runtime_must_be_present_together():
    env = make_phase3_env()
    tape = processing_tape(env)
    recipe = ResearchCandidateAllowlist.phase3_default().recipes[0]

    with pytest.raises(ValueError, match="both be present"):
        SearchNodeState(
            env_snapshot=env.export_snapshot(),
            active_recipe=recipe,
            runtime_snapshot=None,
            tape_hash=tape.digest,
            tape_offset=0,
            physical_step=0,
            search_depth=0,
        )
