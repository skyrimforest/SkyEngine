import pickle
import random

import numpy as np

from experiment.skycausal.candidate_admission import ExternalSolverGate
from experiment.skycausal.counterfactual_evaluation import (
    RecipeRuntime,
    RolloutConfig,
)
from experiment.skycausal.sequential.orchestration_action import TransitionType
from experiment.skycausal.sequential.dynamic_fjsp import (
    phase4_candidate_allowlist,
    phase4_online_fjsp_gate,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
    SolverRecipe,
)
from test.skycausal.phase3_helpers import (
    advance_to_midstate,
    make_phase3_env,
    processing_tape,
)


def _external_gate():
    return ExternalSolverGate(
        artifact_digest=(
            "sha256:"
            "56e8c4c529bc33e110e27b5d84b4b032"
            "46375355223dac2863a7ff12433e75c4"
        ),
        request_id_supported=True,
        session_id_supported=True,
        explicit_seed=True,
        hard_deadline=True,
        structured_failure=True,
        branch_isolated=True,
        snapshot_reconstruction=True,
        same_input_replay_validated=True,
        quiescent_snapshot_required=True,
    )


def _node(env, recipe, tape, catalog):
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


def test_machine_failure_rejects_unsafe_keep_and_admits_dynamic_switch():
    env = make_phase3_env()
    env.exception_injector.inject_manual(
        env.pogema_env,
        env.env_timeline,
        {
            "type": "machine_breakdown",
            "machine_id": 0,
            "duration_steps": 4,
            "reason": "phase4-admission",
        },
    )
    tape = processing_tape(env)
    catalog = SolverCatalog.from_runtime_factories()
    baseline = ResearchCandidateAllowlist.phase3_default().recipes[0]
    dynamic = SolverRecipe(
        "recipe.online_nearest_resastar",
        "fjsp.online_fjsp",
        "assigner.nearest",
        "mapf.reservation_astar",
        {
            "algorithm": "cp_sat",
            "service_url": "http://localhost:18120",
            "config": {
                "num_workers": 1,
                "seed": 42,
                "time_limit": 1.0,
            },
            "timeout": 2.0,
        },
        {},
        {"seed": 42, "max_time": 128},
    )
    policy = SequentialAdmissionPolicy(
        catalog=catalog,
        env_template=env,
        external_gates={"fjsp.online_fjsp": _external_gate()},
    )

    actions = policy.actions(
        _node(env, baseline, tape, catalog),
        [baseline, dynamic],
        rollout_config=RolloutConfig.truncated(5),
    )

    assert [action.action_type for action in actions] == [
        TransitionType.SWITCH
    ]
    assert actions[0].target_recipe == dynamic
    assert policy.last_results[0].action.action_type is TransitionType.KEEP
    assert not policy.last_results[0].admitted
    assert "active FJSP dynamic condition is unsupported" in " ".join(
        policy.last_results[0].reasons
    )


def test_dynamic_fjsp_remains_shadow_without_complete_external_gate():
    env = make_phase3_env()
    tape = processing_tape(env)
    catalog = SolverCatalog.from_runtime_factories()
    dynamic = SolverRecipe(
        "recipe.online_nearest_resastar",
        "fjsp.online_fjsp",
        "assigner.nearest",
        "mapf.reservation_astar",
    )
    root = SearchNodeState(
        env_snapshot=env.export_snapshot(),
        active_recipe=None,
        runtime_snapshot=None,
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=0,
        search_depth=0,
    )

    actions = SequentialAdmissionPolicy(
        catalog=catalog,
        env_template=env,
    ).actions(
        root,
        [dynamic],
        rollout_config=RolloutConfig.truncated(5),
    )

    assert actions == []


def test_admission_probe_preserves_process_rng_for_foreign_root():
    template = make_phase3_env()
    root_env = make_phase3_env()
    root_env.reset(seed=1000)
    tape = processing_tape(root_env)
    catalog = SolverCatalog.from_runtime_factories()
    recipe = ResearchCandidateAllowlist.phase3_default().recipes[0]
    root = SearchNodeState(
        env_snapshot=root_env.export_snapshot(),
        active_recipe=None,
        runtime_snapshot=None,
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=0,
        search_depth=0,
    )
    before = pickle.dumps(
        (random.getstate(), np.random.get_state()),
        protocol=4,
    )

    actions = SequentialAdmissionPolicy(
        catalog=catalog,
        env_template=template,
    ).actions(
        root,
        [recipe],
        rollout_config=RolloutConfig.truncated(5),
    )

    after = pickle.dumps(
        (random.getstate(), np.random.get_state()),
        protocol=4,
    )
    assert actions
    assert after == before


def test_critical_dynamic_states_have_at_least_one_action():
    catalog = SolverCatalog.from_runtime_factories()
    recipes = phase4_candidate_allowlist().recipes
    scenarios = {}

    scenarios["normal"] = make_phase3_env()
    machine_failure = make_phase3_env()
    machine_failure.exception_injector.inject_manual(
        machine_failure.pogema_env,
        machine_failure.env_timeline,
        {
            "type": "machine_breakdown",
            "machine_id": 0,
            "duration_steps": 8,
        },
    )
    scenarios["machine_failure"] = machine_failure
    agv_failure = make_phase3_env()
    agv_failure.exception_injector.inject_manual(
        agv_failure.pogema_env,
        agv_failure.env_timeline,
        {
            "type": "agv_breakdown",
            "agv_id": 0,
            "duration_steps": 8,
        },
    )
    scenarios["agv_failure"] = agv_failure
    active_obstacle = make_phase3_env()
    obstacle_result = active_obstacle.exception_injector.inject_manual(
        active_obstacle.pogema_env,
        active_obstacle.env_timeline,
        {
            "type": "temporary_obstacle",
            "cell": (4, 4),
            "duration_steps": 8,
        },
    )
    assert obstacle_result["status"] == "ok"
    scenarios["active_obstacle"] = active_obstacle
    congestion = make_phase3_env()
    advance_to_midstate(congestion, steps=7)
    scenarios["congestion"] = congestion

    action_counts = {}
    for name, env in scenarios.items():
        tape = processing_tape(env)
        root = SearchNodeState(
            env_snapshot=env.export_snapshot(),
            active_recipe=None,
            runtime_snapshot=None,
            tape_hash=tape.digest,
            tape_offset=0,
            physical_step=int(env.env_timeline),
            search_depth=0,
        )
        actions = SequentialAdmissionPolicy(
            catalog=catalog,
            env_template=env,
            external_gates={
                "fjsp.online_fjsp": phase4_online_fjsp_gate()
            },
        ).actions(
            root,
            recipes,
            rollout_config=RolloutConfig.truncated(5),
        )
        action_counts[name] = len(actions)

    assert all(count >= 1 for count in action_counts.values()), action_counts
