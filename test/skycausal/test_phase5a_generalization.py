import random
from pathlib import Path

import numpy as np

from experiment.skycausal.explanation import PairedBranchExecutor
from experiment.skycausal.monitoring.trigger_dataset import SearchTriggerRecord
from experiment.skycausal.phase5a.route_pairing import run_route_pair
from experiment.skycausal.phase5a.workloads import phase5_workloads
from experiment.skycausal.run_phase5_counterfactual_explanations import (
    _discover_local_node,
    _tape_for,
)
from experiment.skycausal.run_phase5a_trigger_generalization import (
    ACTIVE_RECIPE_ID,
    _env,
    _recipes,
    _root,
    _trigger_analysis,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import ResearchCandidateAllowlist
from test.skycausal.phase4e_helpers import feature_vector
from test.skycausal.phase5_helpers import make_phase5_env
from test.skycausal.phase3_helpers import processing_tape


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_phase5_workload_identities_and_group_split():
    workloads = phase5_workloads(REPO_ROOT)

    assert [item.scale for item in workloads] == [
        "small",
        "medium",
        "large_pilot",
    ]
    assert len({item.workload_hash for item in workloads}) == 3
    assert len({item.family for item in workloads}) == 3
    assert len({item.split for item in workloads}) == 3
    assert workloads[-1].job_count > workloads[0].job_count
    assert workloads[-1].agv_count > workloads[0].agv_count


def test_phase5_workload_construction_has_explicit_rng_identity():
    workload = phase5_workloads(REPO_ROOT)[0]
    random.seed(7)
    np.random.seed(7)
    first = _env(workload)
    random.seed(29)
    np.random.seed(29)
    second = _env(workload)

    assert first.snapshot_hash() == second.snapshot_hash()
    assert first.export_snapshot()["exception_injector"]["random_seed"] == 42
    assert second.export_snapshot()["exception_injector"]["random_seed"] == 42


def test_trigger_analysis_separates_hard_positives_from_false_negatives():
    def record(step, gain, features):
        return SearchTriggerRecord(
            context_id="workload-test",
            snapshot_id=f"snapshot-{step}",
            snapshot_hash=f"{step:064x}",
            tape_id="no_failure",
            tape_hash="b" * 64,
            step=step,
            state_category="normal",
            active_recipe_id=ACTIVE_RECIPE_ID,
            active_recipe_hash="c" * 64,
            active_runtime_hash=f"{step + 100:064x}",
            window_size=10,
            feature_vector=features,
            keep_terminal_outcome=100.0,
            keep_status="TERMINAL",
            oracle_best_outcome=100.0 - gain,
            oracle_status="TERMINAL",
            oracle_best_action="SWITCH:recipe.other",
            oracle_gain=gain,
            search_cost={"rollout_count": 4},
            oracle_switch_count=1,
            fallback_used=False,
        )

    quiet = record(10, 3.0, feature_vector(10))
    triggered = record(
        20,
        4.0,
        feature_vector(
            20,
            production={
                "machine_queue_cv": 2.0,
                "machine_starvation_ratio": 1.0,
            },
            transport={
                "agv_wait_ratio": 1.0,
                "p95_transfer_latency": 100.0,
            },
            progress={"operation_progress_drop": 1.0},
            solver={"fallback_rate": 1.0},
        ),
    )

    analysis = _trigger_analysis((quiet, triggered))

    assert analysis["hard_positive_count"] == 2
    assert analysis["false_negative_count"] == 1
    assert analysis["false_negatives"][0]["record_id"] == quiet.record_id


def test_formal_route_discovery_stays_after_pickup_boundary():
    workload = phase5_workloads(REPO_ROOT)[0]
    env = _env(workload)
    catalog = SolverCatalog.from_runtime_factories()
    tape = _tape_for(env, "no_failure")
    recipes = _recipes()
    active = next(
        item for item in recipes if item.recipe_id == ACTIVE_RECIPE_ID
    )
    root = _root(
        env=env,
        tape=tape,
        recipe=active,
        catalog=catalog,
    )

    node, alternatives = _discover_local_node(
        env=env,
        catalog=catalog,
        root=root,
        tape=tape,
        explanation_type="routing",
    )
    active_tasks = node.env_snapshot["pogema_env"]["agv_current_task"]

    assert alternatives
    assert all(
        active_tasks[item.agent_id] is not None
        and active_tasks[item.agent_id].is_loaded
        for item in alternatives
    )


def test_same_state_route_pair_uses_cold_isolated_branches():
    env = make_phase5_env()
    catalog = SolverCatalog.from_runtime_factories()
    recipes = ResearchCandidateAllowlist.phase3_default().recipes
    reservation = next(
        item
        for item in recipes
        if item.recipe_id == "recipe.greedy_nearest_resastar"
    )
    liveness = next(
        item
        for item in recipes
        if item.recipe_id == "recipe.greedy_nearest_liveness"
    )
    tape = processing_tape(env)
    root = SearchNodeState(
        env_snapshot=env.export_snapshot(),
        active_recipe=None,
        runtime_snapshot=None,
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=0,
        search_depth=0,
    )
    root_hash = env.snapshot_hash()

    result = run_route_pair(
        context_id="route-pair-test",
        node_state=root,
        exogenous_tape=tape,
        executor=PairedBranchExecutor(
            env_template=env,
            catalog=catalog,
            mechanism_interval_steps=10,
            terminal_max_steps=160,
        ),
        actual_recipe=reservation,
        alternative_recipe=liveness,
        route_horizon=20,
        terminal_max_steps=160,
    )

    assert result.root_unchanged
    assert env.snapshot_hash() == root_hash
    assert result.snapshot_hash == root.env_snapshot_hash
    assert result.actual_checkpoint["relative_step"] == 20
    assert result.alternative_checkpoint["relative_step"] == 20
    assert set(result.terminal_outcomes) == {
        reservation.recipe_id,
        liveness.recipe_id,
    }
