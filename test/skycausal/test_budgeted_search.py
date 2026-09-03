from copy import deepcopy
import random

import pytest

from experiment.skycausal.budgeted_search import (
    ExactSearchAdapter,
    FrozenDepth2Backend,
    MCTSSearch,
    RandomSearch,
    SearchBudget,
    SearchTreeArtifact,
    UniformSearch,
    evaluate_result,
)
from experiment.skycausal.budgeted_search.mcts_node import MCTSNode
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.sequential.transition import TransitionEngine
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import SolverRecipe
from test.skycausal.phase3_helpers import (
    make_phase3_protocol_env,
    processing_tape,
    three_recipe_allowlist,
)


def _recipe(name):
    return SolverRecipe(
        recipe_id=f"recipe.{name}",
        fjsp_solver_id="fjsp.greedy",
        assigner_solver_id="assigner.nearest",
        mapf_solver_id="mapf.reservation_astar",
        fjsp_config={"priority_rule": "SPT"},
        mapf_config={"seed": 42, "max_time": 128},
    )


def _transition(action, *, status, cost=None, marker="a"):
    metrics = {
        "timeline": float(cost or 5),
        "unfinished_jobs": int(status != "TERMINAL"),
        "unfinished_operations": int(status != "TERMINAL"),
        "pending_transfers": 0,
        "active_transfers": 0,
        "critical_remaining_job_work": float(status != "TERMINAL"),
        "remaining_transport_distance": 0.0,
    }
    if status == "TERMINAL":
        metrics["completed_makespan"] = float(cost)
    return {
        "status": status,
        "action": action.to_dict(),
        "child_state_hash": marker * 64,
        "metrics": metrics,
        "executed_steps": 5,
        "fallback_used": False,
        "failure_reason": None if status == "TERMINAL" else status,
        "trajectory_hash": marker * 64,
    }


def _path(first, second, cost, marker):
    first_transition = _transition(
        first,
        status="SUCCESS",
        marker=marker,
    )
    second_transition = _transition(
        second,
        status="TERMINAL",
        cost=cost,
        marker=marker,
    )
    return {
        "path_id": f"{first.action_id} -> {second.action_id}",
        "first": first_transition,
        "second": second_transition,
        "terminal": None,
        "terminal_status": "TERMINAL",
        "score": float(cost),
        "switch_count": int(second.action_id != "KEEP"),
        "fallback_used": False,
        "failure_reason": None,
    }


def _payload(*, reverse=False, tie=False, failure=False):
    recipe_a = _recipe("a")
    recipe_b = _recipe("b")
    init_a = OrchestrationAction.initialize(recipe_a)
    init_b = OrchestrationAction.initialize(recipe_b)
    paths = [
        _path(init_a, OrchestrationAction.keep(), 10, "a"),
        _path(init_a, OrchestrationAction.switch(recipe_b), 12, "b"),
        _path(
            init_b,
            OrchestrationAction.keep(),
            10 if tie else 20,
            "c",
        ),
        _path(init_b, OrchestrationAction.switch(recipe_a), 22, "d"),
    ]
    if failure:
        paths[-1]["score"] = None
        paths[-1]["terminal_status"] = "INFEASIBLE"
        paths[-1]["second"]["status"] = "INFEASIBLE"
        paths[-1]["second"]["metrics"].pop("completed_makespan")
        paths[-1]["failure_reason"] = "synthetic failure"
    if reverse:
        paths.reverse()
    return {
        "root_state_hash": "e" * 64,
        "root_env_hash_after": "f" * 64,
        "decision_interval_steps": 50,
        "tape_hash": "1" * 64,
        "paths": paths,
    }


def _backend(**kwargs):
    return FrozenDepth2Backend(_payload(**kwargs))


def test_search_budget_enforcement_and_validation():
    with pytest.raises(ValueError):
        SearchBudget()
    backend = _backend()
    result, _ = RandomSearch().search_backend(
        backend,
        budget=SearchBudget(max_rollouts=2),
        seed=7,
    )

    assert result.rollout_count == 2
    assert result.transition_count == 4
    assert result.simulated_steps == 20


def test_random_search_seed_replay_order_and_process_rng():
    state = random.getstate()
    first, first_tree = RandomSearch().search_backend(
        _backend(),
        budget=SearchBudget(max_rollouts=3),
        seed=11,
    )
    second, second_tree = RandomSearch().search_backend(
        _backend(reverse=True),
        budget=SearchBudget(max_rollouts=3),
        seed=11,
    )

    assert first.digest == second.digest
    assert first_tree.digest == second_tree.digest
    assert random.getstate() == state


def test_uniform_allocation_and_order_invariance():
    budget = SearchBudget(max_rollouts=2)
    first, first_tree = UniformSearch().search_backend(
        _backend(),
        budget=budget,
        seed=0,
    )
    second, second_tree = UniformSearch().search_backend(
        _backend(reverse=True),
        budget=budget,
        seed=99,
    )
    first_actions = {
        _backend().evaluate(path_id).first_action_id
        for path_id in first_tree.evaluated_path_ids
    }

    assert len(first_actions) == 2
    assert first.digest == second.digest
    assert first_tree.digest == second_tree.digest


def test_mcts_uct_reward_direction_and_backup():
    search = MCTSSearch(exploration_constant=1.0)
    better = MCTSNode("a", "a", None, "a", 1, visits=1, value_sum=-10)
    worse = MCTSNode("b", "b", None, "b", 1, visits=1, value_sum=-20)

    assert search.uct_score(parent_visits=2, child=better) > (
        search.uct_score(parent_visits=2, child=worse)
    )

    result, tree = search.search_backend(
        _backend(),
        budget=SearchBudget(max_rollouts=4),
        seed=3,
    )

    assert result.selected_terminal_cost == 10
    assert result.diagnostics["reward_convention"] == "reward=-cost"
    root = next(node for node in tree.nodes if node.depth == 0)
    assert root.visit_count == 4
    assert root.value_sum == pytest.approx(-64)


def test_mcts_seed_replay_and_candidate_order_invariance():
    search = MCTSSearch(
        exploration_constant=0.5,
        root_selection_policy="mean_value",
    )
    first, first_tree = search.search_backend(
        _backend(),
        budget=SearchBudget(max_rollouts=3),
        seed=29,
    )
    second, second_tree = search.search_backend(
        _backend(reverse=True),
        budget=SearchBudget(max_rollouts=3),
        seed=29,
    )

    assert first.digest == second.digest
    assert first_tree.digest == second_tree.digest


@pytest.mark.parametrize(
    "search",
    [ExactSearchAdapter(), RandomSearch(), UniformSearch(), MCTSSearch()],
)
def test_exact_convergence(search):
    backend = _backend()
    result, _tree = search.search_backend(
        backend,
        budget=SearchBudget(max_rollouts=backend.path_count),
        seed=5,
    )
    metrics = evaluate_result(result, backend)

    assert metrics["regret"] == 0
    assert metrics["first_action_recovery"]
    assert result.diagnostics["exact_converged"]


def test_tied_optimal_actions_and_paths_are_recovered():
    backend = _backend(tie=True)
    result, _ = UniformSearch().search_backend(
        backend,
        budget=SearchBudget(max_rollouts=2),
        seed=0,
    )
    metrics = evaluate_result(result, backend)

    assert len(backend.optimal_first_action_ids) == 2
    assert metrics["first_action_recovery"]
    assert metrics["path_recovery"]


def test_failure_reward_is_capped_and_regret_nonnegative():
    backend = _backend(failure=True)
    failed = next(
        item for item in backend.paths() if item.terminal_status != "TERMINAL"
    )
    result, _ = MCTSSearch().search_backend(
        backend,
        budget=SearchBudget(max_rollouts=backend.path_count),
        seed=0,
    )

    assert failed.terminal_cost > max(
        item.terminal_cost
        for item in backend.paths()
        if item.terminal_status == "TERMINAL"
    )
    assert evaluate_result(result, backend)["regret"] >= 0


def test_search_tree_artifact_roundtrip():
    _result, tree = MCTSSearch().search_backend(
        _backend(),
        budget=SearchBudget(max_rollouts=3),
        seed=7,
    )

    restored = SearchTreeArtifact.from_dict(tree.to_dict())

    assert restored.digest == tree.digest


def test_transition_engine_backend_integration_and_root_immutability():
    env = make_phase3_protocol_env()
    tape = processing_tape(env)
    catalog = SolverCatalog.from_runtime_factories()
    recipes = three_recipe_allowlist().recipes[:1]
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
    engine = TransitionEngine(env_template=env, catalog=catalog)
    policy = SequentialAdmissionPolicy(
        catalog=catalog,
        env_template=env,
    )

    result = UniformSearch().search(
        root,
        transition_engine=engine,
        candidate_policy=policy,
        candidate_recipes=recipes,
        exogenous_tape=tape,
        budget=SearchBudget(max_rollouts=1),
        seed=0,
        decision_interval_steps=10,
        terminal_max_steps=180,
    )

    assert result.rollout_count == 1
    assert result.selected_terminal_cost > 0
    assert env.snapshot_hash() == root_hash
