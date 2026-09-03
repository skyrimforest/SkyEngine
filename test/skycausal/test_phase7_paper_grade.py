from __future__ import annotations

from collections import Counter
from types import MethodType

import pytest

from experiment.skycausal.budgeted_search.budget import SearchBudget
from experiment.skycausal.budgeted_search.result import BudgetedSearchResult
from experiment.skycausal.budgeted_search.search_tree_artifact import (
    SearchTreeArtifact,
    SearchTreeNodeArtifact,
    node_id,
)
from experiment.skycausal.counterfactual_evaluation import (
    RecipeRuntime,
    RolloutConfig,
)
from experiment.skycausal.phase6.controller.invocation_policy import (
    InvocationKind,
    OptimizationInvocationPolicy,
)
from experiment.skycausal.phase6.search.live_budgeted_backend import (
    LiveSearchOutcome,
)
from experiment.skycausal.phase7.controller import (
    Phase7OnlineOrchestrationController,
    StatelessAdmissionPolicy,
)
from experiment.skycausal.phase7.analysis import (
    aggregate_policy,
    paired_comparison,
)
from experiment.skycausal.phase7.integrity import (
    audit_result_rows,
    build_frozen_artifacts,
    validate_frozen_artifacts,
)
from experiment.skycausal.phase7.protocol import (
    PHASE7_EPISODE_COUNT,
    PHASE7_POLICY_COUNT,
    PHASE7_PROPOSED_POLICY_ID,
    development_baseline_selection,
    phase7_episode_specs,
    phase7_policy_matrix,
    protocol_core,
    replay_episode_ids,
)
from experiment.skycausal.phase7.search import (
    LiveDepth1Search,
    LiveRandomSearch,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
    TransitionType,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.sequential.transition import TransitionEngine
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import ResearchCandidateAllowlist
from experiment.skycausal.run_phase7_paper_grade import (
    _episode_semantic_payload,
)
from test.skycausal.phase3_helpers import (
    make_phase3_protocol_env,
    processing_tape,
)


def _setup():
    env = make_phase3_protocol_env()
    tape = processing_tape(env)
    catalog = SolverCatalog.from_runtime_factories()
    recipes = ResearchCandidateAllowlist.phase3_default().recipes
    active = recipes[-1]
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
    engine = TransitionEngine(env_template=env, catalog=catalog)
    admission = SequentialAdmissionPolicy(
        catalog=catalog,
        env_template=env,
    )
    candidates = recipes[:3] + (recipes[-1],)
    return env, tape, catalog, candidates, root, engine, admission


@pytest.fixture(scope="module")
def depth1_outcome():
    _env, tape, _catalog, recipes, root, engine, admission = _setup()
    return LiveDepth1Search().search(
        root,
        transition_engine=engine,
        candidate_policy=admission,
        candidate_recipes=recipes,
        exogenous_tape=tape,
        budget=SearchBudget(max_rollouts=4),
        seed=17,
        decision_interval_steps=2,
        terminal_max_steps=80,
    )


@pytest.fixture(scope="module")
def frozen_artifacts():
    return build_frozen_artifacts(
        catalog=SolverCatalog.from_runtime_factories()
    )


def _fake_outcome(root, first, second=None):
    actions = tuple(
        action for action in (first, second) if action is not None
    )
    path_id = " -> ".join(action.action_id for action in actions)
    root_id = node_id(
        root_state_hash=root.search_state_hash,
        parent_id=None,
        action_id=None,
    )
    tree = SearchTreeArtifact(
        method="mcts",
        root_state_hash=root.search_state_hash,
        seed=1,
        exploration_constant=4.0,
        nodes=(
            SearchTreeNodeArtifact(
                node_id=root_id,
                state_hash=root.search_state_hash,
                parent_id=None,
                incoming_action_id=None,
                depth=0,
                visit_count=1,
                value_sum=-1.0,
                mean_value=-1.0,
            ),
        ),
        evaluated_path_ids=(path_id,),
    )
    result = BudgetedSearchResult(
        method="mcts",
        selected_action=first,
        selected_path=actions,
        selected_path_id=path_id,
        predicted_terminal_cost=1.0,
        selected_terminal_cost=1.0,
        rollout_count=1,
        transition_count=2,
        simulated_steps=3,
        solver_calls=3,
        visited_nodes=1,
        expanded_nodes=0,
        search_tree_digest=tree.digest,
        runtime_ms=0.0,
        diagnostics={"root_unchanged": True},
    )
    return LiveSearchOutcome(result, tree, ())


def test_phase7_protocol_freeze():
    core = protocol_core()
    assert core["episode_count"] == PHASE7_EPISODE_COUNT == 72
    assert core["policy_count"] == PHASE7_POLICY_COUNT == 13
    assert core["expected_row_count"] == 936
    assert core["frozen_method"] == {
        "invocation": "periodic",
        "periodic_steps": 30,
        "search_method": "mcts",
        "rollout_budget": 8,
        "search_depth": 2,
        "search_horizon_steps": 50,
        "leaf_evaluation": "terminal",
        "mcts_exploration_constant": 4.0,
        "mcts_root_selection": "mean_value",
        "commit": "first_action_only",
        "runtime_semantics": "warm_keep_cold_switch",
    }
    assert "causal_uct" in core["forbidden_work"]


def test_best_fixed_dev_only():
    selection = development_baseline_selection()
    assert selection["selection_split"] == "development_only"
    assert not selection["formal_outcomes_used"]
    assert (
        selection["global_best_recipe_id"]
        == "recipe.greedy_hungarian_resastar"
    )


def test_context_best_no_online_state_leakage():
    selection = development_baseline_selection()
    assert selection["online_state_features_used"] == []
    assert (
        selection["phase7_context_feature"]
        == "workload_family_static_scale"
    )


def test_one_shot_only_once():
    policy = OptimizationInvocationPolicy(InvocationKind.ONCE)
    first = policy.decide(
        elapsed_steps=0,
        features=None,
        safe_context=None,
    )
    second = policy.decide(
        elapsed_steps=30,
        features=None,
        safe_context=None,
    )
    assert first.invoke and first.reasons == ("initial_once",)
    assert not second.invoke and second.reasons == ("already_invoked",)


def test_depth1_semantics(depth1_outcome):
    assert depth1_outcome.result.method == "mcts_depth1"
    assert all(
        len(path.actions) == 1 for path in depth1_outcome.evaluations
    )
    assert all(
        path.transition_count in {1, 2}
        for path in depth1_outcome.evaluations
    )
    assert any(
        path.transition_count == 2
        for path in depth1_outcome.evaluations
    )
    assert depth1_outcome.result.diagnostics[
        "depth1_semantics"
    ] == "first_action_horizon_then_keep_to_terminal"


def test_depth2_first_action_only():
    env, tape, catalog, recipes, root, _engine, _admission = _setup()
    controller = Phase7OnlineOrchestrationController(
        env_template=env,
        catalog=catalog,
        optimization_recipes=recipes,
        safety_recipes=recipes,
        monitor_window_steps=1,
        decision_interval_steps=1,
        search_horizon_steps=2,
        terminal_max_steps=80,
    )
    first = OrchestrationAction.switch(recipes[0])
    second = OrchestrationAction.switch(recipes[1])
    calls = []

    def fake(self, _config, node, _tape, **_kwargs):
        calls.append(node.physical_step)
        return _fake_outcome(node, first, second)

    controller._run_search = MethodType(fake, controller)
    policy = next(
        item
        for item in phase7_policy_matrix()
        if item.policy_id == "one_shot_mcts_b8"
    )
    run = controller.run(
        episode_id="phase7-first-only",
        state_category="normal",
        failure_class="no_failure",
        root_state=root,
        exogenous_tape=tape,
        policy=policy,
        max_execution_steps=3,
    )
    assert calls == [0]
    commit = run.result.decision_log[0]["commit_result"]
    assert commit["committed_action_id"] == first.action_id
    assert commit["committed_action_id"] != second.action_id


def test_period30_frozen():
    proposed = next(
        item
        for item in phase7_policy_matrix()
        if item.policy_id == PHASE7_PROPOSED_POLICY_ID
    )
    assert proposed.periodic_steps == 30
    assert proposed.rollout_budget == 8
    assert proposed.search_depth == 2


def test_phase7_compute_accounting(depth1_outcome):
    result = depth1_outcome.result
    assert result.rollout_count == len(depth1_outcome.evaluations)
    assert result.transition_count == sum(
        path.transition_count for path in depth1_outcome.evaluations
    )
    assert result.simulated_steps == sum(
        path.simulated_steps for path in depth1_outcome.evaluations
    )
    assert result.solver_calls == result.simulated_steps


def test_no_failure_subset():
    specs = phase7_episode_specs()
    no_failure = [
        spec
        for spec in specs
        if spec.tape_profile.failure_class == "no_failure"
    ]
    assert len(no_failure) == 60
    assert len(no_failure) / len(specs) >= 0.60


def test_runtime_stateless_ablation():
    _env, _tape, _catalog, recipes, root, _engine, admission = _setup()
    actions = StatelessAdmissionPolicy(admission).actions(
        root,
        recipes,
        rollout_config=RolloutConfig.truncated(2),
    )
    restarts = [
        action
        for action in actions
        if action.action_type is TransitionType.RESTART
    ]
    assert len(restarts) == 1
    assert (
        restarts[0].target_recipe.recipe_hash
        == root.active_recipe.recipe_hash
    )
    assert not any(
        action.action_type is TransitionType.KEEP for action in actions
    )


def test_restart_is_same_recipe_cold_initialization():
    _env, tape, _catalog, _recipes, root, engine, _admission = _setup()
    result = engine.transition(
        root,
        OrchestrationAction.restart(root.active_recipe),
        execution_steps=1,
        exogenous_tape=tape,
    )
    assert result.child_state is not None
    assert (
        result.child_state.active_recipe.recipe_hash
        == root.active_recipe.recipe_hash
    )
    assert result.diagnostics["cold_initialization"]
    assert not result.diagnostics["runtime_continuity"]


def test_episode_pairing():
    row = {
        "episode_id": "e0",
        "policy": {"policy_id": "p0"},
        "terminal_status": "TERMINAL",
        "terminal_makespan": 1.0,
        "evaluation_makespan": 1.0,
        "root_unchanged": True,
        "decision_log": [],
    }
    passed = audit_result_rows(
        [row],
        expected_episode_ids=["e0"],
        expected_policy_ids=["p0"],
    )
    failed = audit_result_rows(
        [row, row],
        expected_episode_ids=["e0"],
        expected_policy_ids=["p0"],
    )
    assert passed["passed"]
    assert not failed["passed"]
    assert failed["duplicate_pairs"] == [["e0", "p0"]]


def test_nonterminal_policy_outcome_is_preserved():
    row = {
        "episode_id": "e0",
        "policy": {"policy_id": "p0"},
        "terminal_status": "MAX_STEPS",
        "terminal_makespan": None,
        "evaluation_makespan": 1520.0,
        "root_unchanged": True,
        "decision_log": [],
    }
    result = audit_result_rows(
        [row],
        expected_episode_ids=["e0"],
        expected_policy_ids=["p0"],
    )
    assert result["passed"]
    assert result["terminal_count"] == 0
    assert result["nonterminal_count"] == 1
    assert result["completion_rate"] == 0.0
    assert result["nonterminal_pairs"] == [["e0", "p0"]]


def test_incoherent_terminal_outcome_is_rejected():
    row = {
        "episode_id": "e0",
        "policy": {"policy_id": "p0"},
        "terminal_status": "TERMINAL",
        "terminal_makespan": None,
        "evaluation_makespan": 1520.0,
        "root_unchanged": True,
        "decision_log": [],
    }
    result = audit_result_rows(
        [row],
        expected_episode_ids=["e0"],
        expected_policy_ids=["p0"],
    )
    assert not result["passed"]
    assert result["invalid_outcomes"][0]["pair"] == ["e0", "p0"]


def test_nonterminal_analysis_uses_closed_loop_cost():
    def row(episode_id, policy_id, status, terminal, cost):
        return {
            "episode_id": episode_id,
            "policy": {"policy_id": policy_id},
            "terminal_status": status,
            "terminal_makespan": terminal,
            "evaluation_makespan": cost,
            "decision_latencies_ms": [],
            "optimization_search_count": 0,
            "rollout_count": 0,
            "transition_count": 0,
            "simulated_steps": 0,
            "switch_count": 0,
            "restart_count": 0,
            "fallback_count": 0,
        }

    rows = [
        row("e0", "method", "TERMINAL", 20.0, 20.0),
        row("e1", "method", "MAX_STEPS", None, 1520.0),
        row("e0", "baseline", "TERMINAL", 30.0, 30.0),
        row("e1", "baseline", "TERMINAL", 40.0, 40.0),
    ]
    aggregate = aggregate_policy(
        rows,
        "method",
        best_fixed_by_episode={"e0": 30.0, "e1": 40.0},
    )
    comparison = paired_comparison(
        rows,
        "method",
        "baseline",
        bootstrap_samples=100,
        bootstrap_seed=7,
    )
    assert aggregate["completion_rate"] == 0.5
    assert aggregate["terminal_makespan"]["mean"] == 20.0
    assert aggregate["closed_loop_cost"]["mean"] == 770.0
    assert comparison["metric"] == "penalized_closed_loop_cost"
    assert comparison["method_completion_count"] == 1
    assert comparison["baseline_completion_count"] == 2
    assert comparison["mean_difference"] == 735.0


def test_formal_manifest_no_dev_overlap(frozen_artifacts):
    validate_frozen_artifacts(frozen_artifacts)
    episodes = frozen_artifacts["phase7_episode_manifest.json"]
    baseline = frozen_artifacts["phase7_baseline_manifest.json"]
    assert all(
        row["source_split"] == "phase7_formal_test"
        for row in episodes["episodes"]
    )
    assert baseline["selection"]["selection_split"] == "development_only"
    assert not baseline["formal_outcomes_used"]


def test_phase7_result_roundtrip(depth1_outcome):
    payload = depth1_outcome.tree.to_dict()
    restored = SearchTreeArtifact.from_dict(payload)
    assert restored.digest == depth1_outcome.tree.digest
    assert (
        depth1_outcome.result.to_dict()["result_digest"]
        == depth1_outcome.result.digest
    )


def test_random_search_seeded_and_root_immutable():
    env, tape, _catalog, recipes, root, engine, admission = _setup()
    outputs = []
    for _ in range(2):
        outcome = LiveRandomSearch().search(
            root,
            transition_engine=engine,
            candidate_policy=admission,
            candidate_recipes=recipes,
            exogenous_tape=tape,
            budget=SearchBudget(max_rollouts=3),
            seed=29,
            decision_interval_steps=2,
            terminal_max_steps=80,
        )
        assert outcome.result.diagnostics["root_unchanged"]
        outputs.append(outcome.result.deterministic_signature())
        assert env.snapshot_hash() == engine.env_template.snapshot_hash()
    assert outputs[0] == outputs[1]


def test_replay_subset_is_stratified():
    selected_ids = set(replay_episode_ids())
    selected = [
        spec
        for spec in phase7_episode_specs()
        if spec.episode_id in selected_ids
    ]
    assert len(selected) == 24
    assert set(Counter(
        spec.workload.family for spec in selected
    ).values()) == {4}
    assert set(Counter(
        spec.topology.family for spec in selected
    ).values()) == {4}
    assert set(Counter(
        spec.tape_profile.tape_family for spec in selected
    )) == {
        "no_failure",
        "processing_variation",
        "transport_obstacle",
        "future_agv_recovery",
        "combined_transport_recovery",
    }


def test_episode_semantic_hash_excludes_wall_clock_file_hashes():
    left = {
        "result": {
            "runtime_ms": 1.0,
            "search_runtime_ms": 2.0,
            "terminal_makespan": 10.0,
        },
        "search_calls": [{"sha256": "left", "tree_digest": "same"}],
        "artifacts": {"decision_log.json": "left"},
    }
    right = {
        "result": {
            "runtime_ms": 9.0,
            "search_runtime_ms": 8.0,
            "terminal_makespan": 10.0,
        },
        "search_calls": [{"sha256": "right", "tree_digest": "same"}],
        "artifacts": {"decision_log.json": "right"},
    }
    assert _episode_semantic_payload(left) == _episode_semantic_payload(
        right
    )
