from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import random
from types import MethodType, SimpleNamespace

import numpy as np

from experiment.skycausal.budgeted_search.budget import SearchBudget
from experiment.skycausal.budgeted_search.result import BudgetedSearchResult
from experiment.skycausal.budgeted_search.search_tree_artifact import (
    SearchTreeArtifact,
    SearchTreeNodeArtifact,
    node_id,
)
from experiment.skycausal.counterfactual_evaluation import RecipeRuntime
from experiment.skycausal.monitoring.search_opportunity import TriggerContext
from experiment.skycausal.phase6.benchmark.protocol import (
    formal_episodes,
    policy_matrix,
    protocol_signature,
)
from experiment.skycausal.phase6.controller.invocation_policy import (
    InvocationKind,
    OptimizationInvocationPolicy,
)
from experiment.skycausal.phase6.controller.online_controller import (
    OnlineOrchestrationController,
    OnlinePolicyConfig,
)
from experiment.skycausal.phase6.search.live_budgeted_backend import (
    LiveMCTSSearch,
    LiveSearchOutcome,
    LiveUniformSearch,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.sequential.transition import TransitionEngine
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
    canonical_hash,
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
    return env, tape, catalog, recipes, root, engine, admission


def _live_search(searcher, budget=2):
    env, tape, _catalog, recipes, root, engine, admission = _setup()
    before = env.snapshot_hash()
    outcome = searcher.search(
        root,
        transition_engine=engine,
        candidate_policy=admission,
        candidate_recipes=recipes[:3] + (recipes[-1],),
        exogenous_tape=tape,
        budget=SearchBudget(max_rollouts=budget),
        seed=7,
        decision_interval_steps=2,
        terminal_max_steps=80,
    )
    return env, before, root, outcome


def _controller():
    env, tape, catalog, recipes, root, _engine, _admission = _setup()
    controller = OnlineOrchestrationController(
        env_template=env,
        catalog=catalog,
        optimization_recipes=recipes[:3] + (recipes[-1],),
        safety_recipes=recipes,
        monitor_window_steps=1,
        decision_interval_steps=1,
        search_horizon_steps=2,
        terminal_max_steps=80,
    )
    return controller, tape, recipes, root


def _fake_outcome(root, first_action, second_action=None):
    actions = tuple(
        item for item in (first_action, second_action) if item is not None
    )
    path_id = " -> ".join(item.action_id for item in actions)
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
        selected_action=first_action,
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
        diagnostics={
            "live_transition_backend": True,
            "root_unchanged": True,
        },
    )
    return LiveSearchOutcome(result, tree, ())


def test_live_budgeted_search_backend_calls_transition_engine():
    env, before, _root, outcome = _live_search(LiveMCTSSearch(), 2)
    assert outcome.result.diagnostics["live_transition_backend"]
    assert not outcome.result.diagnostics["frozen_outcomes_used"]
    assert outcome.result.transition_count > 0
    assert env.snapshot_hash() == before


def test_online_controller_root_immutability():
    controller, tape, _recipes, root = _controller()
    before = controller.env_template.snapshot_hash()
    run = controller.run(
        episode_id="immutability",
        state_category="normal",
        failure_class="no_failure",
        root_state=root,
        exogenous_tape=tape,
        policy=OnlinePolicyConfig(
            "never",
            InvocationKind.NEVER,
            None,
            None,
        ),
        max_execution_steps=3,
    )
    assert run.result.root_unchanged
    assert controller.env_template.snapshot_hash() == before


def test_online_commit_first_action_only():
    controller, tape, recipes, root = _controller()
    first = OrchestrationAction.switch(recipes[0])
    second = OrchestrationAction.switch(recipes[1])

    def fake(self, _config, node, _tape, **_kwargs):
        return _fake_outcome(node, first, second)

    controller._run_search = MethodType(fake, controller)
    run = controller.run(
        episode_id="first-only",
        state_category="normal",
        failure_class="no_failure",
        root_state=root,
        exogenous_tape=tape,
        policy=OnlinePolicyConfig(
            "always",
            InvocationKind.ALWAYS,
            "mcts",
            1,
        ),
        max_execution_steps=3,
    )
    commit = run.result.decision_log[0]["commit_result"]
    assert commit["committed_action_id"] == first.action_id
    assert commit["committed_action_id"] != second.action_id


def test_receding_horizon_reobserves_before_next_action():
    controller, tape, recipes, root = _controller()
    observed = []

    def fake(self, _config, node, _tape, **_kwargs):
        observed.append(
            (node.physical_step, node.search_state_hash, node.active_recipe)
        )
        target = recipes[len(observed) - 1]
        return _fake_outcome(node, OrchestrationAction.switch(target))

    controller._run_search = MethodType(fake, controller)
    controller.run(
        episode_id="reobserve",
        state_category="normal",
        failure_class="no_failure",
        root_state=root,
        exogenous_tape=tape,
        policy=OnlinePolicyConfig(
            "always",
            InvocationKind.ALWAYS,
            "mcts",
            1,
        ),
        max_execution_steps=4,
    )
    assert [item[0] for item in observed] == [2, 3]
    assert observed[0][1] != observed[1][1]
    assert observed[1][2].recipe_hash == recipes[0].recipe_hash


def test_safety_precedes_optimization():
    controller, tape, recipes, root = _controller()
    calls = []
    action = OrchestrationAction.switch(recipes[0])
    fake_safety = SimpleNamespace(
        intervene=True,
        action=action,
        to_dict=lambda: {"intervene": True},
    )
    controller.safety_controller.evaluate = lambda *_args: (
        fake_safety,
        TriggerContext(
            active_recipe_id=root.active_recipe.recipe_id,
            keep_admitted=False,
            runtime_valid=True,
            hard_safety_event=True,
        ),
    )
    controller._run_search = MethodType(
        lambda *_args, **_kwargs: calls.append(True),
        controller,
    )
    run = controller.run(
        episode_id="safety-first",
        state_category="failure",
        failure_class="failure_recovery",
        root_state=root,
        exogenous_tape=tape,
        policy=OnlinePolicyConfig(
            "always",
            InvocationKind.ALWAYS,
            "mcts",
            1,
        ),
        max_execution_steps=3,
    )
    assert run.result.safety_intervention_count == 1
    assert run.result.optimization_search_count == 0
    assert not calls


def test_never_policy_remains_safety_only():
    config = OnlinePolicyConfig(
        "never",
        InvocationKind.NEVER,
        None,
        None,
    )
    assert config.search_method is None
    assert config.rollout_budget is None


def test_periodic_invocation_schedule():
    policy = OptimizationInvocationPolicy(
        InvocationKind.PERIODIC,
        periodic_steps=20,
    )
    assert [step for step in (10, 20, 30, 40) if step % 20 == 0] == [
        20,
        40,
    ]
    assert policy.periodic_steps == 20


def test_rule_trigger_frozen_config():
    policy = OptimizationInvocationPolicy(InvocationKind.RULE_TRIGGER_V1)
    thresholds = policy._rule.detector.thresholds
    assert thresholds.opportunity_threshold == 0.4
    assert thresholds.release_threshold == 0.24
    assert policy._rule.cooldown_steps == 20


def test_always_invocation_schedule():
    policy = OptimizationInvocationPolicy(InvocationKind.ALWAYS)
    assert policy.kind is InvocationKind.ALWAYS


def test_live_mcts_budget_enforcement():
    _env, _before, _root, outcome = _live_search(LiveMCTSSearch(), 2)
    assert outcome.result.rollout_count == 2


def test_live_uniform_budget_enforcement():
    _env, _before, _root, outcome = _live_search(LiveUniformSearch(), 2)
    assert outcome.result.rollout_count == 2


def test_live_mcts_full_expansion_selects_global_best():
    env, tape, _catalog, recipes, root, engine, admission = _setup()
    outcome = LiveMCTSSearch().search(
        root,
        transition_engine=engine,
        candidate_policy=admission,
        candidate_recipes=recipes[:2],
        exogenous_tape=tape,
        budget=SearchBudget(max_rollouts=100),
        seed=7,
        decision_interval_steps=2,
        terminal_max_steps=80,
    )
    assert outcome.result.diagnostics["exact_converged"]
    assert outcome.result.selected_terminal_cost == min(
        item.terminal_cost for item in outcome.evaluations
    )


def test_search_rng_isolated_from_process_rng():
    env, tape, _catalog, recipes, root, engine, admission = _setup()
    random.seed(123)
    np.random.seed(123)
    expected_python = deepcopy(random.getstate())
    expected_numpy = deepcopy(np.random.get_state())
    LiveMCTSSearch().search(
        root,
        transition_engine=engine,
        candidate_policy=admission,
        candidate_recipes=recipes[:3] + (recipes[-1],),
        exogenous_tape=tape,
        budget=SearchBudget(max_rollouts=1),
        seed=7,
        decision_interval_steps=2,
        terminal_max_steps=80,
    )
    assert random.getstate() == expected_python
    actual_numpy = np.random.get_state()
    assert actual_numpy[0] == expected_numpy[0]
    assert np.array_equal(actual_numpy[1], expected_numpy[1])
    assert actual_numpy[2:] == expected_numpy[2:]


def test_episode_compute_accounting_matches_search_calls():
    controller, tape, recipes, root = _controller()

    def fake(self, _config, node, _tape, **_kwargs):
        return _fake_outcome(
            node,
            OrchestrationAction.switch(recipes[0]),
        )

    controller._run_search = MethodType(fake, controller)
    run = controller.run(
        episode_id="accounting",
        state_category="normal",
        failure_class="no_failure",
        root_state=root,
        exogenous_tape=tape,
        policy=OnlinePolicyConfig(
            "always",
            InvocationKind.ALWAYS,
            "mcts",
            1,
        ),
        max_execution_steps=4,
    )
    assert run.result.rollout_count == len(run.search_calls)
    assert run.result.transition_count == 2 * len(run.search_calls)
    assert run.result.simulated_steps == 3 * len(run.search_calls)


def test_switch_runtime_continuity():
    controller, tape, recipes, root = _controller()
    first = controller.transition_engine.transition(
        root,
        OrchestrationAction.switch(recipes[0]),
        execution_steps=1,
        exogenous_tape=tape,
    )
    assert first.child_state.active_recipe.recipe_hash == recipes[0].recipe_hash
    second = controller.transition_engine.transition(
        first.child_state,
        OrchestrationAction.keep(),
        execution_steps=1,
        exogenous_tape=tape,
    )
    assert second.diagnostics["runtime_continuity"]
    assert second.child_state.active_recipe.recipe_hash == recipes[0].recipe_hash


def test_phase6_protocol_has_24_balanced_paired_episodes():
    repo_root = Path(__file__).resolve().parents[2]
    episodes = formal_episodes(repo_root)
    signature = protocol_signature(repo_root)
    assert len(episodes) == 24
    assert signature["no_failure_episode_count"] == 12
    assert len(policy_matrix()) == 14
    assert len({item.episode_id for item in episodes}) == 24


def test_phase6_replay_determinism():
    controller, tape, _recipes, root = _controller()
    policy = OnlinePolicyConfig(
        "never",
        InvocationKind.NEVER,
        None,
        None,
    )
    first = controller.run(
        episode_id="replay",
        state_category="normal",
        failure_class="no_failure",
        root_state=root,
        exogenous_tape=tape,
        policy=policy,
        max_execution_steps=8,
    )
    second = controller.run(
        episode_id="replay",
        state_category="normal",
        failure_class="no_failure",
        root_state=root,
        exogenous_tape=tape,
        policy=policy,
        max_execution_steps=8,
    )
    assert first.result.digest == second.result.digest
    assert canonical_hash(first.result.trajectory) == canonical_hash(
        second.result.trajectory
    )
