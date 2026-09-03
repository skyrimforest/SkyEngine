import pytest

from experiment.skycausal.explanation import (
    CounterfactualAlternativeGenerator,
    CounterfactualExplanationDataset,
    CounterfactualExplainer,
    PairedBranchExecutor,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from test.skycausal.phase5_helpers import phase5_context


@pytest.fixture(scope="module")
def context():
    return phase5_context()


def _components(context):
    executor = PairedBranchExecutor(
        env_template=context["env"],
        catalog=context["catalog"],
        mechanism_interval_steps=10,
        terminal_max_steps=180,
    )
    generator = CounterfactualAlternativeGenerator(
        env_template=context["env"],
        catalog=context["catalog"],
    )
    return executor, generator, CounterfactualExplainer(
        executor=executor
    )


def test_solver_counterfactual_explanation(context):
    _, generator, explainer = _components(context)
    actual = OrchestrationAction.keep()
    alternatives = generator.solver_alternatives(
        context["assignment_node"],
        context["recipes"],
        actual_action=actual,
        terminal_max_steps=180,
    )[:2]

    result = explainer.explain_solver(
        context_id="solver-case",
        node_state=context["assignment_node"],
        exogenous_tape=context["tape"],
        actual_action=actual,
        alternatives=alternatives,
        max_steps=180,
    )

    assert result.actual_outcome is not None
    assert len(result.alternative_outcomes) == 2
    assert result.best_alternative_id is not None
    assert result.actual_advantage == pytest.approx(
        result.alternative_outcomes[result.best_alternative_id]
        - result.actual_outcome
    )
    assert result.provenance["same_exogenous_tape"]


def test_solver_explanation_replay_and_order_invariance(context):
    _, generator, explainer = _components(context)
    actual = OrchestrationAction.keep()
    alternatives = generator.solver_alternatives(
        context["assignment_node"],
        context["recipes"],
        actual_action=actual,
        terminal_max_steps=180,
    )[:2]
    first = explainer.explain_solver(
        context_id="solver-replay",
        node_state=context["assignment_node"],
        exogenous_tape=context["tape"],
        actual_action=actual,
        alternatives=alternatives,
        max_steps=180,
    )
    second = explainer.explain_solver(
        context_id="solver-replay",
        node_state=context["assignment_node"],
        exogenous_tape=context["tape"],
        actual_action=actual,
        alternatives=tuple(reversed(alternatives)),
        max_steps=180,
    )

    assert first.digest == second.digest
    assert first.first_divergence_step == second.first_divergence_step
    assert first.actual_branch.root_unchanged
    assert all(
        branch.root_unchanged
        for branch in first.alternative_branches.values()
    )


def test_assignment_alternative_legality_and_isolation(context):
    _, generator, explainer = _components(context)
    alternatives = generator.assignment_alternatives(
        context["assignment_node"]
    )
    assert alternatives
    result = explainer.explain_assignment(
        context_id="assignment-case",
        node_state=context["assignment_node"],
        exogenous_tape=context["tape"],
        alternatives=alternatives[:1],
        max_steps=180,
    )

    alternative = alternatives[0]
    branch = result.alternative_branches[
        alternative.intervention_id
    ]
    actual_actions = result.actual_branch.trajectory[0]["actions"]
    alternative_actions = branch.trajectory[0]["actions"]
    assert branch.trajectory[0]["intervention_changes"][0]["type"] == (
        "assignment_override"
    )
    assert actual_actions["job_transfers"] == (
        alternative_actions["job_transfers"]
    )
    assert actual_actions["pending_transfers"] == (
        alternative_actions["pending_transfers"]
    )
    assert actual_actions["agent_actions"] == (
        alternative_actions["agent_actions"]
    )
    changed = {
        key
        for key in actual_actions["assignments"]
        if actual_actions["assignments"][key]
        != alternative_actions["assignments"][key]
    }
    assert changed == {
        str(alternative.actual_agv_id),
        str(alternative.alternative_agv_id),
    }
    assert result.actual_outcome is not None
    assert result.decision_regret is not None
    assert result.first_divergence_step == 1
    assert any(
        abs(trace.delta) > 0 for trace in result.mechanism_traces
    )


def test_assignment_counterfactual_replay_and_root_immutability(context):
    _, generator, explainer = _components(context)
    alternative = generator.assignment_alternatives(
        context["assignment_node"]
    )[0]
    root_hash = context["env"].snapshot_hash()
    first = explainer.explain_assignment(
        context_id="assignment-replay",
        node_state=context["assignment_node"],
        exogenous_tape=context["tape"],
        alternatives=(alternative,),
        max_steps=180,
    )
    second = explainer.explain_assignment(
        context_id="assignment-replay",
        node_state=context["assignment_node"],
        exogenous_tape=context["tape"],
        alternatives=(alternative,),
        max_steps=180,
    )

    assert first.digest == second.digest
    assert context["env"].snapshot_hash() == root_hash
    assert first.provenance["root_unchanged"]


def test_route_alternative_legality_and_executed_trace(context):
    _, generator, explainer = _components(context)
    alternatives = generator.route_alternatives(
        context["route_node"],
        max_override_steps=30,
    )
    assert alternatives
    result = explainer.explain_routing(
        context_id="route-case",
        node_state=context["route_node"],
        exogenous_tape=context["tape"],
        alternatives=alternatives[:2],
        max_steps=180,
    )

    assert result.actual_outcome is not None
    assert result.best_alternative_id is not None
    assert result.first_divergence_step is not None
    assert result.mechanism_traces
    assert any(
        abs(trace.delta) > 0 for trace in result.mechanism_traces
    )
    best = result.alternative_branches[result.best_alternative_id]
    overrides = [
        change
        for row in best.trajectory
        for change in row["intervention_changes"]
    ]
    assert overrides
    assert all(change["type"] == "route_override" for change in overrides)
    actual_heatmaps = [
        row["heatmap"]
        for row in result.actual_branch.mechanism_checkpoints
    ]
    counterfactual_heatmaps = [
        row["heatmap"] for row in best.mechanism_checkpoints
    ]
    assert actual_heatmaps != counterfactual_heatmaps


def test_route_counterfactual_replay(context):
    _, generator, explainer = _components(context)
    alternative = generator.route_alternatives(
        context["route_node"],
        max_override_steps=30,
    )[0]
    first = explainer.explain_routing(
        context_id="route-replay",
        node_state=context["route_node"],
        exogenous_tape=context["tape"],
        alternatives=(alternative,),
        max_steps=180,
    )
    second = explainer.explain_routing(
        context_id="route-replay",
        node_state=context["route_node"],
        exogenous_tape=context["tape"],
        alternatives=(alternative,),
        max_steps=180,
    )

    assert first.digest == second.digest
    assert first.first_divergence_step == second.first_divergence_step


def test_explanation_dataset_round_trip(context):
    _, generator, explainer = _components(context)
    alternative = generator.assignment_alternatives(
        context["assignment_node"]
    )[0]
    result = explainer.explain_assignment(
        context_id="dataset-case",
        node_state=context["assignment_node"],
        exogenous_tape=context["tape"],
        alternatives=(alternative,),
        max_steps=180,
    )
    dataset = CounterfactualExplanationDataset(
        records=(result,),
        metadata={"expected_record_count": 1},
    )
    restored = CounterfactualExplanationDataset.from_dict(
        dataset.to_dict()
    )

    assert restored.dataset_hash == dataset.dataset_hash
    assert restored.records[0].digest == result.digest
