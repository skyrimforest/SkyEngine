import os

import pytest

from experiment.skycausal.sequential.dynamic_fjsp import (
    phase4_online_fjsp_gate,
    phase4_online_fjsp_recipe,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.transition import (
    TransitionEngine,
    TransitionStatus,
)
from experiment.skycausal.counterfactual_evaluation import BranchCertifier
from sky_executor.grid_factory.factory.Component.solver_protocol import (
    SolverStatus,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from test.skycausal.phase3_helpers import (
    advance_to_midstate,
    make_phase3_env,
    make_phase3_protocol_env,
    processing_tape,
)


SERVICE_URL = os.getenv("PHASE4_FJSP_SERVICE_URL")
pytestmark = pytest.mark.skipif(
    not SERVICE_URL,
    reason="set PHASE4_FJSP_SERVICE_URL for frozen CP-SAT live admission",
)


def _root(env, tape):
    return SearchNodeState(
        env_snapshot=env.export_snapshot(),
        active_recipe=None,
        runtime_snapshot=None,
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=int(env.env_timeline),
        search_depth=0,
    )


def _runtime_solver_state(result):
    return result.child_state.runtime_snapshot.fjsp_state["solver_state"]


def test_active_machine_failure_replays_same_online_fjsp_branch():
    assert phase4_online_fjsp_gate().admitted
    env = make_phase3_env()
    env.exception_injector.inject_manual(
        env.pogema_env,
        env.env_timeline,
        {
            "type": "machine_breakdown",
            "machine_id": 0,
            "duration_steps": 4,
            "reason": "phase4-live-active-root",
        },
    )
    tape = processing_tape(env)
    recipe = phase4_online_fjsp_recipe(service_url=SERVICE_URL)
    engine = TransitionEngine(
        env_template=env,
        catalog=SolverCatalog.from_runtime_factories(),
    )

    first = engine.transition(
        _root(env, tape),
        OrchestrationAction.initialize(recipe),
        execution_steps=10,
        exogenous_tape=tape,
    )
    second = engine.transition(
        _root(env, tape),
        OrchestrationAction.initialize(recipe),
        execution_steps=10,
        exogenous_tape=tape,
    )

    assert first.status is second.status is TransitionStatus.SUCCESS
    assert first.deterministic_signature() == second.deterministic_signature()
    first_state = _runtime_solver_state(first)
    second_state = _runtime_solver_state(second)
    first_revisions = first_state["plan_revision_ledger"]["revisions"]
    second_revisions = second_state["plan_revision_ledger"]["revisions"]
    assert [
        (row["input_hash"], row["output_hash"], row["revision_id"])
        for row in first_revisions
    ] == [
        (row["input_hash"], row["output_hash"], row["revision_id"])
        for row in second_revisions
    ]
    assert [
        row["request_id"]
        for row in first_state["gateway"]["request_audits"]
    ] == [
        row["request_id"]
        for row in second_state["gateway"]["request_audits"]
    ]


def test_running_failure_is_safe_and_machine_recovery_continues():
    env = make_phase3_env()
    tape = processing_tape(
        env,
        exception_events=(
            {
                "step_offset": 8,
                "type": "machine_breakdown",
                "machine_id": 0,
                "duration_steps": 4,
                "reason": "phase4-live-running-failure",
            },
        ),
    )
    recipe = phase4_online_fjsp_recipe(service_url=SERVICE_URL)
    result = TransitionEngine(
        env_template=env,
        catalog=SolverCatalog.from_runtime_factories(),
    ).transition(
        _root(env, tape),
        OrchestrationAction.initialize(recipe),
        execution_steps=20,
        exogenous_tape=tape,
    )

    assert result.status is TransitionStatus.SUCCESS
    assert result.executed_steps == 20
    event_types = [
        event["type"]
        for row in result.diagnostics["trajectory"]
        for event in row["events"]
    ]
    assert "machine_breakdown" in event_types
    assert "machine_recovery" in event_types
    solver_state = _runtime_solver_state(result)
    assert solver_state["gateway"]["request_audits"]
    assert not solver_state["gateway"].get("active_request_ids")
    if solver_state["repair_failure_events"]:
        assert {
            item["failure_type"]
            for item in solver_state["repair_failure_events"]
        } == {"unsafe_unresolved_commitments"}


def test_unsafe_midstate_cold_init_is_structured_infeasible():
    env = make_phase3_protocol_env()
    advance_to_midstate(env, steps=18)
    recipe = phase4_online_fjsp_recipe(service_url=SERVICE_URL)

    result = BranchCertifier().certify(
        env_template=env,
        root_snapshot=env.export_snapshot(),
        recipe=recipe,
        catalog=SolverCatalog.from_runtime_factories(),
    )

    assert not result.certified
    assert result.status is SolverStatus.INFEASIBLE
    fjsp = result.diagnostics["solver_results"]["fjsp"]
    assert fjsp["diagnostics"]["failure_type"] == (
        "unsafe_unresolved_commitments"
    )
