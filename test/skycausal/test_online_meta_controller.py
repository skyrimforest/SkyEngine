import time
import unittest

from experiment.skycausal.online_meta_controller import (
    OnlineMetaBudget,
    RealtimePhysicalAdvancer,
    _feasible_bundle_candidates,
    _screen_commit_candidates,
    rebase_bundle_for_commit,
)
from experiment.skycausal.portfolio_sampling import (
    PortfolioSamplingDecision,
    SolverOption,
)
from experiment.skycausal.solver_orchestration_contract import (
    PortableIncumbentBundle,
)
from experiment.skycausal.state_execution_value import (
    ExecutionValuePrediction,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
    payload_sha256,
)


def _problem(
    *,
    current_time=10.0,
    operations=None,
    reschedulable=None,
):
    operations = operations or [
        {
            "operation": "0:0",
            "op_id": 0,
            "predecessor": None,
            "status": "PENDING",
            "commitment": "none",
            "frozen": False,
            "assigned_machine": None,
            "release": 0.0,
            "due": None,
            "remaining_processing_time": None,
            "alternatives": [
                {"machine_id": 1, "processing_time": 5.0}
            ],
        }
    ]
    reschedulable = reschedulable or [
        item["operation"] for item in operations
    ]
    return ResidualFJSPProblem(
        current_time=current_time,
        jobs=[
            {
                "job_id": 0,
                "release": 0.0,
                "due": None,
                "priority": 0,
                "completion_time": -1.0,
                "operations": operations,
            }
        ],
        machines=[
            {
                "machine_id": 0,
                "location": [0, 0],
                "status": "DOWN",
                "repair_remaining": 20.0,
                "current_operation": None,
                "current_operation_elapsed": 0.0,
                "available_at": current_time + 20.0,
                "input_queue": [],
            },
            {
                "machine_id": 1,
                "location": [4, 4],
                "status": "OK",
                "repair_remaining": 0.0,
                "current_operation": None,
                "current_operation_elapsed": 0.0,
                "available_at": current_time,
                "input_queue": [],
            },
        ],
        transports=[],
        frozen_operations=[],
        reschedulable_operations=reschedulable,
    )


def _bundle(problem, *, schedule=None, transfers=None):
    schedule = schedule or [
        {
            "job_id": 0,
            "op_id": 0,
            "machine_id": 1,
            "start_time": 2.0,
            "expected_end": 7.0,
        }
    ]
    transfers = transfers or [
        {
            "job_id": 0,
            "op_id": 0,
            "source": None,
            "destination": [4, 4],
            "candidate_machines": [1],
            "ready_time": 0.0,
        }
    ]
    certificate = {"passed": True}
    return PortableIncumbentBundle(
        domain="fjsp",
        problem_hash=problem.input_hash,
        snapshot_hash="1" * 64,
        scope_hash="2" * 64,
        incumbent_id="incumbent",
        payload={
            "schedule": schedule,
            "machine_assignments": {"0:0": 1},
            "transfer_requests": transfers,
        },
        objective_name="makespan",
        objective_value=7.0,
        producer_solver="fjsp.test",
        producer_config_hash="3" * 64,
        created_at_monotonic_ns=1,
        feasibility_status="certified",
        feasibility_certificate=certificate,
        certificate_scope="residual_fjsp",
        certificate_hash=payload_sha256(certificate),
        metadata={"execution_ready": True},
    )


def _option(option_id):
    return SolverOption(
        option_id=option_id,
        solver_id=f"fjsp.{option_id}",
        solver_version="v1",
        domain="fjsp",
        config={},
        budget_ms=1000,
    )


def _sampling_decision(
    *,
    options,
    bundles,
    selected_option_id,
    mean_costs,
):
    attempts = []
    for probe_index, option in enumerate(options):
        bundle = bundles[option.option_id]
        attempts.append(
            {
                "probe_index": probe_index,
                "option_id": option.option_id,
                "admitted_probe_budget_ms": 500,
                "measured_elapsed_ms": 100.0,
                "accepted_for_backup": True,
                "result": {
                    "status": "completed",
                    "feasible": True,
                    "elapsed_ms": 100.0,
                    "objective_value": bundle.objective_value,
                    "metadata": {
                        "bundle_hash": bundle.bundle_hash,
                        "instrumentation": {
                            "final_bundle": bundle.to_dict(),
                        },
                    },
                },
            }
        )
    selected = next(
        option
        for option in options
        if option.option_id == selected_option_id
    )
    return PortfolioSamplingDecision(
        selected_option=selected,
        status="selected",
        reason="test",
        used_probe_budget_ms=500 * len(options),
        evaluations=tuple(
            {
                "option_id": option.option_id,
                "mean_cost": mean_costs[option.option_id],
            }
            for option in options
        ),
        attempts=tuple(attempts),
        sampler_config={"type": "test"},
    )


class _FakeEnvironment:
    def __init__(self):
        self.env_timeline = 0
        self.actions = []

    def job_all_done(self):
        return self.env_timeline >= 3

    def step(self, actions):
        self.actions.append(actions)
        self.env_timeline += 1
        return (
            {"timeline": self.env_timeline},
            {},
            {"job_done": self.job_all_done()},
            {},
            {},
        )


class _FakeCoordinator:
    def decide(self, observation):
        return {"seen": observation["timeline"]}


class OnlineMetaBudgetTest(unittest.TestCase):
    def test_budget_exposes_sampling_and_physical_clock(self):
        budget = OnlineMetaBudget(
            total_wall_ms=2500,
            probe_budget_schedule_ms=(500, 1000),
            commit_reserve_ms=500,
            physical_step_period_ms=20,
            max_probes=3,
        )

        self.assertEqual(budget.sampling_budget.search_budget_ms, 2000)
        self.assertEqual(budget.to_dict()["physical_step_period_ms"], 20)

    def test_budget_rejects_invalid_step_period(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            OnlineMetaBudget(
                total_wall_ms=2500,
                probe_budget_schedule_ms=(500,),
                commit_reserve_ms=500,
                physical_step_period_ms=0,
            )


class RealtimePhysicalAdvancerTest(unittest.TestCase):
    def test_factory_advances_while_controller_is_busy(self):
        env = _FakeEnvironment()
        advancer = RealtimePhysicalAdvancer(
            env=env,
            coordinator=_FakeCoordinator(),
            observation={"timeline": 0},
            step_period_ms=5,
        )

        advancer.start()
        time.sleep(0.04)
        audit = advancer.stop()

        self.assertTrue(audit["passed"])
        self.assertEqual(audit["advanced_steps"], 3)
        self.assertTrue(audit["job_done"])
        self.assertEqual(len(env.actions), 3)


class CommitRebaseTest(unittest.TestCase):
    def test_rebase_moves_schedule_to_latest_time(self):
        event_problem = _problem(current_time=0.0)
        current_problem = _problem(current_time=10.0)
        bundle = _bundle(event_problem)

        artifact, audit = rebase_bundle_for_commit(
            bundle=bundle,
            problem=current_problem,
        )

        self.assertTrue(audit["passed"])
        self.assertTrue(audit["snapshot_changed"])
        action = artifact["machine_actions"][0]
        self.assertEqual(action["start_time"], 10.0)
        self.assertEqual(action["expected_end"], 15.0)
        self.assertTrue(artifact["schedule_audit"]["passed"])

    def test_rebase_preserves_precedence_and_machine_order(self):
        operations = [
            {
                "operation": "0:0",
                "op_id": 0,
                "predecessor": None,
                "status": "PENDING",
                "commitment": "none",
                "frozen": False,
                "assigned_machine": None,
                "release": 0.0,
                "due": None,
                "remaining_processing_time": None,
                "alternatives": [
                    {"machine_id": 1, "processing_time": 5.0}
                ],
            },
            {
                "operation": "0:1",
                "op_id": 1,
                "predecessor": "0:0",
                "status": "PENDING",
                "commitment": "none",
                "frozen": False,
                "assigned_machine": None,
                "release": 0.0,
                "due": None,
                "remaining_processing_time": None,
                "alternatives": [
                    {"machine_id": 1, "processing_time": 3.0}
                ],
            },
        ]
        event_problem = _problem(
            current_time=0.0,
            operations=operations,
        )
        current_problem = _problem(
            current_time=10.0,
            operations=operations,
        )
        schedule = [
            {
                "job_id": 0,
                "op_id": 0,
                "machine_id": 1,
                "start_time": 0.0,
                "expected_end": 5.0,
            },
            {
                "job_id": 0,
                "op_id": 1,
                "machine_id": 1,
                "start_time": 5.0,
                "expected_end": 8.0,
            },
        ]
        transfers = [
            {
                "job_id": 0,
                "op_id": op_id,
                "source": None,
                "destination": [4, 4],
                "candidate_machines": [1],
                "ready_time": float(op_id * 5),
            }
            for op_id in (0, 1)
        ]
        bundle = _bundle(
            event_problem,
            schedule=schedule,
            transfers=transfers,
        )

        artifact, audit = rebase_bundle_for_commit(
            bundle=bundle,
            problem=current_problem,
        )

        self.assertTrue(audit["passed"])
        actions = artifact["machine_actions"]
        self.assertEqual(
            [(item["start_time"], item["expected_end"]) for item in actions],
            [(10.0, 15.0), (15.0, 18.0)],
        )

    def test_rebase_respects_future_release(self):
        event_problem = _problem(current_time=0.0)
        current_problem = _problem(current_time=10.0)
        current_problem.jobs[0]["release"] = 100.0
        current_problem.jobs[0]["operations"][0]["release"] = 100.0
        bundle = _bundle(event_problem)

        artifact, audit = rebase_bundle_for_commit(
            bundle=bundle,
            problem=current_problem,
        )

        self.assertTrue(audit["passed"])
        action = artifact["machine_actions"][0]
        self.assertEqual(action["start_time"], 100.0)
        self.assertEqual(action["expected_end"], 105.0)

    def test_rebase_rejects_changed_scope(self):
        event_problem = _problem(current_time=0.0)
        current_problem = _problem(
            current_time=10.0,
            reschedulable=["1:0"],
        )
        bundle = _bundle(event_problem)

        artifact, audit = rebase_bundle_for_commit(
            bundle=bundle,
            problem=current_problem,
        )

        self.assertIsNone(artifact)
        self.assertFalse(audit["passed"])
        self.assertIn("repair_scope_changed", audit["reasons"])


class CommitCandidateScreeningTest(unittest.TestCase):
    def test_fresh_backup_replaces_stale_sampler_selection(self):
        problem = _problem(current_time=10.0)
        stale = _bundle(
            problem,
            schedule=[
                {
                    "job_id": 1,
                    "op_id": 0,
                    "machine_id": 1,
                    "start_time": 10.0,
                    "expected_end": 15.0,
                }
            ],
            transfers=[
                {
                    "job_id": 1,
                    "op_id": 0,
                    "source": None,
                    "destination": [4, 4],
                    "candidate_machines": [1],
                    "ready_time": 10.0,
                }
            ],
        )
        fresh = _bundle(problem)
        options = (_option("stale"), _option("fresh"))
        decision = _sampling_decision(
            options=options,
            bundles={"stale": stale, "fresh": fresh},
            selected_option_id="stale",
            mean_costs={"stale": 1.0, "fresh": 2.0},
        )
        candidates = _feasible_bundle_candidates(
            decision,
            options,
        )

        selected, audit = _screen_commit_candidates(
            decision=decision,
            bundle_candidates=candidates,
            current_problem=problem,
            current_state_context={
                "snapshot_hash": "4" * 64,
                "machines": [],
                "agent_tasks": [],
            },
            current_snapshot_hash="4" * 64,
            current_scope_hash="5" * 64,
        )

        self.assertEqual(selected["option"].option_id, "fresh")
        self.assertEqual(
            audit["ranking_source"],
            "sampler_backup_after_stale_selection",
        )
        self.assertEqual(audit["fresh_candidate_count"], 1)
        self.assertEqual(audit["stale_candidate_count"], 1)
        self.assertEqual(
            audit["selected_action_kind"],
            "solver_option",
        )
        self.assertEqual(
            audit["selected_action"]["probe_budget_ms"],
            500,
        )
        self.assertEqual(
            audit["selected_action"]["solver_id"],
            "fjsp.fresh",
        )

    def test_authorized_value_ranks_only_fresh_candidates(self):
        problem = _problem(current_time=10.0)
        bundle = _bundle(problem)
        options = (_option("first"), _option("second"))
        decision = _sampling_decision(
            options=options,
            bundles={"first": bundle, "second": bundle},
            selected_option_id="first",
            mean_costs={"first": 1.0, "second": 2.0},
        )
        candidates = _feasible_bundle_candidates(
            decision,
            options,
        )

        class Predictor:
            def predict(self, **kwargs):
                option = kwargs["option"]
                cost = 1.0 if option.option_id == "second" else 10.0
                return ExecutionValuePrediction(
                    status="predicted",
                    reason="authorized test prediction",
                    feature_record={
                        "feature_hash": option.option_hash,
                    },
                    predicted_remaining_timeline=cost,
                    uncertainty=0.0,
                    selection_cost=cost,
                    selection_authorized=True,
                )

        selected, audit = _screen_commit_candidates(
            decision=decision,
            bundle_candidates=candidates,
            current_problem=problem,
            current_state_context={
                "snapshot_hash": "4" * 64,
                "machines": [],
                "agent_tasks": [],
            },
            current_snapshot_hash="4" * 64,
            current_scope_hash="5" * 64,
            execution_value_predictor=Predictor(),
        )

        self.assertEqual(selected["option"].option_id, "second")
        self.assertEqual(
            audit["ranking_source"],
            "latest_state_execution_value",
        )
        self.assertTrue(audit["all_value_predictions_authorized"])
        self.assertEqual(
            audit["selected_action_id"],
            "second@500ms",
        )

    def test_no_fresh_bundle_selects_unified_keep_action(self):
        problem = _problem(current_time=10.0)
        stale = _bundle(
            problem,
            schedule=[
                {
                    "job_id": 1,
                    "op_id": 0,
                    "machine_id": 1,
                    "start_time": 10.0,
                    "expected_end": 15.0,
                }
            ],
        )
        options = (_option("stale"),)
        decision = _sampling_decision(
            options=options,
            bundles={"stale": stale},
            selected_option_id="stale",
            mean_costs={"stale": 1.0},
        )
        candidates = _feasible_bundle_candidates(
            decision,
            options,
        )

        selected, audit = _screen_commit_candidates(
            decision=decision,
            bundle_candidates=candidates,
            current_problem=problem,
            current_state_context={
                "snapshot_hash": "4" * 64,
                "machines": [],
                "agent_tasks": [],
            },
            current_snapshot_hash="4" * 64,
            current_scope_hash="5" * 64,
        )

        self.assertIsNone(selected)
        self.assertEqual(audit["selected_action_id"], "keep_current")
        self.assertEqual(
            audit["selected_action_kind"],
            "keep_current",
        )
        self.assertEqual(
            audit["selected_action"]["probe_budget_ms"],
            0,
        )


if __name__ == "__main__":
    unittest.main()
