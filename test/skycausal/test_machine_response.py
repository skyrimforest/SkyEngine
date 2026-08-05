import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiment.skycausal.event_response import (
    ActionEligibility,
    EventResponseController,
    EventResponseRegistry,
    ResponseActionSpec,
)
from experiment.skycausal.machine_response import (
    AFFECTED_JOB_PARTIAL_RESCHEDULING,
    HOLD_UNPICKED_AT_SOURCE,
    GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT,
    MACHINE_BREAKDOWN,
    MACHINE_RESPONSE_ACTIONS,
    PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
    PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
    SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
    _penv,
    _operation_lookup,
    _project_global_schedule,
    _route_profile,
    _select_reassignment_candidate,
    machine_response_controller,
)
from experiment.skycausal.run_machine_response_value import (
    _eligibility_summary,
    _write_checkpoint,
)
from test.skycausal import test_online_fjsp


def _always_eligible(*args):
    del args
    return ActionEligibility.allowed()


def _applied(*args):
    del args
    return {"status": "applied"}


class EventResponseContractTest(unittest.TestCase):
    def test_registry_rejects_duplicate_actions_and_ranks(self):
        registry = EventResponseRegistry()
        registry.register(
            ResponseActionSpec(
                event_type="machine_breakdown",
                response_action="wait",
                rank_within_event=0,
                eligibility=_always_eligible,
                handler=_applied,
            )
        )
        with self.assertRaisesRegex(ValueError, "duplicate event response"):
            registry.register(
                ResponseActionSpec(
                    event_type="machine_breakdown",
                    response_action="wait",
                    rank_within_event=1,
                    eligibility=_always_eligible,
                    handler=_applied,
                )
            )
        with self.assertRaisesRegex(ValueError, "duplicate response rank"):
            registry.register(
                ResponseActionSpec(
                    event_type="machine_breakdown",
                    response_action="repair",
                    rank_within_event=0,
                    eligibility=_always_eligible,
                    handler=_applied,
                )
            )

    def test_event_type_mismatch_is_not_applicable(self):
        registry = EventResponseRegistry()
        registry.register(
            ResponseActionSpec(
                event_type="machine_breakdown",
                response_action="wait",
                rank_within_event=0,
                eligibility=_always_eligible,
                handler=_applied,
            )
        )
        controller = EventResponseController(
            registry,
            "machine_breakdown",
            "wait",
        )

        audit = controller.apply(
            None,
            None,
            {"type": "agv_breakdown"},
        )

        self.assertEqual(audit["status"], "not_applicable")
        self.assertFalse(audit["eligible"])
        self.assertEqual(
            audit["ineligible_reasons"],
            ["event_type_mismatch"],
        )


class MachineResponseTest(unittest.TestCase):
    def test_physical_environment_unwraps_gym_wrapper(self):
        physical = SimpleNamespace()
        wrapper = SimpleNamespace(unwrapped=physical)
        env = SimpleNamespace(pogema_env=wrapper)

        self.assertIs(_penv(env), physical)

    @staticmethod
    def _fixture():
        fixture = (
            test_online_fjsp.OnlineFJSPTest._dynamic_repair_fixture()
        )
        env = fixture[0]
        _penv(env).env_timeline = env.env_timeline
        return fixture

    @staticmethod
    def _event(duration=10):
        return {
            "type": MACHINE_BREAKDOWN,
            "machine_id": 0,
            "duration_steps": duration,
            "intensity": {
                "duration_steps": duration,
                "severity": "test",
            },
        }

    def test_machine_registry_has_core_and_candidate_ranking_actions(self):
        self.assertEqual(
            MACHINE_RESPONSE_ACTIONS,
            (
                WAIT_FOR_REPAIR,
                HOLD_UNPICKED_AT_SOURCE,
                SINGLE_OPERATION_REASSIGNMENT,
                PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
                PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
                GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT,
                AFFECTED_JOB_PARTIAL_RESCHEDULING,
            ),
        )

    def test_v3_route_profile_uses_historical_and_current_congestion(self):
        occupancy = np.zeros((3, 3), dtype=np.int32)
        transit = np.zeros((3, 3), dtype=np.int32)
        occupancy[1, 0] = 10
        transit[2, 0] = 5
        penv = SimpleNamespace(
            env_timeline=10,
            grid=SimpleNamespace(
                obstacles=np.zeros((3, 3), dtype=np.int8),
                positions_xy=[(0, 0), (0, 1)],
            ),
            _mapf_heatmaps={
                "occupancy": occupancy,
                "transit": transit,
            },
        )

        profile = _route_profile(
            penv,
            (0, 0),
            (0, 2),
            excluded_agent_id=0,
        )

        self.assertEqual(profile["distance"], 2)
        self.assertEqual(profile["current_agents_on_route"], 1)
        self.assertAlmostEqual(profile["mean_occupancy_rate"], 0.5)
        self.assertAlmostEqual(profile["mean_transit_rate"], 0.25)
        self.assertAlmostEqual(profile["estimated_duration"], 4.5)

    def test_wait_action_does_not_change_the_plan(self):
        env, solver, _session, pending, old_task = self._fixture()
        del _session
        revision_count = len(solver.plan_revision_ledger.revisions)

        audit = machine_response_controller(WAIT_FOR_REPAIR).apply(
            env,
            self._coordinator(solver),
            self._event(),
        )

        self.assertEqual(audit["status"], "applied")
        self.assertEqual(audit["response_scope"], [])
        self.assertEqual(
            len(solver.plan_revision_ledger.revisions),
            revision_count,
        )
        self.assertEqual(pending.assigned_machine, None)
        self.assertIn(old_task, env.pogema_env.buffered_tasks)

    def test_source_hold_releases_assigned_before_pickup_agv(self):
        env, solver, _session, _pending, old_task = self._fixture()
        del _session, _pending
        penv = env.pogema_env
        penv.buffered_tasks.clear()
        penv.active_transfers.append(old_task)
        penv.agv_current_task[0] = old_task
        old_task.assigned_agent_id = 0
        old_task.assign_time = 4
        penv.grid.finishes_xy[0] = old_task.current_goal

        audit = machine_response_controller(
            HOLD_UNPICKED_AT_SOURCE
        ).apply(
            env,
            self._coordinator(solver),
            self._event(),
        )

        self.assertEqual(audit["status"], "applied")
        self.assertEqual(audit["response_scope"], ["0:1"])
        self.assertEqual(audit["released_agent_ids"], [0])
        self.assertIsNone(penv.agv_current_task[0])
        self.assertEqual(penv.active_transfers, [])
        self.assertIn(old_task, solver.transfer_requests)
        self.assertEqual(old_task.ready_time, 15)
        self.assertEqual(
            tuple(penv.grid.finishes_xy[0]),
            tuple(penv.grid.positions_xy[0]),
        )

    def test_source_hold_is_ineligible_after_pickup(self):
        env, solver, _session, _pending, old_task = self._fixture()
        del _session, _pending
        penv = env.pogema_env
        old_task.pickup_time = 5
        old_task.pickup_at = old_task.source
        penv.buffered_tasks.clear()
        penv.active_transfers.append(old_task)
        penv.agv_current_task[0] = old_task

        audit = machine_response_controller(
            HOLD_UNPICKED_AT_SOURCE
        ).apply(
            env,
            self._coordinator(solver),
            self._event(),
        )

        self.assertEqual(audit["status"], "not_applicable")
        self.assertEqual(
            audit["ineligible_reasons"],
            ["no_unpicked_transport_before_repair"],
        )
        self.assertIs(penv.agv_current_task[0], old_task)

    def test_single_operation_reassignment_activates_one_operation(self):
        env, solver, _session, pending, old_task = self._fixture()
        del _session
        coordinator = self._coordinator(solver)

        audit = machine_response_controller(
            SINGLE_OPERATION_REASSIGNMENT
        ).apply(
            env,
            coordinator,
            self._event(),
        )

        self.assertEqual(audit["status"], "applied")
        self.assertEqual(audit["response_scope"], ["0:1"])
        self.assertEqual(pending.assigned_machine, 1)
        self.assertNotIn(old_task, env.pogema_env.buffered_tasks)
        self.assertEqual(len(solver.transfer_requests), 1)
        replacement = solver.transfer_requests[0]
        self.assertEqual(replacement.candidate_machines, [1])
        self.assertEqual(replacement.destination, (1, 0))
        self.assertEqual(
            audit["activation"]["affected_operations"],
            ["0:1"],
        )
        self.assertGreater(
            audit["actions"][0]["online_estimates"][
                "estimated_wait_completion"
            ],
            audit["actions"][0]["online_estimates"][
                "estimated_completion"
            ],
        )
        diagnostic = audit["actions"][0]["online_estimates"][
            "diagnostic_estimate_v2"
        ]
        self.assertEqual(
            diagnostic["estimator_version"],
            "v2_diagnostic",
        )
        self.assertIn("available", diagnostic)
        if diagnostic["available"]:
            self.assertIn("selected_agent", diagnostic)
            self.assertIn(
                "planned_workload_before",
                diagnostic["reassignment"],
            )
        else:
            self.assertEqual(
                diagnostic["reason"],
                "transport_estimate_unavailable",
            )
        diagnostic_v3 = audit["actions"][0]["online_estimates"][
            "diagnostic_estimate_v3"
        ]
        self.assertEqual(
            diagnostic_v3["estimator_version"],
            "v3_physical_cost",
        )
        if diagnostic_v3["available"]:
            self.assertIn("routes", diagnostic_v3)
            self.assertIn("machine_commitments", diagnostic_v3)
            self.assertIn("job_tail", diagnostic_v3["wait"])
            self.assertIn("plan_change", diagnostic_v3)
            self.assertIn(
                "estimated_reassignment_advantage",
                diagnostic_v3["components"],
            )
        else:
            self.assertIn(
                diagnostic_v3["reason"],
                {
                    "pickup_estimate_unavailable",
                    "congestion_route_estimate_unavailable",
                },
            )

    @staticmethod
    def _three_machine_ranking_fixture():
        env = test_online_fjsp.make_env(
            [],
            machine_positions=[(4, 4), (4, 6), (6, 4)],
            custom_jobs=[
                [([0], 5), ([0, 1, 2], 3)],
            ],
        )
        env.exception_injector.enabled = False
        env.reset(seed=7)
        penv = _penv(env)
        session = test_online_fjsp._SequenceSession(
            [test_online_fjsp._initial_response_on_machine_zero()]
        )
        solver = test_online_fjsp.ReplayableHTTPJobSolver(
            gateway=test_online_fjsp.OnlineFJSPGateway(
                "http://fjsp",
                session=session,
            )
        )
        solver.set_context(env.observe()["task_observation"])
        solver.plan(env.observe()["job_observation"])

        processing, pending = penv.jobs[0].ops
        processing.status = "PROCESSING"
        processing.assigned_machine = 0
        processing.start_process_at = 1
        penv.machines[0].current_op = processing
        penv.machine_process_time[0] = 2
        penv.machines[0].status = "DOWN"
        penv.machines[0].repair_remaining = 10
        penv.env_timeline = 5
        env.env_timeline = 5

        old_task = solver.transfer_requests[0]
        old_task.source = tuple(penv.machines[0].location)
        old_task.destination = tuple(penv.machines[0].location)
        penv.buffered_tasks.clear()
        penv.buffered_tasks.append(old_task)

        occupancy = np.zeros_like(penv.grid.obstacles, dtype=np.int32)
        transit = np.zeros_like(penv.grid.obstacles, dtype=np.int32)
        occupancy[5, 4] = 100
        occupancy[6, 4] = 100
        penv._mapf_heatmaps = {
            "occupancy": occupancy,
            "transit": transit,
        }
        penv._mapf_hm_obstacles = penv.grid.obstacles
        return env, solver, pending

    def test_v3_candidate_ranking_can_disagree_with_v1(self):
        env, solver, _pending = self._three_machine_ranking_fixture()
        coordinator = self._coordinator(solver)

        v1 = machine_response_controller(
            SINGLE_OPERATION_REASSIGNMENT
        ).evaluate(env, coordinator, self._event())
        v3 = machine_response_controller(
            PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT
        ).evaluate(env, coordinator, self._event())

        self.assertTrue(v1.eligible)
        self.assertTrue(v3.eligible)
        self.assertEqual(v1.details["selected"]["to_machine"], 1)
        self.assertEqual(v3.details["selected"]["to_machine"], 2)
        self.assertTrue(
            v3.details["selected"]["v1_v3_machine_disagreement"]
        )
        self.assertEqual(
            len(v3.details["selected"]["candidate_machine_estimates"]),
            2,
        )

    def test_v3_candidate_action_activates_selected_machine(self):
        env, solver, pending = self._three_machine_ranking_fixture()

        audit = machine_response_controller(
            PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT
        ).apply(
            env,
            self._coordinator(solver),
            self._event(),
        )

        self.assertEqual(audit["status"], "applied")
        self.assertEqual(audit["actions"][0]["to_machine"], 2)
        self.assertEqual(
            audit["actions"][0]["online_estimates"][
                "selection_strategy"
            ],
            "v3_physical_cost",
        )
        self.assertEqual(pending.assigned_machine, 2)
        self.assertEqual(solver.transfer_requests[0].destination, (2, 0))

    def test_v3_pair_ranking_can_select_a_later_operation(self):
        def candidate(operation, planned_start, advantage, machine_id):
            variant = {
                "to_machine": machine_id,
                "estimated_reassignment_advantage": advantage,
            }
            return {
                "operation": operation,
                "planned_start": planned_start,
                "candidate_machine_estimates": [{}, {}],
                "_selection_variants": {
                    "v1_local_completion": dict(variant),
                    "v3_physical_cost": dict(variant),
                },
            }

        candidates = [
            candidate("0:1", 10.0, 2.0, 1),
            candidate("1:2", 12.0, 8.0, 2),
        ]

        machine_only = _select_reassignment_candidate(
            candidates,
            "v3_physical_cost",
        )
        pair = _select_reassignment_candidate(
            candidates,
            "v3_operation_machine_pair",
        )

        self.assertEqual(machine_only["operation"], "0:1")
        self.assertEqual(pair["operation"], "1:2")
        self.assertEqual(pair["to_machine"], 2)
        self.assertEqual(pair["eligible_operation_count"], 2)
        self.assertTrue(pair["v1_pair_operation_disagreement"])

    def test_v3_pair_action_reuses_single_operation_activation(self):
        env, solver, pending = self._three_machine_ranking_fixture()

        audit = machine_response_controller(
            PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT
        ).apply(
            env,
            self._coordinator(solver),
            self._event(),
        )

        self.assertEqual(audit["status"], "applied")
        self.assertEqual(audit["actions"][0]["operation"], "0:1")
        self.assertEqual(audit["actions"][0]["to_machine"], 2)
        self.assertEqual(
            audit["actions"][0]["online_estimates"][
                "selection_strategy"
            ],
            "v3_operation_machine_pair",
        )
        self.assertEqual(pending.assigned_machine, 2)

    def test_global_projection_respects_other_job_makespan_competitor(self):
        env, solver, _pending = self._three_machine_ranking_fixture()
        penv = _penv(env)
        schedule = solver.get_schedule_audit()
        planned_finishes = dict(schedule["planned_finish_times"])
        planned_finishes["9:0"] = 100.0

        early = _project_global_schedule(
            penv,
            "0:1",
            1,
            3.0,
            5.0,
            5.0,
            schedule["machine_assignments"],
            schedule["planned_start_times"],
            planned_finishes,
            schedule["operation_order"],
            _operation_lookup(penv),
        )
        late = _project_global_schedule(
            penv,
            "0:1",
            1,
            3.0,
            12.0,
            12.0,
            schedule["machine_assignments"],
            schedule["planned_start_times"],
            planned_finishes,
            schedule["operation_order"],
            _operation_lookup(penv),
        )

        self.assertTrue(early["available"])
        self.assertTrue(late["available"])
        self.assertEqual(early["planned_global_makespan"], 100.0)
        self.assertEqual(early["projected_global_makespan"], 100.0)
        self.assertEqual(late["projected_global_makespan"], 100.0)
        self.assertEqual(early["selected_job_planned_slack"], 92.0)

    def test_global_makespan_action_uses_single_operation_activation(self):
        env, solver, pending = self._three_machine_ranking_fixture()

        audit = machine_response_controller(
            GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT
        ).apply(
            env,
            self._coordinator(solver),
            self._event(),
        )

        self.assertEqual(audit["status"], "applied")
        self.assertEqual(
            audit["actions"][0]["online_estimates"][
                "selection_strategy"
            ],
            "global_operation_machine_pair",
        )
        diagnostic = audit["actions"][0]["online_estimates"][
            "diagnostic_global_makespan"
        ]
        self.assertTrue(diagnostic["available"])
        self.assertIn("projected_global_makespan", diagnostic["wait"])
        self.assertIn(
            pending.assigned_machine,
            {1, 2},
        )

    def test_partial_rescheduling_uses_existing_cp_sat_path(self):
        env, solver, session, pending, _old_task = self._fixture()
        del _old_task

        audit = machine_response_controller(
            AFFECTED_JOB_PARTIAL_RESCHEDULING
        ).apply(
            env,
            self._coordinator(solver),
            self._event(),
        )

        self.assertEqual(audit["status"], "applied")
        self.assertEqual(audit["response_scope"], ["0:1"])
        self.assertEqual(pending.assigned_machine, 1)
        self.assertEqual(len(session.calls), 2)
        self.assertEqual(audit["activation"]["status"], "activated")

    def test_partial_rescheduling_timeout_falls_back_to_wait(self):
        env, solver, _session, pending, _old_task = self._fixture()
        del _session, _old_task
        active_before = (
            solver.plan_revision_ledger.latest_activated().revision_id
        )
        revision_count_before = len(
            solver.plan_revision_ledger.revisions
        )
        timeout_session = (
            test_online_fjsp._TimeoutThenCancelSession()
        )
        solver.gateway._session = timeout_session

        audit = machine_response_controller(
            AFFECTED_JOB_PARTIAL_RESCHEDULING
        ).apply(
            env,
            self._coordinator(solver),
            self._event(),
        )

        self.assertEqual(audit["status"], "fallback_used")
        self.assertEqual(audit["fallback_policy"], WAIT_FOR_REPAIR)
        self.assertEqual(
            audit["fallback_reason"],
            "transport_timeout",
        )
        self.assertEqual(
            audit["retained_plan_revision_id"],
            active_before,
        )
        self.assertEqual(
            len(solver.plan_revision_ledger.revisions),
            revision_count_before,
        )
        self.assertIsNone(pending.assigned_machine)
        self.assertEqual(audit["actions"][0]["type"], WAIT_FOR_REPAIR)
        self.assertIn("/cancel/", timeout_session.calls[1]["url"])

    def test_source_hold_replays_from_the_same_snapshot(self):
        env, solver, _session, _pending, _old_task = self._fixture()
        del _session, _pending, _old_task
        coordinator = self._coordinator(solver)
        snapshot = env.get_state(coordinator=coordinator)

        def run_once():
            def intervention(branch_env, branch_coordinator):
                return machine_response_controller(
                    HOLD_UNPICKED_AT_SOURCE
                ).apply(
                    branch_env,
                    branch_coordinator,
                    self._event(),
                )

            fork_result = env.fork(
                snapshot,
                intervention=intervention,
                exogenous_seed=77,
                coordinator=coordinator,
            )
            info = fork_result[1]
            queue = [
                (
                    task.task_id,
                    task.job_id,
                    task.op_id,
                    task.ready_time,
                )
                for task in solver.transfer_requests
            ]
            return info["intervention_result"], queue

        first = run_once()
        second = run_once()

        self.assertEqual(first, second)

    def test_eligibility_summary_uses_pairwise_intersections(self):
        experiments = []
        for action in MACHINE_RESPONSE_ACTIONS:
            experiments.append(
                {
                    "severity": "low",
                    "response_action": action,
                    "eligible": action != HOLD_UNPICKED_AT_SOURCE,
                    "ineligible_reasons": (
                        []
                        if action != HOLD_UNPICKED_AT_SOURCE
                        else ["no_unpicked_transport_before_repair"]
                    ),
                }
            )
        cases = [
            {
                "family": "fixture",
                "topology": "maze",
                "seed": 0,
                "experiments": experiments,
            }
        ]

        summary = _eligibility_summary(cases)

        self.assertEqual(summary["paired_unit_count"], 1)
        self.assertEqual(
            summary["by_action"][HOLD_UNPICKED_AT_SOURCE][
                "not_applicable"
            ],
            1,
        )
        self.assertEqual(summary["intersection_units"]["all_actions"], 0)
        self.assertEqual(
            summary["intersection_units"][
                "single_reassignment_and_partial_rescheduling"
            ],
            1,
        )

    def test_checkpoint_is_valid_and_contains_eligibility_summary(self):
        results = {"cases": [], "errors": [], "config": {}}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "raw.json"
            _write_checkpoint(output, results)
            restored = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(
            restored["eligibility"]["paired_unit_count"],
            0,
        )
        self.assertFalse((output.parent / ".raw.json.tmp").exists())

    @staticmethod
    def _coordinator(solver):
        class Coordinator:
            def __init__(self):
                self.job_solver = solver
                self.route_solver = None

            def get_state(self):
                return {
                    "job_solver": solver.get_state(),
                }

            def set_state(self, state):
                solver.set_state(state["job_solver"])

        return Coordinator()


if __name__ == "__main__":
    unittest.main()
