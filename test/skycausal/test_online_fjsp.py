import unittest
from copy import deepcopy
from threading import Event

import requests

from experiment.skycausal.r1_recovery import HierarchicalRecoveryController
from test.env_test.test_exception_injector import make_env, wait_actions
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    OnlineFJSPGateway,
    OnlineFJSPGatewayError,
)
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.replayable_http_job_solver import (
    ReplayableHTTPJobSolver,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_activation import (
    PlanActivationError,
    PlanRevisionActivator,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    PlanRevisionLedger,
    build_residual_problem,
)
from sky_executor.grid_factory.factory.Component.JobSolver.priority_solver.solver import (
    GreedyJobSolver,
)
from sky_executor.grid_factory.factory.Utils.recovery_level import (
    normalize_recovery_level,
    recovery_action,
)
from sky_executor.grid_factory.factory.Utils.structure import (
    Job,
    Machine,
    Operation,
    RoutingTask,
)


def _simple_observation():
    jobs = [
        Job(
            0,
            [
                Operation(
                    0,
                    0,
                    machine_options_with_time=[(0, 5)],
                    proc_time=5,
                ),
                Operation(
                    0,
                    1,
                    machine_options_with_time=[(1, 3)],
                    proc_time=3,
                ),
            ],
        )
    ]
    machines = [
        Machine(0, (1, 1)),
        Machine(1, (3, 3)),
    ]
    return {"jobs": jobs, "machines": machines}


def _context(timeline=0):
    return {
        "env_timeline": timeline,
        "pending_transfers": [],
        "buffered_tasks": [],
        "transfers_to_assign": [],
        "active_transfers": [],
        "agents": [],
        "machine_process_time": {0: 0, 1: 0},
    }


class _FakeResponse:
    ok = True
    status_code = 200

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return deepcopy(self._payload)


class _FakeSession:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def post(self, url, json, timeout):
        self.calls.append(
            {"url": url, "json": deepcopy(json), "timeout": timeout}
        )
        return _FakeResponse(self.payload)


class _SequenceSession:
    def __init__(self, payloads):
        self.payloads = [deepcopy(payload) for payload in payloads]
        self.calls = []

    def post(self, url, json, timeout):
        self.calls.append(
            {"url": url, "json": deepcopy(json), "timeout": timeout}
        )
        return _FakeResponse(self.payloads.pop(0))


class _TimeoutThenCancelSession:
    def __init__(self):
        self.calls = []

    def post(self, url, json, timeout):
        self.calls.append(
            {"url": url, "json": deepcopy(json), "timeout": timeout}
        )
        if "/cancel/" in url:
            return _FakeResponse({"status": "cancelled"})
        raise requests.Timeout("read timeout")


class _BlockingAsyncSession:
    def __init__(self, payload):
        self.payload = deepcopy(payload)
        self.solve_started = Event()
        self.release_solve = Event()
        self.calls = []

    def post(self, url, json, timeout):
        self.calls.append(
            {"url": url, "json": deepcopy(json), "timeout": timeout}
        )
        if "/cancel/" in url:
            self.release_solve.set()
            return _FakeResponse({"status": "cancelled"})
        if "/stop/" in url:
            self.release_solve.set()
            return _FakeResponse(
                {
                    "status": "stop_requested",
                    "request_id": url.rsplit("/", 1)[-1],
                    "reason": json["reason"],
                }
            )
        self.solve_started.set()
        if not self.release_solve.wait(2):
            raise requests.Timeout("fixture solve barrier")
        return _FakeResponse(self.payload)

    def get(self, url, timeout):
        self.calls.append({"url": url, "timeout": timeout})
        request_id = url.rsplit("/", 1)[-1]
        return _FakeResponse(
            {
                "schema_version": (
                    "skyengine.fjsp-live-progress.v1"
                ),
                "request_id": request_id,
                "solver_id": "CP-SAT",
                "status": "running",
                "event_count": 2,
                "latest_event": {
                    "event_index": 1,
                    "event_type": "incumbent",
                    "elapsed_ms": 5.0,
                    "incumbent_objective": 8.0,
                    "best_bound": 6.0,
                    "work": {},
                },
            }
        )


def _cp_response():
    return {
        "status": "solved",
        "solver": "CP-SAT",
        "machine_actions": [
            {
                "machine_id": 0,
                "job_id": 0,
                "op_id": 0,
                "start_time": 0,
                "expected_end": 5,
            },
            {
                "machine_id": 1,
                "job_id": 0,
                "op_id": 1,
                "start_time": 5,
                "expected_end": 8,
            },
        ],
        "transfer_requests": [
            {
                "task_id": 0,
                "job_id": 0,
                "op_id": 0,
                "source": [-1, 0],
                "destination": [0, 0],
                "candidate_machines": [0],
                "ready_time": 0,
            },
            {
                "task_id": 1,
                "job_id": 0,
                "op_id": 1,
                "source": [0, 0],
                "destination": [1, 0],
                "candidate_machines": [1],
                "ready_time": 5,
            },
        ],
        "stats": {"makespan": 8, "status": "OPTIMAL"},
    }


def _initial_response_on_machine_zero():
    response = _cp_response()
    response["machine_actions"][1]["machine_id"] = 0
    response["transfer_requests"][1]["destination"] = [0, 0]
    response["transfer_requests"][1]["candidate_machines"] = [0]
    return response


def _partial_response_on_machine_one():
    return {
        "status": "solved",
        "solver": "CP-SAT",
        "machine_actions": [
            {
                "machine_id": 1,
                "job_id": 0,
                "op_id": 0,
                "start_time": 13,
                "expected_end": 16,
            },
        ],
        "transfer_requests": [
            {
                "task_id": 0,
                "job_id": 0,
                "op_id": 0,
                "source": [-1, 0],
                "destination": [1, 0],
                "candidate_machines": [1],
                "ready_time": 13,
            },
        ],
        "stats": {"makespan": 16, "status": "OPTIMAL"},
    }


class OnlineFJSPTest(unittest.TestCase):
    def test_async_gateway_cooperative_stop_preserves_artifact(self):
        session = _BlockingAsyncSession(_cp_response())
        gateway = OnlineFJSPGateway(
            "http://fjsp",
            budget_ms=500,
            session=session,
        )
        problem = build_residual_problem(
            _simple_observation(),
            _context(),
        )

        request_id = gateway.begin_solve(problem)
        self.assertTrue(session.solve_started.wait(1))
        stopped = gateway.request_stop(
            request_id,
            "solver_switch",
        )
        artifact = gateway.await_request(
            request_id,
            timeout_ms=1000,
        )

        self.assertEqual(stopped["status"], "stop_requested")
        self.assertIsNotNone(artifact)
        self.assertEqual(artifact["stats"]["makespan"], 8)
        self.assertEqual(gateway.active_request_ids(), ())
        self.assertEqual(len(gateway.stop_audits), 1)
        gateway.forget_request(request_id)

    def test_async_gateway_observes_and_awaits_same_request(self):
        session = _BlockingAsyncSession(_cp_response())
        gateway = OnlineFJSPGateway(
            "http://fjsp",
            budget_ms=500,
            session=session,
        )
        problem = build_residual_problem(
            _simple_observation(),
            _context(),
        )

        request_id = gateway.begin_solve(problem)
        self.assertTrue(session.solve_started.wait(1))
        observation = gateway.observe_request(request_id)

        self.assertEqual(observation["status"], "running")
        self.assertEqual(
            observation["progress"]["event_count"],
            2,
        )
        self.assertIn(request_id, gateway.active_request_ids())
        with self.assertRaisesRegex(
            RuntimeError,
            "active or unresolved requests",
        ):
            gateway.get_state()

        session.release_solve.set()
        artifact = gateway.await_request(request_id, timeout_ms=1000)

        self.assertIsNotNone(artifact)
        self.assertEqual(artifact["stats"]["makespan"], 8)
        self.assertEqual(gateway.active_request_ids(), ())
        self.assertEqual(len(gateway.progress_audits), 1)
        gateway.forget_request(request_id)
        self.assertEqual(gateway.diagnostics()["async_requests"], {})

    def test_gateway_propagates_budget_and_absolute_deadline(self):
        fake = _FakeSession(_cp_response())
        gateway = OnlineFJSPGateway(
            "http://fjsp",
            budget_ms=200,
            session=fake,
        )
        problem = build_residual_problem(
            _simple_observation(),
            _context(),
        )

        artifact = gateway.solve(problem)

        request = fake.calls[0]
        self.assertTrue(
            request["json"]["request_id"].startswith("fjsp-")
        )
        self.assertEqual(request["json"]["solver_budget_ms"], 200)
        self.assertIsInstance(
            request["json"]["hard_deadline_unix_ns"],
            int,
        )
        self.assertEqual(request["timeout"], (0.2, 0.5))
        self.assertEqual(
            artifact["gateway_record"]["budget_ms"],
            200,
        )
        self.assertEqual(len(gateway.request_audits), 1)

    def test_gateway_prefixes_request_id_and_preserves_prefix_state(self):
        fake = _FakeSession(_cp_response())
        gateway = OnlineFJSPGateway(
            "http://fjsp",
            budget_ms=200,
            session=fake,
            request_id_prefix="root-worker-1",
        )
        problem = build_residual_problem(
            _simple_observation(),
            _context(),
        )

        gateway.solve(problem)
        restored = OnlineFJSPGateway(
            "http://fjsp",
            session=_FakeSession(None),
        )
        restored.set_request_id_prefix("root-worker-1")
        restored.set_state(gateway.get_state())

        self.assertTrue(
            fake.calls[0]["json"]["request_id"].startswith(
                "root-worker-1-fjsp-"
            )
        )
        self.assertEqual(
            restored._request_id_prefix,
            "root-worker-1",
        )

    def test_gateway_transport_timeout_requests_cancel(self):
        session = _TimeoutThenCancelSession()
        gateway = OnlineFJSPGateway(
            "http://fjsp",
            budget_ms=100,
            session=session,
        )
        problem = build_residual_problem(
            _simple_observation(),
            _context(),
        )

        with self.assertRaises(OnlineFJSPGatewayError) as caught:
            gateway.solve(problem)

        request_id = session.calls[0]["json"]["request_id"]
        self.assertEqual(
            session.calls[1]["url"],
            f"http://fjsp/cancel/{request_id}",
        )
        self.assertEqual(
            session.calls[1]["json"],
            {"reason": "client_timeout"},
        )
        self.assertEqual(
            caught.exception.failure_type,
            "transport_timeout",
        )
        self.assertEqual(
            gateway.request_audits[-1]["cancel"]["status"],
            "cancelled",
        )
        self.assertEqual(gateway._artifact_cache, {})
        self.assertEqual(len(gateway.failure_events), 1)

    def test_timeout_does_not_append_or_activate_plan_revision(self):
        gateway = OnlineFJSPGateway(
            "http://fjsp",
            budget_ms=100,
            session=_FakeSession(_cp_response()),
        )
        solver = ReplayableHTTPJobSolver(gateway=gateway)
        obs = _simple_observation()
        solver.set_context(_context(timeline=0))
        solver.plan(obs)
        active_before = (
            solver.plan_revision_ledger.latest_activated().revision_id
        )
        revision_count_before = len(
            solver.plan_revision_ledger.revisions
        )

        gateway._session = _TimeoutThenCancelSession()
        solver.set_context(_context(timeline=1))
        with self.assertRaises(OnlineFJSPGatewayError):
            solver.request_plan_revision(
                obs,
                recovery_level=3,
                trigger={"type": "deadline-test"},
                activate=False,
            )

        self.assertEqual(
            len(solver.plan_revision_ledger.revisions),
            revision_count_before,
        )
        self.assertEqual(
            solver.plan_revision_ledger.latest_activated().revision_id,
            active_before,
        )

    @staticmethod
    def _dynamic_repair_fixture(historical_task_id=None):
        env = make_env(
            [],
            machine_positions=[(2, 2), (2, 4)],
            custom_jobs=[
                [([0], 5), ([0, 1], 3)],
            ],
        )
        env.exception_injector.enabled = False
        env.reset(seed=7)
        penv = env.pogema_env
        session = _SequenceSession(
            [
                _initial_response_on_machine_zero(),
                _partial_response_on_machine_one(),
            ]
        )
        solver = ReplayableHTTPJobSolver(
            gateway=OnlineFJSPGateway("http://fjsp", session=session)
        )
        if historical_task_id is not None:
            penv.agv_finished_tasks[0].append(
                RoutingTask(
                    task_id=int(historical_task_id),
                    job_id=0,
                    op_id=0,
                    source=(-1, 0),
                    destination=tuple(penv.machines[0].location),
                    candidate_machines=[0],
                    ready_time=0,
                    finish_time=1,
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
        return env, solver, session, pending, old_task

    def test_step_and_observe_build_the_same_residual_problem(self):
        env = make_env([])
        env.exception_injector.enabled = False
        env.reset(seed=7)

        step_observation, *_ = env.step(wait_actions())
        rebuilt_observation = env.observe()
        from_step = build_residual_problem(
            step_observation["job_observation"],
            step_observation["task_observation"],
        )
        from_observe = build_residual_problem(
            rebuilt_observation["job_observation"],
            rebuilt_observation["task_observation"],
        )

        self.assertEqual(from_step.input_hash, from_observe.input_hash)

    def test_recovery_level_aliases_normalize_to_numeric_level(self):
        for value in (2, "2", "U2", "L2", "transport_reassignment"):
            self.assertEqual(int(normalize_recovery_level(value)), 2)
            self.assertEqual(
                recovery_action(value),
                "transport_reassignment",
            )

        controller = HierarchicalRecoveryController(
            "transport_reassignment"
        )
        audit = controller.audit.as_dict()
        self.assertEqual(audit["recovery_level"], 2)
        self.assertEqual(
            audit["recovery_action"],
            "transport_reassignment",
        )
        self.assertEqual(audit["strategy"], "U2")

    def test_residual_problem_freezes_processing_operation(self):
        obs = _simple_observation()
        operation = obs["jobs"][0].ops[0]
        operation.status = "PROCESSING"
        operation.assigned_machine = 0
        obs["machines"][0].current_op = operation
        context = _context(timeline=5)
        context["machine_process_time"][0] = 2

        problem = build_residual_problem(obs, context)

        self.assertEqual(problem.frozen_operations, ["0:0"])
        self.assertEqual(problem.reschedulable_operations, ["0:1"])
        self.assertEqual(problem.machines[0]["available_at"], 8.0)
        self.assertEqual(problem.input_hash, problem.input_hash)

    def test_partial_scope_includes_earlier_pending_predecessors(self):
        obs = _simple_observation()
        obs["jobs"][0].ops.append(
            Operation(
                0,
                2,
                machine_options_with_time=[(0, 2), (1, 4)],
                proc_time=2,
            )
        )
        context = _context()
        problem = build_residual_problem(obs, context)
        solver = ReplayableHTTPJobSolver(
            gateway=OnlineFJSPGateway(
                "http://fjsp",
                session=_FakeSession(None),
            )
        )
        solver.plan_revision_ledger.append(
            problem=problem,
            output_artifact={
                "machine_actions": [
                    {
                        "machine_id": 1,
                        "job_id": 0,
                        "op_id": 0,
                        "start_time": 0,
                        "expected_end": 5,
                    },
                    {
                        "machine_id": 1,
                        "job_id": 0,
                        "op_id": 1,
                        "start_time": 5,
                        "expected_end": 8,
                    },
                    {
                        "machine_id": 0,
                        "job_id": 0,
                        "op_id": 2,
                        "start_time": 8,
                        "expected_end": 10,
                    },
                ],
                "transfer_requests": [],
                "stats": {"makespan": 10, "status": "OPTIMAL"},
            },
            solver={"solver_type": "test"},
            trigger={"type": "initial_schedule"},
            recovery_level=None,
            status="activated",
        )
        solver.set_context(context)

        scope, frozen = solver._partial_repair_scope(obs, 0)

        self.assertEqual(scope, ["0:0", "0:1", "0:2"])
        self.assertEqual(frozen, [])

    def test_plan_revision_ledger_round_trip_is_exact(self):
        problem = build_residual_problem(
            _simple_observation(),
            _context(),
        )
        ledger = PlanRevisionLedger()
        revision = ledger.append(
            problem=problem,
            output_artifact={"machine_actions": [], "transfer_requests": []},
            solver={"solver_type": "test"},
            trigger={"type": "initial_schedule"},
            recovery_level=None,
        )
        restored = PlanRevisionLedger()
        restored.set_state(ledger.get_state())

        self.assertEqual(restored.current.to_dict(), revision.to_dict())

    def test_greedy_plan_revision_is_in_solver_snapshot(self):
        obs = _simple_observation()
        solver = GreedyJobSolver()
        solver.set_context(_context())
        solver.plan(obs)
        state = solver.get_state()

        restored = GreedyJobSolver()
        restored.set_state(state)

        self.assertEqual(
            restored.get_plan_revisions(),
            solver.get_plan_revisions(),
        )
        self.assertEqual(
            restored.get_schedule_audit(),
            solver.get_schedule_audit(),
        )

    def test_gateway_cache_replays_without_second_http_request(self):
        fake = _FakeSession(_cp_response())
        gateway = OnlineFJSPGateway(
            "http://fjsp",
            config={"num_workers": 1, "seed": 7},
            session=fake,
        )
        problem = build_residual_problem(
            _simple_observation(),
            _context(),
        )

        first = gateway.solve(problem)
        state = gateway.get_state()
        restored = OnlineFJSPGateway(
            "http://wrong-service",
            config={"num_workers": 8, "seed": 999},
            session=_FakeSession(None),
        )
        restored.set_state(state)
        second = restored.solve(problem)

        self.assertEqual(first, second)
        self.assertEqual(restored.service_url, "http://fjsp")
        self.assertEqual(restored.config["seed"], 7)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(restored.diagnostics()["cache_hit_count"], 1)

    def test_gateway_preserves_processing_freeze_and_relative_release(self):
        obs = _simple_observation()
        processing = obs["jobs"][0].ops[0]
        processing.status = "PROCESSING"
        processing.assigned_machine = 0
        obs["machines"][0].current_op = processing
        context = _context(timeline=5)
        context["machine_process_time"][0] = 2
        response = {
            "status": "solved",
            "machine_actions": [
                {
                    "machine_id": 1,
                    "job_id": 0,
                    "op_id": 0,
                    "start_time": 3,
                    "expected_end": 6,
                }
            ],
            "transfer_requests": [
                {
                    "task_id": 0,
                    "job_id": 0,
                    "op_id": 0,
                    "source": [-1, 0],
                    "destination": [1, 0],
                    "candidate_machines": [1],
                    "ready_time": 0,
                }
            ],
            "stats": {"makespan": 6, "status": "OPTIMAL"},
        }
        fake = _FakeSession(response)
        gateway = OnlineFJSPGateway("http://fjsp", session=fake)

        artifact = gateway.solve(build_residual_problem(obs, context))
        request_obs = fake.calls[0]["json"]["obs"]

        self.assertEqual(request_obs["machine_available_times"][0], 3)
        self.assertEqual(request_obs["job_release_times"], [3])
        self.assertEqual(
            artifact["machine_actions"][0]["op_id"],
            1,
        )
        self.assertEqual(
            artifact["transfer_requests"][0]["source"],
            [0, 0],
        )
        self.assertEqual(
            artifact["transfer_requests"][0]["ready_time"],
            8.0,
        )

    def test_replayable_solver_restores_plan_and_local_cursor(self):
        fake = _FakeSession(_cp_response())
        gateway = OnlineFJSPGateway(
            "http://fjsp",
            session=fake,
        )
        solver = ReplayableHTTPJobSolver(gateway=gateway)
        obs = _simple_observation()
        solver.set_context(_context(timeline=0))

        first_actions = solver.plan(obs)
        state = solver.get_state()
        restored = ReplayableHTTPJobSolver(
            service_url="http://wrong-service",
            config={"seed": 999, "num_workers": 8},
            gateway=OnlineFJSPGateway(
                "http://wrong-service",
                config={"seed": 999, "num_workers": 8},
                session=_FakeSession(None),
            ),
        )
        restored.set_state(state)

        solver.set_context(_context(timeline=5))
        restored.set_context(_context(timeline=5))
        self.assertEqual(len(first_actions["transfer_requests"]), 1)
        self.assertEqual(solver.plan(obs), restored.plan(obs))
        self.assertEqual(
            solver.get_plan_revisions(),
            restored.get_plan_revisions(),
        )
        self.assertEqual(restored.service_url, "http://fjsp")
        self.assertEqual(restored.solver_config["seed"], 42)

        with self.assertRaisesRegex(
            RuntimeError,
            "execution environment",
        ):
            restored.request_plan_revision(
                obs,
                recovery_level=3,
                trigger={"type": "unsafe_activation"},
                activate=True,
            )

    def test_dynamic_activation_replaces_waiting_transport_and_releases_agv(
        self,
    ):
        env, solver, _session, pending, old_task = (
            self._dynamic_repair_fixture()
        )
        penv = env.pogema_env
        penv.buffered_tasks.clear()
        penv.active_transfers.clear()
        penv.active_transfers.append(old_task)
        penv.agv_current_task[0] = old_task
        old_task.assigned_agent_id = 0
        old_task.assign_time = 4
        old_task.priority = 200
        penv.machines[0].urgent_reservations.add((0, 1))
        penv.grid.finishes_xy[0] = old_task.current_goal
        observation = env.observe()
        solver.set_context(observation["task_observation"])

        revision = solver.request_partial_schedule_repair(
            observation["job_observation"],
            execution_env=penv,
            route_solver=None,
            failed_machine_id=0,
            trigger={"type": "machine_breakdown"},
        )

        self.assertEqual(revision.status, "activated")
        self.assertEqual(revision.trigger["repair_scope"], ["0:1"])
        self.assertIsNone(penv.agv_current_task[0])
        self.assertEqual(penv.active_transfers, [])
        self.assertEqual(penv.buffered_tasks, [])
        self.assertNotIn((0, 1), penv.machines[0].urgent_reservations)
        self.assertEqual(tuple(penv.grid.finishes_xy[0]), tuple(penv.grid.positions_xy[0]))
        self.assertEqual(pending.assigned_machine, 1)
        self.assertEqual(len(solver.transfer_requests), 1)
        replacement = solver.transfer_requests[0]
        self.assertNotEqual(replacement.task_id, old_task.task_id)
        self.assertEqual(replacement.source, (0, 0))
        self.assertEqual(replacement.destination, (1, 0))
        self.assertEqual(
            revision.activation["released_agent_ids"],
            [0],
        )
        self.assertEqual(
            len(revision.activation["machine_assignment_changes"]),
            1,
        )

    def test_midstate_cold_init_and_repair_use_fresh_global_task_ids(self):
        env, solver, _session, _pending, old_task = (
            self._dynamic_repair_fixture(historical_task_id=20)
        )
        penv = env.pogema_env
        self.assertGreater(old_task.task_id, 20)
        observation = env.observe()
        solver.set_context(observation["task_observation"])

        revision = solver.request_partial_schedule_repair(
            observation["job_observation"],
            execution_env=penv,
            route_solver=None,
            failed_machine_id=0,
            trigger={"type": "machine_breakdown"},
        )

        replacement_ids = revision.activation["replacement_task_ids"]
        all_ids = [
            int(task.task_id)
            for tasks in penv.agv_finished_tasks
            for task in tasks
        ]
        all_ids.extend(
            int(task.task_id) for task in solver.transfer_requests
        )
        self.assertTrue(all(task_id > 20 for task_id in replacement_ids))
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_greedy_midstate_cold_init_reserves_observed_task_ids(self):
        context = _context(timeline=50)
        context["agents"] = [
            type(
                "Agent",
                (),
                {
                    "current_task": None,
                    "finished_tasks": [
                        RoutingTask(
                            task_id=5,
                            job_id=0,
                            op_id=0,
                            source=(-1, 0),
                            destination=(0, 0),
                            ready_time=0,
                            finish_time=1,
                        )
                    ],
                },
            )()
        ]
        solver = GreedyJobSolver()

        solver.set_context(context)

        self.assertEqual(solver.task_idx, 6)

    def test_dynamic_activation_rejects_loaded_transport(self):
        env, solver, _session, _pending, old_task = (
            self._dynamic_repair_fixture()
        )
        penv = env.pogema_env
        observation = env.observe()
        solver.set_context(observation["task_observation"])
        scope, frozen = solver._partial_repair_scope(
            observation["job_observation"],
            0,
        )
        revision = solver.request_plan_revision(
            observation["job_observation"],
            recovery_level=3,
            trigger={"type": "machine_breakdown", "repair_scope": scope},
            frozen_operations=frozen,
            activate=False,
        )
        old_task.pickup_time = 5
        old_task.pickup_at = old_task.source
        penv.active_transfers.clear()
        penv.active_transfers.append(old_task)
        penv.agv_current_task[0] = old_task

        with self.assertRaisesRegex(
            PlanActivationError,
            "loaded material",
        ):
            PlanRevisionActivator(solver).activate(penv, revision)

        self.assertEqual(revision.status, "activation_failed")
        self.assertIs(penv.agv_current_task[0], old_task)
        self.assertEqual(penv.buffered_tasks, [old_task])
        self.assertEqual(
            solver.get_schedule_audit()["machine_assignments"]["0:1"],
            0,
        )

    def test_dynamic_activation_rolls_back_partial_mutation(self):
        env, solver, _session, _pending, old_task = (
            self._dynamic_repair_fixture()
        )
        penv = env.pogema_env
        observation = env.observe()
        solver.set_context(observation["task_observation"])
        scope, frozen = solver._partial_repair_scope(
            observation["job_observation"],
            0,
        )
        revision = solver.request_plan_revision(
            observation["job_observation"],
            recovery_level=3,
            trigger={"type": "machine_breakdown", "repair_scope": scope},
            frozen_operations=frozen,
            activate=False,
        )
        old_task_id = old_task.task_id
        old_task_idx = solver.task_idx
        original_factory = solver._routing_task

        def fail_after_cancellation(_payload):
            raise RuntimeError("injected activation failure")

        solver._routing_task = fail_after_cancellation
        try:
            with self.assertRaisesRegex(
                PlanActivationError,
                "injected activation failure",
            ):
                PlanRevisionActivator(solver).activate(penv, revision)
        finally:
            solver._routing_task = original_factory

        self.assertEqual(revision.status, "activation_failed")
        self.assertEqual(solver.task_idx, old_task_idx)
        self.assertEqual(
            [task.task_id for task in penv.buffered_tasks],
            [old_task_id],
        )
        self.assertIsNone(penv.jobs[0].ops[1].assigned_machine)
        self.assertIn(
            "injected activation failure",
            revision.activation["rollback_reason"],
        )


if __name__ == "__main__":
    unittest.main()
