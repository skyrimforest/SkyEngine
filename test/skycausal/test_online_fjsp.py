import unittest
from copy import deepcopy

from experiment.skycausal.r1_recovery import HierarchicalRecoveryController
from test.env_test.test_exception_injector import make_env, wait_actions
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    OnlineFJSPGateway,
)
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.replayable_http_job_solver import (
    ReplayableHTTPJobSolver,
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


class OnlineFJSPTest(unittest.TestCase):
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
            "pending-task replacement protocol",
        ):
            restored.request_plan_revision(
                obs,
                recovery_level=3,
                trigger={"type": "unsafe_activation"},
                activate=True,
            )


if __name__ == "__main__":
    unittest.main()
