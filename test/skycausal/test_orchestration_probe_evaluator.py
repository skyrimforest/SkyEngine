from copy import deepcopy
import hashlib
from pathlib import Path
import unittest

from experiment.skycausal.orchestration_probe_evaluator import (
    FJSPOrchestrationProbeEvaluator,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.two_stage_instrumentation import (
    TwoStageInstrumentationRunner,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
)


MANIFEST_DIR = (
    Path(__file__).resolve().parents[2]
    / "experiment"
    / "skycausal"
    / "manifests"
    / "fjsp"
)


def _digest(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _problem():
    return ResidualFJSPProblem(
        current_time=10.0,
        jobs=[
            {
                "job_id": 7,
                "release": 0.0,
                "operations": [
                    {
                        "operation": "7:0",
                        "op_id": 0,
                        "predecessor": None,
                        "status": "FINISHED",
                        "commitment": "completed",
                        "assigned_machine": 0,
                        "alternatives": [
                            {
                                "machine_id": 0,
                                "processing_time": 2,
                            }
                        ],
                    },
                    {
                        "operation": "7:1",
                        "op_id": 1,
                        "predecessor": "7:0",
                        "status": "PENDING",
                        "commitment": "none",
                        "assigned_machine": None,
                        "alternatives": [
                            {
                                "machine_id": 0,
                                "processing_time": 3,
                            },
                            {
                                "machine_id": 1,
                                "processing_time": 2,
                            },
                        ],
                    },
                ],
            }
        ],
        machines=[
            {
                "machine_id": 0,
                "location": [0, 0],
                "available_at": 10.0,
                "current_operation": None,
            },
            {
                "machine_id": 1,
                "location": [1, 0],
                "available_at": 10.0,
                "current_operation": None,
            },
        ],
        transports=[],
        frozen_operations=["7:0"],
        reschedulable_operations=["7:1"],
    )


def _trace():
    return {
        "schema_version": "skyengine.fjsp-solver-progress-trace.v1",
        "objective_name": "makespan",
        "objective_sense": "minimize",
        "time_origin": "fixture_optimizer_start",
        "sampling": "fixture",
        "events": [
            {
                "event_index": 0,
                "event_type": "initial",
                "elapsed_ms": 1.0,
                "incumbent_objective": 5.0,
                "best_bound": None,
                "work": {"iteration": 0},
            },
            {
                "event_index": 1,
                "event_type": "improvement",
                "elapsed_ms": 2.0,
                "incumbent_objective": 4.0,
                "best_bound": None,
                "work": {"iteration": 1},
            },
            {
                "event_index": 2,
                "event_type": "final",
                "elapsed_ms": 3.0,
                "incumbent_objective": 4.0,
                "best_bound": None,
                "work": {"termination": "completed"},
            },
        ],
    }


def _artifact():
    return {
        "machine_actions": [
            {
                "job_id": 7,
                "op_id": 1,
                "machine_id": 1,
                "start_time": 12,
                "expected_end": 14,
            }
        ],
        "transfer_requests": [],
        "stats": {
            "makespan": 4,
            "status": "HEURISTIC",
            "wall_time": 0.01,
            "solver_progress_trace": _trace(),
        },
        "execution_ready": True,
    }


class FakeClock:
    def __init__(self):
        self.now_ns = 1_000_000_000

    def __call__(self):
        return self.now_ns

    def sleep(self, seconds):
        self.now_ns += int(float(seconds) * 1_000_000_000)


class FakeGateway:
    def __init__(self, *, mode, **kwargs):
        self.mode = mode
        self.service_url = kwargs["service_url"]
        self.config = deepcopy(kwargs["config"])
        self.timeout = kwargs["timeout"]
        self.budget_ms = kwargs["budget_ms"]
        self.cancellation_grace_ms = kwargs[
            "cancellation_grace_ms"
        ]
        self.cancel_ack_timeout_ms = kwargs[
            "cancel_ack_timeout_ms"
        ]
        self.request_id_prefix = kwargs["request_id_prefix"]
        self.request_audits = []
        self._active = set()
        self._stopped = False
        self._cancelled = False
        self._audit_recorded = False

    def active_request_ids(self):
        return tuple(sorted(self._active))

    def begin_solve(self, _problem, warm_start_bundle=None):
        self.warm_start_bundle = warm_start_bundle
        request_id = f"{self.request_id_prefix}-request"
        self._active.add(request_id)
        return request_id

    def observe_request(self, request_id):
        if self.mode == "completed":
            return {
                "status": "completed",
                "request_id": request_id,
                "artifact": _artifact(),
            }
        if self.mode == "no_incumbent":
            progress = {
                "schema_version": "skyengine.fjsp-live-progress.v1",
                "request_id": request_id,
                "status": "running",
                "event_count": 0,
                "latest_event": None,
            }
        else:
            progress = {
                "schema_version": "skyengine.fjsp-live-progress.v1",
                "request_id": request_id,
                "status": "running",
                "event_count": 1,
                "latest_event": deepcopy(_trace()["events"][0]),
            }
        return {
            "status": "running",
            "request_id": request_id,
            "progress": progress,
        }

    def await_request(self, request_id, timeout_ms=None):
        if (
            self.mode == "no_incumbent"
            and not self._cancelled
            and timeout_ms == 0
        ):
            return None
        if (
            self.mode == "running"
            and not self._stopped
            and timeout_ms == 0
        ):
            return None
        self._active.discard(request_id)
        if self._cancelled:
            return None
        if not self._audit_recorded:
            self.request_audits.append(
                {
                    "request_id": request_id,
                    "deadline_audit": {
                        "status": "completed",
                        "cooperative_stop_reason": (
                            "budget_reallocation"
                            if self._stopped
                            else None
                        ),
                    },
                }
            )
            self._audit_recorded = True
        return _artifact()

    def forget_request(self, request_id):
        if request_id in self._active:
            raise RuntimeError("cannot forget active request")

    def request_stop(self, request_id, reason="controller_stop"):
        self._stopped = True
        return {
            "status": "stop_requested",
            "request_id": request_id,
            "reason": reason,
        }

    def cancel_request(self, request_id, reason="client_cancel"):
        self._cancelled = True
        self._active.discard(request_id)
        return {
            "status": "cancelled",
            "request_id": request_id,
            "reason": reason,
        }

    def cancel_active_requests(self, reason="client_cancel"):
        return [
            {
                "request_id": request_id,
                "result": self.cancel_request(request_id, reason),
            }
            for request_id in list(self._active)
        ]


def _gateway_factory(mode, instances):
    def create(**kwargs):
        gateway = FakeGateway(mode=mode, **kwargs)
        instances.append(gateway)
        return gateway

    return create


def _runner_factory(clock):
    def create(budget, **kwargs):
        return TwoStageInstrumentationRunner(
            budget,
            clock_ns=clock,
            sleeper=clock.sleep,
            **kwargs,
        )

    return create


class FJSPOrchestrationProbeEvaluatorTest(unittest.TestCase):
    def setUp(self):
        self.catalog = SolverCatalog.load_directory(MANIFEST_DIR)
        self.problem = _problem()

    def _evaluator(self, mode, instances, clock):
        return FJSPOrchestrationProbeEvaluator(
            catalog=self.catalog,
            problem=self.problem,
            snapshot_hash=_digest("snapshot"),
            scope_hash=_digest("scope"),
            experiment_id="probe-fixture",
            cluster_id="maze/fixture",
            gateway_factory=_gateway_factory(mode, instances),
            runner_factory=_runner_factory(clock),
        )

    def test_normal_completion_returns_certified_probe(self):
        instances = []
        clock = FakeClock()
        evaluator = self._evaluator(
            "completed",
            instances,
            clock,
        )
        option = self.catalog.create_option(
            "fjsp.cp_sat",
            budget_ms=2000,
        )

        result = evaluator(option, 2000, 1234, 0)

        self.assertEqual(result.status, "completed")
        self.assertTrue(result.feasible)
        self.assertEqual(result.objective_value, 4)
        self.assertAlmostEqual(result.improvement_rate, 1 / 3)
        self.assertEqual(instances[0].config["seed"], 1234)
        self.assertEqual(instances[0].config["time_limit"], 2.0)
        self.assertEqual(instances[0].active_request_ids(), ())
        instrumentation = result.metadata["instrumentation"]
        self.assertTrue(instrumentation["commit_ready"])
        self.assertEqual(
            instrumentation["status"],
            "completed",
        )

    def test_running_solver_is_cooperatively_stopped_at_guard(self):
        instances = []
        clock = FakeClock()
        evaluator = self._evaluator("running", instances, clock)
        option = self.catalog.create_option(
            "fjsp.de",
            budget_ms=1000,
        )

        result = evaluator(option, 1000, 22, 1)

        self.assertEqual(result.status, "completed")
        self.assertTrue(result.feasible)
        self.assertTrue(instances[0]._stopped)
        self.assertEqual(instances[0].active_request_ids(), ())
        summaries = result.metadata["instrumentation"][
            "budget_audit"
        ]["live_stage_summaries"]
        self.assertEqual(
            summaries[0]["status"],
            "cooperative_stop",
        )
        self.assertTrue(
            summaries[0]["cooperative_stop_requested"]
        )

    def test_no_incumbent_is_algorithmic_failure_and_cleans_up(self):
        instances = []
        clock = FakeClock()
        evaluator = self._evaluator(
            "no_incumbent",
            instances,
            clock,
        )
        option = self.catalog.create_option(
            "fjsp.pso",
            budget_ms=1000,
        )

        result = evaluator(option, 1000, 33, 2)

        self.assertEqual(result.status, "solver_failure")
        self.assertFalse(result.feasible)
        self.assertTrue(instances[0]._cancelled)
        self.assertEqual(instances[0].active_request_ids(), ())
        self.assertIn(
            "no_incumbent_at_guard",
            result.metadata["instrumentation"]["status"],
        )

    def test_budget_below_manifest_range_is_rejected(self):
        evaluator = self._evaluator(
            "completed",
            [],
            FakeClock(),
        )
        option = self.catalog.create_option(
            "fjsp.de",
            budget_ms=1000,
        )

        with self.assertRaisesRegex(ValueError, "must be within"):
            evaluator(option, 100, 1, 0)

    def test_probe_cannot_exceed_option_budget(self):
        evaluator = self._evaluator(
            "completed",
            [],
            FakeClock(),
        )
        option = self.catalog.create_option(
            "fjsp.de",
            budget_ms=1000,
        )

        with self.assertRaisesRegex(
            ValueError,
            "cannot exceed",
        ):
            evaluator(option, 2000, 1, 0)


if __name__ == "__main__":
    unittest.main()
