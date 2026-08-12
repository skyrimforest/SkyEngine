import hashlib
import time
import unittest
from copy import deepcopy

from experiment.skycausal.fjsp_orchestration_adapter import (
    StatelessFJSPOrchestrationAdapter,
)
from experiment.skycausal.solver_trajectory import SolverTrajectoryLog
from experiment.skycausal.two_stage_instrumentation import (
    LiveCutoffPolicy,
    OrchestrationBudget,
    TwoStageInstrumentationRunner,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
)


def _digest(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _problem():
    return ResidualFJSPProblem(
        current_time=10.0,
        jobs=[
            {
                "job_id": 0,
                "release": 0.0,
                "operations": [
                    {
                        "operation": "0:0",
                        "op_id": 0,
                        "predecessor": None,
                        "status": "PENDING",
                        "commitment": "none",
                        "assigned_machine": None,
                        "alternatives": [
                            {
                                "machine_id": 0,
                                "processing_time": 2,
                            }
                        ],
                    }
                ],
            }
        ],
        machines=[
            {
                "machine_id": 0,
                "location": [0, 0],
                "available_at": 10.0,
                "current_operation": None,
            }
        ],
        transports=[],
        frozen_operations=[],
        reschedulable_operations=["0:0"],
    )


def _artifact(objective=2):
    return {
        "machine_actions": [
            {
                "job_id": 0,
                "op_id": 0,
                "machine_id": 0,
                "start_time": 10,
                "expected_end": 12,
            }
        ],
        "transfer_requests": [],
        "stats": {
            "makespan": objective,
            "status": "FEASIBLE",
            "wall_time": 0.001,
            "solver_progress_trace": {
                "schema_version": (
                    "skyengine.fjsp-solver-progress-trace.v1"
                ),
                "objective_name": "makespan",
                "objective_sense": "minimize",
                "time_origin": "fixture_optimizer_start",
                "sampling": "fixture",
                "events": [
                    {
                        "event_index": 0,
                        "event_type": "initial",
                        "elapsed_ms": 0.1,
                        "incumbent_objective": float(objective),
                        "best_bound": None,
                        "work": {},
                    },
                    {
                        "event_index": 1,
                        "event_type": "final",
                        "elapsed_ms": 0.2,
                        "incumbent_objective": float(objective),
                        "best_bound": None,
                        "work": {"termination": "completed"},
                    },
                ],
            },
        },
        "execution_ready": True,
    }


class FakeGateway:
    def __init__(
        self,
        *,
        objective=2,
        delay_seconds=0,
        cleanup_fails=False,
    ):
        self.service_url = "http://fixture-fjsp:8002"
        self.config = {"time_limit": 1, "seed": 7}
        self.budget_ms = 1000
        self.cancel_ack_timeout_ms = 50
        self.request_audits = []
        self.last_warm_start_bundle = None
        self.objective = objective
        self.delay_seconds = delay_seconds
        self.cleanup_fails = cleanup_fails
        self._active = set()

    def solve(self, problem, warm_start_bundle=None):
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        if self.cleanup_fails:
            self._active.add("orphan")
        self.last_warm_start_bundle = warm_start_bundle
        self.request_audits.append(
            {
                "request_id": f"request-{len(self.request_audits)}",
                "deadline_audit": {"status": "completed"},
            }
        )
        return _artifact(self.objective)

    def active_request_ids(self):
        return tuple(sorted(self._active))

    def cancel_active_requests(self, reason="client_cancel"):
        cancelled = [
            {
                "request_id": request_id,
                "result": {"status": "cancelled", "reason": reason},
            }
            for request_id in sorted(self._active)
        ]
        if not self.cleanup_fails:
            self._active.clear()
        return cancelled


class FakeClock:
    def __init__(self):
        self.now_ns = 0

    def __call__(self):
        return self.now_ns

    def sleep(self, seconds):
        self.now_ns += int(float(seconds) * 1_000_000_000)

    def advance_ms(self, milliseconds):
        self.now_ns += int(milliseconds) * 1_000_000


class LiveFakeGateway:
    def __init__(
        self,
        *,
        clock,
        incumbent_after_polls=2,
        complete_after_polls=None,
        finalization_delay_ms=5,
        objective=2,
    ):
        self.service_url = "http://fixture-live-fjsp:8002"
        self.config = {"time_limit": 1, "seed": 7}
        self.budget_ms = 1000
        self.cancel_ack_timeout_ms = 50
        self.request_audits = []
        self.last_warm_start_bundle = None
        self.clock = clock
        self.incumbent_after_polls = incumbent_after_polls
        self.complete_after_polls = complete_after_polls
        self.finalization_delay_ms = finalization_delay_ms
        self.objective = objective
        self._active = set()
        self._handles = {}
        self._request_counter = 0

    def _live_artifact(self):
        artifact = _artifact(objective=self.objective)
        return artifact

    def begin_solve(self, problem, warm_start_bundle=None):
        request_id = f"live-request-{self._request_counter}"
        self._request_counter += 1
        self.last_warm_start_bundle = warm_start_bundle
        self._active.add(request_id)
        self._handles[request_id] = {
            "artifact": self._live_artifact(),
            "polls": 0,
            "done": False,
            "cancelled": False,
            "stop_requested": False,
            "audit_written": False,
        }
        return request_id

    def _finish(self, request_id):
        handle = self._handles[request_id]
        handle["done"] = True
        self._active.discard(request_id)
        if not handle["audit_written"]:
            self.request_audits.append(
                {
                    "request_id": request_id,
                    "deadline_audit": {
                        "status": "completed",
                        "termination_signal": None,
                    },
                }
            )
            handle["audit_written"] = True
        return deepcopy(handle["artifact"])

    def observe_request(self, request_id):
        handle = self._handles[request_id]
        if handle["done"]:
            return {
                "status": "completed",
                "request_id": request_id,
                "artifact": deepcopy(handle["artifact"]),
            }
        handle["polls"] += 1
        if (
            self.complete_after_polls is not None
            and handle["polls"] >= self.complete_after_polls
        ):
            artifact = self._finish(request_id)
            return {
                "status": "completed",
                "request_id": request_id,
                "artifact": artifact,
            }
        progress = {
            "schema_version": "skyengine.fjsp-live-progress.v1",
            "request_id": request_id,
            "status": "starting",
            "event_count": 0,
            "latest_event": None,
        }
        if handle["polls"] >= self.incumbent_after_polls:
            progress.update(
                {
                    "status": "running",
                    "event_count": 1,
                    "latest_event": deepcopy(
                        handle["artifact"]["stats"][
                            "solver_progress_trace"
                        ]["events"][0]
                    ),
                }
            )
        return {
            "status": "running",
            "request_id": request_id,
            "progress": progress,
        }

    def await_request(self, request_id, timeout_ms=None):
        handle = self._handles[request_id]
        if handle["done"]:
            return deepcopy(handle["artifact"])
        if handle["cancelled"]:
            return self._finish(request_id)
        if handle["stop_requested"]:
            timeout_ms = int(timeout_ms or 0)
            if self.finalization_delay_ms <= timeout_ms:
                self.clock.advance_ms(self.finalization_delay_ms)
                return self._finish(request_id)
            self.clock.advance_ms(timeout_ms)
            return None
        return None

    def request_stop(self, request_id, reason="controller_stop"):
        handle = self._handles[request_id]
        if handle["done"]:
            return {
                "status": "not_active",
                "request_id": request_id,
            }
        handle["stop_requested"] = True
        return {
            "status": "stop_requested",
            "request_id": request_id,
            "reason": reason,
        }

    def cancel_request(self, request_id, reason="client_cancel"):
        handle = self._handles[request_id]
        handle["cancelled"] = True
        handle["done"] = True
        self._active.discard(request_id)
        return {
            "status": "cancelled",
            "request_id": request_id,
            "reason": reason,
        }

    def forget_request(self, request_id):
        if not self._handles[request_id]["done"]:
            raise RuntimeError("cannot forget active request")
        del self._handles[request_id]

    def active_request_ids(self):
        return tuple(sorted(self._active))

    def cancel_active_requests(self, reason="client_cancel"):
        return [
            {
                "request_id": request_id,
                "result": self.cancel_request(request_id, reason),
            }
            for request_id in tuple(sorted(self._active))
        ]


def _adapter(
    solver_id,
    *,
    warm=False,
    objective=2,
    delay=0,
    cleanup_fails=False,
    require_trace=False,
):
    return StatelessFJSPOrchestrationAdapter(
        solver_id=solver_id,
        solver_version="fixture-v1",
        algorithm=solver_id,
        gateway=FakeGateway(
            objective=objective,
            delay_seconds=delay,
            cleanup_fails=cleanup_fails,
        ),
        supports_warm_start=warm,
        require_solver_progress_trace=require_trace,
    )


def _live_adapter(
    solver_id,
    *,
    clock,
    warm=False,
    incumbent_after_polls=2,
    complete_after_polls=None,
    finalization_delay_ms=5,
    objective=2,
):
    return StatelessFJSPOrchestrationAdapter(
        solver_id=solver_id,
        solver_version="fixture-live-v1",
        algorithm=solver_id,
        gateway=LiveFakeGateway(
            clock=clock,
            incumbent_after_polls=incumbent_after_polls,
            complete_after_polls=complete_after_polls,
            finalization_delay_ms=finalization_delay_ms,
            objective=objective,
        ),
        supports_warm_start=warm,
        require_solver_progress_trace=True,
        supports_live_observe=True,
        supports_cooperative_stop=True,
    )


def _context():
    return {
        "snapshot_hash": _digest("snapshot"),
        "scope_hash": _digest("scope"),
    }


def _runner(total=1000, reserve=100, stage1=300):
    return TwoStageInstrumentationRunner(
        OrchestrationBudget(
            total_wall_ms=total,
            commit_reserve_ms=reserve,
            stage1_budget_ms=stage1,
        )
    )


def _live_runner(clock, total=150, reserve=50, stage1=50):
    return TwoStageInstrumentationRunner(
        OrchestrationBudget(
            total_wall_ms=total,
            commit_reserve_ms=reserve,
            stage1_budget_ms=stage1,
        ),
        clock_ns=clock,
        sleeper=clock.sleep,
        live_cutoff_policy=LiveCutoffPolicy(
            cooperative_finalize_reserve_ms=20,
            poll_interval_ms=10,
        ),
    )


class OrchestrationBudgetTest(unittest.TestCase):
    def test_commit_reserve_must_leave_selection_budget(self):
        with self.assertRaisesRegex(ValueError, "commit reserve"):
            OrchestrationBudget(
                total_wall_ms=100,
                commit_reserve_ms=100,
                stage1_budget_ms=1,
            )

    def test_stage1_cannot_borrow_commit_reserve(self):
        with self.assertRaisesRegex(ValueError, "stage1 budget"):
            OrchestrationBudget(
                total_wall_ms=100,
                commit_reserve_ms=20,
                stage1_budget_ms=81,
            )

    def test_live_poll_interval_cannot_exceed_finalize_reserve(self):
        with self.assertRaisesRegex(
            ValueError,
            "poll interval",
        ):
            LiveCutoffPolicy(
                cooperative_finalize_reserve_ms=10,
                poll_interval_ms=11,
            )


class TwoStageInstrumentationRunnerTest(unittest.TestCase):
    def test_single_stage_records_complete_trajectory(self):
        result = _runner().run_single(
            adapter=_adapter(
                "cp_sat",
                warm=True,
                require_trace=True,
            ),
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="instrumentation",
            cluster_id="maze/300",
            alternative_id="cp-sat-full",
        )

        self.assertEqual(result.status, "completed")
        self.assertTrue(result.commit_ready)
        self.assertEqual(
            [event.event_type for event in result.trajectory.events],
            ["start", "run", "observe", "export", "cleanup", "audit"],
        )
        self.assertFalse(result.budget_audit["deadline_overrun"])
        observe = next(
            event
            for event in result.trajectory.events
            if event.event_type == "observe"
        )
        self.assertTrue(
            observe.progress[
                "solver_progress_trace_audit"
            ]["passed"]
        )
        self.assertEqual(
            result.budget_audit["selection_budget_ms"],
            900,
        )
        restored = SolverTrajectoryLog.from_dict(
            result.trajectory.to_dict()
        )
        self.assertEqual(
            restored.to_dict(),
            result.trajectory.to_dict(),
        )
        self.assertEqual(len(result.to_dict()["result_hash"]), 64)

    def test_warm_switch_imports_source_bundle(self):
        source = _adapter("de", objective=4)
        target = _adapter("cp_sat", warm=True, objective=3)

        result = _runner().run_switch(
            source=source,
            target=target,
            warm=True,
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="instrumentation",
            cluster_id="maze/300",
            alternative_id="de-to-cp-warm",
        )

        self.assertEqual(result.status, "completed")
        self.assertTrue(result.commit_ready)
        self.assertEqual(result.transition_mode, "warm_switch")
        self.assertIsNotNone(target.gateway.last_warm_start_bundle)
        self.assertIn(
            "import",
            [event.event_type for event in result.trajectory.events],
        )
        self.assertGreater(
            result.budget_audit["admitted_stage2_ms"],
            0,
        )
        self.assertEqual(result.final_bundle.objective_value, 3)

    def test_cold_switch_does_not_expose_source_bundle_to_target(self):
        source = _adapter("de", objective=4)
        target = _adapter("cp_sat", warm=True, objective=3)

        result = _runner().run_switch(
            source=source,
            target=target,
            warm=False,
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="instrumentation",
            cluster_id="maze/300",
            alternative_id="de-to-cp-cold",
        )

        self.assertEqual(result.status, "completed")
        self.assertTrue(result.commit_ready)
        self.assertIsNone(target.gateway.last_warm_start_bundle)
        self.assertNotIn(
            "import",
            [event.event_type for event in result.trajectory.events],
        )

    def test_switch_retains_better_certified_source_incumbent(self):
        result = _runner().run_switch(
            source=_adapter("de", objective=2),
            target=_adapter("cp_sat", warm=True, objective=7),
            warm=False,
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="instrumentation",
            cluster_id="maze/300",
            alternative_id="de-to-cp-source-retained",
        )

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_bundle.objective_value, 2)
        selected = next(
            event
            for event in result.trajectory.events
            if event.event_type == "select_incumbent"
        )
        self.assertTrue(selected.transition["source_retained"])
        self.assertEqual(
            selected.transition["selected_producer"],
            "de",
        )

    def test_warm_switch_rejects_target_without_import_capability(self):
        result = _runner().run_switch(
            source=_adapter("de"),
            target=_adapter("pso", warm=False),
            warm=True,
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="instrumentation",
            cluster_id="maze/300",
            alternative_id="de-to-pso-warm",
        )

        self.assertEqual(result.status, "warm_import_failed")
        self.assertFalse(result.commit_ready)
        self.assertEqual(
            result.failure["operation_status"],
            "unsupported",
        )
        self.assertEqual(
            [event.event_type for event in result.trajectory.events][-2:],
            ["failure_cleanup", "failure_audit"],
        )

    def test_cleanup_failure_blocks_commit(self):
        result = _runner().run_single(
            adapter=_adapter("cp_sat", cleanup_fails=True),
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="instrumentation",
            cluster_id="maze/300",
            alternative_id="cp-sat-unclean",
        )

        self.assertEqual(result.status, "certification_failed")
        self.assertFalse(result.commit_ready)
        self.assertIsNone(result.final_bundle)

    def test_stage_a_overrun_cannot_consume_commit_reserve(self):
        result = _runner(
            total=20,
            reserve=10,
            stage1=10,
        ).run_switch(
            source=_adapter("de", delay=0.02),
            target=_adapter("cp_sat", warm=True),
            warm=True,
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="instrumentation",
            cluster_id="maze/300",
            alternative_id="de-to-cp-overrun",
        )

        self.assertFalse(result.commit_ready)
        self.assertTrue(result.budget_audit["deadline_overrun"])
        self.assertEqual(
            result.status,
            "stage_b_admission_rejected",
        )
        self.assertEqual(
            result.budget_audit["commit_reserve_ms"],
            10,
        )


class LiveCutoffInstrumentationRunnerTest(unittest.TestCase):
    def test_warm_switch_stops_both_stages_cooperatively(self):
        clock = FakeClock()
        source = _live_adapter("de", clock=clock)
        target = _live_adapter(
            "cp_sat",
            clock=clock,
            warm=True,
        )

        result = _live_runner(clock).run_live_switch(
            source=source,
            target=target,
            warm=True,
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="live-instrumentation",
            cluster_id="maze/400",
            alternative_id="de-to-cp-warm",
        )

        self.assertEqual(result.status, "completed")
        self.assertTrue(result.commit_ready)
        self.assertIsNotNone(
            target.gateway.last_warm_start_bundle
        )
        summaries = result.budget_audit["live_stage_summaries"]
        self.assertEqual(
            [item["status"] for item in summaries],
            ["cooperative_stop", "cooperative_stop"],
        )
        self.assertTrue(
            all(
                item["cooperative_stop_requested"]
                for item in summaries
            )
        )
        self.assertTrue(
            all(
                item["finalization_wall_ms"] <= 20
                for item in summaries
            )
        )
        self.assertTrue(
            all(
                item["omitted_observe_audit_count"] > 0
                for item in summaries
            )
        )
        stop_events = [
            event
            for event in result.trajectory.events
            if event.event_type == "request_stop"
        ]
        self.assertEqual(len(stop_events), 2)
        self.assertTrue(
            all(
                event.timestamp_monotonic_ns
                <= event.transition["stop_guard_monotonic_ns"]
                for event in stop_events
            )
        )
        self.assertFalse(result.budget_audit["deadline_overrun"])
        self.assertEqual(source.gateway.active_request_ids(), ())
        self.assertEqual(target.gateway.active_request_ids(), ())

    def test_cold_switch_never_imports_source_bundle(self):
        clock = FakeClock()
        source = _live_adapter("pso", clock=clock)
        target = _live_adapter(
            "cp_sat",
            clock=clock,
            warm=True,
        )

        result = _live_runner(clock).run_live_switch(
            source=source,
            target=target,
            warm=False,
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="live-instrumentation",
            cluster_id="maze/400",
            alternative_id="pso-to-cp-cold",
        )

        self.assertEqual(result.status, "completed")
        self.assertIsNone(target.gateway.last_warm_start_bundle)
        self.assertNotIn(
            "import",
            [event.event_type for event in result.trajectory.events],
        )

    def test_live_switch_retains_better_source_incumbent(self):
        clock = FakeClock()
        source = _live_adapter(
            "de",
            clock=clock,
            objective=2,
        )
        target = _live_adapter(
            "cp_sat",
            clock=clock,
            warm=True,
            objective=7,
        )

        result = _live_runner(clock).run_live_switch(
            source=source,
            target=target,
            warm=True,
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="live-instrumentation",
            cluster_id="maze/400",
            alternative_id="de-to-cp-source-retained",
        )

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_bundle.objective_value, 2)
        selected = next(
            event
            for event in result.trajectory.events
            if event.event_type == "select_incumbent"
        )
        self.assertTrue(selected.transition["source_retained"])

    def test_early_normal_completion_is_not_stopped(self):
        clock = FakeClock()
        adapter = _live_adapter(
            "cp_sat",
            clock=clock,
            complete_after_polls=2,
        )

        result = _live_runner(clock).run_live_single(
            adapter=adapter,
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="live-instrumentation",
            cluster_id="maze/400",
            alternative_id="cp-full",
        )

        self.assertEqual(result.status, "completed")
        summary = result.budget_audit["live_stage_summaries"][0]
        self.assertEqual(summary["status"], "normal_completion")
        self.assertFalse(summary["cooperative_stop_requested"])
        self.assertNotIn(
            "request_stop",
            [event.event_type for event in result.trajectory.events],
        )

    def test_no_incumbent_at_guard_is_algorithmic_capped_failure(self):
        clock = FakeClock()
        source = _live_adapter(
            "de",
            clock=clock,
            incumbent_after_polls=100,
        )
        target = _live_adapter(
            "cp_sat",
            clock=clock,
            warm=True,
        )

        result = _live_runner(clock).run_live_switch(
            source=source,
            target=target,
            warm=True,
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="live-instrumentation",
            cluster_id="maze/400",
            alternative_id="de-to-cp-no-incumbent",
        )

        self.assertEqual(
            result.status,
            "stage_a_no_incumbent_at_guard",
        )
        self.assertFalse(result.commit_ready)
        self.assertEqual(
            result.failure["outcome_class"],
            "algorithmic_failure",
        )
        summary = result.budget_audit["live_stage_summaries"][0]
        self.assertFalse(summary["live_incumbent_seen"])
        self.assertFalse(
            summary["hard_cancel_after_observed_incumbent"]
        )
        self.assertIn(
            "hard_stop",
            [event.event_type for event in result.trajectory.events],
        )
        self.assertEqual(source.gateway.active_request_ids(), ())

    def test_finalization_timeout_is_safety_failure(self):
        clock = FakeClock()
        adapter = _live_adapter(
            "cp_sat",
            clock=clock,
            incumbent_after_polls=1,
            finalization_delay_ms=25,
        )

        result = _live_runner(clock).run_live_single(
            adapter=adapter,
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="live-instrumentation",
            cluster_id="maze/400",
            alternative_id="cp-finalization-timeout",
        )

        self.assertEqual(
            result.status,
            "single_cooperative_finalization_timeout",
        )
        self.assertFalse(result.commit_ready)
        self.assertEqual(
            result.failure["outcome_class"],
            "infrastructure_or_safety_failure",
        )
        summary = result.budget_audit["live_stage_summaries"][0]
        self.assertTrue(summary["live_incumbent_seen"])
        self.assertTrue(
            summary["hard_cancel_after_observed_incumbent"]
        )
        self.assertEqual(adapter.gateway.active_request_ids(), ())

    def test_missing_live_capability_never_falls_back_to_sync_run(self):
        clock = FakeClock()
        adapter = _adapter("de")

        result = _live_runner(clock).run_live_single(
            adapter=adapter,
            problem=_problem().to_dict(),
            budget_context=_context(),
            experiment_id="live-instrumentation",
            cluster_id="maze/400",
            alternative_id="de-without-live-capability",
        )

        self.assertEqual(
            result.status,
            "single_live_capability_missing",
        )
        self.assertFalse(result.commit_ready)
        self.assertEqual(adapter.gateway.request_audits, [])
        summary = result.budget_audit["live_stage_summaries"][0]
        self.assertIn("request_stop", summary["missing_capabilities"])


if __name__ == "__main__":
    unittest.main()
