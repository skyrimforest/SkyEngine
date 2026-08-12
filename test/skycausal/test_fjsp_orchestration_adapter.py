import hashlib
import json
from copy import deepcopy
from pathlib import Path
import unittest

import requests

from experiment.skycausal.fjsp_orchestration_adapter import (
    StatelessFJSPOrchestrationAdapter,
    audit_fjsp_schedule,
    audit_solver_progress_trace,
)
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    OnlineFJSPGateway,
    OnlineFJSPGatewayError,
)
from experiment.skycausal.solver_orchestration_contract import (
    PORTABLE_INCUMBENT_SCHEMA_VERSION,
    SolverCompatibilityMatrix,
    SolverTransferRule,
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
        "stats": {"makespan": 4, "status": "HEURISTIC"},
        "execution_ready": True,
    }


def _progress_stats():
    return {
        "makespan": 4,
        "wall_time": 0.01,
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
                    "elapsed_ms": 1.0,
                    "incumbent_objective": 5.0,
                    "best_bound": None,
                    "work": {"generation": 0},
                },
                {
                    "event_index": 1,
                    "event_type": "improvement",
                    "elapsed_ms": 2.0,
                    "incumbent_objective": 4.0,
                    "best_bound": None,
                    "work": {"generation": 1},
                },
                {
                    "event_index": 2,
                    "event_type": "final",
                    "elapsed_ms": 3.0,
                    "incumbent_objective": 4.0,
                    "best_bound": None,
                    "work": {
                        "generation": 1,
                        "termination": "completed",
                    },
                },
            ],
        },
    }


class FakeGateway:
    def __init__(self):
        self.service_url = "http://fixture-fjsp:8002"
        self.config = {"seed": 7, "time_limit": 1}
        self.budget_ms = 1000
        self.request_audits = []
        self.last_warm_start_bundle = None
        self._active = set()
        self._async_artifacts = {}

    def solve(self, problem, warm_start_bundle=None):
        self.last_warm_start_bundle = warm_start_bundle
        self.request_audits.append(
            {
                "request_id": "fixture-request",
                "deadline_audit": {"status": "completed"},
            }
        )
        return _artifact()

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
        self._active.clear()
        return cancelled

    def begin_solve(self, problem, warm_start_bundle=None):
        request_id = "fixture-live-request"
        artifact = _artifact()
        artifact["stats"] = _progress_stats()
        self._async_artifacts[request_id] = artifact
        self._active.add(request_id)
        self.last_warm_start_bundle = warm_start_bundle
        return request_id

    def observe_request(self, request_id):
        return {
            "status": "running",
            "request_id": request_id,
            "progress": {
                "schema_version": (
                    "skyengine.fjsp-live-progress.v1"
                ),
                "request_id": request_id,
                "status": "running",
                "event_count": 2,
                "latest_event": deepcopy(
                    _progress_stats()[
                        "solver_progress_trace"
                    ]["events"][1]
                ),
            },
        }

    def await_request(self, request_id, timeout_ms=None):
        self._active.discard(request_id)
        return deepcopy(self._async_artifacts[request_id])

    def forget_request(self, request_id):
        self._async_artifacts.pop(request_id, None)

    def cancel_request(self, request_id, reason="client_cancel"):
        self._active.discard(request_id)
        return {
            "status": "cancelled",
            "request_id": request_id,
            "reason": reason,
        }

    def request_stop(self, request_id, reason="controller_stop"):
        return {
            "status": "stop_requested",
            "request_id": request_id,
            "reason": reason,
        }


class _FailedCancelResponse:
    ok = False
    status_code = 500


class _TimeoutAndFailedCancelSession:
    def post(self, url, json, timeout):
        if "/cancel/" in url:
            return _FailedCancelResponse()
        raise requests.Timeout("fixture timeout")


def _adapter(
    solver_id,
    *,
    warm=False,
    require_trace=False,
    live=False,
    cooperative=False,
):
    return StatelessFJSPOrchestrationAdapter(
        solver_id=solver_id,
        solver_version="fixture-v1",
        algorithm=solver_id,
        gateway=FakeGateway(),
        supports_warm_start=warm,
        require_solver_progress_trace=require_trace,
        supports_live_observe=live,
        supports_cooperative_stop=cooperative,
    )


def _budget():
    return {
        "stage_budget_ms": 1000,
        "snapshot_hash": _digest("snapshot"),
        "scope_hash": _digest("scope"),
    }


class FJSPScheduleAuditTest(unittest.TestCase):
    def test_valid_residual_schedule_passes(self):
        audit = audit_fjsp_schedule(_problem(), _artifact())

        self.assertTrue(audit["passed"])
        self.assertEqual(audit["observed_operation_count"], 1)

    def test_invalid_machine_is_rejected(self):
        artifact = _artifact()
        artifact["machine_actions"][0]["machine_id"] = 9

        audit = audit_fjsp_schedule(_problem(), artifact)

        self.assertFalse(audit["passed"])
        self.assertIn("invalid_machine:7:1:9", audit["reasons"])


class SolverProgressTraceAuditTest(unittest.TestCase):
    def test_valid_trace_reports_improvement_summary(self):
        audit = audit_solver_progress_trace(_progress_stats())

        self.assertTrue(audit["passed"])
        self.assertEqual(audit["event_count"], 3)
        self.assertEqual(audit["improvement_count"], 1)
        self.assertEqual(
            audit["last_improvement_elapsed_ms"],
            2.0,
        )
        self.assertEqual(len(audit["trace_hash"]), 64)

    def test_worsening_incumbent_is_rejected(self):
        stats = _progress_stats()
        stats["solver_progress_trace"]["events"][1][
            "incumbent_objective"
        ] = 6.0

        audit = audit_solver_progress_trace(stats)

        self.assertFalse(audit["passed"])
        self.assertIn("incumbent_worsened:1", audit["reasons"])


class StatelessFJSPOrchestrationAdapterTest(unittest.TestCase):
    def test_cooperative_stop_preserves_exportable_incumbent(self):
        adapter = _adapter(
            "de",
            require_trace=True,
            live=True,
            cooperative=True,
        )
        adapter.start(_problem().to_dict(), _budget())
        adapter.start_run(1000)
        adapter.observe()

        stopped = adapter.request_stop("solver_switch")
        completed = adapter.await_run(timeout_ms=100)
        bundle, exported = adapter.export_incumbent()

        self.assertEqual(stopped.status, "completed")
        self.assertTrue(stopped.details["artifact_pending"])
        self.assertEqual(completed.status, "completed")
        self.assertEqual(exported.status, "completed")
        self.assertIsNotNone(bundle)
        self.assertTrue(
            adapter.descriptor.supports("request_stop")
        )

    def test_cooperative_stop_requires_observed_incumbent(self):
        adapter = _adapter(
            "de",
            live=True,
            cooperative=True,
        )
        adapter.start(_problem().to_dict(), _budget())
        adapter.start_run(1000)

        stopped = adapter.request_stop("solver_switch")

        self.assertEqual(stopped.status, "rejected")
        self.assertEqual(
            stopped.details["reason"],
            "no_live_incumbent_observed",
        )
        self.assertEqual(
            adapter.await_run(timeout_ms=100).status,
            "completed",
        )

    def test_live_run_observes_then_collects_certified_artifact(self):
        adapter = _adapter(
            "de",
            require_trace=True,
            live=True,
        )
        adapter.start(_problem().to_dict(), _budget())

        started = adapter.start_run(1000)
        observation, observed = adapter.observe()
        completed = adapter.await_run(timeout_ms=100)
        bundle, exported = adapter.export_incumbent()

        self.assertEqual(started.status, "running")
        self.assertEqual(observed.status, "completed")
        self.assertEqual(
            observation["live_observation"]["status"],
            "running",
        )
        self.assertEqual(completed.status, "completed")
        self.assertTrue(
            completed.details[
                "solver_progress_trace_audit"
            ]["passed"]
        )
        self.assertEqual(exported.status, "completed")
        self.assertIsNotNone(bundle)

    def test_stage_exports_certified_portable_bundle(self):
        adapter = _adapter("de")

        started = adapter.start(_problem().to_dict(), _budget())
        run = adapter.continue_run(1000)
        bundle, exported = adapter.export_incumbent()
        final_audit = adapter.audit()

        self.assertEqual(started.status, "completed")
        self.assertEqual(run.status, "completed")
        self.assertEqual(exported.status, "completed")
        self.assertIsNotNone(bundle)
        self.assertEqual(bundle.feasibility_status, "certified")
        self.assertEqual(bundle.problem_hash, _problem().input_hash)
        self.assertEqual(
            bundle.payload["schedule"],
            _artifact()["machine_actions"],
        )
        self.assertEqual(final_audit.status, "completed")

    def test_de_to_cp_sat_warm_pair_is_compatible(self):
        source = _adapter("de")
        target = _adapter("cp_sat", warm=True)
        rule = SolverTransferRule(
            source_solver="de",
            target_solver="cp_sat",
            transition_mode="warm_switch",
            allowed=True,
            portable_schema_version=(
                PORTABLE_INCUMBENT_SCHEMA_VERSION
            ),
            safe_switch_boundary="no_loaded_transport",
        )
        matrix = SolverCompatibilityMatrix(
            version="fjsp-fixture-v1",
            descriptors=(source.descriptor, target.descriptor),
            rules=(rule,),
        )

        self.assertTrue(
            matrix.evaluate("de", "cp_sat", "warm_switch").allowed
        )

        source.start(_problem().to_dict(), _budget())
        source.continue_run(1000)
        bundle, _audit = source.export_incumbent()
        target.start(_problem().to_dict(), _budget())
        imported = target.import_warm_start(bundle)
        run = target.continue_run(1000)

        self.assertEqual(imported.status, "completed")
        self.assertEqual(run.status, "completed")
        self.assertEqual(
            target.gateway.last_warm_start_bundle["bundle_hash"],
            bundle.bundle_hash,
        )

    def test_scope_mismatch_rejects_warm_start(self):
        source = _adapter("de")
        source.start(_problem().to_dict(), _budget())
        source.continue_run(1000)
        bundle, _audit = source.export_incumbent()

        target = _adapter("cp_sat", warm=True)
        other_budget = {**_budget(), "scope_hash": _digest("other")}
        target.start(_problem().to_dict(), other_budget)
        imported = target.import_warm_start(bundle)

        self.assertEqual(imported.status, "rejected")
        self.assertIn(
            "scope_hash_mismatch",
            imported.details["reasons"],
        )

    def test_native_checkpoint_is_explicitly_unsupported(self):
        adapter = _adapter("de")

        checkpoint, audit = adapter.native_checkpoint()

        self.assertIsNone(checkpoint)
        self.assertFalse(audit.supported)
        self.assertEqual(audit.status, "unsupported")

    def test_single_shot_stage_cannot_run_twice(self):
        adapter = _adapter("de")
        adapter.start(_problem().to_dict(), _budget())
        adapter.continue_run(1000)

        repeated = adapter.continue_run(1000)

        self.assertEqual(repeated.status, "rejected")
        self.assertEqual(
            repeated.details["reason"],
            "single_shot_stage_already_completed",
        )

    def test_stop_cancels_all_active_requests(self):
        adapter = _adapter("de")
        adapter.gateway._active.update({"request-a", "request-b"})

        audit = adapter.stop("client_cancel")

        self.assertEqual(audit.status, "completed")
        self.assertEqual(adapter.gateway.active_request_ids(), ())
        self.assertEqual(len(audit.details["cancellations"]), 2)

    def test_required_progress_trace_rejects_legacy_artifact(self):
        adapter = _adapter("de", require_trace=True)
        adapter.start(_problem().to_dict(), _budget())

        run = adapter.continue_run(1000)

        self.assertEqual(run.status, "failed")
        self.assertEqual(
            run.details["failure_type"],
            "solver_progress_trace_invalid",
        )
        self.assertFalse(
            run.details["trace_audit"]["passed"]
        )


class FJSPGatewayCancellationAuditTest(unittest.TestCase):
    def test_failed_cancel_remains_unresolved_and_blocks_snapshot(self):
        gateway = OnlineFJSPGateway(
            "http://fixture-fjsp",
            config={"time_limit": 1},
            budget_ms=100,
            session=_TimeoutAndFailedCancelSession(),
        )

        with self.assertRaises(OnlineFJSPGatewayError):
            gateway.solve(_problem())

        self.assertEqual(len(gateway.active_request_ids()), 1)
        self.assertEqual(
            len(gateway.diagnostics()["unresolved_request_ids"]),
            1,
        )
        with self.assertRaisesRegex(
            RuntimeError,
            "active or unresolved requests",
        ):
            gateway.get_state()


class SolverCapabilityAuditTest(unittest.TestCase):
    def test_frozen_audit_authorizes_capture_not_pilot_execution(self):
        root = Path(__file__).resolve().parents[2]
        path = (
            root
            / "experiment"
            / "skycausal"
            / "protocols"
            / "fjsp_two_stage_capability_audit_v0.json"
        )
        audit = json.loads(path.read_text())

        self.assertEqual(
            audit["status"],
            "PILOT_INFRASTRUCTURE_FROZEN",
        )
        pairs = {
            (item["source"], item["target"]): item
            for item in audit["candidate_pairs"]
        }
        self.assertEqual(
            pairs[("de", "cp_sat")]["mechanism_status"],
            "cooperative_live_warm_switch_smoke_passed",
        )
        self.assertFalse(
            pairs[("de", "cp_sat")]["allowed_for_pilot"]
        )
        self.assertEqual(
            pairs[("pso", "cp_sat")]["mechanism_status"],
            "cooperative_live_warm_switch_smoke_passed",
        )
        self.assertFalse(
            pairs[("pso", "cp_sat")]["allowed_for_pilot"]
        )
        self.assertFalse(
            audit["mapf_findings"][
                "cross_solver_warm_pair_allowed"
            ]
        )
        self.assertFalse(
            audit["evidence"]["de_to_cp_sat_smoke"][
                "quality_claim_authorized"
            ]
        )
        instrumentation = audit["evidence"][
            "p2_instrumentation_smoke"
        ]
        self.assertEqual(instrumentation["status"], "PASS")
        self.assertFalse(
            instrumentation["budget_selection_claim_authorized"]
        )
        self.assertFalse(
            instrumentation["quality_claim_authorized"]
        )
        trace_smoke = audit["evidence"][
            "strict_solver_progress_trace_smoke"
        ]
        self.assertEqual(trace_smoke["status"], "PASS")
        self.assertFalse(
            trace_smoke["live_switch_decision_authorized"]
        )
        self.assertFalse(
            trace_smoke["budget_selection_claim_authorized"]
        )
        self.assertFalse(trace_smoke["quality_claim_authorized"])
        for solver in ("cp_sat", "de", "pso"):
            self.assertTrue(
                audit["capabilities"]["fjsp"][solver][
                    "live_observe"
                ]
            )
            self.assertTrue(
                audit["capabilities"]["fjsp"][solver][
                    "cooperative_stopped_incumbent_recoverable"
                ]
            )
            self.assertFalse(
                audit["capabilities"]["fjsp"][solver][
                    "hard_cancelled_incumbent_recoverable"
                ]
            )
        live_smoke = audit["evidence"]["live_observation_smoke"]
        self.assertEqual(live_smoke["status"], "PASS_WITH_BLOCKER")
        self.assertTrue(
            live_smoke["live_observation_authorized"]
        )
        self.assertFalse(
            live_smoke["live_switch_decision_authorized"]
        )
        self.assertFalse(live_smoke["quality_claim_authorized"])
        cooperative = audit["evidence"]["cooperative_stop_smoke"]
        self.assertEqual(cooperative["status"], "PASS")
        self.assertTrue(
            cooperative["cooperative_switch_mechanism_authorized"]
        )
        self.assertFalse(
            cooperative["controller_decision_authorized"]
        )
        self.assertFalse(cooperative["quality_claim_authorized"])
        preflight = audit["evidence"]["cooperative_preflight"]
        self.assertEqual(preflight["status"], "PASS")
        self.assertEqual(preflight["record_count"], 150)
        self.assertEqual(preflight["pass_count"], 150)
        self.assertTrue(preflight["preflight_gate_authorized"])
        self.assertFalse(
            preflight["pilot_arm_execution_authorized"]
        )
        self.assertFalse(preflight["quality_claim_authorized"])
        freeze = audit["evidence"]["code_image_freeze"]
        self.assertEqual(freeze["status"], "PASS")
        self.assertEqual(
            freeze["exact_image_validation"]["record_count"],
            150,
        )
        self.assertEqual(
            freeze["exact_image_validation"]["pass_count"],
            150,
        )
        self.assertEqual(
            freeze["exact_image_validation"]["failure_count"],
            0,
        )
        self.assertTrue(
            freeze["exact_image_validation"][
                "manifest_chain_valid"
            ]
        )
        self.assertTrue(
            freeze["pilot_snapshot_capture_authorized"]
        )
        self.assertFalse(
            freeze["pilot_snapshot_capture_performed"]
        )
        self.assertFalse(
            freeze["pilot_arm_execution_authorized"]
        )
        self.assertFalse(
            freeze["confirmation_access_authorized"]
        )
        self.assertFalse(freeze["quality_claim_authorized"])


if __name__ == "__main__":
    unittest.main()
