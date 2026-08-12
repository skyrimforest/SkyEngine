from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiment.skycausal.portfolio_sampling import OptionProbeResult
from experiment.skycausal.run_fjsp_probe_calibration import (
    DEFAULT_CATALOG_DIR,
    DEFAULT_PROTOCOL,
    REPO_ROOT,
    _load_protocol_and_catalog,
    _preflight_seed,
    estimate_workload,
    evaluate_preflight_gate,
    main,
    run_historical_preflight,
)


class FakeEvaluator:
    calls = []

    def __init__(self, **kwargs):
        self.catalog = kwargs["catalog"]

    def __call__(
        self,
        option,
        probe_budget_ms,
        planning_seed,
        probe_index,
    ):
        self.calls.append(
            {
                "solver_id": option.solver_id,
                "probe_budget_ms": probe_budget_ms,
                "planning_seed": planning_seed,
                "probe_index": probe_index,
            }
        )
        return OptionProbeResult(
            status="completed",
            feasible=True,
            elapsed_ms=100.0,
            objective_value=10.0,
            metadata={
                "feasibility_certificate": {"passed": True},
                "instrumentation": {
                    "budget_audit": {
                        "deadline_overrun": False,
                    }
                },
            },
        )


def _healthy(_service_url):
    return {
        "status": "ok",
        "active_request_count": 0,
        "active_request_ids": [],
        "passed": True,
    }


class FJSPProbeCalibrationProtocolTest(unittest.TestCase):
    def setUp(self):
        self.protocol, self.protocol_hash, self.catalog = (
            _load_protocol_and_catalog(
                DEFAULT_PROTOCOL,
                DEFAULT_CATALOG_DIR,
            )
        )

    def test_protocol_is_preflight_only(self):
        authorization = self.protocol["authorization"]

        self.assertTrue(authorization["historical_preflight"])
        self.assertFalse(
            authorization["capture_calibration_cohort"]
        )
        self.assertFalse(authorization["execute_calibration"])
        self.assertFalse(authorization["quality_claim"])
        self.assertEqual(
            self.catalog.catalog_hash,
            self.protocol["catalog"]["catalog_hash"],
        )

    def test_workload_is_deterministic(self):
        workload = estimate_workload(self.protocol)

        self.assertEqual(
            workload["historical_preflight_requests"],
            9,
        )
        self.assertEqual(
            workload["maximum_calibration_requests"],
            720,
        )
        self.assertAlmostEqual(
            workload["maximum_solver_service_hours"],
            0.44,
        )
        self.assertFalse(
            workload["calibration_execution_authorized"]
        )

    def test_preflight_seed_mapping_is_unique(self):
        preflight = self.protocol["historical_preflight"]
        seeds = [
            _preflight_seed(preflight, solver_id, repetition)
            for repetition in range(
                preflight["repetitions_per_solver"]
            )
            for solver_id in preflight["solver_order"]
        ]

        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertEqual(len(seeds), 9)

    def test_calibration_seed_does_not_depend_on_solver(self):
        formula = self.protocol["seeds"]["formula"]
        policy = self.protocol["calibration_design"][
            "planning_seed_policy"
        ]

        self.assertNotIn("solver_code", formula)
        self.assertEqual(
            policy,
            "paired_by_state_and_replicate_across_solver_and_budget",
        )

    def test_authorization_tampering_is_rejected(self):
        record = deepcopy(self.protocol)
        record["authorization"][
            "capture_calibration_cohort"
        ] = True
        with TemporaryDirectory() as directory:
            path = Path(directory) / "protocol.json"
            path.write_text(
                json.dumps(record),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "must remain false",
            ):
                _load_protocol_and_catalog(
                    path,
                    DEFAULT_CATALOG_DIR,
                )

    def test_capture_cli_is_blocked(self):
        with self.assertRaisesRegex(RuntimeError, "blocked"):
            main(
                [
                    "--protocol",
                    str(DEFAULT_PROTOCOL),
                    "--catalog-dir",
                    str(DEFAULT_CATALOG_DIR),
                    "--capture-only",
                ]
            )


class FJSPProbePreflightGateTest(unittest.TestCase):
    def setUp(self):
        self.protocol, self.protocol_hash, self.catalog = (
            _load_protocol_and_catalog(
                DEFAULT_PROTOCOL,
                DEFAULT_CATALOG_DIR,
            )
        )

    def _passing_records(self):
        count = self.protocol["historical_preflight"][
            "requirements"
        ]["record_count"]
        return [
            {
                "status": "completed",
                "feasible": True,
                "deadline_overrun": False,
                "schedule_audit_passed": True,
                "orphan_request_count": 0,
                "health_passed": True,
                "passed": True,
            }
            for _ in range(count)
        ]

    def test_gate_requires_complete_zero_failure_matrix(self):
        gate = evaluate_preflight_gate(
            self._passing_records(),
            self.protocol["historical_preflight"],
        )

        self.assertTrue(gate["passed"])
        self.assertTrue(all(gate["checks"].values()))

    def test_gate_rejects_deadline_overrun(self):
        records = self._passing_records()
        records[0]["deadline_overrun"] = True
        records[0]["passed"] = False

        gate = evaluate_preflight_gate(
            records,
            self.protocol["historical_preflight"],
        )

        self.assertFalse(gate["passed"])
        self.assertEqual(gate["deadline_overrun_count"], 1)

    def test_runner_writes_signed_resumable_artifact(self):
        FakeEvaluator.calls = []
        preflight = self.protocol["historical_preflight"]
        fixture_path = (
            REPO_ROOT / preflight["fixture"]["relative_path"]
        ).resolve()
        endpoints = {
            solver_id: f"http://{solver_id}:8002"
            for solver_id in preflight["solver_order"]
        }
        images = {
            entry["solver_id"]: entry["image_digest"]
            for entry in self.protocol["catalog"]["solvers"]
        }
        with TemporaryDirectory() as directory:
            output_dir = Path(directory) / "artifact"
            summary = run_historical_preflight(
                protocol_path=DEFAULT_PROTOCOL,
                protocol=self.protocol,
                protocol_sha256=self.protocol_hash,
                base_catalog=self.catalog,
                residual_problem_path=fixture_path,
                output_dir=output_dir,
                endpoints=endpoints,
                image_digests=images,
                resume=False,
                evaluator_factory=FakeEvaluator,
                health_check=_healthy,
            )

            self.assertTrue(summary["gate"]["passed"])
            self.assertEqual(len(FakeEvaluator.calls), 9)
            self.assertTrue(
                (output_dir / "manifest.start.json").is_file()
            )
            self.assertTrue((output_dir / "manifest.json").is_file())
            self.assertTrue((output_dir / "summary.json").is_file())
            self.assertTrue((output_dir / "checksums.json").is_file())
            self.assertEqual(
                len(list((output_dir / "records").glob("*.json"))),
                9,
            )

            resumed = run_historical_preflight(
                protocol_path=DEFAULT_PROTOCOL,
                protocol=self.protocol,
                protocol_sha256=self.protocol_hash,
                base_catalog=self.catalog,
                residual_problem_path=fixture_path,
                output_dir=output_dir,
                endpoints=endpoints,
                image_digests=images,
                resume=True,
                evaluator_factory=lambda **_kwargs: self.fail(
                    "completed resume must not create evaluator"
                ),
                health_check=_healthy,
            )
            self.assertEqual(
                resumed["summary_hash"],
                summary["summary_hash"],
            )

    def test_resume_rejects_tampered_record(self):
        FakeEvaluator.calls = []
        preflight = self.protocol["historical_preflight"]
        fixture_path = (
            REPO_ROOT / preflight["fixture"]["relative_path"]
        ).resolve()
        endpoints = {
            solver_id: f"http://{solver_id}:8002"
            for solver_id in preflight["solver_order"]
        }
        images = {
            entry["solver_id"]: entry["image_digest"]
            for entry in self.protocol["catalog"]["solvers"]
        }
        with TemporaryDirectory() as directory:
            output_dir = Path(directory) / "artifact"
            run_historical_preflight(
                protocol_path=DEFAULT_PROTOCOL,
                protocol=self.protocol,
                protocol_sha256=self.protocol_hash,
                base_catalog=self.catalog,
                residual_problem_path=fixture_path,
                output_dir=output_dir,
                endpoints=endpoints,
                image_digests=images,
                resume=False,
                evaluator_factory=FakeEvaluator,
                health_check=_healthy,
            )
            record_path = next(
                (output_dir / "records").glob("*.json")
            )
            record = json.loads(
                record_path.read_text(encoding="utf-8")
            )
            record["objective_value"] = 999
            record_path.write_text(
                json.dumps(record),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "checksum mismatch",
            ):
                run_historical_preflight(
                    protocol_path=DEFAULT_PROTOCOL,
                    protocol=self.protocol,
                    protocol_sha256=self.protocol_hash,
                    base_catalog=self.catalog,
                    residual_problem_path=fixture_path,
                    output_dir=output_dir,
                    endpoints=endpoints,
                    image_digests=images,
                    resume=True,
                    evaluator_factory=FakeEvaluator,
                    health_check=_healthy,
                )


if __name__ == "__main__":
    unittest.main()
