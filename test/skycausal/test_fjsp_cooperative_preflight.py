import hashlib
import json
import unittest
from pathlib import Path

from experiment.skycausal.run_fjsp_cooperative_preflight import (
    _evaluate_gate,
    _preflight_seed,
    _r7_percentile,
    _signed_payload,
    _validate_signed_payload,
)


def _preflight():
    return {
        "cooperative_stop_repetitions_per_solver": 50,
        "solver_seed_base": 82000000,
        "replicate_stride": 10,
        "solver_codes": {
            "de": 1,
            "pso": 2,
            "cp_sat": 3,
        },
        "requirements": {
            "schedule_audit_failure_count": 0,
            "deadline_overrun_count": 0,
            "orphan_request_count": 0,
            "unresolved_request_count": 0,
            "termination_signal_count": 0,
            "stop_ack_failure_count": 0,
            "finalization_p99_ms_max": 200,
            "finalization_max_ms_max": 250,
        },
    }


def _records():
    return [
        {
            "solver_id": solver_id,
            "repetition": repetition,
            "passed": True,
            "completion_mode": "cooperative_stop",
            "schedule_audit": {"passed": True},
            "deadline_audit": {"status": "completed"},
            "active_request_ids_after": [],
            "unresolved_request_ids_after": [],
            "termination_signal": None,
            "finalization_ms": (
                100.0 + repetition / 10.0
            ),
        }
        for repetition in range(50)
        for solver_id in ("de", "pso", "cp_sat")
    ]


class CooperativePreflightTest(unittest.TestCase):
    def test_r7_percentile_uses_linear_interpolation(self):
        values = [float(value) for value in range(1, 51)]

        self.assertAlmostEqual(
            _r7_percentile(values, 0.99),
            49.51,
        )

    def test_solver_seed_mapping_is_unique(self):
        preflight = _preflight()
        generated = {
            _preflight_seed(preflight, solver_id, repetition)
            for repetition in range(50)
            for solver_id in ("de", "pso", "cp_sat")
        }

        self.assertEqual(len(generated), 150)
        self.assertEqual(
            _preflight_seed(preflight, "de", 0),
            82000001,
        )
        self.assertEqual(
            _preflight_seed(preflight, "cp_sat", 49),
            82000493,
        )

    def test_signed_record_rejects_tampering(self):
        signed = _signed_payload(
            {"schema_version": "fixture", "passed": True},
            "record_hash",
        )
        _validate_signed_payload(signed, "record_hash")
        signed["passed"] = False

        with self.assertRaisesRegex(ValueError, "record_hash"):
            _validate_signed_payload(signed, "record_hash")

    def test_gate_requires_complete_zero_failure_matrix(self):
        gate = _evaluate_gate(_records(), _preflight())

        self.assertTrue(gate["passed"])
        self.assertEqual(gate["observed_records"], 150)
        self.assertTrue(
            all(
                item["passed"]
                for item in gate["by_solver"].values()
            )
        )

    def test_gate_rejects_latency_or_missing_record(self):
        records = _records()
        records[-1]["finalization_ms"] = 300.0
        latency_gate = _evaluate_gate(records, _preflight())
        missing_gate = _evaluate_gate(records[:-1], _preflight())

        self.assertFalse(latency_gate["passed"])
        self.assertFalse(
            latency_gate["by_solver"]["cp_sat"]["passed"]
        )
        self.assertFalse(missing_gate["passed"])

    def test_frozen_result_authorizes_preflight_only(self):
        root = Path(__file__).resolve().parents[2]
        protocol_path = (
            root
            / "experiment"
            / "skycausal"
            / "protocols"
            / "fjsp_two_stage_pilot_v0.json"
        )
        result_path = protocol_path.with_name(
            "fjsp_cooperative_preflight_result_v0.json"
        )
        result = json.loads(result_path.read_text())
        protocol_hash = hashlib.sha256(
            protocol_path.read_bytes()
        ).hexdigest()
        unsigned_result = dict(result)
        expected_result_hash = unsigned_result.pop("result_hash")
        actual_result_hash = hashlib.sha256(
            json.dumps(
                unsigned_result,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        self.assertEqual(result["status"], "PASS")
        self.assertEqual(actual_result_hash, expected_result_hash)
        self.assertEqual(
            result["protocol"]["sha256"],
            protocol_hash,
        )
        self.assertEqual(
            result["independent_verification"][
                "signed_record_count"
            ],
            150,
        )
        self.assertTrue(result["gate"]["passed"])
        self.assertTrue(
            result["authorization"][
                "cooperative_preflight_gate"
            ]
        )
        self.assertFalse(
            result["authorization"]["pilot_snapshot_capture"]
        )
        self.assertFalse(
            result["authorization"]["pilot_arm_execution"]
        )
        self.assertFalse(
            result["authorization"]["quality_claim"]
        )
        self.assertTrue(
            all(
                count == 0
                for count in result["gate"][
                    "failure_counts"
                ].values()
            )
        )


if __name__ == "__main__":
    unittest.main()
