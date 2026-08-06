import unittest

from experiment.skycausal.run_deadline_infrastructure_stress import (
    _fjsp_problem,
    _normal_payload,
    _request_modes,
    _service_identity,
    _summarize_component,
    _unique_components,
    _validate_fjsp,
)


class DeadlineInfrastructureStressTest(unittest.TestCase):
    def test_service_identity_matches_declared_algorithm(self):
        self.assertTrue(
            _service_identity(
                {
                    "component": "fjsp",
                    "algorithm": "cp_sat",
                },
                {"solver": "CP-SAT"},
            )["matched"]
        )
        self.assertFalse(
            _service_identity(
                {
                    "component": "mapf",
                    "algorithm": "eecbs",
                },
                {"algorithm": "lg_lacam"},
            )["matched"]
        )

    def test_mapf_requests_use_explicit_session_id(self):
        component = {
            "component": "mapf",
            "algorithm": "eecbs",
            "service_url": "http://mapf",
            "config": {"time_limit_ms": 500},
            "budget_ms": 500,
        }

        _, payload, _ = _normal_payload(
            component,
            scale=0,
            request_id="stress-mapf-eecbs-0",
        )

        self.assertEqual(
            payload["session_id"],
            payload["request_id"],
        )

    def test_request_modes_are_deterministic_and_balanced(self):
        modes = _request_modes(100)

        self.assertEqual(len(modes), 100)
        self.assertEqual(modes.count("normal"), 50)
        self.assertEqual(modes.count("hard_deadline"), 25)
        self.assertEqual(modes.count("explicit_cancel"), 25)
        self.assertNotEqual(
            modes,
            sorted(modes),
        )

    def test_unique_components_deduplicate_shared_endpoints(self):
        spec = {
            "fjsp": {
                "service_url": "http://fjsp",
                "algorithm": "de",
                "config": {"maxgen": 10},
                "budget_ms": 1000,
                "timeout_seconds": 2,
                "image_digest": "sha256:fjsp",
            },
            "mapf": {
                "service_url": "http://mapf",
                "algorithm": "eecbs",
                "config": {"time_limit_ms": 200},
                "budget_ms": 200,
                "timeout_seconds": 2,
                "image_digest": "sha256:mapf",
            },
            "decision_budget_ms": 1200,
        }

        components = _unique_components(
            {"a": spec, "b": spec}
        )

        self.assertEqual(len(components), 2)
        self.assertEqual(
            components[0]["profiles"],
            ["a", "b"],
        )

    def test_fjsp_validator_checks_complete_schedule(self):
        obs = _fjsp_problem(0)
        actions = []
        clock = 0
        for job_id, operations in obs["jobs"].items():
            for op_id, alternatives in enumerate(operations):
                duration, machine_id = alternatives[0]
                start = max(
                    clock,
                    obs["job_release_times"][int(job_id)],
                    obs["machine_available_times"][
                        str(machine_id)
                    ],
                )
                end = start + duration
                actions.append(
                    {
                        "job_id": int(job_id),
                        "op_id": op_id,
                        "machine_id": machine_id,
                        "start_time": start,
                        "expected_end": end,
                    }
                )
                clock = end

        valid, error, artifact_hash = _validate_fjsp(
            {
                "machine_actions": actions,
                "transfer_requests": [],
            },
            obs,
        )

        self.assertTrue(valid)
        self.assertIsNone(error)
        self.assertEqual(len(artifact_hash), 64)

    def test_normal_fjsp_fixtures_are_bounded_lifecycle_cases(self):
        problem = _fjsp_problem(2)

        self.assertEqual(len(problem["jobs"]), 8)
        self.assertEqual(len(problem["machines"]), 5)
        self.assertTrue(
            all(
                len(operations) == 4
                for operations in problem["jobs"].values()
            )
        )

    def test_summary_requires_quiescence_and_artifact_hash(self):
        rows = []
        for index, mode in enumerate(_request_modes(4)):
            rows.append(
                {
                    "mode": mode,
                    "scale": 0 if mode == "normal" else "stress",
                    "elapsed_ms": 10.0,
                    "cancel_ack_ms": 5.0,
                    "physical_valid": (
                        True if mode == "normal" else None
                    ),
                    "artifact_hash": (
                        "a" * 64 if mode == "normal" else None
                    ),
                    "quiescent": True,
                    "ok": True,
                }
            )
        component = {
            "component": "fjsp",
            "algorithm": "de",
            "service_url": "http://fjsp",
            "config": {"maxgen": 10},
            "budget_ms": 1000,
            "timeout_seconds": 2,
            "image_digest": "sha256:fjsp",
            "profiles": ["a"],
        }

        summary = _summarize_component(
            component,
            rows,
            iterations=4,
            hard_deadline_ms=20,
            normal_grace_ms=350,
            hard_grace_ms=150,
            cancel_ack_limit_ms=250,
        )

        self.assertTrue(summary["gate_passed"])
        normal_rows = [
            row for row in rows if row["mode"] == "normal"
        ]
        normal_rows[-1]["artifact_hash"] = "b" * 64
        summary = _summarize_component(
            component,
            rows,
            iterations=4,
            hard_deadline_ms=20,
            normal_grace_ms=350,
            hard_grace_ms=150,
            cancel_ack_limit_ms=250,
        )
        self.assertTrue(summary["gate_passed"])
        self.assertFalse(
            summary["diagnostics"][
                "same_input_output_hash_consistent"
            ]
        )
        normal_rows[-1]["artifact_hash"] = None
        summary = _summarize_component(
            component,
            rows,
            iterations=4,
            hard_deadline_ms=20,
            normal_grace_ms=350,
            hard_grace_ms=150,
            cancel_ack_limit_ms=250,
        )
        self.assertFalse(summary["gate_passed"])
        self.assertIn(None, summary["artifact_hashes"]["0"])
        rows[-1]["quiescent"] = False
        summary = _summarize_component(
            component,
            rows,
            iterations=4,
            hard_deadline_ms=20,
            normal_grace_ms=350,
            hard_grace_ms=150,
            cancel_ack_limit_ms=250,
        )
        self.assertFalse(summary["gate_passed"])


if __name__ == "__main__":
    unittest.main()
