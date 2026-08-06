import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiment.skycausal.analyze_joint_profile_headroom import (
    _fjsp_deadline_accounted,
    _mapf_deadline_accounted,
    analyze_joint_rows,
)
from experiment.skycausal.run_joint_profile_headroom import (
    PROFILE_CONFIG_SCHEMA_VERSION,
    _apply_mapf_budget_override,
    _load_profile_config,
    _safe_switch_snapshot,
    _terminal_physical_invariants,
)


class JointProfileHeadroomTest(unittest.TestCase):
    @staticmethod
    def _profile():
        return {
            "fjsp": {
                "service_url": "http://fjsp:8002",
                "algorithm": "de",
                "config": {"popsize": 10, "maxgen": 5},
                "budget_ms": 1000,
            },
            "mapf": {
                "service_url": "http://mapf:8001",
                "algorithm": "eecbs",
                "config": {
                    "time_limit_ms": 200,
                    "suboptimality": 1.2,
                },
                "budget_ms": 200,
            },
            "decision_budget_ms": 1200,
        }

    def test_joint_profile_config_requires_combined_budget(self):
        profile = self._profile()
        payload = {
            "schema_version": PROFILE_CONFIG_SCHEMA_VERSION,
            "baseline_profile": "a",
            "profiles": {
                "a": profile,
                "b": profile,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            baseline, profiles = _load_profile_config(path)
            self.assertEqual(baseline, "a")
            self.assertEqual(profiles["a"]["decision_budget_ms"], 1200)

            payload["profiles"]["b"] = {
                **profile,
                "decision_budget_ms": 1199,
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least 1200ms"):
                _load_profile_config(path)

    def test_safe_switch_snapshot_rejects_loaded_transport(self):
        env = SimpleNamespace(
            active_transfers=[],
            agv_current_task=[],
        )
        self.assertTrue(_safe_switch_snapshot(env, None))

        loaded = SimpleNamespace(pickup_time=3, finish_time=-1)
        env.active_transfers.append(loaded)
        env.agv_current_task.append(loaded)
        self.assertFalse(_safe_switch_snapshot(env, None))

    def test_mapf_budget_override_updates_combined_budget(self):
        profiles = {
            "a": {
                "fjsp": {"budget_ms": 1000},
                "mapf": {
                    "budget_ms": 200,
                    "config": {"time_limit_ms": 200},
                },
                "decision_budget_ms": 1200,
            }
        }
        _apply_mapf_budget_override(
            profiles,
            budget_ms=500,
            time_limit_ms=500,
        )
        self.assertEqual(profiles["a"]["mapf"]["budget_ms"], 500)
        self.assertEqual(
            profiles["a"]["mapf"]["config"]["time_limit_ms"],
            500,
        )
        self.assertEqual(profiles["a"]["decision_budget_ms"], 1500)

    def test_terminal_physical_invariants_normalize_negative_flags(self):
        invariants = _terminal_physical_invariants(
            {
                "immediate_invariants": {
                    "machine_capacity": True,
                },
                "transport_audit": {
                    "transport_semantics_valid": True,
                    "terminal_transport_count_valid": True,
                    "duplicate_operation_delivery": False,
                    "duplicate_finished_task_id": False,
                    "cancelled_task_executed": False,
                },
            }
        )
        self.assertTrue(all(invariants.values()))
        self.assertTrue(invariants["no_cancelled_task_executed"])

    def test_mapf_deadline_accounts_for_non_admitted_retry(self):
        row = {
            "mapf_query_events": [
                {
                    "query_succeeded": False,
                    "fallback_used": True,
                    "failure_attempts": [
                        {
                            "failure_type": "hard_deadline",
                            "http_status": 503,
                            "deadline_audit": {
                                "status": "hard_deadline_exceeded",
                            },
                        },
                        {
                            "failure_type": "transport_timeout",
                            "http_status": None,
                            "exception": (
                                "Timeout: MAPF request has no "
                                "remaining budget"
                            ),
                            "request_control": {
                                "cancel": {"status": "not_started"},
                            },
                        },
                    ],
                }
            ]
        }

        self.assertTrue(_mapf_deadline_accounted(row))
        row["mapf_query_events"][0]["failure_attempts"][1][
            "exception"
        ] = "Timeout: unexplained transport timeout"
        self.assertFalse(_mapf_deadline_accounted(row))

    def test_fjsp_deadline_accounts_for_audited_worker_error(self):
        row = {
            "fjsp_fallback_used": True,
            "fjsp_fallback_reason": "worker_error",
            "fjsp_request_audit": {
                "request_id": "root-worker-fjsp-1",
                "deadline_audit": {
                    "status": "completed",
                    "returncode": 1,
                },
            },
        }

        self.assertTrue(_fjsp_deadline_accounted(row))
        row["fjsp_request_audit"]["deadline_audit"][
            "returncode"
        ] = 0
        self.assertFalse(_fjsp_deadline_accounted(row))
        row["fjsp_request_audit"]["deadline_audit"][
            "returncode"
        ] = 1
        row["fjsp_fallback_reason"] = "no_solution"
        self.assertFalse(_fjsp_deadline_accounted(row))

    @staticmethod
    def _headroom_rows():
        profiles = {
            "a": ("cp_sat", "lg_lacam"),
            "b": ("de", "lg_lacam"),
            "c": ("de", "eecbs"),
        }
        rows = []
        for seed in range(10):
            costs = {
                "a": 10,
                "b": 5 if 4 <= seed < 7 else 20,
                "c": 5 if seed >= 7 else 20,
            }
            for profile, (fjsp, mapf) in profiles.items():
                rows.append(
                    {
                        "solver": profile,
                        "fjsp_instance": "fixture",
                        "map": "maze",
                        "seed": seed,
                        "severity": "high",
                        "response_action": "partial",
                        "done": True,
                        "capped_makespan": costs[profile],
                        "episode_cap": 100,
                        "profile_compute_time_seconds": 0.1,
                        "fjsp_algorithm": fjsp,
                        "mapf_algorithm": mapf,
                        "fjsp_budget_ms": 1000,
                        "mapf_budget_ms": 200,
                        "fjsp_compute_time_seconds": 0.05,
                        "mapf_max_solver_runtime_ms": 5,
                        "fjsp_request_audit": {
                            "deadline_audit": {
                                "status": "completed",
                            }
                        },
                        "fjsp_fallback_used": False,
                        "mapf_query_events": [
                            {
                                "query_succeeded": True,
                                "deadline_audit": {
                                    "status": "completed",
                                },
                            }
                        ],
                        "failed_immediate_invariants": [],
                        "error": None,
                    }
                )
        return rows

    def test_joint_gate_requires_component_winner_diversity(self):
        rows = self._headroom_rows()
        analysis = analyze_joint_rows(
            rows,
            bootstrap_samples=5000,
            bootstrap_seed=7,
        )
        self.assertTrue(analysis["gate_passed"])
        self.assertEqual(
            analysis["strict_winner_fjsp_algorithms"],
            ["cp_sat", "de"],
        )
        self.assertEqual(
            analysis["strict_winner_mapf_algorithms"],
            ["eecbs", "lg_lacam"],
        )
        self.assertTrue(
            analysis["joint_gate_checks"][
                "fjsp_deadline_accounted"
            ]
        )
        self.assertTrue(
            analysis["joint_gate_checks"][
                "mapf_deadline_accounted"
            ]
        )

        for row in rows:
            row["mapf_algorithm"] = "lg_lacam"
        analysis = analyze_joint_rows(
            rows,
            bootstrap_samples=5000,
            bootstrap_seed=7,
        )
        self.assertFalse(analysis["gate_passed"])
        self.assertFalse(
            analysis["joint_gate_checks"][
                "minimum_mapf_winner_algorithm_diversity"
            ]
        )


if __name__ == "__main__":
    unittest.main()
