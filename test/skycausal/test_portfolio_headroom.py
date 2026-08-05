import json
import tempfile
import unittest
from pathlib import Path

from experiment.skycausal.analyze_portfolio_headroom import analyze_rows
from experiment.skycausal.extract_machine_response_profile import (
    extract_rows,
)
from experiment.skycausal.run_fjsp_profile_headroom import (
    PROFILE_CONFIG_SCHEMA_VERSION,
    _load_profile_config,
)


def _rows():
    costs = {
        "profile-a": [10, 10, 20, 20, 20, 20],
        "profile-b": [20, 20, 10, 10, 20, 20],
        "profile-c": [20, 20, 20, 20, 10, 10],
    }
    rows = []
    for profile, profile_costs in costs.items():
        for seed, cost in enumerate(profile_costs):
            rows.append(
                {
                    "solver": profile,
                    "fjsp_instance": "fixture",
                    "map": "map-a",
                    "seed": seed,
                    "done": True,
                    "capped_makespan": cost,
                    "episode_cap": 100,
                    "mapf_query_time_seconds": 0.1,
                    "error": None,
                }
            )
    return rows


class PortfolioHeadroomTest(unittest.TestCase):
    def test_paired_oracle_detects_diverse_profile_winners(self):
        analysis = analyze_rows(
            _rows(),
            bootstrap_samples=5000,
            bootstrap_seed=7,
        )

        self.assertEqual(analysis["cluster_count"], 6)
        self.assertEqual(analysis["best_fixed_profile"], "profile-a")
        self.assertAlmostEqual(
            analysis["oracle_mean_improvement"],
            40 / 6,
        )
        self.assertGreater(
            analysis["oracle_improvement_ci_95"]["low"],
            0,
        )
        self.assertEqual(
            analysis["strict_winner_profiles"],
            ["profile-a", "profile-b", "profile-c"],
        )
        self.assertTrue(analysis["gate_passed"])

    def test_duplicate_profile_cluster_is_rejected(self):
        rows = _rows()
        rows.append(dict(rows[0]))

        with self.assertRaisesRegex(ValueError, "duplicate row"):
            analyze_rows(rows)

    def test_mismatched_cluster_coverage_is_rejected(self):
        rows = _rows()
        rows = [
            row
            for row in rows
            if not (
                row["solver"] == "profile-c"
                and row["seed"] == 5
            )
        ]

        with self.assertRaisesRegex(
            ValueError,
            "mismatched cluster coverage",
        ):
            analyze_rows(rows)

    def test_ties_do_not_create_false_strict_winner_diversity(self):
        rows = _rows()
        for row in rows:
            row["capped_makespan"] = 10

        analysis = analyze_rows(
            rows,
            bootstrap_samples=100,
            minimum_non_fixed_winner_rate=0,
        )

        self.assertEqual(analysis["strict_winner_profiles"], [])
        self.assertEqual(analysis["oracle_mean_improvement"], 0)
        self.assertFalse(analysis["gate_passed"])

    def test_machine_response_extractor_preserves_paired_fields(self):
        payload = {
            "config": {"max_steps": 1000},
            "cases": [
                {
                    "family": "j10",
                    "topology": "maze",
                    "seed": 70,
                    "experiments": [
                        {
                            "severity": "high",
                            "response_action": "partial",
                            "eligible": True,
                            "immediate_invariants": {
                                "capacity": True,
                            },
                            "outcome": {
                                "done": True,
                                "capped_makespan": 321,
                                "rollout_wall_time": 0.8,
                                "physical_outcome_hash": "abc",
                                "plan_revisions": [
                                    {"solver_wall_time": 0.2},
                                    {"solver_wall_time": 0.3},
                                ],
                            },
                        }
                    ],
                }
            ],
        }

        rows = extract_rows(payload, profile="cp-sat-1s")

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["fjsp_instance"], "j10")
        self.assertEqual(rows[0]["capped_makespan"], 321)
        self.assertAlmostEqual(
            rows[0]["profile_compute_time_seconds"],
            0.5,
        )
        self.assertIsNone(rows[0]["error"])

    def test_multi_algorithm_profile_config_is_strict(self):
        payload = {
            "schema_version": PROFILE_CONFIG_SCHEMA_VERSION,
            "profiles": {
                "cp": {
                    "service_url": "http://cp:8002",
                    "algorithm": "cp_sat",
                    "config": {"time_limit": 1},
                    "budget_ms": 1000,
                },
                "de": {
                    "service_url": "http://de:8002",
                    "algorithm": "de",
                    "config": {"popsize": 20, "maxgen": 50},
                    "budget_ms": 1000,
                },
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            profiles = _load_profile_config(path)
            self.assertEqual(profiles["de"]["algorithm"], "de")
            self.assertEqual(profiles["de"]["budget_ms"], 1000)

            payload["profiles"]["de"]["unknown"] = True
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown fields"):
                _load_profile_config(path)


if __name__ == "__main__":
    unittest.main()
