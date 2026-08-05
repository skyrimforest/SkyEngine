import unittest

from experiment.skycausal.analyze_root_monte_carlo import (
    analyze_root_runs,
    combine_planning_and_heldout_runs,
)


class AnalyzeRootMonteCarloTest(unittest.TestCase):
    @staticmethod
    def _result(seed):
        profiles = ("a", "b", "c")
        heldout = {
            "a": 10.0,
            "b": 5.0 if seed < 2 else 20.0,
            "c": 5.0 if seed >= 2 else 20.0,
        }
        preferred = "b" if seed < 2 else "c"
        evaluations = []
        for profile in profiles:
            planning = 4.0 if profile == preferred else 20.0
            evaluations.append(
                {
                    "action_id": profile,
                    "planning_seeds": [100, 101, 102],
                    "costs": [
                        planning,
                        planning + 1.0,
                        heldout[profile],
                    ],
                }
            )
        process_audits = [
            {
                "planning_seed": planning_seed,
                "elapsed_ms": 100.0,
            }
            for planning_seed in (100, 101, 102)
            for _profile in profiles
        ]
        return {
            "schema_version": "skycausal.root-monte-carlo-run.v1",
            "gate_passed": True,
            "config": {
                "family": "fixture",
                "topology": "maze",
                "seed": seed,
                "processing_time_preset": "moderate_variance",
            },
            "state_build": {
                "snapshot_artifact": {
                    "sha256": f"snapshot-{seed}",
                }
            },
            "decision_state": {
                "features": {
                    "affected_operations": [[0, 0]],
                    "alternative_operations": ["0:1"],
                    "branch_step": 10,
                    "current_operation": "0:0",
                    "current_operation_on_critical_path": True,
                    "earliest_allowed_step": 5,
                    "frozen_operations": ["1:0"],
                    "machine_id": 0,
                    "planned_on_failed_machine": ["0:1"],
                    "repair_scope": ["0:1", "0:2"],
                }
            },
            "decision": {"evaluations": evaluations},
            "process_audits": process_audits,
            "_source_file": f"fixture-{seed}.json",
            "_source_sha256": f"source-{seed}",
        }

    def test_prefix_selection_is_scored_on_heldout_stratum(self):
        analysis = analyze_root_runs(
            [self._result(seed) for seed in range(4)],
            planning_prefixes=(1, 2),
            heldout_stratum=3,
            bootstrap_samples=1000,
            bootstrap_seed=7,
            minimum_clusters=4,
        )

        self.assertTrue(analysis["gate_passed"])
        self.assertEqual(analysis["best_fixed_profile"], "a")
        self.assertEqual(
            analysis["best_fixed_mean_heldout_cost"],
            10.0,
        )
        self.assertEqual(analysis["heldout_oracle_mean_cost"], 5.0)
        for summary in analysis["prefix_summaries"]:
            self.assertTrue(summary["gate_passed"])
            self.assertEqual(
                summary["mean_improvement_vs_best_fixed"],
                5.0,
            )
            self.assertEqual(
                summary["improvement_ci_95"],
                {"low": 5.0, "high": 5.0},
            )
            self.assertEqual(
                summary["mean_heldout_oracle_regret"],
                0.0,
            )
            self.assertEqual(
                summary["oracle_regret_closed"],
                1.0,
            )
            self.assertEqual(
                summary["mean_improvement_vs_static_selector"],
                5.0,
            )
            self.assertEqual(
                summary["static_selector_improvement_ci_95"],
                {"low": 5.0, "high": 5.0},
            )
            self.assertEqual(
                summary["heldout_oracle_hit_rate"],
                1.0,
            )
            self.assertEqual(
                summary["mean_planning_compute_seconds"],
                0.3 * summary["planning_strata"],
            )

    def test_planning_prefix_cannot_include_heldout_stratum(self):
        with self.assertRaisesRegex(
            ValueError,
            "before held-out",
        ):
            analyze_root_runs(
                [self._result(0)],
                planning_prefixes=(1, 3),
                heldout_stratum=3,
                minimum_clusters=1,
            )

    def test_action_order_must_match_across_clusters(self):
        first = self._result(0)
        second = self._result(1)
        second["decision"]["evaluations"].reverse()

        with self.assertRaisesRegex(
            ValueError,
            "same ordered action set",
        ):
            analyze_root_runs(
                [first, second],
                minimum_clusters=2,
            )

    def test_external_planning_is_scored_on_heldout_run(self):
        planning_results = []
        heldout_results = []
        for seed in range(3):
            planning = self._result(seed)
            heldout = self._result(seed)
            planning["_source_file"] = f"planning-{seed}.json"
            planning["_source_sha256"] = f"planning-sha-{seed}"
            planning["decision"]["backend_config"] = {
                "stratum_evaluation_mode": "parallel"
            }
            heldout["_source_file"] = (
                "heldout.json"
                if seed == 0
                else f"heldout-{seed}.json"
            )
            heldout["_source_sha256"] = f"heldout-sha-{seed}"
            for evaluation in planning["decision"]["evaluations"]:
                evaluation["planning_seeds"] = [100]
                evaluation["costs"] = evaluation["costs"][:1]
            planning_results.append(planning)
            heldout_results.append(heldout)

        combined = combine_planning_and_heldout_runs(
            planning_results,
            heldout_results,
            heldout_stratum=3,
        )
        analysis = analyze_root_runs(
            combined,
            planning_prefixes=(1,),
            heldout_stratum=2,
            bootstrap_samples=100,
            minimum_clusters=3,
        )

        self.assertEqual(
            analysis["clusters"][0]["heldout_seed"],
            102,
        )
        self.assertEqual(
            analysis["clusters"][0]["heldout_source_file"],
            "heldout.json",
        )
        self.assertEqual(
            analysis["prefix_summaries"][0][
                "heldout_oracle_hit_rate"
            ],
            1.0,
        )
        self.assertAlmostEqual(
            analysis["prefix_summaries"][0][
                "mean_planning_compute_seconds"
            ],
            0.1,
        )
        self.assertAlmostEqual(
            analysis["prefix_summaries"][0][
                "mean_planning_aggregate_compute_seconds"
            ],
            0.3,
        )


if __name__ == "__main__":
    unittest.main()
