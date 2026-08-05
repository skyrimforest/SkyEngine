import unittest

from experiment.skycausal.analyze_open_loop_uct import (
    analyze_uct_runs,
)


def _planning(seed, *, gate_passed=True):
    return {
        "schema_version": "skycausal.open-loop-uct-run.v1",
        "topology": "maze",
        "seed": seed,
        "gate_passed": gate_passed,
        "gate_checks": {
            "complete_paired_root_coverage": gate_passed,
        },
        "search_wall_time_seconds": 2.0,
        "decision": {
            "evaluations": [
                {
                    "simulation_attempts": [
                        {"planning_seed": 100 + seed}
                    ]
                }
            ]
        },
    }


def _heldout(seed, improvement):
    flat_cost = 10.0
    uct_cost = flat_cost - improvement
    return {
        "schema_version": "skycausal.open-loop-heldout.v1",
        "planning_result": {
            "path": f"/app/maze_seed{seed}_planning.json",
        },
        "execution_seed": 200 + seed,
        "gate_passed": True,
        "results": {
            "uct": {
                "profile_sequence": ["a", "b"],
                "heldout_cost": uct_cost,
                "simulation": {
                    "metadata": {
                        "physical_outcome_hash": f"u-{seed}",
                    }
                },
            },
            "flat_root_monte_carlo": {
                "profile_sequence": ["a", "a"],
                "heldout_cost": flat_cost,
                "simulation": {
                    "metadata": {
                        "physical_outcome_hash": f"f-{seed}",
                    }
                },
            },
        },
        "uct_improvement_vs_flat_root": improvement,
    }


class AnalyzeOpenLoopUCTTest(unittest.TestCase):
    def test_positive_cluster_effect_passes(self):
        planning = [_planning(seed) for seed in range(5)]
        heldout = [_heldout(seed, 2.0) for seed in range(5)]

        result = analyze_uct_runs(
            planning,
            heldout,
            bootstrap_samples=100,
        )

        self.assertTrue(result["gate_passed"])
        self.assertEqual(result["eligible_cluster_count"], 5)
        self.assertEqual(result["uct_win_count"], 5)
        self.assertEqual(
            result["mean_uct_improvement_vs_flat"],
            2.0,
        )

    def test_negative_effect_and_ineligible_cluster_are_reported(self):
        planning = [
            *[_planning(seed) for seed in range(5)],
            _planning(9, gate_passed=False),
        ]
        heldout = [_heldout(seed, -1.0) for seed in range(5)]

        result = analyze_uct_runs(
            planning,
            heldout,
            bootstrap_samples=100,
        )

        self.assertFalse(result["gate_passed"])
        self.assertEqual(result["excluded_cluster_count"], 1)
        self.assertEqual(result["uct_loss_count"], 5)
        self.assertFalse(
            result["gate_checks"]["mean_improvement_positive"]
        )


if __name__ == "__main__":
    unittest.main()
