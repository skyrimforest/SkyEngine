import unittest

from experiment.skycausal.analyze_root_mc_budget_curve import (
    analyze_budget_curve,
)


class RootMonteCarloBudgetCurveTest(unittest.TestCase):
    @staticmethod
    def _analysis():
        clusters = []
        for seed, planning_wall in enumerate((1.0, 4.0, 8.0)):
            clusters.append(
                {
                    "cluster": {
                        "topology": "fixture",
                        "seed": seed,
                    },
                    "heldout_costs": {
                        "a": 10.0,
                        "b": 12.0,
                        "c": 0.0,
                    },
                    "heldout_oracle_cost": 0.0,
                    "static_selector": {
                        "heldout_selected_cost": 8.0,
                    },
                    "prefixes": {
                        "1": {
                            "selected_profile": "c",
                            "planning_wall_time_seconds": (
                                planning_wall
                            ),
                        }
                    },
                }
            )
        return {
            "schema_version": "skycausal.root-mc-generalization.v1",
            "gate_passed": True,
            "profiles": ["a", "b", "c"],
            "best_fixed_profile": "a",
            "clusters": clusters,
        }

    def test_incomplete_budget_uses_fixed_fallback(self):
        result = analyze_budget_curve(
            self._analysis(),
            budgets_seconds=(2, 5, 10, 20),
            fallback_profile="b",
            bootstrap_samples=100,
        )

        self.assertTrue(result["gate_passed"])
        self.assertEqual(
            [row["root_coverage_count"] for row in result["rows"]],
            [1, 2, 3, 3],
        )
        self.assertEqual(
            [row["mean_heldout_cost"] for row in result["rows"]],
            [8.0, 4.0, 0.0, 0.0],
        )
        self.assertTrue(
            result["gate_checks"][
                "mean_cost_nonincreasing_with_budget"
            ]
        )

    def test_budgets_must_be_increasing(self):
        with self.assertRaisesRegex(
            ValueError,
            "unique and increasing",
        ):
            analyze_budget_curve(
                self._analysis(),
                budgets_seconds=(5, 2),
                fallback_profile="b",
            )


if __name__ == "__main__":
    unittest.main()
