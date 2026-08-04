import unittest

from experiment.skycausal.analyze_machine_operation_pair_screen import (
    analyze,
)
from experiment.skycausal.machine_response import (
    PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
    PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
)


def _row(action, severity, pair_disagrees):
    pair_operation = "1:2" if pair_disagrees else "0:1"
    pair_advantage = 8.0 if pair_disagrees else 2.0
    operation = (
        "0:1"
        if action == PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT
        else pair_operation
    )
    advantage = (
        2.0
        if action == PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT
        else pair_advantage
    )
    return {
        "response_action": action,
        "severity": severity,
        "eligible": True,
        "ineligible_reasons": [],
        "response_audit": {
            "eligibility_details": {
                "selected": {
                    "operation": operation,
                    "to_machine": 1 if operation == "0:1" else 2,
                    "v1_selected_operation": "0:1",
                    "pair_selected_operation": pair_operation,
                    "eligible_operation_count": 2,
                    "eligible_operation_machine_pair_count": 4,
                    "estimated_reassignment_advantage": advantage,
                    "operation_machine_estimates": [
                        {
                            "operation": "0:1",
                            "estimated_reassignment_advantage": 2.0,
                        },
                        {
                            "operation": "1:2",
                            "estimated_reassignment_advantage": (
                                8.0 if pair_disagrees else 1.0
                            ),
                        },
                    ],
                }
            }
        },
    }


def _cases():
    cases = []
    for index in range(15):
        pair_disagrees = index < 10
        experiments = []
        for severity in ("low", "medium", "high"):
            experiments.extend(
                [
                    _row(
                        PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
                        severity,
                        pair_disagrees,
                    ),
                    _row(
                        PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
                        severity,
                        pair_disagrees,
                    ),
                ]
            )
        cases.append(
            {
                "fjsp_path": (
                    "/fjsp/a.json" if index < 5 else "/fjsp/b.json"
                ),
                "family": "fixture",
                "topology": "maze" if index % 2 == 0 else "random",
                "seed": index,
                "experiments": experiments,
            }
        )
    return cases


class MachineOperationPairScreenTest(unittest.TestCase):
    def test_screen_counts_operation_disagreement_by_cluster(self):
        result = analyze(_cases())

        self.assertEqual(result["unit_count"], 45)
        self.assertEqual(result["cluster_count"], 15)
        self.assertEqual(result["multi_operation"]["cluster_count"], 15)
        self.assertEqual(
            result["operation_disagreement"]["cluster_count"],
            10,
        )
        self.assertEqual(
            result["operation_disagreement"][
                "mean_predicted_pair_gain"
            ],
            6.0,
        )
        self.assertEqual(result["status"], "PASSED")

    def test_screen_rejects_missing_pair_action(self):
        cases = _cases()
        cases[0]["experiments"] = [
            row
            for row in cases[0]["experiments"]
            if row["response_action"]
            != PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT
        ]

        result = analyze(cases)

        self.assertEqual(len(result["missing_pairs"]), 3)
        self.assertFalse(result["gate"]["no_missing_action_pairs"])


if __name__ == "__main__":
    unittest.main()
