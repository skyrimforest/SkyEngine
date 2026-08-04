import unittest

from experiment.skycausal.analyze_machine_candidate_ranking_screen import (
    analyze,
)
from experiment.skycausal.machine_response import (
    PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
    SINGLE_OPERATION_REASSIGNMENT,
)


def _candidate(machine_id, advantage):
    return {
        "machine_id": machine_id,
        "diagnostic_estimate_v3": {
            "available": True,
            "estimated_reassignment_advantage": float(advantage),
        },
    }


def _row(action, severity, selected_machine):
    candidates = [_candidate(1, 2.0), _candidate(2, 5.0)]
    return {
        "response_action": action,
        "severity": severity,
        "eligible": True,
        "ineligible_reasons": [],
        "response_audit": {
            "eligibility_details": {
                "selected": {
                    "operation": "0:1",
                    "to_machine": selected_machine,
                    "candidate_machine_estimates": candidates,
                }
            }
        },
    }


def _cases():
    cases = []
    for index in range(10):
        instance = "a.json" if index < 5 else "b.json"
        topology = "maze" if index % 2 == 0 else "random"
        experiments = []
        for severity in ("low", "medium", "high"):
            experiments.extend(
                [
                    _row(
                        SINGLE_OPERATION_REASSIGNMENT,
                        severity,
                        1,
                    ),
                    _row(
                        PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
                        severity,
                        2,
                    ),
                ]
            )
        cases.append(
            {
                "fjsp_path": f"/fjsp/{instance}",
                "family": "fixture",
                "topology": topology,
                "seed": index,
                "experiments": experiments,
            }
        )
    return cases


class MachineCandidateRankingScreenTest(unittest.TestCase):
    def test_screen_counts_independent_disagreement_clusters(self):
        result = analyze(_cases())

        self.assertEqual(result["unit_count"], 30)
        self.assertEqual(result["cluster_count"], 10)
        self.assertEqual(
            result["multi_alternative"]["cluster_count"],
            10,
        )
        self.assertEqual(result["disagreement"]["cluster_count"], 10)
        self.assertEqual(result["disagreement"]["instance_count"], 2)
        self.assertEqual(result["disagreement"]["topology_count"], 2)
        self.assertEqual(
            result["disagreement"]["mean_predicted_ranking_gain"],
            3.0,
        )
        self.assertFalse(result["status"] == "PASSED")
        self.assertFalse(
            result["gate"][
                "multi_alternative_clusters_at_least_15"
            ]
        )

    def test_screen_rejects_ineligible_v3_action(self):
        cases = _cases()
        row = cases[0]["experiments"][1]
        row["eligible"] = False
        row["ineligible_reasons"] = ["no_physical_cost"]

        result = analyze(cases)

        self.assertEqual(len(result["invalid_rows"]), 1)
        self.assertFalse(result["gate"]["paired_actions_eligible"])


if __name__ == "__main__":
    unittest.main()
