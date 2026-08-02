import unittest

from experiment.skycausal.analyze_coupling_results import (
    pair_rows,
    paired_records,
    summarize,
)


def episode(map_name, seed, makespan, machine, inter_machine):
    return {
        "map": map_name,
        "seed": seed,
        "done": True,
        "capped_makespan": makespan,
        "schedule_audit": {
            "machine_assignments": {"0:0": machine},
        },
        "transport_execution_audit": {
            "inter_machine_task_count": inter_machine,
            "invalid_source_pickup_count": 0,
            "timestamp_order_violation_count": 0,
        },
    }


class CouplingAnalysisTest(unittest.TestCase):
    def test_paired_summary_preserves_map_seed_pairing(self):
        baseline = [
            episode("map-a", 40, 100, 0, 4),
            episode("map-a", 41, 120, 0, 5),
        ]
        treatment = [
            episode("map-a", 41, 90, 1, 2),
            episode("map-a", 40, 80, 1, 2),
        ]

        records = paired_records(pair_rows(baseline, treatment))
        summary = summarize(records, samples=2000, seed=7)

        self.assertEqual(
            [record["seed"] for record in records],
            [40, 41],
        )
        self.assertEqual(
            summary["capped_makespan"]["paired_mean_improvement"],
            25.0,
        )
        self.assertEqual(
            summary["machine_assignments"]["changed_case_fraction"],
            1.0,
        )
        self.assertTrue(
            summary["gate_assessment"]["static_coupling_support"]
        )
        self.assertFalse(
            summary["gate_assessment"]["route_feedback_gate1_passed"]
        )


if __name__ == "__main__":
    unittest.main()
