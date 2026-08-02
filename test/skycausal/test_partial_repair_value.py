import unittest

from experiment.skycausal.analyze_partial_repair_value import analyze


def _outcome(level: int, makespan: float) -> dict:
    revision = {
        "revision_id": f"revision-{level}",
        "status": "activated",
        "recovery_level": 3,
        "reschedulable_operations": ["0:1"],
        "activation": {
            "cancelled_task_ids": [1],
            "released_agent_ids": [],
        },
        "solver_wall_time": 0.1,
    }
    return {
        "done": True,
        "capped_makespan": makespan,
        "total_weighted_tardiness": makespan,
        "on_time_delivery_rate": 1.0,
        "physical_outcome_hash": (
            "level-1-and-2" if level in {1, 2} else f"level-{level}"
        ),
        "immediate_invariants": {
            "processing_operations_preserved": True,
            "processing_elapsed_preserved": True,
            "machine_queues_preserved": True,
            "loaded_transports_preserved": True,
            "preemption_counts_preserved": True,
        },
        "transport_audit": {
            "duplicate_operation_delivery": False,
            "duplicate_finished_task_id": False,
            "cancelled_task_executed": False,
            "transport_semantics_valid": True,
            "terminal_transport_count_valid": True,
        },
        "job_solver_diagnostics": {"failure_events": []},
        "plan_revisions": [revision] if level == 3 else [],
        "schedule_nervousness": {
            "changed_operation_count": 1 if level == 3 else 0,
            "machine_assignment_change_count": 1 if level == 3 else 0,
            "operation_sequence_change_count": 0,
            "start_time_shift_total": 2.0 if level == 3 else 0.0,
        },
    }


def _cases(level3_makespan: float) -> list[dict]:
    cases = []
    for family in ("fattahi", "brandimarte"):
        for topology in ("maze", "random"):
            for seed in range(5):
                experiments = []
                for severity in ("low", "medium", "high"):
                    for level in range(4):
                        experiments.append(
                            {
                                "severity": severity,
                                "recovery_level": level,
                                "event_applied": True,
                                "outcome": _outcome(
                                    level,
                                    (
                                        level3_makespan
                                        if level == 3
                                        else 100.0
                                    ),
                                ),
                            }
                        )
                cases.append(
                    {
                        "family": family,
                        "topology": topology,
                        "seed": seed,
                        "target_found": True,
                        "target": {
                            "machine_id": 0,
                            "current_operation_on_critical_path": True,
                        },
                        "no_event_twin": {
                            "capped_makespan": 95.0,
                        },
                        "experiments": experiments,
                    }
                )
    return cases


class PartialRepairValueAnalysisTest(unittest.TestCase):
    def test_positive_paired_effect_passes_gate(self):
        result = analyze(_cases(level3_makespan=90.0), [], [{}])

        self.assertEqual(result["status"], "PASSED")
        self.assertEqual(result["paired_unit_count"], 60)
        self.assertEqual(result["level1_level2_equal_count"], 60)
        self.assertTrue(all(result["gate_checks"].values()))
        self.assertEqual(
            result["comparisons"]["level3_vs_level1"][
                "mean_makespan_improvement"
            ],
            10.0,
        )

    def test_negative_paired_effect_fails_value_gate_only(self):
        result = analyze(_cases(level3_makespan=105.0), [], [{}])

        self.assertEqual(result["status"], "NOT_PASSED")
        self.assertFalse(
            result["gate_checks"][
                "mean_capped_makespan_improvement_positive"
            ]
        )
        self.assertFalse(
            result["gate_checks"][
                "cluster_bootstrap_ci_lower_positive"
            ]
        )
        self.assertTrue(
            result["gate_checks"]["infrastructure_invariants_100pct"]
        )


if __name__ == "__main__":
    unittest.main()
