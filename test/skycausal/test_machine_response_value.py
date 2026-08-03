import unittest

from experiment.skycausal.analyze_machine_response_value import analyze
from experiment.skycausal.machine_response import (
    AFFECTED_JOB_PARTIAL_RESCHEDULING,
    HOLD_UNPICKED_AT_SOURCE,
    MACHINE_RESPONSE_ACTIONS,
    SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
)


RANKS = {
    action: rank for rank, action in enumerate(MACHINE_RESPONSE_ACTIONS)
}


def _outcome(makespan: float) -> dict:
    return {
        "done": True,
        "capped_makespan": makespan,
        "total_weighted_tardiness": makespan,
        "on_time_delivery_rate": 1.0,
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
    }


def _experiment(
    action: str,
    severity: str,
    makespan: float | None,
) -> dict:
    eligible = makespan is not None
    return {
        "severity": severity,
        "event_applied": True,
        "response_action": action,
        "response_rank_within_event": RANKS[action],
        "eligible": eligible,
        "ineligible_reasons": (
            [] if eligible else ["fixture_not_applicable"]
        ),
        "response_scope": [] if action == WAIT_FOR_REPAIR else ["0:1"],
        "response_audit": {
            "status": "applied" if eligible else "not_applicable",
        },
        "immediate_invariants": {
            "processing_operations_preserved": True,
            "processing_elapsed_preserved": True,
            "machine_queues_preserved": True,
            "loaded_transports_preserved": True,
            "preemption_counts_preserved": True,
        },
        "outcome": _outcome(makespan) if eligible else None,
    }


def _cases(hold_makespan: float) -> list[dict]:
    cases = []
    for family, topology in (
        ("fattahi", "maze"),
        ("brandimarte", "random"),
    ):
        experiments = []
        for severity in ("low", "medium", "high"):
            experiments.extend(
                [
                    _experiment(WAIT_FOR_REPAIR, severity, 100.0),
                    _experiment(
                        HOLD_UNPICKED_AT_SOURCE,
                        severity,
                        hold_makespan,
                    ),
                    _experiment(
                        SINGLE_OPERATION_REASSIGNMENT,
                        severity,
                        95.0,
                    ),
                    _experiment(
                        AFFECTED_JOB_PARTIAL_RESCHEDULING,
                        severity,
                        105.0,
                    ),
                ]
            )
        cases.append(
            {
                "family": family,
                "topology": topology,
                "seed": 0,
                "target_found": True,
                "experiments": experiments,
            }
        )
    return cases


class MachineResponseValueAnalysisTest(unittest.TestCase):
    def test_pairwise_eligible_actions_and_positive_gate(self):
        result = analyze(_cases(hold_makespan=90.0), [], [{}])

        self.assertEqual(result["infrastructure_status"], "PASSED")
        self.assertEqual(result["fixed_action_value_status"], "PASSED")
        self.assertEqual(result["paired_unit_count"], 6)
        self.assertEqual(
            result["comparisons"]["source_hold_vs_wait"]["paired_count"],
            6,
        )
        self.assertEqual(
            result["comparisons"]["source_hold_vs_wait"][
                "mean_makespan_improvement"
            ],
            10.0,
        )
        self.assertIn(
            "source_hold_vs_wait",
            result["fixed_actions_with_positive_ci"],
        )
        self.assertTrue(all(result["infrastructure_gate"].values()))

    def test_ineligible_action_is_not_added_to_pairwise_cohort(self):
        cases = _cases(hold_makespan=90.0)
        for experiment in cases[0]["experiments"]:
            if (
                experiment["severity"] == "low"
                and experiment["response_action"]
                == HOLD_UNPICKED_AT_SOURCE
            ):
                experiment["eligible"] = False
                experiment["ineligible_reasons"] = ["fixture_not_applicable"]
                experiment["response_audit"]["status"] = "not_applicable"
                experiment["outcome"] = None

        result = analyze(cases, [], [{}])

        self.assertEqual(
            result["comparisons"]["source_hold_vs_wait"]["paired_count"],
            5,
        )
        self.assertEqual(
            result["action_summary"][HOLD_UNPICKED_AT_SOURCE][
                "ineligible_reasons"
            ],
            {"fixture_not_applicable": 1},
        )
        self.assertEqual(result["infrastructure_status"], "PASSED")

    def test_no_fixed_action_with_positive_ci_fails_value_gate(self):
        cases = _cases(hold_makespan=110.0)
        for case in cases:
            for experiment in case["experiments"]:
                if (
                    experiment["response_action"]
                    == SINGLE_OPERATION_REASSIGNMENT
                ):
                    experiment["outcome"] = _outcome(110.0)

        result = analyze(cases, [], [{}])

        self.assertEqual(result["infrastructure_status"], "PASSED")
        self.assertEqual(result["fixed_action_value_status"], "NOT_PASSED")
        self.assertEqual(result["fixed_actions_with_positive_ci"], [])


if __name__ == "__main__":
    unittest.main()
