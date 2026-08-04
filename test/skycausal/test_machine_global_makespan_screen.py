import unittest

from experiment.skycausal.analyze_machine_global_makespan_screen import (
    analyze,
)
from experiment.skycausal.machine_response import (
    GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT,
    PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
    PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
)


def _screen_row(action, severity, estimate):
    is_global = action == GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT
    operation = "1:1" if is_global else "0:1"
    return {
        "response_action": action,
        "severity": severity,
        "eligible": True,
        "response_audit": {
            "eligibility_details": {
                "selected": {
                    "operation": operation,
                    "to_machine": 2 if is_global else 1,
                    "diagnostic_global_makespan": {
                        "available": True,
                        "estimated_reassignment_advantage": float(
                            estimate
                        ),
                        "selected_job_planned_slack": (
                            2.0 if is_global else 5.0
                        ),
                    },
                }
            }
        },
    }


def _outcome_row(action, severity, makespan, operation, machine):
    return {
        "response_action": action,
        "severity": severity,
        "eligible": True,
        "response_audit": {
            "eligibility_details": {
                "selected": {
                    "operation": operation,
                    "to_machine": machine,
                }
            }
        },
        "outcome": {
            "done": True,
            "capped_makespan": float(makespan),
        },
    }


def _fixtures():
    screen_cases = []
    outcome_cases = []
    for index in range(10):
        instance = "a.json" if index < 5 else "b.json"
        topology = "maze" if index % 2 == 0 else "random"
        estimate = float(index + 1)
        screen_rows = []
        outcome_rows = []
        for severity in ("low", "medium", "high"):
            screen_rows.extend(
                [
                    _screen_row(
                        PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
                        severity,
                        estimate,
                    ),
                    _screen_row(
                        GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT,
                        severity,
                        estimate,
                    ),
                ]
            )
            outcome_rows.extend(
                [
                    _outcome_row(
                        WAIT_FOR_REPAIR,
                        severity,
                        100.0,
                        "0:1",
                        0,
                    ),
                    _outcome_row(
                        PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
                        severity,
                        100.0 - estimate,
                        "0:1",
                        1,
                    ),
                    _outcome_row(
                        PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
                        severity,
                        100.0 - estimate,
                        "0:1",
                        1,
                    ),
                ]
            )
        common = {
            "fjsp_path": f"/fjsp/{instance}",
            "family": "fixture",
            "topology": topology,
            "seed": index,
        }
        screen_cases.append({**common, "experiments": screen_rows})
        outcome_cases.append({**common, "experiments": outcome_rows})
    return screen_cases, outcome_cases


class MachineGlobalMakespanScreenTest(unittest.TestCase):
    def test_screen_requires_calibration_and_selection_coverage(self):
        screen, outcomes = _fixtures()

        result = analyze(screen, outcomes)

        self.assertEqual(result["status"], "PASSED")
        self.assertEqual(result["unit_count"], 30)
        self.assertEqual(
            result["selection_disagreement"]["cluster_count"],
            10,
        )
        self.assertEqual(
            result["calibration"]["overall"][
                "pearson_correlation"
            ],
            1.0,
        )
        self.assertEqual(
            result["calibration"]["overall"]["sign_accuracy"],
            1.0,
        )

    def test_unavailable_global_action_fails_coverage(self):
        screen, outcomes = _fixtures()
        for index in (1, 3):
            row = screen[0]["experiments"][index]
            row["eligible"] = False
            row["ineligible_reasons"] = ["projection_unavailable"]

        result = analyze(screen, outcomes)

        self.assertEqual(result["status"], "NOT_PASSED")
        self.assertLess(result["coverage_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
