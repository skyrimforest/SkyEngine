import unittest

from experiment.skycausal.analyze_machine_operation_pair_value import (
    analyze,
)
from experiment.skycausal.machine_response import (
    PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
    PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
)


def _outcome(makespan, physical_hash):
    return {
        "done": True,
        "capped_makespan": float(makespan),
        "physical_outcome_hash": physical_hash,
        "transport_audit": {
            "duplicate_operation_delivery": False,
            "duplicate_finished_task_id": False,
            "cancelled_task_executed": False,
            "transport_semantics_valid": True,
            "terminal_transport_count_valid": True,
        },
        "job_solver_diagnostics": {"failure_events": []},
    }


def _row(action, severity, operation, makespan, physical_hash):
    return {
        "response_action": action,
        "severity": severity,
        "eligible": True,
        "event_applied": True,
        "response_audit": {
            "status": "applied",
            "eligibility_details": {
                "selected": {
                    "operation": operation,
                    "to_machine": 1,
                    "estimated_reassignment_advantage": (
                        8.0
                        if (
                            action
                            == PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT
                            and operation == "1:2"
                        )
                        else 2.0
                    ),
                }
            },
        },
        "immediate_invariants": {
            "processing_operations_preserved": True,
            "processing_elapsed_preserved": True,
            "machine_queues_preserved": True,
            "loaded_transports_preserved": True,
            "preemption_counts_preserved": True,
        },
        "outcome": _outcome(makespan, physical_hash),
    }


def _cases():
    cases = []
    for index in range(15):
        disagreement = index < 10
        experiments = []
        for severity in ("low", "medium", "high"):
            suffix = f"{index}-{severity}"
            machine_operation = "0:1"
            pair_operation = "1:2" if disagreement else "0:1"
            machine_hash = f"machine-{suffix}"
            pair_hash = (
                f"pair-{suffix}" if disagreement else machine_hash
            )
            experiments.extend(
                [
                    _row(
                        WAIT_FOR_REPAIR,
                        severity,
                        "0:1",
                        105,
                        f"wait-{suffix}",
                    ),
                    _row(
                        PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
                        severity,
                        machine_operation,
                        100,
                        machine_hash,
                    ),
                    _row(
                        PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
                        severity,
                        pair_operation,
                        90 if disagreement else 100,
                        pair_hash,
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


class MachineOperationPairValueTest(unittest.TestCase):
    def test_value_gate_uses_disagreement_cohort(self):
        result = analyze(_cases())

        self.assertEqual(result["infrastructure_status"], "PASSED")
        self.assertEqual(result["value_status"], "PASSED")
        self.assertEqual(result["disagreement_cluster_count"], 10)
        self.assertEqual(result["disagreement_unit_count"], 30)
        self.assertEqual(result["agreement_unit_count"], 15)
        self.assertEqual(
            result["pair_vs_machine"]["disagreement"][
                "mean_makespan_improvement"
            ],
            10.0,
        )
        self.assertEqual(
            result["pair_vs_machine"]["agreement"][
                "mean_makespan_improvement"
            ],
            0.0,
        )

    def test_agreement_hash_mismatch_fails_infrastructure(self):
        cases = _cases()
        pair = cases[-1]["experiments"][-1]
        pair["outcome"]["physical_outcome_hash"] = "mismatch"

        result = analyze(cases)

        self.assertEqual(
            result["infrastructure_status"],
            "NOT_PASSED",
        )
        self.assertEqual(len(result["agreement_hash_mismatches"]), 1)


if __name__ == "__main__":
    unittest.main()
