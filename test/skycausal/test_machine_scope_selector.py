import unittest

from experiment.skycausal.analyze_machine_scope_selector import analyze
from experiment.skycausal.machine_response import (
    SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
)


def _outcome(makespan):
    return {
        "done": True,
        "capped_makespan": float(makespan),
        "transport_audit": {
            "duplicate_operation_delivery": False,
            "duplicate_finished_task_id": False,
            "cancelled_task_executed": False,
            "transport_semantics_valid": True,
            "terminal_transport_count_valid": True,
        },
        "job_solver_diagnostics": {"failure_events": []},
    }


def _experiment(action, scope, makespan, eligible=True):
    return {
        "severity": "low",
        "response_action": action,
        "eligible": eligible,
        "event_applied": True,
        "event": {
            "intensity": {
                "repair_scope_size": scope,
            }
        },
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


def _case(
    family,
    instance,
    seed,
    scope,
    wait=100,
    reassigned=90,
    reassignment_eligible=True,
):
    return {
        "family": family,
        "fjsp_path": f"/fjsp/{family}/{instance}",
        "topology": "maze",
        "seed": seed,
        "target_found": True,
        "experiments": [
            _experiment(WAIT_FOR_REPAIR, scope, wait),
            _experiment(
                SINGLE_OPERATION_REASSIGNMENT,
                scope,
                reassigned,
                eligible=reassignment_eligible,
            ),
        ],
    }


class MachineScopeSelectorTest(unittest.TestCase):
    def test_frozen_scope_rule_selects_reassignment_at_18(self):
        cases = [
            _case("fattahi", "mfjs02.json", 0, 17),
            _case("brandimarte", "mk02.json", 0, 18),
        ]

        result = analyze(cases, [], [{}])

        self.assertEqual(
            result["selection_count"],
            {
                WAIT_FOR_REPAIR: 1,
                SINGLE_OPERATION_REASSIGNMENT: 1,
            },
        )
        self.assertEqual(result["fallback_count"], 0)
        self.assertEqual(result["development_contamination"], [])
        self.assertTrue(
            result["infrastructure_gate"][
                "no_development_instance_contamination"
            ]
        )
        self.assertEqual(
            result["diagnostics"]["scope_distribution"],
            {
                "brandimarte": {"18": 1},
                "fattahi": {"17": 1},
            },
        )
        self.assertEqual(
            result["diagnostics"]["fixed_reassignment_vs_wait"][
                "mean_makespan_improvement"
            ],
            10.0,
        )

    def test_ineligible_reassignment_falls_back_to_wait(self):
        cases = [
            _case(
                "brandimarte",
                "mk02.json",
                0,
                20,
                reassignment_eligible=False,
            )
        ]

        result = analyze(cases, [], [{}])

        self.assertEqual(
            result["selection_count"],
            {WAIT_FOR_REPAIR: 1},
        )
        self.assertEqual(result["fallback_count"], 1)

    def test_development_instances_fail_infrastructure_gate(self):
        cases = [
            _case("fattahi", "mfjs01.json", 0, 20),
            _case("brandimarte", "mk02.json", 0, 20),
        ]

        result = analyze(cases, [], [{}])

        self.assertEqual(
            result["development_contamination"],
            ["mfjs01.json"],
        )
        self.assertEqual(result["infrastructure_status"], "NOT_PASSED")


if __name__ == "__main__":
    unittest.main()
