import unittest

from experiment.skycausal.analyze_machine_response_selector import (
    ONLINE_FEATURE_NAMES,
    _fixed_advantage_policy,
    build_units,
    cross_fitted_screen,
    diagnostic_v2_calibration,
    leakage_audit,
    reassignment_calibration,
)
from experiment.skycausal.machine_response import (
    AFFECTED_JOB_PARTIAL_RESCHEDULING,
    HOLD_UNPICKED_AT_SOURCE,
    SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
)


def _outcome(makespan):
    return {"done": True, "capped_makespan": float(makespan)}


def _experiment(action, makespan, eligible=True):
    audit = {
        "eligibility_details": {
            "physical_state": {
                "machine_queue_operations": [],
                "loaded_target_transport_count": 0,
                "unpicked_target_transport_count": 1,
                "target_transport_count": 1,
            }
        }
    }
    if action == SINGLE_OPERATION_REASSIGNMENT:
        audit["eligibility_details"]["selected"] = {
            "estimated_wait_completion": 30.0,
            "estimated_completion": 20.0,
            "estimated_reassignment_advantage": 10.0,
            "planned_start": 12.0,
            "ready_time": 11.0,
            "alternative_estimates": [
                {
                    "loaded_distance": 3,
                    "processing_time": 4,
                }
            ],
        }
    return {
        "severity": "low",
        "response_action": action,
        "eligible": eligible,
        "event": {
            "duration_steps": 5,
            "intensity": {
                "repair_scope_size": 2,
                "alternative_operation_count": 1,
            },
        },
        "response_audit": audit,
        "outcome": _outcome(makespan) if eligible else None,
    }


def _case(seed=0):
    return {
        "family": "fixture",
        "topology": "maze",
        "seed": seed,
        "target_found": True,
        "target": {
            "branch_step": 10,
            "repair_scope": ["0:1", "0:2"],
            "planned_on_failed_machine": ["0:1"],
            "frozen_operations": ["1:0"],
            "current_operation_on_critical_path": True,
        },
        "clean_reference": {"makespan": 99},
        "no_event_twin": {"makespan": 100},
        "experiments": [
            _experiment(WAIT_FOR_REPAIR, 100),
            _experiment(
                HOLD_UNPICKED_AT_SOURCE,
                None,
                eligible=False,
            ),
            _experiment(SINGLE_OPERATION_REASSIGNMENT, 90),
            _experiment(AFFECTED_JOB_PARTIAL_RESCHEDULING, 95),
        ],
    }


def _unit(seed):
    features = {name: 0.0 for name in ONLINE_FEATURE_NAMES}
    features.update(
        {
            "duration_steps": 5.0,
            "repair_scope_size": 2.0,
            "single_reassignment_eligible": 1.0,
            "partial_rescheduling_eligible": 1.0,
            "estimated_reassignment_advantage": 10.0,
        }
    )
    return {
        "family": "fixture",
        "topology": "maze",
        "seed": seed,
        "severity": "low",
        "cluster": ("fixture", "maze", seed),
        "features": features,
        "eligible_actions": [
            WAIT_FOR_REPAIR,
            SINGLE_OPERATION_REASSIGNMENT,
            AFFECTED_JOB_PARTIAL_RESCHEDULING,
        ],
        "outcomes": {
            WAIT_FOR_REPAIR: _outcome(100),
            SINGLE_OPERATION_REASSIGNMENT: _outcome(90),
            AFFECTED_JOB_PARTIAL_RESCHEDULING: _outcome(95),
        },
    }


class MachineResponseSelectorTest(unittest.TestCase):
    def test_feature_contract_excludes_terminal_and_oracle_fields(self):
        units = build_units([_case()])
        self.assertEqual(len(units), 1)
        self.assertEqual(
            tuple(units[0]["features"]),
            ONLINE_FEATURE_NAMES,
        )
        self.assertNotIn(
            "current_operation_on_critical_path",
            units[0]["features"],
        )
        self.assertNotIn("capped_makespan", units[0]["features"])
        self.assertTrue(leakage_audit(units)["passed"])

    def test_leakage_audit_rejects_forbidden_feature(self):
        units = [_unit(0)]
        units[0]["features"]["capped_makespan"] = 100.0

        audit = leakage_audit(units)

        self.assertFalse(audit["passed"])
        self.assertEqual(
            audit["invalid_feature_names"],
            ["capped_makespan"],
        )

    def test_fixed_advantage_policy_falls_back_when_ineligible(self):
        features = _unit(0)["features"]

        selected = _fixed_advantage_policy(
            features,
            {WAIT_FOR_REPAIR},
        )

        self.assertEqual(selected, WAIT_FOR_REPAIR)

    def test_leave_one_seed_out_screen_uses_every_seed_as_test(self):
        result = cross_fitted_screen([_unit(seed) for seed in range(5)])
        policy = result["policies"]["estimated_advantage_positive"]

        self.assertEqual(
            [row["fold_seed"] for row in policy["fold_models"]],
            [0, 1, 2, 3, 4],
        )
        self.assertEqual(policy["summary"]["paired_count"], 5)
        self.assertEqual(policy["status"], "PASSED")
        self.assertEqual(
            policy["selection_count"],
            {SINGLE_OPERATION_REASSIGNMENT: 5},
        )

    def test_reassignment_calibration_uses_estimate_and_realized_value(self):
        result = reassignment_calibration(
            [_unit(seed) for seed in range(5)]
        )

        self.assertEqual(
            result["overall"]["mean_estimated_advantage"],
            10.0,
        )
        self.assertEqual(
            result["overall"]["mean_realized_improvement"],
            10.0,
        )
        self.assertEqual(result["overall"]["mean_absolute_error"], 0.0)
        self.assertEqual(result["overall"]["sign_accuracy"], 1.0)

    def test_v2_diagnostic_calibration_reports_policy_value(self):
        units = [_unit(seed) for seed in range(5)]
        estimates = {
            ("fixture", "maze", seed, "low"): {
                "available": True,
                "estimated_reassignment_advantage": 10.0,
            }
            for seed in range(5)
        }

        result = diagnostic_v2_calibration(units, estimates)

        self.assertEqual(result["coverage"]["available"], 5)
        self.assertEqual(result["coverage"]["unavailable"], 0)
        self.assertEqual(
            result["positive_advantage_policy"]["summary"][
                "mean_makespan_improvement"
            ],
            10.0,
        )
        self.assertEqual(
            result["positive_advantage_policy"]["selection_count"],
            {SINGLE_OPERATION_REASSIGNMENT: 5},
        )


if __name__ == "__main__":
    unittest.main()
