import unittest

from experiment.skycausal.analyze_machine_reassignment_estimator import (
    FORBIDDEN_MODEL_FIELDS,
    V3_CALIBRATION_FEATURES,
    build_rows,
    cross_instance_calibration,
)


def _outcome_unit(instance, seed, improvement):
    return {
        "key": (instance, "fixture", "maze", seed, "low"),
        "instance": instance,
        "family": "fixture",
        "topology": "maze",
        "seed": seed,
        "severity": "low",
        "cluster": (instance, "maze", seed),
        "wait_done": True,
        "reassignment_done": True,
        "wait_capped_makespan": 100.0,
        "reassignment_capped_makespan": 100.0 - improvement,
        "realized_improvement": float(improvement),
    }


def _v3_diagnostic(advantage):
    return {
        "available": True,
        "estimated_reassignment_advantage": float(advantage),
        "components": {
            "job_completion_advantage": float(advantage),
            "failed_machine_externality_advantage": 0.0,
            "alternative_machine_externality_cost": 0.0,
        },
        "routes": {
            "wait_loaded": {
                "historical_congestion_delay": 0.0,
                "current_conflict_delay": 0.0,
            },
            "reassignment_loaded": {
                "historical_congestion_delay": 0.0,
                "current_conflict_delay": 0.0,
            },
            "transport_duration_delta": 0.0,
        },
        "system_scale": {
            "remaining_operation_count": 10,
            "remaining_processing_time": 20.0,
            "remaining_job_count": 2,
        },
        "plan_change": {
            "machine_assignment_change_count": 1,
            "transport_rebuild_count": 1,
        },
    }


class MachineReassignmentEstimatorTest(unittest.TestCase):
    def test_build_rows_extracts_only_physical_v3_model_features(self):
        key = ("a.json", "fixture", "maze", 0, "low")
        outcome = _outcome_unit("a.json", 0, 5.0)
        diagnostics = {
            key: {
                "v1": {
                    "available": True,
                    "estimated_reassignment_advantage": 1.0,
                },
                "v2": {
                    "available": True,
                    "estimated_reassignment_advantage": 2.0,
                },
                "v3": _v3_diagnostic(3.0),
            }
        }

        rows, missing = build_rows({key: outcome}, diagnostics)

        self.assertEqual(missing, [])
        self.assertEqual(
            tuple(rows["v3"][0]["model_features"]),
            V3_CALIBRATION_FEATURES,
        )
        self.assertFalse(
            set(rows["v3"][0]["model_features"])
            & set(FORBIDDEN_MODEL_FIELDS)
        )
        self.assertEqual(rows["v3"][0]["estimated_advantage"], 3.0)

    def test_ridge_calibration_holds_out_each_fjsp_instance(self):
        rows = []
        instances = ["a.json", "b.json", "c.json", "d.json"]
        value = 1.0
        for instance in instances:
            for seed in range(3):
                row = _outcome_unit(instance, seed, 2.0 * value)
                row["model_features"] = {
                    name: (
                        value
                        if name == "job_completion_advantage"
                        else 0.0
                    )
                    for name in V3_CALIBRATION_FEATURES
                }
                rows.append(row)
                value += 1.0

        result = cross_instance_calibration(rows)

        self.assertEqual(
            result["fold_definition"],
            "leave_one_fjsp_instance_out",
        )
        self.assertEqual(result["fold_instances"], instances)
        self.assertEqual(len(result["fold_models"]), 4)
        self.assertTrue(
            all(
                fold["test_unit_count"] == 3
                for fold in result["fold_models"]
            )
        )
        self.assertGreater(
            result["overall"]["pearson_correlation"],
            0.9,
        )
        self.assertEqual(result["overall"]["sign_accuracy"], 1.0)
        self.assertEqual(
            result["positive_advantage_policy"]["status"],
            "PASSED",
        )


if __name__ == "__main__":
    unittest.main()
