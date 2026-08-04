#!/usr/bin/env python3
"""Cross-instance calibration for machine reassignment estimators."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from experiment.skycausal.analyze_partial_repair_value import (
    _comparison_summary,
)
from experiment.skycausal.machine_response import (
    SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
)


ANALYSIS_SCHEMA_VERSION = "skycausal.machine-reassignment-estimator.v3"
RIDGE_PENALTY = 10.0
V3_CALIBRATION_FEATURES = (
    "job_completion_advantage",
    "failed_machine_externality_advantage",
    "alternative_machine_externality_avoidance",
    "loaded_route_congestion_advantage",
    "transport_duration_advantage",
)
FORBIDDEN_MODEL_FIELDS = (
    "family",
    "instance",
    "topology",
    "seed",
    "severity",
    "realized_improvement",
    "wait_capped_makespan",
    "reassignment_capped_makespan",
)


def _read_json(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as file:
            return json.load(file)
    return json.loads(path.read_text(encoding="utf-8"))


def _unit_key(case: dict, severity: str) -> tuple:
    return (
        Path(case["fjsp_path"]).name,
        case["family"],
        case["topology"],
        int(case["seed"]),
        severity,
    )


def _action_rows(case: dict, severity: str) -> dict[str, dict]:
    return {
        row["response_action"]: row
        for row in case.get("experiments", [])
        if row.get("severity") == severity
    }


def load_outcomes(paths: list[Path]) -> dict[tuple, dict]:
    units = {}
    for path in paths:
        payload = _read_json(path)
        if payload.get("errors"):
            raise ValueError(f"{path} contains runner errors")
        for case in payload.get("cases", []):
            if not case.get("target_found"):
                continue
            severities = sorted(
                {
                    row["severity"]
                    for row in case.get("experiments", [])
                }
            )
            for severity in severities:
                rows = _action_rows(case, severity)
                if not {
                    WAIT_FOR_REPAIR,
                    SINGLE_OPERATION_REASSIGNMENT,
                }.issubset(rows):
                    continue
                wait = rows[WAIT_FOR_REPAIR]
                reassignment = rows[SINGLE_OPERATION_REASSIGNMENT]
                if (
                    wait.get("outcome") is None
                    or reassignment.get("outcome") is None
                    or not reassignment.get("eligible")
                ):
                    continue
                key = _unit_key(case, severity)
                if key in units:
                    raise ValueError(f"duplicate outcome unit: {key}")
                wait_makespan = float(
                    wait["outcome"]["capped_makespan"]
                )
                reassignment_makespan = float(
                    reassignment["outcome"]["capped_makespan"]
                )
                units[key] = {
                    "key": key,
                    "instance": key[0],
                    "family": key[1],
                    "topology": key[2],
                    "seed": key[3],
                    "severity": key[4],
                    "cluster": (key[0], key[2], key[3]),
                    "wait_done": bool(wait["outcome"]["done"]),
                    "reassignment_done": bool(
                        reassignment["outcome"]["done"]
                    ),
                    "wait_capped_makespan": wait_makespan,
                    "reassignment_capped_makespan": (
                        reassignment_makespan
                    ),
                    "realized_improvement": (
                        wait_makespan - reassignment_makespan
                    ),
                }
    return units


def load_diagnostics(paths: list[Path]) -> dict[tuple, dict]:
    diagnostics = {}
    for path in paths:
        payload = _read_json(path)
        if payload.get("errors"):
            raise ValueError(f"{path} contains runner errors")
        for case in payload.get("cases", []):
            for row in case.get("experiments", []):
                if (
                    row.get("response_action")
                    != SINGLE_OPERATION_REASSIGNMENT
                    or not row.get("eligible")
                ):
                    continue
                selected = (
                    row.get("response_audit", {})
                    .get("eligibility_details", {})
                    .get("selected", {})
                )
                key = _unit_key(case, row["severity"])
                if key in diagnostics:
                    raise ValueError(f"duplicate diagnostic unit: {key}")
                diagnostics[key] = {
                    "v1": {
                        "available": True,
                        "estimated_reassignment_advantage": selected.get(
                            "estimated_reassignment_advantage"
                        ),
                    },
                    "v2": selected.get("diagnostic_estimate_v2"),
                    "v3": selected.get("diagnostic_estimate_v3"),
                }
    return diagnostics


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or not xs:
        return 0.0
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    covariance = sum(
        (x - mean_x) * (y - mean_y)
        for x, y in zip(xs, ys)
    )
    variance_x = sum((x - mean_x) ** 2 for x in xs)
    variance_y = sum((y - mean_y) ** 2 for y in ys)
    denominator = math.sqrt(variance_x * variance_y)
    return covariance / denominator if denominator > 0 else 0.0


def _calibration_summary(rows: list[dict]) -> dict:
    estimates = [float(row["estimated_advantage"]) for row in rows]
    realized = [float(row["realized_improvement"]) for row in rows]
    return {
        "count": len(rows),
        "mean_estimated_advantage": (
            sum(estimates) / len(estimates) if estimates else 0.0
        ),
        "mean_realized_improvement": (
            sum(realized) / len(realized) if realized else 0.0
        ),
        "mean_absolute_error": (
            sum(
                abs(estimate - actual)
                for estimate, actual in zip(estimates, realized)
            )
            / len(rows)
            if rows
            else 0.0
        ),
        "pearson_correlation": _pearson(estimates, realized),
        "sign_accuracy": (
            sum(
                (estimate > 0) == (actual > 0)
                for estimate, actual in zip(estimates, realized)
            )
            / len(rows)
            if rows
            else 0.0
        ),
    }


def _policy_summary(rows: list[dict]) -> dict:
    policy_rows = []
    selections = Counter()
    for row in rows:
        reassign = float(row["estimated_advantage"]) > 0
        selected_action = (
            SINGLE_OPERATION_REASSIGNMENT
            if reassign
            else WAIT_FOR_REPAIR
        )
        selections[selected_action] += 1
        improvement = (
            float(row["realized_improvement"]) if reassign else 0.0
        )
        policy_rows.append(
            {
                "instance": row["instance"],
                "family": row["family"],
                "topology": row["topology"],
                "seed": row["seed"],
                "severity": row["severity"],
                "cluster": row["cluster"],
                "selected_action": selected_action,
                "selected_done": (
                    row["reassignment_done"]
                    if reassign
                    else row["wait_done"]
                ),
                "makespan_improvement": improvement,
                "relative_improvement": (
                    improvement / float(row["wait_capped_makespan"])
                    if float(row["wait_capped_makespan"]) > 0
                    else 0.0
                ),
            }
        )
    summary = _comparison_summary(policy_rows)
    completion_rate = (
        sum(row["selected_done"] for row in policy_rows)
        / len(policy_rows)
        if policy_rows
        else 0.0
    )
    gate = {
        "completion_100pct": completion_rate == 1.0,
        "mean_improvement_positive": (
            summary["mean_makespan_improvement"] > 0
        ),
        "bootstrap_ci_lower_positive": summary["ci_lower_positive"],
    }
    return {
        "status": "PASSED" if all(gate.values()) else "NOT_PASSED",
        "gate": gate,
        "completion_rate": completion_rate,
        "selection_count": dict(selections),
        "summary": summary,
        "records": policy_rows,
    }


def _estimator_result(rows: list[dict], version: str) -> dict:
    overall = _calibration_summary(rows)
    by_instance = {
        instance: _calibration_summary(
            [row for row in rows if row["instance"] == instance]
        )
        for instance in sorted({row["instance"] for row in rows})
    }
    gate = {
        "pearson_at_least_0_30": (
            overall["pearson_correlation"] >= 0.30
        ),
        "sign_accuracy_at_least_0_65": (
            overall["sign_accuracy"] >= 0.65
        ),
    }
    return {
        "estimator_version": version,
        "status": "PASSED" if all(gate.values()) else "NOT_PASSED",
        "gate": gate,
        "overall": overall,
        "by_instance": by_instance,
        "positive_advantage_policy": _policy_summary(rows),
        "records": rows,
    }


def _v3_features(diagnostic: dict) -> dict[str, float]:
    components = diagnostic["components"]
    wait_route = diagnostic["routes"]["wait_loaded"]
    reassignment_route = diagnostic["routes"]["reassignment_loaded"]
    wait_congestion = (
        float(wait_route["historical_congestion_delay"])
        + float(wait_route["current_conflict_delay"])
    )
    reassignment_congestion = (
        float(reassignment_route["historical_congestion_delay"])
        + float(reassignment_route["current_conflict_delay"])
    )
    return {
        "job_completion_advantage": float(
            components["job_completion_advantage"]
        ),
        "failed_machine_externality_advantage": float(
            components["failed_machine_externality_advantage"]
        ),
        "alternative_machine_externality_avoidance": -float(
            components["alternative_machine_externality_cost"]
        ),
        "loaded_route_congestion_advantage": float(
            wait_congestion - reassignment_congestion
        ),
        "transport_duration_advantage": -float(
            diagnostic["routes"]["transport_duration_delta"]
        ),
    }


def build_rows(
    outcomes: dict[tuple, dict],
    diagnostics: dict[tuple, dict],
) -> tuple[dict[str, list[dict]], list[dict]]:
    rows = {"v1": [], "v2": [], "v3": []}
    missing = []
    for key, outcome in sorted(outcomes.items()):
        diagnostic_set = diagnostics.get(key)
        if diagnostic_set is None:
            missing.append({"key": list(key), "reason": "missing"})
            continue
        for version in rows:
            diagnostic = diagnostic_set.get(version)
            if (
                not diagnostic
                or not diagnostic.get("available")
                or diagnostic.get("estimated_reassignment_advantage")
                is None
            ):
                missing.append(
                    {
                        "key": list(key),
                        "estimator": version,
                        "reason": (
                            "missing"
                            if not diagnostic
                            else diagnostic.get("reason", "unavailable")
                        ),
                    }
                )
                continue
            row = {
                **outcome,
                "estimated_advantage": float(
                    diagnostic["estimated_reassignment_advantage"]
                ),
            }
            if version == "v3":
                row["model_features"] = _v3_features(diagnostic)
                row["diagnostic_context"] = {
                    "system_scale": diagnostic["system_scale"],
                    "plan_change": diagnostic["plan_change"],
                }
            rows[version].append(row)
    return rows, missing


def _fit_ridge(training: list[dict]) -> dict:
    feature_matrix = np.asarray(
        [
            [
                float(row["model_features"][name])
                for name in V3_CALIBRATION_FEATURES
            ]
            for row in training
        ],
        dtype=float,
    )
    target = np.asarray(
        [float(row["realized_improvement"]) for row in training],
        dtype=float,
    )
    means = feature_matrix.mean(axis=0)
    scales = feature_matrix.std(axis=0)
    scales[scales == 0] = 1.0
    standardized = (feature_matrix - means) / scales
    design = np.column_stack(
        [np.ones(len(standardized)), standardized]
    )
    penalty = np.diag(
        [0.0] + [RIDGE_PENALTY] * len(V3_CALIBRATION_FEATURES)
    )
    coefficients = np.linalg.solve(
        design.T @ design + penalty,
        design.T @ target,
    )
    return {
        "means": means,
        "scales": scales,
        "coefficients": coefficients,
    }


def _predict_ridge(model: dict, row: dict) -> float:
    values = np.asarray(
        [
            float(row["model_features"][name])
            for name in V3_CALIBRATION_FEATURES
        ],
        dtype=float,
    )
    standardized = (values - model["means"]) / model["scales"]
    design = np.concatenate([[1.0], standardized])
    return float(design @ model["coefficients"])


def cross_instance_calibration(v3_rows: list[dict]) -> dict:
    instances = sorted({row["instance"] for row in v3_rows})
    predictions = []
    fold_models = []
    for held_out in instances:
        training = [
            row for row in v3_rows if row["instance"] != held_out
        ]
        testing = [
            row for row in v3_rows if row["instance"] == held_out
        ]
        model = _fit_ridge(training)
        fold_models.append(
            {
                "held_out_instance": held_out,
                "training_unit_count": len(training),
                "test_unit_count": len(testing),
                "feature_names": list(V3_CALIBRATION_FEATURES),
                "feature_means": model["means"].tolist(),
                "feature_scales": model["scales"].tolist(),
                "standardized_coefficients": (
                    model["coefficients"].tolist()
                ),
                "ridge_penalty": RIDGE_PENALTY,
            }
        )
        for row in testing:
            predictions.append(
                {
                    **row,
                    "estimated_advantage": _predict_ridge(model, row),
                    "held_out_instance": held_out,
                }
            )
    result = _estimator_result(
        predictions,
        "v3_ridge_leave_one_instance_out",
    )
    result["fold_definition"] = "leave_one_fjsp_instance_out"
    result["fold_instances"] = instances
    result["model_feature_names"] = list(V3_CALIBRATION_FEATURES)
    result["forbidden_model_fields"] = list(FORBIDDEN_MODEL_FIELDS)
    result["ridge_penalty"] = RIDGE_PENALTY
    result["fold_models"] = fold_models
    return result


def _component_diagnostics(v3_rows: list[dict]) -> dict:
    realized = [
        float(row["realized_improvement"]) for row in v3_rows
    ]
    return {
        name: {
            "pearson_correlation": _pearson(
                [
                    float(row["model_features"][name])
                    for row in v3_rows
                ],
                realized,
            ),
            "mean": (
                sum(
                    float(row["model_features"][name])
                    for row in v3_rows
                )
                / len(v3_rows)
                if v3_rows
                else 0.0
            ),
        }
        for name in V3_CALIBRATION_FEATURES
    }


def analyze(
    outcomes: dict[tuple, dict],
    diagnostics: dict[tuple, dict],
) -> dict:
    rows, missing = build_rows(outcomes, diagnostics)
    results = {
        version: _estimator_result(
            version_rows,
            {
                "v1": "v1_operation_completion",
                "v2": "v2_end_to_end_diagnostic",
                "v3": "v3_physical_cost",
            }[version],
        )
        for version, version_rows in rows.items()
    }
    cross_instance = (
        cross_instance_calibration(rows["v3"])
        if len({row["instance"] for row in rows["v3"]}) >= 2
        else None
    )
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "outcome_unit_count": len(outcomes),
        "diagnostic_unit_count": len(diagnostics),
        "instances": sorted(
            {unit["instance"] for unit in outcomes.values()}
        ),
        "missing_diagnostics": missing,
        "estimators": results,
        "v3_component_diagnostics": _component_diagnostics(rows["v3"]),
        "v3_cross_instance_calibration": cross_instance,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--outcome-input",
        action="append",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--diagnostic-input",
        action="append",
        required=True,
        type=Path,
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(
        load_outcomes(args.outcome_input),
        load_diagnostics(args.diagnostic_input),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
