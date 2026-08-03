#!/usr/bin/env python3
"""Retrospective screening for transparent machine-response selectors.

The selector sees only branch-point features and action eligibility. Terminal
outcomes are available to policy fitting on training folds and to held-out
evaluation, but are never passed to ``choose``.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Callable

from experiment.skycausal.analyze_partial_repair_value import (
    _comparison_summary,
)
from experiment.skycausal.machine_response import (
    AFFECTED_JOB_PARTIAL_RESCHEDULING,
    HOLD_UNPICKED_AT_SOURCE,
    SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
)


ANALYSIS_SCHEMA_VERSION = "skycausal.machine-response-selector-screen.v1"
NEVER_THRESHOLD = 1e300
POLICY_ACTIONS = (
    WAIT_FOR_REPAIR,
    SINGLE_OPERATION_REASSIGNMENT,
    AFFECTED_JOB_PARTIAL_RESCHEDULING,
)
ONLINE_FEATURE_NAMES = (
    "duration_steps",
    "branch_step",
    "repair_scope_size",
    "alternative_operation_count",
    "planned_on_failed_machine_count",
    "frozen_operation_count",
    "machine_queue_length",
    "loaded_target_transport_count",
    "unpicked_target_transport_count",
    "target_transport_count",
    "hold_eligible",
    "single_reassignment_eligible",
    "partial_rescheduling_eligible",
    "estimated_wait_completion",
    "estimated_reassignment_completion",
    "estimated_reassignment_advantage",
    "planned_start_lead",
    "ready_time_lead",
    "reassignment_loaded_distance",
    "reassignment_processing_time",
)
FORBIDDEN_POLICY_FIELDS = (
    "outcome",
    "makespan",
    "capped_makespan",
    "total_weighted_tardiness",
    "on_time_delivery_rate",
    "physical_outcome_hash",
    "clean_reference",
    "no_event_twin",
    "critical_path",
    "current_operation_on_critical_path",
)


def _load(paths: list[Path]) -> tuple[list[dict], list[dict]]:
    cases = []
    configs = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("errors"):
            raise ValueError(f"{path} contains runner errors")
        cases.extend(payload.get("cases", []))
        configs.append(payload.get("config", {}))
    return cases, configs


def _load_diagnostic_estimates(paths: list[Path]) -> dict[tuple, dict]:
    estimates = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("errors"):
            raise ValueError(f"{path} contains runner errors")
        for case in payload.get("cases", []):
            for row in case.get("experiments", []):
                if (
                    row.get("response_action")
                    != SINGLE_OPERATION_REASSIGNMENT
                ):
                    continue
                selected = (
                    row.get("response_audit", {})
                    .get("eligibility_details", {})
                    .get("selected", {})
                )
                diagnostic = selected.get("diagnostic_estimate_v2")
                if diagnostic is None:
                    continue
                key = (
                    case["family"],
                    case["topology"],
                    int(case["seed"]),
                    row["severity"],
                )
                if key in estimates:
                    raise ValueError(
                        f"duplicate diagnostic estimate for {key}"
                    )
                estimates[key] = diagnostic
    return estimates


def _action_rows(case: dict, severity: str) -> dict[str, dict]:
    return {
        row["response_action"]: row
        for row in case.get("experiments", [])
        if row.get("severity") == severity
    }


def _physical_state(wait_row: dict) -> dict:
    return (
        wait_row.get("response_audit", {})
        .get("eligibility_details", {})
        .get("physical_state", {})
    )


def _single_estimate(single_row: dict) -> dict:
    if not single_row.get("eligible"):
        return {}
    return (
        single_row.get("response_audit", {})
        .get("eligibility_details", {})
        .get("selected", {})
    )


def _number(value, default=0.0) -> float:
    if value is None:
        return float(default)
    return float(value)


def build_units(cases: list[dict]) -> list[dict]:
    units = []
    for case in cases:
        if not case.get("target_found"):
            continue
        severities = sorted(
            {
                row["severity"]
                for row in case.get("experiments", [])
            },
            key=lambda value: {"low": 0, "medium": 1, "high": 2}.get(
                value,
                99,
            ),
        )
        for severity in severities:
            rows = _action_rows(case, severity)
            missing = set(POLICY_ACTIONS) - set(rows)
            if missing:
                raise ValueError(
                    f"missing policy actions for {case['family']}/"
                    f"{case['topology']}/seed-{case['seed']}/{severity}: "
                    f"{sorted(missing)}"
                )
            wait = rows[WAIT_FOR_REPAIR]
            single = rows[SINGLE_OPERATION_REASSIGNMENT]
            partial = rows[AFFECTED_JOB_PARTIAL_RESCHEDULING]
            hold = rows.get(HOLD_UNPICKED_AT_SOURCE, {})
            event = wait["event"]
            intensity = event.get("intensity", {})
            physical = _physical_state(wait)
            estimate = _single_estimate(single)
            branch_step = int(case["target"]["branch_step"])
            alternatives = estimate.get("alternative_estimates", [])
            selected_alternative = alternatives[0] if alternatives else {}
            features = {
                "duration_steps": _number(event.get("duration_steps")),
                "branch_step": float(branch_step),
                "repair_scope_size": _number(
                    intensity.get("repair_scope_size")
                ),
                "alternative_operation_count": _number(
                    intensity.get("alternative_operation_count")
                ),
                "planned_on_failed_machine_count": float(
                    len(case["target"].get("planned_on_failed_machine", []))
                ),
                "frozen_operation_count": float(
                    len(case["target"].get("frozen_operations", []))
                ),
                "machine_queue_length": float(
                    len(physical.get("machine_queue_operations", []))
                ),
                "loaded_target_transport_count": _number(
                    physical.get("loaded_target_transport_count")
                ),
                "unpicked_target_transport_count": _number(
                    physical.get("unpicked_target_transport_count")
                ),
                "target_transport_count": _number(
                    physical.get("target_transport_count")
                ),
                "hold_eligible": float(bool(hold.get("eligible"))),
                "single_reassignment_eligible": float(
                    bool(single.get("eligible"))
                ),
                "partial_rescheduling_eligible": float(
                    bool(partial.get("eligible"))
                ),
                "estimated_wait_completion": _number(
                    estimate.get("estimated_wait_completion")
                ),
                "estimated_reassignment_completion": _number(
                    estimate.get("estimated_completion")
                ),
                "estimated_reassignment_advantage": _number(
                    estimate.get("estimated_reassignment_advantage")
                ),
                "planned_start_lead": (
                    _number(estimate.get("planned_start")) - branch_step
                    if estimate
                    else 0.0
                ),
                "ready_time_lead": (
                    _number(estimate.get("ready_time")) - branch_step
                    if estimate
                    else 0.0
                ),
                "reassignment_loaded_distance": _number(
                    selected_alternative.get("loaded_distance")
                ),
                "reassignment_processing_time": _number(
                    selected_alternative.get("processing_time")
                ),
            }
            if tuple(features) != ONLINE_FEATURE_NAMES:
                raise RuntimeError("online feature schema drift")
            outcomes = {}
            eligible_actions = []
            for action in POLICY_ACTIONS:
                row = rows[action]
                if row.get("eligible") and row.get("outcome") is not None:
                    eligible_actions.append(action)
                    outcomes[action] = {
                        "done": bool(row["outcome"]["done"]),
                        "capped_makespan": float(
                            row["outcome"]["capped_makespan"]
                        ),
                    }
            if WAIT_FOR_REPAIR not in outcomes:
                raise ValueError("wait outcome is required for every unit")
            units.append(
                {
                    "family": case["family"],
                    "topology": case["topology"],
                    "seed": int(case["seed"]),
                    "severity": severity,
                    "cluster": (
                        case["family"],
                        case["topology"],
                        int(case["seed"]),
                    ),
                    "features": features,
                    "eligible_actions": eligible_actions,
                    "outcomes": outcomes,
                }
            )
    return units


def leakage_audit(units: list[dict]) -> dict:
    feature_names = set()
    invalid_names = set()
    non_finite = []
    for index, unit in enumerate(units):
        names = set(unit["features"])
        feature_names.update(names)
        invalid_names.update(names & set(FORBIDDEN_POLICY_FIELDS))
        for name, value in unit["features"].items():
            if not math.isfinite(float(value)):
                non_finite.append({"unit_index": index, "feature": name})
    return {
        "passed": (
            feature_names == set(ONLINE_FEATURE_NAMES)
            and not invalid_names
            and not non_finite
        ),
        "feature_names": sorted(feature_names),
        "forbidden_fields": list(FORBIDDEN_POLICY_FIELDS),
        "invalid_feature_names": sorted(invalid_names),
        "non_finite_values": non_finite,
        "metadata_not_available_to_policy": [
            "family",
            "topology",
            "seed",
            "severity",
            "cluster",
        ],
    }


def _choose_wait(_features: dict, eligible_actions: set[str]) -> str:
    if WAIT_FOR_REPAIR not in eligible_actions:
        raise RuntimeError("wait action is unavailable")
    return WAIT_FOR_REPAIR


def _fixed_advantage_policy(
    features: dict,
    eligible_actions: set[str],
) -> str:
    if (
        SINGLE_OPERATION_REASSIGNMENT in eligible_actions
        and features["estimated_reassignment_advantage"] > 0
    ):
        return SINGLE_OPERATION_REASSIGNMENT
    return _choose_wait(features, eligible_actions)


def _policy_improvements(
    units: list[dict],
    choose: Callable[[dict, set[str]], str],
) -> tuple[list[float], Counter]:
    values = []
    selections = Counter()
    for unit in units:
        action = choose(
            dict(unit["features"]),
            set(unit["eligible_actions"]),
        )
        if action not in unit["eligible_actions"]:
            raise RuntimeError(f"policy selected ineligible action: {action}")
        selections[action] += 1
        wait = unit["outcomes"][WAIT_FOR_REPAIR]["capped_makespan"]
        selected = unit["outcomes"][action]["capped_makespan"]
        values.append(float(wait) - float(selected))
    return values, selections


def _candidate_thresholds(
    units: list[dict],
    feature: str,
) -> list[float]:
    values = sorted({float(unit["features"][feature]) for unit in units})
    if not values:
        return [NEVER_THRESHOLD]
    return values + [NEVER_THRESHOLD]


def _reported_threshold(value: float):
    return None if value == NEVER_THRESHOLD else float(value)


def _threshold_policy(
    action: str,
    feature: str,
    threshold: float,
) -> Callable[[dict, set[str]], str]:
    def choose(features: dict, eligible_actions: set[str]) -> str:
        if (
            action in eligible_actions
            and float(features[feature]) >= float(threshold)
        ):
            return action
        return _choose_wait(features, eligible_actions)

    return choose


def _fit_single_threshold(
    units: list[dict],
    action: str,
    feature: str,
) -> tuple[Callable, dict]:
    candidates = []
    for threshold in _candidate_thresholds(units, feature):
        choose = _threshold_policy(action, feature, threshold)
        values, selections = _policy_improvements(units, choose)
        mean = sum(values) / len(values)
        intervention_count = sum(
            count
            for selected, count in selections.items()
            if selected != WAIT_FOR_REPAIR
        )
        candidates.append(
            (
                mean,
                -intervention_count,
                float(threshold),
                choose,
                dict(selections),
            )
        )
    mean, _negative_count, threshold, choose, selections = max(
        candidates,
        key=lambda row: row[:3],
    )
    return choose, {
        "action": action,
        "feature": feature,
        "threshold": _reported_threshold(threshold),
        "training_mean_improvement": mean,
        "training_selection_count": selections,
    }


def _fit_partial_rule(units: list[dict]) -> tuple[Callable, dict]:
    candidates = []
    duration_thresholds = _candidate_thresholds(
        units,
        "duration_steps",
    )
    scope_thresholds = _candidate_thresholds(
        units,
        "repair_scope_size",
    )
    for duration_threshold in duration_thresholds:
        for scope_threshold in scope_thresholds:
            def choose(
                features,
                eligible_actions,
                duration_threshold=duration_threshold,
                scope_threshold=scope_threshold,
            ):
                if (
                    AFFECTED_JOB_PARTIAL_RESCHEDULING
                    in eligible_actions
                    and features["duration_steps"] >= duration_threshold
                    and features["repair_scope_size"] >= scope_threshold
                ):
                    return AFFECTED_JOB_PARTIAL_RESCHEDULING
                return _choose_wait(features, eligible_actions)

            values, selections = _policy_improvements(units, choose)
            mean = sum(values) / len(values)
            intervention_count = selections[
                AFFECTED_JOB_PARTIAL_RESCHEDULING
            ]
            candidates.append(
                (
                    mean,
                    -intervention_count,
                    float(duration_threshold),
                    float(scope_threshold),
                    choose,
                    dict(selections),
                )
            )
    (
        mean,
        _negative_count,
        duration_threshold,
        scope_threshold,
        choose,
        selections,
    ) = max(candidates, key=lambda row: row[:4])
    return choose, {
        "action": AFFECTED_JOB_PARTIAL_RESCHEDULING,
        "duration_threshold": _reported_threshold(duration_threshold),
        "scope_threshold": _reported_threshold(scope_threshold),
        "training_mean_improvement": mean,
        "training_selection_count": selections,
    }


def _fit_joint_rule(units: list[dict]) -> tuple[Callable, dict]:
    candidates = []
    advantage_thresholds = _candidate_thresholds(
        units,
        "estimated_reassignment_advantage",
    )
    duration_thresholds = _candidate_thresholds(
        units,
        "duration_steps",
    )
    scope_thresholds = _candidate_thresholds(
        units,
        "repair_scope_size",
    )
    for advantage_threshold in advantage_thresholds:
        for duration_threshold in duration_thresholds:
            for scope_threshold in scope_thresholds:
                for priority in ("reassignment_first", "partial_first"):
                    def choose(
                        features,
                        eligible_actions,
                        advantage_threshold=advantage_threshold,
                        duration_threshold=duration_threshold,
                        scope_threshold=scope_threshold,
                        priority=priority,
                    ):
                        reassign = (
                            SINGLE_OPERATION_REASSIGNMENT
                            in eligible_actions
                            and features[
                                "estimated_reassignment_advantage"
                            ] >= advantage_threshold
                        )
                        partial = (
                            AFFECTED_JOB_PARTIAL_RESCHEDULING
                            in eligible_actions
                            and features["duration_steps"]
                            >= duration_threshold
                            and features["repair_scope_size"]
                            >= scope_threshold
                        )
                        if priority == "reassignment_first":
                            if reassign:
                                return SINGLE_OPERATION_REASSIGNMENT
                            if partial:
                                return AFFECTED_JOB_PARTIAL_RESCHEDULING
                        else:
                            if partial:
                                return AFFECTED_JOB_PARTIAL_RESCHEDULING
                            if reassign:
                                return SINGLE_OPERATION_REASSIGNMENT
                        return _choose_wait(features, eligible_actions)

                    values, selections = _policy_improvements(units, choose)
                    mean = sum(values) / len(values)
                    intervention_count = sum(
                        count
                        for action, count in selections.items()
                        if action != WAIT_FOR_REPAIR
                    )
                    candidates.append(
                        (
                            mean,
                            -intervention_count,
                            float(advantage_threshold),
                            float(duration_threshold),
                            float(scope_threshold),
                            priority,
                            choose,
                            dict(selections),
                        )
                    )
    best = max(candidates, key=lambda row: row[:6])
    (
        mean,
        _negative_count,
        advantage_threshold,
        duration_threshold,
        scope_threshold,
        priority,
        choose,
        selections,
    ) = best
    return choose, {
        "advantage_threshold": _reported_threshold(advantage_threshold),
        "duration_threshold": _reported_threshold(duration_threshold),
        "scope_threshold": _reported_threshold(scope_threshold),
        "priority": priority,
        "training_mean_improvement": mean,
        "training_selection_count": selections,
    }


POLICY_SPECS = {
    "wait_only": lambda _units: (_choose_wait, {"fitted": False}),
    "estimated_advantage_positive": lambda _units: (
        _fixed_advantage_policy,
        {"fitted": False, "threshold": 0.0},
    ),
    "fitted_reassignment_threshold": lambda units: _fit_single_threshold(
        units,
        SINGLE_OPERATION_REASSIGNMENT,
        "estimated_reassignment_advantage",
    ),
    "fitted_reassignment_scope": lambda units: _fit_single_threshold(
        units,
        SINGLE_OPERATION_REASSIGNMENT,
        "repair_scope_size",
    ),
    "fitted_partial_scope_duration": _fit_partial_rule,
    "fitted_joint_threshold": _fit_joint_rule,
}


def _evaluation_record(
    unit: dict,
    policy_name: str,
    selected_action: str,
    fold_seed: int,
) -> dict:
    wait = unit["outcomes"][WAIT_FOR_REPAIR]
    selected = unit["outcomes"][selected_action]
    wait_makespan = float(wait["capped_makespan"])
    selected_makespan = float(selected["capped_makespan"])
    improvement = wait_makespan - selected_makespan
    return {
        "family": unit["family"],
        "topology": unit["topology"],
        "seed": unit["seed"],
        "severity": unit["severity"],
        "cluster": unit["cluster"],
        "fold_seed": int(fold_seed),
        "policy": policy_name,
        "selected_action": selected_action,
        "selected_done": bool(selected["done"]),
        "wait_capped_makespan": wait_makespan,
        "selected_capped_makespan": selected_makespan,
        "makespan_improvement": improvement,
        "relative_improvement": (
            improvement / wait_makespan if wait_makespan > 0 else 0.0
        ),
    }


def cross_fitted_screen(units: list[dict]) -> dict:
    seeds = sorted({int(unit["seed"]) for unit in units})
    records = {name: [] for name in POLICY_SPECS}
    fold_models = {name: [] for name in POLICY_SPECS}
    for fold_seed in seeds:
        training = [
            unit for unit in units if int(unit["seed"]) != fold_seed
        ]
        testing = [
            unit for unit in units if int(unit["seed"]) == fold_seed
        ]
        for policy_name, fit in POLICY_SPECS.items():
            choose, parameters = fit(training)
            fold_models[policy_name].append(
                {
                    "fold_seed": fold_seed,
                    "training_unit_count": len(training),
                    "test_unit_count": len(testing),
                    "parameters": parameters,
                }
            )
            for unit in testing:
                selected = choose(
                    dict(unit["features"]),
                    set(unit["eligible_actions"]),
                )
                records[policy_name].append(
                    _evaluation_record(
                        unit,
                        policy_name,
                        selected,
                        fold_seed,
                    )
                )
    policies = {}
    for name, rows in records.items():
        summary = _comparison_summary(rows)
        selection_count = Counter(
            row["selected_action"] for row in rows
        )
        completion_rate = (
            sum(row["selected_done"] for row in rows) / len(rows)
            if rows
            else 0.0
        )
        passed = (
            name != "wait_only"
            and completion_rate == 1.0
            and summary["mean_makespan_improvement"] > 0
            and summary["ci_lower_positive"]
        )
        policies[name] = {
            "status": "PASSED" if passed else "NOT_PASSED",
            "completion_rate": completion_rate,
            "selection_count": dict(selection_count),
            "summary": summary,
            "fold_models": fold_models[name],
            "records": rows,
        }
    passed_policies = [
        name
        for name, payload in policies.items()
        if payload["status"] == "PASSED"
    ]
    return {
        "status": "PASSED" if passed_policies else "NOT_PASSED",
        "fold_definition": "leave_one_seed_out",
        "fold_seeds": seeds,
        "passed_policies": passed_policies,
        "policies": policies,
    }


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
    estimates = [row["estimated_advantage"] for row in rows]
    realized = [row["realized_improvement"] for row in rows]
    confusion = Counter(
        (
            "estimated_positive"
            if row["estimated_advantage"] > 0
            else "estimated_nonpositive",
            "realized_positive"
            if row["realized_improvement"] > 0
            else "realized_nonpositive",
        )
        for row in rows
    )
    return {
        "count": len(rows),
        "mean_estimated_advantage": (
            sum(estimates) / len(estimates) if estimates else 0.0
        ),
        "mean_realized_improvement": (
            sum(realized) / len(realized) if realized else 0.0
        ),
        "mean_absolute_error": (
            sum(abs(estimate - actual) for estimate, actual in zip(
                estimates,
                realized,
            ))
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
        "confusion": {
            f"{estimated}__{actual}": confusion[(estimated, actual)]
            for estimated in (
                "estimated_positive",
                "estimated_nonpositive",
            )
            for actual in (
                "realized_positive",
                "realized_nonpositive",
            )
        },
    }


def _calibration_result(
    rows: list[dict],
    estimator_version: str,
) -> dict:
    subgroups = {}
    for field in ("family", "topology", "severity"):
        values = sorted({row[field] for row in rows})
        subgroups[field] = {
            str(value): _calibration_summary(
                [row for row in rows if row[field] == value]
            )
            for value in values
        }
    overall = _calibration_summary(rows)
    gate = {
        "pearson_at_least_0_30": (
            overall["pearson_correlation"] >= 0.30
        ),
        "sign_accuracy_at_least_0_65": (
            overall["sign_accuracy"] >= 0.65
        ),
    }
    return {
        "estimator_version": estimator_version,
        "status": "PASSED" if all(gate.values()) else "NOT_PASSED",
        "gate": gate,
        "overall": overall,
        "subgroups": subgroups,
        "records": rows,
    }


def reassignment_calibration(units: list[dict]) -> dict:
    rows = []
    for unit in units:
        if SINGLE_OPERATION_REASSIGNMENT not in unit["outcomes"]:
            continue
        wait = unit["outcomes"][WAIT_FOR_REPAIR]["capped_makespan"]
        reassigned = unit["outcomes"][
            SINGLE_OPERATION_REASSIGNMENT
        ]["capped_makespan"]
        rows.append(
            {
                "family": unit["family"],
                "topology": unit["topology"],
                "seed": unit["seed"],
                "severity": unit["severity"],
                "estimated_advantage": unit["features"][
                    "estimated_reassignment_advantage"
                ],
                "realized_improvement": float(wait) - float(reassigned),
            }
        )
    return _calibration_result(rows, "v1_operation_completion")


def diagnostic_v2_calibration(
    units: list[dict],
    estimates: dict[tuple, dict],
) -> dict:
    rows = []
    unavailable = []
    policy_records = []
    for unit in units:
        key = (
            unit["family"],
            unit["topology"],
            int(unit["seed"]),
            unit["severity"],
        )
        diagnostic = estimates.get(key)
        if diagnostic is None or not diagnostic.get("available"):
            unavailable.append(
                {
                    "family": unit["family"],
                    "topology": unit["topology"],
                    "seed": unit["seed"],
                    "severity": unit["severity"],
                    "reason": (
                        "missing"
                        if diagnostic is None
                        else diagnostic.get("reason", "unavailable")
                    ),
                }
            )
            continue
        wait = unit["outcomes"][WAIT_FOR_REPAIR]["capped_makespan"]
        reassigned = unit["outcomes"][
            SINGLE_OPERATION_REASSIGNMENT
        ]["capped_makespan"]
        estimate = float(
            diagnostic["estimated_reassignment_advantage"]
        )
        realized = float(wait) - float(reassigned)
        rows.append(
            {
                "family": unit["family"],
                "topology": unit["topology"],
                "seed": unit["seed"],
                "severity": unit["severity"],
                "estimated_advantage": estimate,
                "realized_improvement": realized,
            }
        )
        selected = (
            SINGLE_OPERATION_REASSIGNMENT
            if estimate > 0
            else WAIT_FOR_REPAIR
        )
        selected_outcome = unit["outcomes"][selected]
        improvement = (
            float(wait)
            - float(selected_outcome["capped_makespan"])
        )
        policy_records.append(
            {
                "family": unit["family"],
                "topology": unit["topology"],
                "seed": unit["seed"],
                "severity": unit["severity"],
                "cluster": unit["cluster"],
                "selected_action": selected,
                "selected_done": selected_outcome["done"],
                "makespan_improvement": improvement,
                "relative_improvement": (
                    improvement / float(wait)
                    if float(wait) > 0
                    else 0.0
                ),
            }
        )
    result = _calibration_result(rows, "v2_end_to_end_diagnostic")
    result["coverage"] = {
        "available": len(rows),
        "unavailable": len(unavailable),
        "unavailable_units": unavailable,
    }
    result["positive_advantage_policy"] = {
        "summary": _comparison_summary(policy_records),
        "selection_count": dict(
            Counter(
                row["selected_action"] for row in policy_records
            )
        ),
        "completion_rate": (
            sum(row["selected_done"] for row in policy_records)
            / len(policy_records)
            if policy_records
            else 0.0
        ),
        "records": policy_records,
    }
    return result


def analyze(
    cases: list[dict],
    configs: list[dict],
    diagnostic_estimates: dict[tuple, dict] | None = None,
) -> dict:
    units = build_units(cases)
    audit = leakage_audit(units)
    if not audit["passed"]:
        raise RuntimeError("online feature leakage audit failed")
    screen = cross_fitted_screen(units)
    feature_rows = [
        {
            "family": unit["family"],
            "topology": unit["topology"],
            "seed": unit["seed"],
            "severity": unit["severity"],
            "features": unit["features"],
            "eligible_actions": unit["eligible_actions"],
        }
        for unit in units
    ]
    v1_calibration = reassignment_calibration(units)
    estimator_comparison = {
        "v1_operation_completion": v1_calibration,
    }
    if diagnostic_estimates:
        estimator_comparison["v2_end_to_end_diagnostic"] = (
            diagnostic_v2_calibration(units, diagnostic_estimates)
        )
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "study_type": "retrospective_hypothesis_screen",
        "independent_confirmation_required": True,
        "status": screen["status"],
        "case_count": len(cases),
        "unit_count": len(units),
        "config_count": len(configs),
        "online_feature_contract": {
            "schema_version": "skycausal.machine-response-features.v1",
            "features": list(ONLINE_FEATURE_NAMES),
            "policy_actions": list(POLICY_ACTIONS),
            "excluded_action": HOLD_UNPICKED_AT_SOURCE,
            "excluded_action_reason": (
                "36 eligible units and one post-hoc oracle selection; "
                "retain as an action but exclude from the first selector"
            ),
        },
        "leakage_audit": audit,
        "feature_rows": feature_rows,
        "reassignment_estimator_calibration": v1_calibration,
        "reassignment_estimator_comparison": estimator_comparison,
        "cross_fitted_screen": screen,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument(
        "--diagnostic-input",
        action="append",
        default=[],
        type=Path,
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases, configs = _load(args.inputs)
    diagnostics = _load_diagnostic_estimates(args.diagnostic_input)
    result = analyze(cases, configs, diagnostics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
