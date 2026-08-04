#!/usr/bin/env python3
"""Analyze the preregistered machine-breakdown scope selector."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from experiment.skycausal.analyze_machine_response_value import (
    _invariant_checks,
)
from experiment.skycausal.analyze_partial_repair_value import (
    _comparison_summary,
)
from experiment.skycausal.machine_response import (
    SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
)


ANALYSIS_SCHEMA_VERSION = "skycausal.machine-scope-selector.v1"
FROZEN_SCOPE_THRESHOLD = 18
DEVELOPMENT_INSTANCES = {"mfjs01.json", "mk01.json"}


def _load(paths: list[Path]) -> tuple[list[dict], list[dict], list[dict]]:
    cases = []
    errors = []
    configs = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cases.extend(payload.get("cases", []))
        errors.extend(payload.get("errors", []))
        configs.append(payload.get("config", {}))
    return cases, errors, configs


def _rows_for_severity(case: dict, severity: str) -> dict[str, dict]:
    return {
        row["response_action"]: row
        for row in case.get("experiments", [])
        if row.get("severity") == severity
    }


def _selector_record(
    case: dict,
    severity: str,
    rows: dict[str, dict],
) -> dict:
    wait = rows[WAIT_FOR_REPAIR]
    reassignment = rows[SINGLE_OPERATION_REASSIGNMENT]
    scope_size = int(
        wait["event"]["intensity"]["repair_scope_size"]
    )
    should_reassign = scope_size >= FROZEN_SCOPE_THRESHOLD
    fallback = should_reassign and not reassignment.get("eligible")
    selected_action = (
        SINGLE_OPERATION_REASSIGNMENT
        if should_reassign and reassignment.get("eligible")
        else WAIT_FOR_REPAIR
    )
    selected = rows[selected_action]
    selected_outcome = selected.get("outcome")
    wait_outcome = wait.get("outcome")
    if selected_outcome is None or wait_outcome is None:
        raise ValueError(
            f"missing selected outcome for {case['family']}/"
            f"{case['topology']}/seed-{case['seed']}/{severity}"
        )
    wait_makespan = float(wait_outcome["capped_makespan"])
    selected_makespan = float(selected_outcome["capped_makespan"])
    improvement = wait_makespan - selected_makespan
    return {
        "family": case["family"],
        "topology": case["topology"],
        "seed": int(case["seed"]),
        "severity": severity,
        "cluster": (
            case["family"],
            case["topology"],
            int(case["seed"]),
        ),
        "instance": Path(case["fjsp_path"]).name,
        "repair_scope_size": scope_size,
        "single_reassignment_eligible": bool(
            reassignment.get("eligible")
        ),
        "selected_action": selected_action,
        "fallback_to_wait_due_to_ineligibility": fallback,
        "selected_done": bool(selected_outcome["done"]),
        "wait_done": bool(wait_outcome["done"]),
        "wait_capped_makespan": wait_makespan,
        "selected_capped_makespan": selected_makespan,
        "makespan_improvement": improvement,
        "relative_improvement": (
            improvement / wait_makespan if wait_makespan > 0 else 0.0
        ),
        "selected_invariants": _invariant_checks(selected),
    }


def _fixed_reassignment_record(
    case: dict,
    severity: str,
    rows: dict[str, dict],
) -> dict:
    wait = rows[WAIT_FOR_REPAIR]
    reassignment = rows[SINGLE_OPERATION_REASSIGNMENT]
    wait_outcome = wait.get("outcome")
    reassignment_outcome = reassignment.get("outcome")
    if wait_outcome is None or reassignment_outcome is None:
        raise ValueError("fixed reassignment diagnostic requires outcomes")
    wait_makespan = float(wait_outcome["capped_makespan"])
    reassignment_makespan = float(
        reassignment_outcome["capped_makespan"]
    )
    improvement = wait_makespan - reassignment_makespan
    return {
        "family": case["family"],
        "topology": case["topology"],
        "seed": int(case["seed"]),
        "severity": severity,
        "cluster": (
            case["family"],
            case["topology"],
            int(case["seed"]),
        ),
        "repair_scope_size": int(
            wait["event"]["intensity"]["repair_scope_size"]
        ),
        "makespan_improvement": improvement,
        "relative_improvement": (
            improvement / wait_makespan if wait_makespan > 0 else 0.0
        ),
    }


def analyze(
    cases: list[dict],
    errors: list[dict],
    configs: list[dict],
) -> dict:
    records = []
    fixed_reassignment_records = []
    missing_action_rows = []
    target_cases = [case for case in cases if case.get("target_found")]
    for case in target_cases:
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
            rows = _rows_for_severity(case, severity)
            missing = {
                WAIT_FOR_REPAIR,
                SINGLE_OPERATION_REASSIGNMENT,
            } - set(rows)
            if missing:
                missing_action_rows.append(
                    {
                        "family": case["family"],
                        "topology": case["topology"],
                        "seed": int(case["seed"]),
                        "severity": severity,
                        "missing": sorted(missing),
                    }
                )
                continue
            records.append(_selector_record(case, severity, rows))
            if rows[SINGLE_OPERATION_REASSIGNMENT].get("eligible"):
                fixed_reassignment_records.append(
                    _fixed_reassignment_record(case, severity, rows)
                )

    instances = sorted({record["instance"] for record in records})
    development_contamination = sorted(
        set(instances) & DEVELOPMENT_INSTANCES
    )
    summary = _comparison_summary(records)
    subgroup_summaries = {}
    for field in ("family", "topology", "severity"):
        grouped = defaultdict(list)
        for record in records:
            grouped[record[field]].append(record)
        subgroup_summaries[field] = {
            str(group): _comparison_summary(rows)
            for group, rows in sorted(grouped.items())
        }
    fixed_reassignment_subgroups = {}
    for field in ("family", "topology", "severity"):
        grouped = defaultdict(list)
        for record in fixed_reassignment_records:
            grouped[record[field]].append(record)
        fixed_reassignment_subgroups[field] = {
            str(group): _comparison_summary(rows)
            for group, rows in sorted(grouped.items())
        }
    scope_distribution = {}
    for family in sorted(
        {record["family"] for record in fixed_reassignment_records}
    ):
        counts = Counter(
            record["repair_scope_size"]
            for record in fixed_reassignment_records
            if record["family"] == family
        )
        scope_distribution[family] = {
            str(scope): count for scope, count in sorted(counts.items())
        }
    selection_count = Counter(
        record["selected_action"] for record in records
    )
    reassignment_count = selection_count[
        SINGLE_OPERATION_REASSIGNMENT
    ]
    selected_invariant_pass = sum(
        record["selected_invariants"]["passed"]
        for record in records
    )
    family_means = [
        group["mean_makespan_improvement"]
        for group in subgroup_summaries.get("family", {}).values()
    ]
    attempted_case_count = len(cases) + len(errors)
    infrastructure_gate = {
        "all_cases_have_target": (
            attempted_case_count > 0
            and len(target_cases) == attempted_case_count
        ),
        "no_runner_errors": not errors,
        "required_actions_present": not missing_action_rows,
        "no_development_instance_contamination": (
            not development_contamination
        ),
        "all_selected_outcomes_complete": (
            bool(records)
            and all(record["selected_done"] for record in records)
        ),
        "wait_outcomes_complete": (
            bool(records)
            and all(record["wait_done"] for record in records)
        ),
        "selected_invariants_100pct": (
            bool(records)
            and selected_invariant_pass == len(records)
        ),
    }
    intervention_rate = (
        reassignment_count / len(records) if records else 0.0
    )
    value_gate = {
        "mean_improvement_positive": (
            summary["mean_makespan_improvement"] > 0
        ),
        "bootstrap_ci_lower_positive": summary["ci_lower_positive"],
        "completion_not_below_wait": (
            all(record["selected_done"] for record in records)
            and all(record["wait_done"] for record in records)
        ),
        "both_families_nonnegative": (
            len(family_means) >= 2
            and all(value >= 0 for value in family_means)
        ),
        "reassignment_rate_at_least_20pct": intervention_rate >= 0.20,
    }
    infrastructure_status = (
        "PASSED"
        if all(infrastructure_gate.values())
        else "NOT_PASSED"
    )
    value_status = (
        "PASSED"
        if infrastructure_status == "PASSED"
        and all(value_gate.values())
        else "NOT_PASSED"
    )
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "study_type": "independent_confirmation",
        "frozen_rule": {
            "feature": "repair_scope_size",
            "operator": ">=",
            "threshold": FROZEN_SCOPE_THRESHOLD,
            "eligible_action": SINGLE_OPERATION_REASSIGNMENT,
            "fallback_action": WAIT_FOR_REPAIR,
        },
        "infrastructure_status": infrastructure_status,
        "value_status": value_status,
        "attempted_case_count": attempted_case_count,
        "target_case_count": len(target_cases),
        "unit_count": len(records),
        "instances": instances,
        "development_instances": sorted(DEVELOPMENT_INSTANCES),
        "development_contamination": development_contamination,
        "config_count": len(configs),
        "error_count": len(errors),
        "errors": errors,
        "missing_action_rows": missing_action_rows,
        "selection_count": dict(selection_count),
        "fallback_count": sum(
            record["fallback_to_wait_due_to_ineligibility"]
            for record in records
        ),
        "reassignment_rate": intervention_rate,
        "selected_invariant_pass_count": selected_invariant_pass,
        "summary": summary,
        "subgroups": subgroup_summaries,
        "diagnostics": {
            "scope_distribution": scope_distribution,
            "fixed_reassignment_vs_wait": _comparison_summary(
                fixed_reassignment_records
            ),
            "fixed_reassignment_subgroups": (
                fixed_reassignment_subgroups
            ),
        },
        "infrastructure_gate": infrastructure_gate,
        "value_gate": value_gate,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases, errors, configs = _load(args.inputs)
    result = analyze(cases, errors, configs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
