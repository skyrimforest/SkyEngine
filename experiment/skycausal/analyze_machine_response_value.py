#!/usr/bin/env python3
"""Analyze event-specific machine-breakdown response experiments."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from experiment.skycausal.analyze_partial_repair_value import (
    _comparison_summary,
    _mean,
)
from experiment.skycausal.machine_response import (
    AFFECTED_JOB_PARTIAL_RESCHEDULING,
    HOLD_UNPICKED_AT_SOURCE,
    MACHINE_RESPONSE_ACTIONS,
    SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
)


ANALYSIS_SCHEMA_VERSION = "skycausal.machine-response-analysis.v1"
PAIR_DEFINITIONS = {
    "source_hold_vs_wait": (
        WAIT_FOR_REPAIR,
        HOLD_UNPICKED_AT_SOURCE,
    ),
    "single_reassignment_vs_wait": (
        WAIT_FOR_REPAIR,
        SINGLE_OPERATION_REASSIGNMENT,
    ),
    "partial_rescheduling_vs_wait": (
        WAIT_FOR_REPAIR,
        AFFECTED_JOB_PARTIAL_RESCHEDULING,
    ),
    "single_reassignment_vs_partial_rescheduling": (
        AFFECTED_JOB_PARTIAL_RESCHEDULING,
        SINGLE_OPERATION_REASSIGNMENT,
    ),
}


def _load(paths: list[Path]) -> tuple[list[dict], list[dict], list[dict]]:
    cases = []
    errors = []
    configs = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        configs.append(payload.get("config", {}))
        errors.extend(payload.get("errors", []))
        cases.extend(payload.get("cases", []))
    return cases, errors, configs


def _invariant_checks(experiment: dict) -> dict:
    outcome = experiment.get("outcome")
    immediate = experiment.get("immediate_invariants", {})
    response = experiment.get("response_audit", {})
    if outcome is None:
        checks = {"outcome_present": False}
        return {"passed": False, "checks": checks}
    transport = outcome.get("transport_audit", {})
    checks = {
        "outcome_present": True,
        "event_applied": bool(experiment.get("event_applied")),
        "response_applied": response.get("status") == "applied",
        "processing_operations_preserved": immediate.get(
            "processing_operations_preserved",
            False,
        ),
        "processing_elapsed_preserved": immediate.get(
            "processing_elapsed_preserved",
            False,
        ),
        "machine_queues_preserved": immediate.get(
            "machine_queues_preserved",
            False,
        ),
        "loaded_transports_preserved": immediate.get(
            "loaded_transports_preserved",
            False,
        ),
        "preemption_counts_preserved": immediate.get(
            "preemption_counts_preserved",
            False,
        ),
        "no_duplicate_operation_delivery": not transport.get(
            "duplicate_operation_delivery",
            True,
        ),
        "no_duplicate_finished_task_id": not transport.get(
            "duplicate_finished_task_id",
            True,
        ),
        "cancelled_task_not_executed": not transport.get(
            "cancelled_task_executed",
            True,
        ),
        "transport_semantics_valid": transport.get(
            "transport_semantics_valid",
            False,
        ),
        "terminal_transport_count_valid": transport.get(
            "terminal_transport_count_valid",
            False,
        ),
        "no_gateway_failure": not outcome.get(
            "job_solver_diagnostics",
            {},
        ).get("failure_events"),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _paired_record(
    unit_key: tuple,
    baseline_action: str,
    candidate_action: str,
    baseline: dict,
    candidate: dict,
) -> dict:
    family, topology, seed, severity = unit_key
    baseline_outcome = baseline["outcome"]
    candidate_outcome = candidate["outcome"]
    baseline_makespan = float(baseline_outcome["capped_makespan"])
    candidate_makespan = float(candidate_outcome["capped_makespan"])
    improvement = baseline_makespan - candidate_makespan
    return {
        "family": family,
        "topology": topology,
        "seed": int(seed),
        "severity": severity,
        "cluster": (family, topology, int(seed)),
        "baseline_action": baseline_action,
        "candidate_action": candidate_action,
        "baseline_capped_makespan": baseline_makespan,
        "candidate_capped_makespan": candidate_makespan,
        "makespan_improvement": improvement,
        "relative_improvement": (
            improvement / baseline_makespan
            if baseline_makespan > 0
            else 0.0
        ),
        "twt_improvement": float(
            baseline_outcome["total_weighted_tardiness"]
        )
        - float(candidate_outcome["total_weighted_tardiness"]),
        "otd_change": float(
            candidate_outcome["on_time_delivery_rate"]
        )
        - float(baseline_outcome["on_time_delivery_rate"]),
        "candidate_scope": list(candidate.get("response_scope", [])),
    }


def analyze(
    cases: list[dict],
    errors: list[dict],
    configs: list[dict],
) -> dict:
    attempted_case_count = len(cases) + len(errors)
    target_cases = [case for case in cases if case.get("target_found")]
    target_coverage = len(target_cases) / max(attempted_case_count, 1)
    units = {}
    duplicate_rows = []
    action_attempted = Counter()
    action_eligible = Counter()
    ineligible_reasons = defaultdict(Counter)
    for case in target_cases:
        for experiment in case.get("experiments", []):
            action = experiment["response_action"]
            action_attempted[action] += 1
            if experiment.get("eligible"):
                action_eligible[action] += 1
            else:
                ineligible_reasons[action].update(
                    experiment.get("ineligible_reasons", [])
                )
            key = (
                case["family"],
                case["topology"],
                int(case["seed"]),
                experiment["severity"],
            )
            rows = units.setdefault(key, {})
            if action in rows:
                duplicate_rows.append((*key, action))
            rows[action] = experiment

    comparisons = {name: [] for name in PAIR_DEFINITIONS}
    for key, rows in sorted(units.items()):
        for name, (baseline_action, candidate_action) in (
            PAIR_DEFINITIONS.items()
        ):
            baseline = rows.get(baseline_action)
            candidate = rows.get(candidate_action)
            if (
                baseline is None
                or candidate is None
                or not baseline.get("eligible")
                or not candidate.get("eligible")
                or baseline.get("outcome") is None
                or candidate.get("outcome") is None
            ):
                continue
            comparisons[name].append(
                _paired_record(
                    key,
                    baseline_action,
                    candidate_action,
                    baseline,
                    candidate,
                )
            )

    comparison_summaries = {
        name: _comparison_summary(records)
        for name, records in comparisons.items()
    }
    subgroup_summaries = {}
    for name, records in comparisons.items():
        subgroup_summaries[name] = {}
        for field in ("family", "topology", "severity"):
            grouped = defaultdict(list)
            for record in records:
                grouped[record[field]].append(record)
            subgroup_summaries[name][field] = {
                str(group): _comparison_summary(rows)
                for group, rows in sorted(grouped.items())
            }

    action_outcomes = defaultdict(list)
    invariant_rows = []
    for key, rows in sorted(units.items()):
        for action, experiment in rows.items():
            if not experiment.get("eligible"):
                continue
            outcome = experiment.get("outcome")
            if outcome is not None:
                action_outcomes[action].append(outcome)
            invariant_rows.append(
                {
                    "unit": key,
                    "response_action": action,
                    **_invariant_checks(experiment),
                }
            )

    oracle_records = []
    oracle_selection = Counter()
    for key, rows in sorted(units.items()):
        wait = rows.get(WAIT_FOR_REPAIR)
        if wait is None or wait.get("outcome") is None:
            continue
        candidates = [
            row
            for row in rows.values()
            if row.get("eligible") and row.get("outcome") is not None
        ]
        best = min(
            candidates,
            key=lambda row: (
                float(row["outcome"]["capped_makespan"]),
                int(row["response_rank_within_event"]),
            ),
        )
        oracle_selection[best["response_action"]] += 1
        oracle_records.append(
            _paired_record(
                key,
                WAIT_FOR_REPAIR,
                best["response_action"],
                wait,
                best,
            )
        )

    action_summary = {}
    for action in MACHINE_RESPONSE_ACTIONS:
        outcomes = action_outcomes[action]
        action_summary[action] = {
            "attempted": action_attempted[action],
            "eligible": action_eligible[action],
            "eligibility_rate": (
                action_eligible[action] / action_attempted[action]
                if action_attempted[action]
                else 0.0
            ),
            "ineligible_reasons": dict(ineligible_reasons[action]),
            "outcome_count": len(outcomes),
            "completion_rate": _mean(
                [float(outcome["done"]) for outcome in outcomes]
            ),
            "mean_capped_makespan": _mean(
                [
                    float(outcome["capped_makespan"])
                    for outcome in outcomes
                ]
            ),
        }

    expected_outcome_count = sum(action_eligible.values())
    invariant_pass_count = sum(
        row["passed"] for row in invariant_rows
    )
    fixed_positive = [
        name
        for name in (
            "source_hold_vs_wait",
            "single_reassignment_vs_wait",
            "partial_rescheduling_vs_wait",
        )
        if comparison_summaries[name][
            "mean_makespan_improvement"
        ] > 0
        and comparison_summaries[name]["ci_lower_positive"]
    ]
    infrastructure_gate = {
        "target_coverage_at_least_80pct": target_coverage >= 0.80,
        "no_execution_errors": not errors,
        "no_duplicate_action_rows": not duplicate_rows,
        "wait_available_for_every_unit": (
            len(units) > 0
            and action_eligible[WAIT_FOR_REPAIR] == len(units)
        ),
        "eligible_actions_have_outcomes": (
            len(invariant_rows) == expected_outcome_count
        ),
        "infrastructure_invariants_100pct": (
            bool(invariant_rows)
            and invariant_pass_count == len(invariant_rows)
        ),
        "all_action_completion_at_least_95pct": all(
            action_summary[action]["completion_rate"] >= 0.95
            for action in MACHINE_RESPONSE_ACTIONS
            if action_summary[action]["outcome_count"]
        ),
    }
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "infrastructure_status": (
            "PASSED"
            if all(infrastructure_gate.values())
            else "NOT_PASSED"
        ),
        "fixed_action_value_status": (
            "PASSED" if fixed_positive else "NOT_PASSED"
        ),
        "config_count": len(configs),
        "attempted_case_count": attempted_case_count,
        "target_case_count": len(target_cases),
        "target_coverage": target_coverage,
        "paired_unit_count": len(units),
        "error_count": len(errors),
        "errors": errors,
        "duplicate_rows": duplicate_rows,
        "action_summary": action_summary,
        "comparison_records": comparisons,
        "comparisons": comparison_summaries,
        "subgroups": subgroup_summaries,
        "oracle": {
            "summary": _comparison_summary(oracle_records),
            "selection_count": dict(oracle_selection),
        },
        "fixed_actions_with_positive_ci": fixed_positive,
        "invariant_episode_count": len(invariant_rows),
        "invariant_pass_count": invariant_pass_count,
        "infrastructure_gate": infrastructure_gate,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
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
