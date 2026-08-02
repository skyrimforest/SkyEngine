#!/usr/bin/env python3
"""Analyze paired recovery-level 3 value experiments."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


ANALYSIS_SCHEMA_VERSION = "skycausal.partial-repair-value-analysis.v1"


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        max(0, int(round(quantile * (len(ordered) - 1)))),
    )
    return float(ordered[index])


def _pearson(rows: list[dict], x_key: str, y_key: str) -> float:
    if len(rows) < 2:
        return 0.0
    xs = [float(row[x_key]) for row in rows]
    ys = [float(row[y_key]) for row in rows]
    mean_x = _mean(xs)
    mean_y = _mean(ys)
    numerator = sum(
        (x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)
    )
    denominator = math.sqrt(
        sum((x - mean_x) ** 2 for x in xs)
        * sum((y - mean_y) ** 2 for y in ys)
    )
    return numerator / denominator if denominator > 0 else 0.0


def _cluster_bootstrap(
    records: list[dict],
    value_key: str,
    iterations: int = 20000,
    seed: int = 20260803,
) -> tuple[float, float]:
    clusters = defaultdict(list)
    for record in records:
        clusters[record["cluster"]].append(float(record[value_key]))
    cluster_ids = sorted(clusters)
    if not cluster_ids:
        return 0.0, 0.0
    rng = random.Random(seed)
    samples = []
    for _ in range(iterations):
        selected = [
            cluster_ids[rng.randrange(len(cluster_ids))]
            for _ in cluster_ids
        ]
        values = [
            value
            for cluster_id in selected
            for value in clusters[cluster_id]
        ]
        samples.append(_mean(values))
    samples.sort()
    return (
        samples[int(0.025 * (iterations - 1))],
        samples[int(0.975 * (iterations - 1))],
    )


def load_payloads(paths: list[Path]) -> tuple[list[dict], list[dict], list[dict]]:
    cases = []
    errors = []
    configs = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        configs.append(payload.get("config", {}))
        errors.extend(payload.get("errors", []))
        for case in payload.get("cases", []):
            row = dict(case)
            row["_source"] = str(path)
            cases.append(row)
    return cases, errors, configs


def _level3_revision(outcome: dict) -> dict | None:
    revisions = [
        revision
        for revision in outcome.get("plan_revisions", [])
        if revision.get("recovery_level") == 3
    ]
    return revisions[-1] if revisions else None


def _level3_invariants(row: dict) -> dict:
    outcome = row["outcome"]
    immediate = outcome.get("immediate_invariants", {})
    transport = outcome.get("transport_audit", {})
    revision = _level3_revision(outcome)
    checks = {
        "event_applied": bool(row.get("event_applied")),
        "revision_activated": (
            revision is not None and revision.get("status") == "activated"
        ),
        "repair_scope_nonempty": bool(
            revision
            and revision.get("reschedulable_operations")
        ),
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
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "revision": revision,
    }


def _comparison_summary(records: list[dict]) -> dict:
    values = [float(record["makespan_improvement"]) for record in records]
    relative = [float(record["relative_improvement"]) for record in records]
    ci_low, ci_high = _cluster_bootstrap(
        records,
        "makespan_improvement",
    )
    relative_low, relative_high = _cluster_bootstrap(
        records,
        "relative_improvement",
    )
    return {
        "paired_count": len(records),
        "cluster_count": len({record["cluster"] for record in records}),
        "mean_makespan_improvement": _mean(values),
        "median_makespan_improvement": _percentile(values, 0.5),
        "mean_relative_improvement": _mean(relative),
        "median_relative_improvement": _percentile(relative, 0.5),
        "win_count": sum(value > 0 for value in values),
        "tie_count": sum(value == 0 for value in values),
        "loss_count": sum(value < 0 for value in values),
        "bootstrap_95_ci": [ci_low, ci_high],
        "relative_bootstrap_95_ci": [
            relative_low,
            relative_high,
        ],
        "ci_lower_positive": ci_low > 0,
    }


def analyze(
    cases: list[dict],
    errors: list[dict],
    configs: list[dict],
) -> dict:
    attempted_cases = len(cases) + len(errors)
    eligible_cases = [case for case in cases if case.get("target_found")]
    target_coverage = len(eligible_cases) / max(attempted_cases, 1)
    target_missing = [
        {
            "family": case["family"],
            "topology": case["topology"],
            "seed": case["seed"],
        }
        for case in cases
        if not case.get("target_found")
    ]

    indexed = {}
    case_context = {}
    duplicate_keys = []
    for case in eligible_cases:
        case_key = (
            case["family"],
            case["topology"],
            int(case["seed"]),
        )
        case_context[case_key] = {
            "no_event_capped_makespan": float(
                case["no_event_twin"]["capped_makespan"]
            ),
            "current_operation_on_critical_path": bool(
                case["target"].get(
                    "current_operation_on_critical_path",
                    False,
                )
            ),
            "target_machine_id": int(case["target"]["machine_id"]),
        }
        for row in case.get("experiments", []):
            key = (
                case["family"],
                case["topology"],
                int(case["seed"]),
                row["severity"],
            )
            levels = indexed.setdefault(key, {})
            level = int(row["recovery_level"])
            if level in levels:
                duplicate_keys.append((*key, level))
            levels[level] = row
    complete_units = {
        key: levels
        for key, levels in indexed.items()
        if set(levels) == {0, 1, 2, 3}
    }
    incomplete_units = [
        {
            "family": key[0],
            "topology": key[1],
            "seed": key[2],
            "severity": key[3],
            "levels": sorted(levels),
        }
        for key, levels in indexed.items()
        if set(levels) != {0, 1, 2, 3}
    ]

    comparisons = {"level3_vs_level1": [], "level3_vs_level0": []}
    level3_invariants = []
    level1_level2_equal = []
    solver_wall_times = []
    nervousness_rows = []
    completion = defaultdict(list)
    for key, levels in sorted(complete_units.items()):
        family, topology, seed, severity = key
        cluster = (family, topology, seed)
        for level, row in levels.items():
            completion[level].append(bool(row["outcome"]["done"]))
        for baseline_level, name in (
            (1, "level3_vs_level1"),
            (0, "level3_vs_level0"),
        ):
            baseline = levels[baseline_level]["outcome"]
            repaired = levels[3]["outcome"]
            baseline_makespan = float(baseline["capped_makespan"])
            repaired_makespan = float(repaired["capped_makespan"])
            improvement = baseline_makespan - repaired_makespan
            context = case_context[(family, topology, seed)]
            comparisons[name].append(
                {
                    "family": family,
                    "topology": topology,
                    "seed": seed,
                    "severity": severity,
                    "cluster": cluster,
                    "baseline_level": baseline_level,
                    "baseline_capped_makespan": baseline_makespan,
                    "level3_capped_makespan": repaired_makespan,
                    "no_event_capped_makespan": context[
                        "no_event_capped_makespan"
                    ],
                    "level1_disturbance_loss_vs_twin": (
                        float(levels[1]["outcome"]["capped_makespan"])
                        - context["no_event_capped_makespan"]
                    ),
                    "current_operation_on_critical_path": context[
                        "current_operation_on_critical_path"
                    ],
                    "makespan_improvement": improvement,
                    "relative_improvement": (
                        improvement / baseline_makespan
                        if baseline_makespan > 0
                        else 0.0
                    ),
                    "twt_improvement": float(
                        baseline["total_weighted_tardiness"]
                    )
                    - float(repaired["total_weighted_tardiness"]),
                    "otd_change": float(
                        repaired["on_time_delivery_rate"]
                    )
                    - float(baseline["on_time_delivery_rate"]),
                }
            )
        level1_level2_equal.append(
            levels[1]["outcome"]["physical_outcome_hash"]
            == levels[2]["outcome"]["physical_outcome_hash"]
        )
        invariant = _level3_invariants(levels[3])
        level3_invariants.append(
            {
                "family": family,
                "topology": topology,
                "seed": seed,
                "severity": severity,
                **invariant,
            }
        )
        revision = invariant["revision"]
        if revision is not None and revision.get("solver_wall_time") is not None:
            solver_wall_times.append(
                float(revision["solver_wall_time"])
            )
        nervousness = levels[3]["outcome"]["schedule_nervousness"]
        activation = (
            (revision or {}).get("activation") or {}
        )
        nervousness_rows.append(
            {
                "family": family,
                "topology": topology,
                "seed": seed,
                "severity": severity,
                "makespan_improvement": (
                    float(levels[1]["outcome"]["capped_makespan"])
                    - float(levels[3]["outcome"]["capped_makespan"])
                ),
                "changed_operation_count": float(
                    nervousness.get("changed_operation_count", 0)
                ),
                "machine_assignment_change_count": float(
                    nervousness.get(
                        "machine_assignment_change_count",
                        0,
                    )
                ),
                "operation_sequence_change_count": float(
                    nervousness.get(
                        "operation_sequence_change_count",
                        0,
                    )
                ),
                "start_time_shift_total": float(
                    nervousness.get("start_time_shift_total", 0.0)
                ),
                "repair_scope_size": len(
                    (revision or {}).get(
                        "reschedulable_operations",
                        [],
                    )
                ),
                "cancelled_task_count": len(
                    activation.get("cancelled_task_ids", [])
                ),
                "released_agent_count": len(
                    activation.get("released_agent_ids", [])
                ),
            }
        )

    main_records = comparisons["level3_vs_level1"]
    comparison_summaries = {
        name: _comparison_summary(records)
        for name, records in comparisons.items()
    }
    subgroup_summaries = {}
    for field in ("family", "topology", "severity"):
        groups = defaultdict(list)
        for record in main_records:
            groups[record[field]].append(record)
        subgroup_summaries[field] = {
            str(group): _comparison_summary(records)
            for group, records in sorted(groups.items())
        }

    disturbance_groups = {
        "positive_level1_loss": [
            record
            for record in main_records
            if record["level1_disturbance_loss_vs_twin"] > 0
        ],
        "nonpositive_level1_loss": [
            record
            for record in main_records
            if record["level1_disturbance_loss_vs_twin"] <= 0
        ],
        "current_operation_on_critical_path": [
            record
            for record in main_records
            if record["current_operation_on_critical_path"]
        ],
        "current_operation_off_critical_path": [
            record
            for record in main_records
            if not record["current_operation_on_critical_path"]
        ],
    }
    posthoc_diagnostics = {
        "disturbance_groups": {
            name: _comparison_summary(records)
            for name, records in disturbance_groups.items()
        },
        "correlations": {
            "disturbance_loss_vs_repair_improvement": _pearson(
                main_records,
                "level1_disturbance_loss_vs_twin",
                "makespan_improvement",
            ),
            "scope_size_vs_repair_improvement": _pearson(
                nervousness_rows,
                "repair_scope_size",
                "makespan_improvement",
            ),
            "changed_operations_vs_repair_improvement": _pearson(
                nervousness_rows,
                "changed_operation_count",
                "makespan_improvement",
            ),
            "start_shift_vs_repair_improvement": _pearson(
                nervousness_rows,
                "start_time_shift_total",
                "makespan_improvement",
            ),
        },
        "mean_repair_scope_size": _mean(
            [row["repair_scope_size"] for row in nervousness_rows]
        ),
        "mean_changed_operation_count": _mean(
            [
                row["changed_operation_count"]
                for row in nervousness_rows
            ]
        ),
        "mean_machine_assignment_change_count": _mean(
            [
                row["machine_assignment_change_count"]
                for row in nervousness_rows
            ]
        ),
        "mean_start_time_shift_total": _mean(
            [row["start_time_shift_total"] for row in nervousness_rows]
        ),
    }

    level3_completion = _mean(
        [float(value) for value in completion[3]]
    )
    level1_completion = _mean(
        [float(value) for value in completion[1]]
    )
    valid_families = {case["family"] for case in eligible_cases}
    valid_topologies = {case["topology"] for case in eligible_cases}
    invariant_pass_count = sum(
        row["passed"] for row in level3_invariants
    )
    activation_success_count = sum(
        row["revision"] is not None
        and row["revision"].get("status") == "activated"
        for row in level3_invariants
    )
    level3_episode_count = len(level3_invariants)
    p95_solver_wall_time = _percentile(solver_wall_times, 0.95)
    main_summary = comparison_summaries["level3_vs_level1"]

    gate_checks = {
        "target_coverage_at_least_80pct": target_coverage >= 0.80,
        "both_fjsp_families_represented": len(valid_families) >= 2,
        "both_topologies_represented": len(valid_topologies) >= 2,
        "no_execution_errors": not errors,
        "no_duplicate_or_incomplete_pairs": (
            not duplicate_keys and not incomplete_units
        ),
        "level3_activation_success_100pct": (
            level3_episode_count > 0
            and activation_success_count == level3_episode_count
        ),
        "infrastructure_invariants_100pct": (
            level3_episode_count > 0
            and invariant_pass_count == level3_episode_count
        ),
        "level1_level2_physical_equality_100pct": (
            bool(level1_level2_equal)
            and all(level1_level2_equal)
        ),
        "level3_completion_at_least_95pct": (
            level3_completion >= 0.95
        ),
        "level3_completion_not_lower_than_level1": (
            level3_completion >= level1_completion
        ),
        "mean_capped_makespan_improvement_positive": (
            main_summary["mean_makespan_improvement"] > 0
        ),
        "cluster_bootstrap_ci_lower_positive": (
            main_summary["ci_lower_positive"]
        ),
        "cp_sat_p95_at_most_5_5_seconds": (
            bool(solver_wall_times)
            and p95_solver_wall_time <= 5.5
        ),
    }
    status = "PASSED" if all(gate_checks.values()) else "NOT_PASSED"
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "status": status,
        "config_count": len(configs),
        "attempted_case_count": attempted_cases,
        "valid_case_count": len(cases),
        "eligible_case_count": len(eligible_cases),
        "target_coverage": target_coverage,
        "target_missing": target_missing,
        "error_count": len(errors),
        "errors": errors,
        "paired_unit_count": len(complete_units),
        "level3_episode_count": level3_episode_count,
        "level3_activation_success_count": activation_success_count,
        "level3_invariant_pass_count": invariant_pass_count,
        "level1_level2_equal_count": sum(level1_level2_equal),
        "level1_completion_rate": level1_completion,
        "level3_completion_rate": level3_completion,
        "solver_wall_time": {
            "count": len(solver_wall_times),
            "mean": _mean(solver_wall_times),
            "p95": p95_solver_wall_time,
            "max": max(solver_wall_times, default=0.0),
        },
        "comparisons": comparison_summaries,
        "subgroups": subgroup_summaries,
        "posthoc_diagnostics": posthoc_diagnostics,
        "paired_records": main_records,
        "nervousness_records": nervousness_rows,
        "level3_invariants": level3_invariants,
        "duplicate_keys": duplicate_keys,
        "incomplete_units": incomplete_units,
        "gate_checks": gate_checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases, errors, configs = load_payloads(args.inputs)
    result = analyze(cases, errors, configs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "paired_unit_count": result["paired_unit_count"],
                "target_coverage": result["target_coverage"],
                "main_comparison": result["comparisons"][
                    "level3_vs_level1"
                ],
                "gate_checks": result["gate_checks"],
            },
            sort_keys=True,
        )
    )
    print(f"WROTE {args.output}")
    if result["status"] != "PASSED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
