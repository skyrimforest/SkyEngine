#!/usr/bin/env python3
"""Analyze terminal value of v3 operation-machine pair selection."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiment.skycausal.analyze_machine_response_value import (
    _invariant_checks,
)
from experiment.skycausal.analyze_partial_repair_value import (
    _comparison_summary,
)
from experiment.skycausal.machine_response import (
    PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
    PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
)


ANALYSIS_SCHEMA_VERSION = "skycausal.machine-operation-pair-value.v1"


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or not xs:
        return 0.0
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    numerator = sum(
        (x - mean_x) * (y - mean_y)
        for x, y in zip(xs, ys)
    )
    denominator = math.sqrt(
        sum((x - mean_x) ** 2 for x in xs)
        * sum((y - mean_y) ** 2 for y in ys)
    )
    return numerator / denominator if denominator > 0 else 0.0


def _prediction_summary(records: list[dict]) -> dict:
    predicted = [
        float(record["predicted_pair_gain"]) for record in records
    ]
    realized = [
        float(record["makespan_improvement"]) for record in records
    ]
    return {
        "count": len(records),
        "mean_predicted_pair_gain": (
            sum(predicted) / len(predicted) if predicted else 0.0
        ),
        "mean_realized_improvement": (
            sum(realized) / len(realized) if realized else 0.0
        ),
        "pearson_correlation": _pearson(predicted, realized),
        "sign_accuracy": (
            sum(
                (estimate > 0) == (actual > 0)
                for estimate, actual in zip(predicted, realized)
            )
            / len(records)
            if records
            else 0.0
        ),
    }


def _selected(row: dict) -> dict:
    return (
        row.get("response_audit", {})
        .get("eligibility_details", {})
        .get("selected", {})
    )


def _record(
    case: dict,
    severity: str,
    baseline: dict,
    candidate: dict,
) -> dict:
    baseline_makespan = float(
        baseline["outcome"]["capped_makespan"]
    )
    candidate_makespan = float(
        candidate["outcome"]["capped_makespan"]
    )
    improvement = baseline_makespan - candidate_makespan
    return {
        "instance": Path(case["fjsp_path"]).name,
        "family": case["family"],
        "topology": case["topology"],
        "seed": int(case["seed"]),
        "severity": severity,
        "cluster": (
            Path(case["fjsp_path"]).name,
            case["topology"],
            int(case["seed"]),
        ),
        "baseline_action": baseline["response_action"],
        "candidate_action": candidate["response_action"],
        "baseline_capped_makespan": baseline_makespan,
        "candidate_capped_makespan": candidate_makespan,
        "makespan_improvement": improvement,
        "relative_improvement": (
            improvement / baseline_makespan
            if baseline_makespan > 0
            else 0.0
        ),
        "baseline_done": bool(baseline["outcome"]["done"]),
        "candidate_done": bool(candidate["outcome"]["done"]),
    }


def analyze(cases: list[dict], errors: list[dict] | None = None) -> dict:
    errors = list(errors or [])
    all_records = []
    disagreement_records = []
    agreement_records = []
    pair_vs_wait = []
    machine_vs_wait = []
    invariant_rows = []
    missing_units = []
    agreement_hash_mismatches = []
    for case in cases:
        severities = sorted(
            {
                row["severity"]
                for row in case.get("experiments", [])
            }
        )
        for severity in severities:
            rows = {
                row["response_action"]: row
                for row in case.get("experiments", [])
                if row.get("severity") == severity
            }
            required = {
                WAIT_FOR_REPAIR,
                PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
                PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
            }
            if not required.issubset(rows):
                missing_units.append(
                    {
                        "instance": Path(case["fjsp_path"]).name,
                        "topology": case["topology"],
                        "seed": int(case["seed"]),
                        "severity": severity,
                        "reason": "missing_action",
                    }
                )
                continue
            wait = rows[WAIT_FOR_REPAIR]
            machine = rows[
                PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT
            ]
            pair = rows[
                PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT
            ]
            if any(
                not row.get("eligible") or row.get("outcome") is None
                for row in (wait, machine, pair)
            ):
                missing_units.append(
                    {
                        "instance": Path(case["fjsp_path"]).name,
                        "topology": case["topology"],
                        "seed": int(case["seed"]),
                        "severity": severity,
                        "reason": "ineligible_or_missing_outcome",
                    }
                )
                continue
            for row in (wait, machine, pair):
                invariant_rows.append(
                    {
                        "instance": Path(case["fjsp_path"]).name,
                        "topology": case["topology"],
                        "seed": int(case["seed"]),
                        "severity": severity,
                        "action": row["response_action"],
                        **_invariant_checks(row),
                    }
                )
            pair_record = _record(case, severity, machine, pair)
            machine_selected = _selected(machine)
            pair_selected = _selected(pair)
            operation_disagreement = (
                machine_selected["operation"]
                != pair_selected["operation"]
            )
            pair_record.update(
                {
                    "machine_only_operation": machine_selected[
                        "operation"
                    ],
                    "machine_only_machine": int(
                        machine_selected["to_machine"]
                    ),
                    "pair_operation": pair_selected["operation"],
                    "pair_machine": int(pair_selected["to_machine"]),
                    "operation_disagreement": operation_disagreement,
                    "predicted_pair_gain": float(
                        pair_selected[
                            "estimated_reassignment_advantage"
                        ]
                        - machine_selected[
                            "estimated_reassignment_advantage"
                        ]
                    ),
                }
            )
            all_records.append(pair_record)
            if operation_disagreement:
                disagreement_records.append(pair_record)
            else:
                agreement_records.append(pair_record)
                machine_hash = machine["outcome"].get(
                    "physical_outcome_hash"
                )
                pair_hash = pair["outcome"].get("physical_outcome_hash")
                if machine_hash != pair_hash:
                    agreement_hash_mismatches.append(
                        {
                            "instance": pair_record["instance"],
                            "topology": pair_record["topology"],
                            "seed": pair_record["seed"],
                            "severity": severity,
                            "machine_hash": machine_hash,
                            "pair_hash": pair_hash,
                        }
                    )
            pair_vs_wait.append(_record(case, severity, wait, pair))
            machine_vs_wait.append(
                _record(case, severity, wait, machine)
            )

    disagreement_summary = _comparison_summary(
        disagreement_records
    )
    by_instance = {
        instance: _comparison_summary(
            [
                row
                for row in disagreement_records
                if row["instance"] == instance
            ]
        )
        for instance in sorted(
            {row["instance"] for row in disagreement_records}
        )
    }
    by_topology = {
        topology: _comparison_summary(
            [
                row
                for row in disagreement_records
                if row["topology"] == topology
            ]
        )
        for topology in sorted(
            {row["topology"] for row in disagreement_records}
        )
    }
    by_severity = {
        severity: _comparison_summary(
            [
                row
                for row in disagreement_records
                if row["severity"] == severity
            ]
        )
        for severity in sorted(
            {row["severity"] for row in disagreement_records}
        )
    }
    positive_instances = [
        instance
        for instance, summary in by_instance.items()
        if summary["mean_makespan_improvement"] > 0
    ]
    completion_100pct = all(
        row["baseline_done"] and row["candidate_done"]
        for row in all_records
    ) and bool(all_records)
    invariants_100pct = all(
        row["passed"] for row in invariant_rows
    ) and bool(invariant_rows)
    disagreement_clusters = {
        tuple(row["cluster"]) for row in disagreement_records
    }
    infrastructure_gate = {
        "no_runner_errors": not errors,
        "no_missing_units": not missing_units,
        "completion_100pct": completion_100pct,
        "invariants_100pct": invariants_100pct,
        "agreement_physical_hash_identical": (
            not agreement_hash_mismatches
        ),
        "disagreement_clusters_at_least_10": (
            len(disagreement_clusters) >= 10
        ),
    }
    value_gate = {
        "mean_improvement_positive": (
            disagreement_summary["mean_makespan_improvement"] > 0
        ),
        "bootstrap_ci_lower_positive": disagreement_summary[
            "ci_lower_positive"
        ],
        "positive_mean_in_two_instances": (
            len(positive_instances) >= 2
        ),
    }
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "infrastructure_status": (
            "PASSED"
            if all(infrastructure_gate.values())
            else "NOT_PASSED"
        ),
        "value_status": (
            "PASSED" if all(value_gate.values()) else "NOT_PASSED"
        ),
        "infrastructure_gate": infrastructure_gate,
        "value_gate": value_gate,
        "error_count": len(errors),
        "errors": errors,
        "missing_units": missing_units,
        "unit_count": len(all_records),
        "disagreement_unit_count": len(disagreement_records),
        "disagreement_cluster_count": len(disagreement_clusters),
        "agreement_unit_count": len(agreement_records),
        "agreement_hash_mismatches": agreement_hash_mismatches,
        "invariant_pass_count": sum(
            row["passed"] for row in invariant_rows
        ),
        "invariant_count": len(invariant_rows),
        "pair_vs_machine": {
            "all": _comparison_summary(all_records),
            "disagreement": disagreement_summary,
            "agreement": _comparison_summary(agreement_records),
            "by_instance": by_instance,
            "by_topology": by_topology,
            "by_severity": by_severity,
            "positive_mean_instances": positive_instances,
            "prediction_calibration": {
                "overall": _prediction_summary(
                    disagreement_records
                ),
                "by_instance": {
                    instance: _prediction_summary(
                        [
                            row
                            for row in disagreement_records
                            if row["instance"] == instance
                        ]
                    )
                    for instance in sorted(by_instance)
                },
            },
            "records": all_records,
        },
        "pair_vs_wait": _comparison_summary(pair_vs_wait),
        "machine_vs_wait": _comparison_summary(machine_vs_wait),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    result = analyze(
        payload.get("cases", []),
        payload.get("errors", []),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
