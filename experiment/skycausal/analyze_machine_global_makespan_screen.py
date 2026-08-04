#!/usr/bin/env python3
"""Screen and calibrate global-makespan operation-machine ranking."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiment.skycausal.machine_response import (
    GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT,
    PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
    PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
)


ANALYSIS_SCHEMA_VERSION = "skycausal.global-makespan-screen.v1"
MIN_SELECTION_DISAGREEMENT_CLUSTERS = 10


def _key(case: dict, severity: str) -> tuple:
    return (
        Path(case["fjsp_path"]).name,
        case["topology"],
        int(case["seed"]),
        severity,
    )


def _selected(row: dict) -> dict:
    return (
        row.get("response_audit", {})
        .get("eligibility_details", {})
        .get("selected", {})
    )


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


def _calibration(rows: list[dict]) -> dict:
    estimated = [
        float(row["estimated_advantage"]) for row in rows
    ]
    realized = [
        float(row["realized_improvement"]) for row in rows
    ]
    return {
        "count": len(rows),
        "mean_estimated_advantage": (
            sum(estimated) / len(estimated) if estimated else 0.0
        ),
        "mean_realized_improvement": (
            sum(realized) / len(realized) if realized else 0.0
        ),
        "mean_absolute_error": (
            sum(
                abs(estimate - actual)
                for estimate, actual in zip(estimated, realized)
            )
            / len(rows)
            if rows
            else 0.0
        ),
        "pearson_correlation": _pearson(estimated, realized),
        "sign_accuracy": (
            sum(
                (estimate > 0) == (actual > 0)
                for estimate, actual in zip(estimated, realized)
            )
            / len(rows)
            if rows
            else 0.0
        ),
    }


def _outcome_units(cases: list[dict]) -> dict[tuple, dict]:
    units = {}
    for case in cases:
        for severity in {
            row["severity"] for row in case.get("experiments", [])
        }:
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
                continue
            units[_key(case, severity)] = {
                "wait": rows[WAIT_FOR_REPAIR],
                "machine": rows[
                    PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT
                ],
                "pair": rows[
                    PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT
                ],
            }
    return units


def analyze(
    screen_cases: list[dict],
    outcome_cases: list[dict],
    screen_errors: list[dict] | None = None,
) -> dict:
    screen_errors = list(screen_errors or [])
    outcomes = _outcome_units(outcome_cases)
    records = []
    calibration_rows = []
    missing = []
    unavailable = []
    matched_global_outcomes = []
    for case in screen_cases:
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
                PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
                GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT,
            }
            key = _key(case, severity)
            if not required.issubset(rows) or key not in outcomes:
                missing.append({"key": list(key)})
                continue
            v3_row = rows[
                PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT
            ]
            global_row = rows[
                GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT
            ]
            if not v3_row.get("eligible") or not global_row.get(
                "eligible"
            ):
                unavailable.append(
                    {
                        "key": list(key),
                        "v3_eligible": bool(v3_row.get("eligible")),
                        "global_eligible": bool(
                            global_row.get("eligible")
                        ),
                        "global_reasons": global_row.get(
                            "ineligible_reasons",
                            [],
                        ),
                    }
                )
                continue
            v3 = _selected(v3_row)
            global_selected = _selected(global_row)
            diagnostic = v3.get("diagnostic_global_makespan", {})
            if not diagnostic.get("available"):
                unavailable.append(
                    {
                        "key": list(key),
                        "reason": diagnostic.get(
                            "reason",
                            "global_diagnostic_unavailable",
                        ),
                    }
                )
                continue
            outcome = outcomes[key]
            wait_makespan = float(
                outcome["wait"]["outcome"]["capped_makespan"]
            )
            pair_makespan = float(
                outcome["pair"]["outcome"]["capped_makespan"]
            )
            realized = wait_makespan - pair_makespan
            estimate = float(
                diagnostic["estimated_reassignment_advantage"]
            )
            instance = key[0]
            cluster = (key[0], key[1], key[2])
            calibration_rows.append(
                {
                    "instance": instance,
                    "topology": key[1],
                    "seed": key[2],
                    "severity": severity,
                    "cluster": cluster,
                    "estimated_advantage": estimate,
                    "realized_improvement": realized,
                }
            )
            v3_choice = (v3["operation"], int(v3["to_machine"]))
            global_choice = (
                global_selected["operation"],
                int(global_selected["to_machine"]),
            )
            disagreement = v3_choice != global_choice
            records.append(
                {
                    "instance": instance,
                    "topology": key[1],
                    "seed": key[2],
                    "severity": severity,
                    "cluster": cluster,
                    "v3_operation": v3_choice[0],
                    "v3_machine": v3_choice[1],
                    "global_operation": global_choice[0],
                    "global_machine": global_choice[1],
                    "selection_disagreement": disagreement,
                    "selected_job_planned_slack": float(
                        global_selected[
                            "diagnostic_global_makespan"
                        ]["selected_job_planned_slack"]
                    ),
                }
            )
            machine_selected = _selected(outcome["machine"])
            pair_selected = _selected(outcome["pair"])
            matched_action = None
            if global_choice == (
                pair_selected["operation"],
                int(pair_selected["to_machine"]),
            ):
                matched_action = "pair"
            elif global_choice == (
                machine_selected["operation"],
                int(machine_selected["to_machine"]),
            ):
                matched_action = "machine"
            if matched_action is not None:
                selected_makespan = float(
                    outcome[matched_action]["outcome"][
                        "capped_makespan"
                    ]
                )
                matched_global_outcomes.append(
                    {
                        "instance": instance,
                        "topology": key[1],
                        "seed": key[2],
                        "severity": severity,
                        "cluster": cluster,
                        "matched_action": matched_action,
                        "makespan_improvement": (
                            wait_makespan - selected_makespan
                        ),
                    }
                )

    disagreement_records = [
        record
        for record in records
        if record["selection_disagreement"]
    ]
    disagreement_clusters = {
        tuple(record["cluster"]) for record in disagreement_records
    }
    overall = _calibration(calibration_rows)
    by_instance = {
        instance: _calibration(
            [
                row
                for row in calibration_rows
                if row["instance"] == instance
            ]
        )
        for instance in sorted(
            {row["instance"] for row in calibration_rows}
        )
    }
    instance_sign_stable = all(
        summary["sign_accuracy"] >= 0.50
        for summary in by_instance.values()
        if summary["count"] >= 10
    )
    coverage_rate = (
        len(records) / (len(records) + len(unavailable))
        if records or unavailable
        else 0.0
    )
    gate = {
        "no_runner_errors": not screen_errors,
        "no_missing_units": not missing,
        "global_coverage_at_least_95pct": coverage_rate >= 0.95,
        "pearson_at_least_0_30": (
            overall["pearson_correlation"] >= 0.30
        ),
        "sign_accuracy_at_least_0_65": (
            overall["sign_accuracy"] >= 0.65
        ),
        "instance_sign_accuracy_at_least_0_50": (
            instance_sign_stable
        ),
        "selection_disagreement_clusters_at_least_10": (
            len(disagreement_clusters)
            >= MIN_SELECTION_DISAGREEMENT_CLUSTERS
        ),
    }
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "status": "PASSED" if all(gate.values()) else "NOT_PASSED",
        "gate": gate,
        "unit_count": len(records),
        "coverage_rate": coverage_rate,
        "missing": missing,
        "unavailable": unavailable,
        "selection_disagreement": {
            "unit_count": len(disagreement_records),
            "cluster_count": len(disagreement_clusters),
            "instance_count": len(
                {
                    record["instance"]
                    for record in disagreement_records
                }
            ),
            "topology_count": len(
                {
                    record["topology"]
                    for record in disagreement_records
                }
            ),
        },
        "calibration": {
            "overall": overall,
            "by_instance": by_instance,
            "records": calibration_rows,
        },
        "matched_existing_outcomes": {
            "unit_count": len(matched_global_outcomes),
            "records": matched_global_outcomes,
        },
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--screen-input", required=True, type=Path)
    parser.add_argument("--outcome-input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    screen = json.loads(args.screen_input.read_text(encoding="utf-8"))
    outcomes = json.loads(
        args.outcome_input.read_text(encoding="utf-8")
    )
    result = analyze(
        screen.get("cases", []),
        outcomes.get("cases", []),
        screen.get("errors", []),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
