#!/usr/bin/env python3
"""Analyze eligibility-only coverage for v1 versus v3 machine ranking."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from experiment.skycausal.machine_response import (
    PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
    SINGLE_OPERATION_REASSIGNMENT,
)


ANALYSIS_SCHEMA_VERSION = "skycausal.machine-candidate-ranking-screen.v1"
MIN_MULTI_ALTERNATIVE_CLUSTERS = 15
MIN_DISAGREEMENT_CLUSTERS = 10


def _selected(row: dict) -> dict:
    return (
        row.get("response_audit", {})
        .get("eligibility_details", {})
        .get("selected", {})
    )


def _advantage_for_machine(selected: dict, machine_id: int) -> float:
    matches = [
        estimate
        for estimate in selected.get("candidate_machine_estimates", [])
        if int(estimate["machine_id"]) == int(machine_id)
        and estimate.get("diagnostic_estimate_v3", {}).get("available")
    ]
    if len(matches) != 1:
        raise ValueError(
            f"missing unique v3 estimate for machine {machine_id}"
        )
    return float(
        matches[0]["diagnostic_estimate_v3"][
            "estimated_reassignment_advantage"
        ]
    )


def _subgroup_summary(records: list[dict], field: str) -> dict:
    result = {}
    for value in sorted({record[field] for record in records}):
        rows = [record for record in records if record[field] == value]
        clusters = {tuple(record["cluster"]) for record in rows}
        disagreements = [
            record for record in rows if record["machine_disagreement"]
        ]
        result[str(value)] = {
            "unit_count": len(rows),
            "cluster_count": len(clusters),
            "multi_alternative_unit_count": sum(
                record["alternative_machine_count"] >= 2
                for record in rows
            ),
            "disagreement_unit_count": len(disagreements),
            "disagreement_cluster_count": len(
                {
                    tuple(record["cluster"])
                    for record in disagreements
                }
            ),
        }
    return result


def analyze(cases: list[dict], errors: list[dict] | None = None) -> dict:
    errors = list(errors or [])
    records = []
    missing_pairs = []
    invalid_rows = []
    for case in cases:
        instance = Path(case["fjsp_path"]).name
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
            if not {
                SINGLE_OPERATION_REASSIGNMENT,
                PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
            }.issubset(rows):
                missing_pairs.append(
                    {
                        "instance": instance,
                        "topology": case["topology"],
                        "seed": int(case["seed"]),
                        "severity": severity,
                    }
                )
                continue
            v1_row = rows[SINGLE_OPERATION_REASSIGNMENT]
            v3_row = rows[
                PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT
            ]
            if not v1_row.get("eligible") or not v3_row.get("eligible"):
                invalid_rows.append(
                    {
                        "instance": instance,
                        "topology": case["topology"],
                        "seed": int(case["seed"]),
                        "severity": severity,
                        "v1_eligible": bool(v1_row.get("eligible")),
                        "v3_eligible": bool(v3_row.get("eligible")),
                        "v1_reasons": v1_row.get(
                            "ineligible_reasons",
                            [],
                        ),
                        "v3_reasons": v3_row.get(
                            "ineligible_reasons",
                            [],
                        ),
                    }
                )
                continue
            v1 = _selected(v1_row)
            v3 = _selected(v3_row)
            v1_machine = int(v1["to_machine"])
            v3_machine = int(v3["to_machine"])
            if v1["operation"] != v3["operation"]:
                raise RuntimeError(
                    "v1 and v3 candidate ranking changed operation scope"
                )
            v1_v3_estimate = _advantage_for_machine(
                v3,
                v1_machine,
            )
            selected_v3_estimate = _advantage_for_machine(
                v3,
                v3_machine,
            )
            available_estimates = [
                float(
                    estimate["diagnostic_estimate_v3"][
                        "estimated_reassignment_advantage"
                    ]
                )
                for estimate in v3["candidate_machine_estimates"]
                if estimate.get("diagnostic_estimate_v3", {}).get(
                    "available"
                )
            ]
            if selected_v3_estimate != max(available_estimates):
                raise RuntimeError(
                    "v3 action did not select maximum estimated advantage"
                )
            records.append(
                {
                    "instance": instance,
                    "family": case["family"],
                    "topology": case["topology"],
                    "seed": int(case["seed"]),
                    "severity": severity,
                    "cluster": (
                        instance,
                        case["topology"],
                        int(case["seed"]),
                    ),
                    "operation": v1["operation"],
                    "alternative_machine_count": int(
                        len(v3["candidate_machine_estimates"])
                    ),
                    "v1_machine": v1_machine,
                    "v3_machine": v3_machine,
                    "machine_disagreement": (
                        v1_machine != v3_machine
                    ),
                    "v1_candidate_v3_advantage": v1_v3_estimate,
                    "v3_candidate_v3_advantage": selected_v3_estimate,
                    "predicted_ranking_gain": float(
                        selected_v3_estimate - v1_v3_estimate
                    ),
                }
            )

    clusters = {tuple(record["cluster"]) for record in records}
    multi_alternative = [
        record
        for record in records
        if record["alternative_machine_count"] >= 2
    ]
    disagreements = [
        record for record in records if record["machine_disagreement"]
    ]
    multi_clusters = {
        tuple(record["cluster"]) for record in multi_alternative
    }
    disagreement_clusters = {
        tuple(record["cluster"]) for record in disagreements
    }
    disagreement_instances = {
        record["instance"] for record in disagreements
    }
    disagreement_topologies = {
        record["topology"] for record in disagreements
    }
    gate = {
        "no_runner_errors": not errors,
        "no_missing_action_pairs": not missing_pairs,
        "paired_actions_eligible": not invalid_rows and bool(records),
        "operation_scope_identical": True,
        "multi_alternative_clusters_at_least_15": (
            len(multi_clusters) >= MIN_MULTI_ALTERNATIVE_CLUSTERS
        ),
        "disagreement_clusters_at_least_10": (
            len(disagreement_clusters) >= MIN_DISAGREEMENT_CLUSTERS
        ),
        "disagreement_spans_two_instances": (
            len(disagreement_instances) >= 2
        ),
        "disagreement_spans_two_topologies": (
            len(disagreement_topologies) >= 2
        ),
    }
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "status": "PASSED" if all(gate.values()) else "NOT_PASSED",
        "gate": gate,
        "unit_count": len(records),
        "cluster_count": len(clusters),
        "missing_pairs": missing_pairs,
        "invalid_rows": invalid_rows,
        "multi_alternative": {
            "unit_count": len(multi_alternative),
            "cluster_count": len(multi_clusters),
        },
        "disagreement": {
            "unit_count": len(disagreements),
            "cluster_count": len(disagreement_clusters),
            "instance_count": len(disagreement_instances),
            "topology_count": len(disagreement_topologies),
            "v1_machine_count": dict(
                Counter(
                    record["v1_machine"] for record in disagreements
                )
            ),
            "v3_machine_count": dict(
                Counter(
                    record["v3_machine"] for record in disagreements
                )
            ),
            "mean_predicted_ranking_gain": (
                sum(
                    record["predicted_ranking_gain"]
                    for record in disagreements
                )
                / len(disagreements)
                if disagreements
                else 0.0
            ),
        },
        "subgroups": {
            field: _subgroup_summary(records, field)
            for field in ("instance", "topology", "severity")
        },
        "records": records,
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
