#!/usr/bin/env python3
"""Screen v3 machine-only versus operation-machine pair selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment.skycausal.machine_response import (
    PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
    PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
)


ANALYSIS_SCHEMA_VERSION = "skycausal.machine-operation-pair-screen.v1"
MIN_MULTI_OPERATION_CLUSTERS = 15
MIN_OPERATION_DISAGREEMENT_CLUSTERS = 10


def _selected(row: dict) -> dict:
    return (
        row.get("response_audit", {})
        .get("eligibility_details", {})
        .get("selected", {})
    )


def _subgroups(records: list[dict], field: str) -> dict:
    result = {}
    for value in sorted({record[field] for record in records}):
        rows = [record for record in records if record[field] == value]
        disagreements = [
            row for row in rows if row["operation_disagreement"]
        ]
        result[str(value)] = {
            "unit_count": len(rows),
            "cluster_count": len(
                {tuple(row["cluster"]) for row in rows}
            ),
            "multi_operation_unit_count": sum(
                row["eligible_operation_count"] >= 2 for row in rows
            ),
            "multi_operation_cluster_count": len(
                {
                    tuple(row["cluster"])
                    for row in rows
                    if row["eligible_operation_count"] >= 2
                }
            ),
            "operation_disagreement_unit_count": len(disagreements),
            "operation_disagreement_cluster_count": len(
                {
                    tuple(row["cluster"])
                    for row in disagreements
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
            required = {
                PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
                PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
            }
            if not required.issubset(rows):
                missing_pairs.append(
                    {
                        "instance": instance,
                        "topology": case["topology"],
                        "seed": int(case["seed"]),
                        "severity": severity,
                    }
                )
                continue
            machine_row = rows[
                PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT
            ]
            pair_row = rows[
                PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT
            ]
            if (
                not machine_row.get("eligible")
                or not pair_row.get("eligible")
            ):
                invalid_rows.append(
                    {
                        "instance": instance,
                        "topology": case["topology"],
                        "seed": int(case["seed"]),
                        "severity": severity,
                        "machine_only_eligible": bool(
                            machine_row.get("eligible")
                        ),
                        "pair_eligible": bool(pair_row.get("eligible")),
                        "machine_only_reasons": machine_row.get(
                            "ineligible_reasons",
                            [],
                        ),
                        "pair_reasons": pair_row.get(
                            "ineligible_reasons",
                            [],
                        ),
                    }
                )
                continue
            machine_selected = _selected(machine_row)
            pair_selected = _selected(pair_row)
            machine_operation = machine_selected["operation"]
            pair_operation = pair_selected["operation"]
            if (
                machine_operation
                != machine_selected["v1_selected_operation"]
            ):
                raise RuntimeError(
                    "machine-only action changed the frozen v1 operation"
                )
            if pair_operation != pair_selected["pair_selected_operation"]:
                raise RuntimeError(
                    "pair action did not select its audited operation"
                )
            estimates = pair_selected["operation_machine_estimates"]
            maximum = max(
                float(item["estimated_reassignment_advantage"])
                for item in estimates
            )
            if (
                float(pair_selected["estimated_reassignment_advantage"])
                != maximum
            ):
                raise RuntimeError(
                    "pair action did not maximize estimated advantage"
                )
            cluster = (
                instance,
                case["topology"],
                int(case["seed"]),
            )
            records.append(
                {
                    "instance": instance,
                    "family": case["family"],
                    "topology": case["topology"],
                    "seed": int(case["seed"]),
                    "severity": severity,
                    "cluster": cluster,
                    "eligible_operation_count": int(
                        pair_selected["eligible_operation_count"]
                    ),
                    "eligible_operation_machine_pair_count": int(
                        pair_selected[
                            "eligible_operation_machine_pair_count"
                        ]
                    ),
                    "machine_only_operation": machine_operation,
                    "machine_only_machine": int(
                        machine_selected["to_machine"]
                    ),
                    "pair_operation": pair_operation,
                    "pair_machine": int(pair_selected["to_machine"]),
                    "operation_disagreement": (
                        machine_operation != pair_operation
                    ),
                    "machine_disagreement": (
                        int(machine_selected["to_machine"])
                        != int(pair_selected["to_machine"])
                    ),
                    "machine_only_estimated_advantage": float(
                        machine_selected[
                            "estimated_reassignment_advantage"
                        ]
                    ),
                    "pair_estimated_advantage": float(
                        pair_selected[
                            "estimated_reassignment_advantage"
                        ]
                    ),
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

    clusters = {tuple(record["cluster"]) for record in records}
    multi_operation = [
        record
        for record in records
        if record["eligible_operation_count"] >= 2
    ]
    disagreements = [
        record for record in records if record["operation_disagreement"]
    ]
    multi_clusters = {
        tuple(record["cluster"]) for record in multi_operation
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
        "machine_only_operation_frozen": True,
        "pair_selection_matches_audit": True,
        "multi_operation_clusters_at_least_15": (
            len(multi_clusters) >= MIN_MULTI_OPERATION_CLUSTERS
        ),
        "operation_disagreement_clusters_at_least_10": (
            len(disagreement_clusters)
            >= MIN_OPERATION_DISAGREEMENT_CLUSTERS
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
        "multi_operation": {
            "unit_count": len(multi_operation),
            "cluster_count": len(multi_clusters),
        },
        "operation_disagreement": {
            "unit_count": len(disagreements),
            "cluster_count": len(disagreement_clusters),
            "instance_count": len(disagreement_instances),
            "topology_count": len(disagreement_topologies),
            "mean_predicted_pair_gain": (
                sum(
                    record["predicted_pair_gain"]
                    for record in disagreements
                )
                / len(disagreements)
                if disagreements
                else 0.0
            ),
        },
        "subgroups": {
            field: _subgroups(records, field)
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
