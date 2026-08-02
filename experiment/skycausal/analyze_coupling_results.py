#!/usr/bin/env python3
"""Analyze paired static FJSP-MAPF coupling experiments."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_rows(path: Path) -> list[dict]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, list):
        raise ValueError(f"{path} does not contain an episode list")
    return payload


def load_many(paths: list[Path]) -> list[dict]:
    return [
        row
        for path in paths
        for row in load_rows(path)
    ]


def pair_rows(
    baseline_rows: list[dict],
    treatment_rows: list[dict],
) -> list[tuple[dict, dict]]:
    def index(rows):
        result = {}
        for row in rows:
            key = (
                row.get("fjsp_instance"),
                row.get("map"),
                int(row.get("seed")),
            )
            if key in result:
                raise ValueError(f"Duplicate paired unit: {key}")
            result[key] = row
        return result

    baseline = index(baseline_rows)
    treatment = index(treatment_rows)
    if baseline.keys() != treatment.keys():
        missing_treatment = sorted(baseline.keys() - treatment.keys())
        missing_baseline = sorted(treatment.keys() - baseline.keys())
        raise ValueError(
            "Unpaired inputs: "
            f"missing treatment={missing_treatment}, "
            f"missing baseline={missing_baseline}"
        )
    return [(baseline[key], treatment[key]) for key in sorted(baseline)]


def bootstrap_mean(
    values: np.ndarray,
    rng: np.random.Generator,
    samples: int,
) -> tuple[float, float, np.ndarray]:
    if values.size == 0:
        return 0.0, 0.0, np.zeros(samples)
    indices = rng.integers(0, values.size, size=(samples, values.size))
    distribution = values[indices].mean(axis=1)
    low, high = np.quantile(distribution, [0.025, 0.975])
    return float(low), float(high), distribution


def assignments(row: dict) -> dict:
    return row.get("schedule_audit", {}).get("machine_assignments", {})


def operation_order(row: dict) -> dict:
    return row.get("schedule_audit", {}).get("operation_order", {})


def execution_audit(row: dict) -> dict:
    return row.get("transport_execution_audit", {})


def paired_records(pairs: list[tuple[dict, dict]]) -> list[dict]:
    records = []
    for baseline, treatment in pairs:
        baseline_makespan = float(baseline["capped_makespan"])
        treatment_makespan = float(treatment["capped_makespan"])
        baseline_assignments = assignments(baseline)
        treatment_assignments = assignments(treatment)
        common_operations = sorted(
            baseline_assignments.keys() & treatment_assignments.keys()
        )
        changed = sum(
            baseline_assignments[key] != treatment_assignments[key]
            for key in common_operations
        )
        baseline_audit = execution_audit(baseline)
        treatment_audit = execution_audit(treatment)
        baseline_agv = baseline_audit.get("agv_assignments", {})
        treatment_agv = treatment_audit.get("agv_assignments", {})
        common_agv_tasks = sorted(baseline_agv.keys() & treatment_agv.keys())
        changed_agv = sum(
            baseline_agv[key] != treatment_agv[key]
            for key in common_agv_tasks
        )
        records.append(
            {
                "fjsp_instance": baseline.get("fjsp_instance"),
                "map": baseline["map"],
                "topology": (
                    "random-obstacle"
                    if str(baseline["map"]).startswith("validation-random")
                    else "maze"
                ),
                "seed": int(baseline["seed"]),
                "baseline_done": bool(baseline.get("done")),
                "treatment_done": bool(treatment.get("done")),
                "baseline_capped_makespan": baseline_makespan,
                "treatment_capped_makespan": treatment_makespan,
                "makespan_improvement": (
                    baseline_makespan - treatment_makespan
                ),
                "relative_improvement": (
                    (baseline_makespan - treatment_makespan)
                    / baseline_makespan
                    if baseline_makespan > 0
                    else 0.0
                ),
                "machine_assignment_changes": changed,
                "compared_operations": len(common_operations),
                "machine_assignment_change_fraction": (
                    changed / len(common_operations)
                    if common_operations
                    else 0.0
                ),
                "operation_order_changed": (
                    operation_order(baseline) != operation_order(treatment)
                    if operation_order(baseline)
                    and operation_order(treatment)
                    else False
                ),
                "agv_assignment_changes": changed_agv,
                "compared_agv_tasks": len(common_agv_tasks),
                "baseline_inter_machine_tasks": int(
                    baseline_audit.get("inter_machine_task_count", 0)
                ),
                "treatment_inter_machine_tasks": int(
                    treatment_audit.get("inter_machine_task_count", 0)
                ),
                "baseline_invalid_pickups": int(
                    baseline_audit.get("invalid_source_pickup_count", 0)
                ),
                "treatment_invalid_pickups": int(
                    treatment_audit.get("invalid_source_pickup_count", 0)
                ),
                "baseline_timestamp_violations": int(
                    baseline_audit.get(
                        "timestamp_order_violation_count",
                        0,
                    )
                ),
                "treatment_timestamp_violations": int(
                    treatment_audit.get(
                        "timestamp_order_violation_count",
                        0,
                    )
                ),
            }
        )
    return records


def summarize(
    records: list[dict],
    samples: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    absolute = np.asarray(
        [record["makespan_improvement"] for record in records],
        dtype=float,
    )
    relative = np.asarray(
        [record["relative_improvement"] for record in records],
        dtype=float,
    )
    absolute_low, absolute_high, _ = bootstrap_mean(
        absolute,
        rng,
        samples,
    )
    relative_low, relative_high, _ = bootstrap_mean(
        relative,
        rng,
        samples,
    )
    changed_cases = np.asarray(
        [record["machine_assignment_changes"] > 0 for record in records],
        dtype=float,
    )
    total_changed = sum(
        record["machine_assignment_changes"] for record in records
    )
    total_operations = sum(record["compared_operations"] for record in records)
    total_agv_changes = sum(
        record["agv_assignment_changes"] for record in records
    )
    total_agv_tasks = sum(
        record["compared_agv_tasks"] for record in records
    )
    baseline_makespan = np.asarray(
        [record["baseline_capped_makespan"] for record in records],
        dtype=float,
    )
    treatment_makespan = np.asarray(
        [record["treatment_capped_makespan"] for record in records],
        dtype=float,
    )
    baseline_inter = np.asarray(
        [record["baseline_inter_machine_tasks"] for record in records],
        dtype=float,
    )
    treatment_inter = np.asarray(
        [record["treatment_inter_machine_tasks"] for record in records],
        dtype=float,
    )
    completion_baseline = float(
        np.mean([record["baseline_done"] for record in records])
    )
    completion_treatment = float(
        np.mean([record["treatment_done"] for record in records])
    )
    static_support = bool(
        relative_low > 0
        and float(np.median(relative)) >= 0.05
        and float(np.mean(changed_cases)) >= 0.10
        and completion_treatment >= completion_baseline
    )
    summary = {
        "paired_units": len(records),
        "maps": sorted({record["map"] for record in records}),
        "topologies": sorted(
            {record["topology"] for record in records}
        ),
        "fjsp_instances": sorted(
            {
                record["fjsp_instance"]
                for record in records
                if record["fjsp_instance"] is not None
            }
        ),
        "seeds": sorted({record["seed"] for record in records}),
        "bootstrap_samples": samples,
        "completion": {
            "baseline": completion_baseline,
            "treatment": completion_treatment,
        },
        "capped_makespan": {
            "baseline_mean": float(np.mean(baseline_makespan)),
            "treatment_mean": float(np.mean(treatment_makespan)),
            "paired_mean_improvement": float(np.mean(absolute)),
            "paired_mean_improvement_ci95": [
                absolute_low,
                absolute_high,
            ],
            "paired_mean_relative_improvement": float(np.mean(relative)),
            "paired_mean_relative_improvement_ci95": [
                relative_low,
                relative_high,
            ],
            "paired_median_relative_improvement": float(
                np.median(relative)
            ),
            "wins": int(np.sum(absolute > 0)),
            "ties": int(np.sum(absolute == 0)),
            "losses": int(np.sum(absolute < 0)),
        },
        "machine_assignments": {
            "changed_case_fraction": float(np.mean(changed_cases)),
            "changed_operation_fraction": (
                total_changed / total_operations
                if total_operations
                else 0.0
            ),
            "changed_operations": total_changed,
            "compared_operations": total_operations,
        },
        "operation_order": {
            "changed_case_fraction": float(
                np.mean(
                    [
                        record["operation_order_changed"]
                        for record in records
                    ]
                )
            ),
        },
        "agv_assignments": {
            "changed_task_fraction": (
                total_agv_changes / total_agv_tasks
                if total_agv_tasks
                else None
            ),
            "changed_tasks": total_agv_changes,
            "compared_tasks": total_agv_tasks,
        },
        "inter_machine_tasks": {
            "baseline_mean": float(np.mean(baseline_inter)),
            "treatment_mean": float(np.mean(treatment_inter)),
            "paired_mean_reduction": float(
                np.mean(baseline_inter - treatment_inter)
            ),
        },
        "semantic_violations": {
            "invalid_source_pickups": int(
                sum(
                    record["baseline_invalid_pickups"]
                    + record["treatment_invalid_pickups"]
                    for record in records
                )
            ),
            "timestamp_order": int(
                sum(
                    record["baseline_timestamp_violations"]
                    + record["treatment_timestamp_violations"]
                    for record in records
                )
            ),
        },
        "gate_assessment": {
            "static_coupling_support": static_support,
            "route_feedback_gate1_passed": False,
            "reason": (
                "B0-vs-B1 tests static transport-aware scheduling only; "
                "B3 route-feedback repair and cross-family/topology "
                "replication remain required."
            ),
        },
    }
    return summary


def save_outputs(
    records: list[dict],
    summary: dict,
    output_dir: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "coupling_static_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    with (output_dir / "coupling_static_pairs.csv").open(
        "w",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    baseline = np.asarray(
        [record["baseline_capped_makespan"] for record in records]
    )
    treatment = np.asarray(
        [record["treatment_capped_makespan"] for record in records]
    )
    by_map = defaultdict(list)
    for record in records:
        plot_key = (
            f"{Path(record['fjsp_instance']).stem}:{record['map']}"
            if record["fjsp_instance"]
            else record["map"]
        )
        by_map[plot_key].append(
            100 * record["relative_improvement"]
        )
    labels = sorted(by_map)
    figure_height = max(5.0, 0.3 * len(labels) + 1.8)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, figure_height))
    colors = [
        "#1b9e77" if right < left else "#d95f02"
        for left, right in zip(baseline, treatment)
    ]
    axes[0].scatter(
        baseline,
        treatment,
        c=colors,
        s=42,
        alpha=0.82,
        edgecolor="white",
        linewidth=0.6,
    )
    lower = min(float(baseline.min()), float(treatment.min())) - 10
    upper = max(float(baseline.max()), float(treatment.max())) + 10
    axes[0].plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="#444444",
        linewidth=1.1,
    )
    axes[0].set_xlim(lower, upper)
    axes[0].set_ylim(lower, upper)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_title("(a) Paired terminal makespan")
    axes[0].set_xlabel("B0 zero-transfer schedule")
    axes[0].set_ylabel("B1 static BFS schedule")
    axes[0].grid(alpha=0.22)

    values = [float(np.mean(by_map[label])) for label in labels]
    y = np.arange(len(labels))
    axes[1].barh(
        y,
        values,
        color=["#1b9e77" if value > 0 else "#d95f02" for value in values],
        alpha=0.85,
    )
    axes[1].axvline(0, color="#333333", linewidth=1)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(
        [
            label.replace("medium-mazes-seed-", "maze-").replace(
                "validation-random-seed-",
                "random-",
            )
            for label in labels
        ]
    )
    axes[1].set_xlabel("Mean paired makespan improvement (%)")
    axes[1].set_ylabel("Map seed")
    axes[1].set_title("(b) Improvement by map")
    axes[1].grid(axis="x", alpha=0.22)

    ci = summary["capped_makespan"][
        "paired_mean_relative_improvement_ci95"
    ]
    fig.text(
        0.5,
        0.015,
        "B1 relative improvement: "
        f"{100 * summary['capped_makespan']['paired_mean_relative_improvement']:.1f}% "
        f"(paired bootstrap 95% CI {100 * ci[0]:.1f}% to "
        f"{100 * ci[1]:.1f}%). Green indicates B1 improvement.",
        ha="center",
        fontsize=8.8,
        color="#333333",
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(
        output_dir / "coupling_static_paired.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        output_dir / "coupling_static_paired.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--treatment", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260802)
    args = parser.parse_args()

    pairs = pair_rows(load_many(args.baseline), load_many(args.treatment))
    records = paired_records(pairs)
    summary = summarize(
        records,
        args.bootstrap_samples,
        args.seed,
    )
    save_outputs(records, summary, args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
