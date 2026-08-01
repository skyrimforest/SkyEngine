#!/usr/bin/env python3
"""Aggregate paired MAPF experiments and render publication-ready figures."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FAMILY_BY_BACKEND = {
    "eecbs": "EECBS",
    "pbs": "PBS",
    "mapf_lns2": "MAPF-LNS2",
    "lacam3": "LaCAM3",
    "rhcr_style_pbs": "RHCR-style (PBS)",
    "cbsh2_rtc": "CBSH2-RTC",
    "lg_lacam": "LG-LaCAM",
}
FAMILY_COLORS = {
    "Local A*": "#7f8c8d",
    "PIBT": "#8e44ad",
    "LaCAM": "#3498db",
    "Adaptive LaCAM": "#e67e22",
    "EECBS": "#1b9e77",
    "PBS": "#d95f02",
    "MAPF-LNS2": "#7570b3",
    "LaCAM3": "#e7298a",
    "RHCR-style (PBS)": "#66a61e",
    "CBSH2-RTC": "#e6ab02",
    "LG-LaCAM": "#1f78b4",
}
MARKERS = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "h", "*"]


def family_name(row: dict) -> str:
    backend = row.get("mapf_backend")
    if backend in FAMILY_BY_BACKEND:
        return FAMILY_BY_BACKEND[backend]
    solver = str(row.get("solver", "unknown"))
    lowered = solver.lower()
    if lowered == "astar":
        return "Local A*"
    if "adaptive" in lowered and "lacam" in lowered:
        return "Adaptive LaCAM"
    if "lacam" in lowered:
        return "LaCAM"
    if "pibt" in lowered:
        return "PIBT"
    return solver


def short_label(config: str) -> str:
    budget = re.search(r"-b(\d+)", config)
    if budget:
        return f"{budget.group(1)} ms"
    horizon = re.search(r"-h(\d+)-w(\d+)", config)
    if horizon:
        return f"h={horizon.group(1)}, w={horizon.group(2)}"
    if "Adaptive" in config:
        return "adaptive"
    return config


def discover_json(paths: list[Path]) -> list[Path]:
    files = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(path.glob("*.json")))
        else:
            files.append(path)
    return [
        path
        for path in files
        if not path.name.endswith(("summary.json", "pareto_summary.json"))
    ]


def load_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for path in discover_json(paths):
        payload = json.loads(path.read_text())
        if not isinstance(payload, list):
            continue
        rows.extend(row for row in payload if isinstance(row, dict))
    if not rows:
        raise ValueError("No episode rows found in the supplied JSON files")
    return rows


def bootstrap_ci(
    values: list[float],
    rng: np.random.Generator,
    samples: int,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    if array.size <= 1:
        value = float(array[0]) if array.size else 0.0
        return value, value
    indices = rng.integers(0, array.size, size=(samples, array.size))
    means = array[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def metric_summary(
    values: list[float],
    rng: np.random.Generator,
    samples: int,
) -> dict:
    mean = float(np.mean(values)) if values else 0.0
    low, high = bootstrap_ci(values, rng, samples)
    return {"mean": mean, "ci_low": low, "ci_high": high}


def summarize(
    rows: list[dict],
    bootstrap_samples: int,
    seed: int,
) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row.get("solver", "unknown"))].append(row)

    rng = np.random.default_rng(seed)
    points = []
    for config, config_rows in sorted(grouped.items()):
        completion = [float(bool(row.get("done"))) for row in config_rows]
        operation = [
            float(row.get("operation_completion_rate", 0.0))
            for row in config_rows
        ]
        capped = [
            float(row.get("capped_makespan", row.get("steps", 0)))
            for row in config_rows
        ]
        query_time = [
            float(row.get("mapf_query_time_seconds", 0.0))
            for row in config_rows
        ]
        solver_time = [
            float(row.get("mapf_solver_runtime_seconds", 0.0))
            for row in config_rows
        ]
        has_mapf_compute = any(
            int(row.get("mapf_query_count", 0)) > 0 for row in config_rows
        )
        points.append(
            {
                "configuration": config,
                "family": family_name(config_rows[0]),
                "episodes": len(config_rows),
                "maps": len({row.get("map") for row in config_rows}),
                "paired_units": len(
                    {(row.get("map"), row.get("seed")) for row in config_rows}
                ),
                "completion": metric_summary(
                    completion, rng, bootstrap_samples
                ),
                "operation_completion": metric_summary(
                    operation, rng, bootstrap_samples
                ),
                "capped_makespan": metric_summary(
                    capped, rng, bootstrap_samples
                ),
                "query_time_seconds": (
                    metric_summary(query_time, rng, bootstrap_samples)
                    if has_mapf_compute
                    else None
                ),
                "solver_runtime_seconds": (
                    metric_summary(solver_time, rng, bootstrap_samples)
                    if has_mapf_compute
                    else None
                ),
                "failure_count": int(
                    sum(row.get("mapf_failure_count", 0) for row in config_rows)
                ),
                "episode_error_count": int(
                    sum(bool(row.get("error")) for row in config_rows)
                ),
                "time_limit_ms": config_rows[0].get("mapf_time_limit_ms"),
                "suboptimality": config_rows[0].get("mapf_suboptimality"),
                "planning_horizon": config_rows[0].get(
                    "mapf_planning_horizon"
                ),
                "execution_window": config_rows[0].get(
                    "mapf_execution_window"
                ),
            }
        )
    return points


def dominates(left: dict, right: dict) -> bool:
    left_compute = left["query_time_seconds"]["mean"]
    right_compute = right["query_time_seconds"]["mean"]
    left_makespan = left["capped_makespan"]["mean"]
    right_makespan = right["capped_makespan"]["mean"]
    left_completion = left["completion"]["mean"]
    right_completion = right["completion"]["mean"]
    weak = (
        left_compute <= right_compute
        and left_makespan <= right_makespan
        and left_completion >= right_completion
    )
    strict = (
        left_compute < right_compute
        or left_makespan < right_makespan
        or left_completion > right_completion
    )
    return weak and strict


def mark_pareto(
    points: list[dict],
    min_completion: float,
) -> list[dict]:
    candidates = [point for point in points if point["query_time_seconds"]]
    reliable = [
        point
        for point in candidates
        if point["completion"]["mean"] >= min_completion
    ]
    for point in points:
        point["pareto_nondominated"] = (
            point in candidates
            and not any(
                dominates(other, point)
                for other in candidates
                if other is not point
            )
        )
        point["reliable_pareto_nondominated"] = (
            point in reliable
            and not any(
                dominates(other, point)
                for other in reliable
                if other is not point
            )
        )
    return points


def asymmetric_error(metric: dict) -> tuple[float, float]:
    mean = metric["mean"]
    return mean - metric["ci_low"], metric["ci_high"] - mean


def save_figure(
    fig,
    output_dir: Path,
    name: str,
    rect=(0.0, 0.0, 1.0, 1.0),
):
    fig.tight_layout(rect=rect)
    fig.savefig(output_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_pareto(points: list[dict], output_dir: Path):
    candidates = [point for point in points if point["query_time_seconds"]]
    families = sorted({point["family"] for point in candidates})
    markers = {
        family: MARKERS[index % len(MARKERS)]
        for index, family in enumerate(families)
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.4))

    for family in families:
        family_points = sorted(
            [point for point in candidates if point["family"] == family],
            key=lambda point: point["query_time_seconds"]["mean"],
        )
        color = FAMILY_COLORS.get(family, "#333333")
        if len(family_points) > 1:
            axes[0].plot(
                [point["query_time_seconds"]["mean"] for point in family_points],
                [point["capped_makespan"]["mean"] for point in family_points],
                color=color,
                alpha=0.38,
                linewidth=1.2,
            )
            axes[1].plot(
                [point["query_time_seconds"]["mean"] for point in family_points],
                [100 * point["completion"]["mean"] for point in family_points],
                color=color,
                alpha=0.38,
                linewidth=1.2,
            )

        for point in family_points:
            x = point["query_time_seconds"]["mean"]
            xerr = asymmetric_error(point["query_time_seconds"])
            makespan = point["capped_makespan"]["mean"]
            makespan_err = asymmetric_error(point["capped_makespan"])
            completion = 100 * point["completion"]["mean"]
            completion_err = tuple(
                100 * value for value in asymmetric_error(point["completion"])
            )
            common = {
                "fmt": markers[family],
                "color": color,
                "markersize": 7,
                "capsize": 2.5,
                "elinewidth": 1,
                "markeredgecolor": (
                    "black"
                    if point["reliable_pareto_nondominated"]
                    else "white"
                ),
                "markeredgewidth": (
                    1.8 if point["reliable_pareto_nondominated"] else 0.8
                ),
                "zorder": (
                    4 if point["reliable_pareto_nondominated"] else 3
                ),
            }
            axes[0].errorbar(
                x,
                makespan,
                xerr=np.asarray(xerr).reshape(2, 1),
                yerr=np.asarray(makespan_err).reshape(2, 1),
                **common,
            )
            axes[1].errorbar(
                x,
                completion,
                xerr=np.asarray(xerr).reshape(2, 1),
                yerr=np.asarray(completion_err).reshape(2, 1),
                label=family
                if point is family_points[0]
                else None,
                **common,
            )
            if point["reliable_pareto_nondominated"]:
                axes[0].annotate(
                    short_label(point["configuration"]),
                    (x, makespan),
                    xytext=(5, 6),
                    textcoords="offset points",
                    fontsize=7.5,
                    color="#222222",
                )

    front = sorted(
        [
            point
            for point in candidates
            if point["reliable_pareto_nondominated"]
        ],
        key=lambda point: point["query_time_seconds"]["mean"],
    )
    axes[0].plot(
        [point["query_time_seconds"]["mean"] for point in front],
        [point["capped_makespan"]["mean"] for point in front],
        color="black",
        linestyle="--",
        linewidth=1.1,
        alpha=0.65,
        label="Reliability-gated non-dominated set",
        zorder=2,
    )
    axes[0].set_title("(a) Compute vs. terminal quality", pad=10)
    axes[0].set_xlabel("Mean MAPF query time per episode (s)")
    axes[0].set_ylabel("Mean capped makespan (steps, lower is better)")
    axes[1].set_title("(b) Compute vs. completion", pad=10)
    axes[1].set_xlabel("Mean MAPF query time per episode (s)")
    axes[1].set_ylabel("Episode completion (%)")
    axes[1].set_ylim(-4, 104)
    for axis in axes:
        axis.grid(alpha=0.23)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(6, len(families)),
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.text(
        0.5,
        0.015,
        "Whiskers: paired map-seed bootstrap 95% CI. Black rings: "
        "non-dominated after the configured completion gate.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    save_figure(
        fig,
        output_dir,
        "mapf_pareto_frontier",
        rect=(0.0, 0.045, 1.0, 0.89),
    )


def plot_completion(points: list[dict], output_dir: Path):
    ordered = sorted(
        points,
        key=lambda point: (
            point["completion"]["mean"],
            point["operation_completion"]["mean"],
        ),
    )
    height = max(6.0, 0.34 * len(ordered) + 1.8)
    fig, ax = plt.subplots(figsize=(9.4, height))
    y = np.arange(len(ordered))

    for index, point in enumerate(ordered):
        color = FAMILY_COLORS.get(point["family"], "#333333")
        completion = 100 * point["completion"]["mean"]
        completion_err = tuple(
            100 * value for value in asymmetric_error(point["completion"])
        )
        operation = 100 * point["operation_completion"]["mean"]
        operation_err = tuple(
            100
            * value
            for value in asymmetric_error(point["operation_completion"])
        )
        ax.errorbar(
            completion,
            index + 0.11,
            xerr=np.asarray(completion_err).reshape(2, 1),
            fmt="o",
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=7,
            capsize=2.5,
        )
        ax.errorbar(
            operation,
            index - 0.11,
            xerr=np.asarray(operation_err).reshape(2, 1),
            fmt="s",
            color=color,
            alpha=0.55,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=5.5,
            capsize=2.5,
        )

    ax.set_yticks(y, [point["configuration"] for point in ordered])
    ax.set_xlim(-3, 103)
    ax.set_xlabel("Completion rate (%)")
    ax.set_title("End-to-end completion with paired bootstrap uncertainty", pad=14)
    ax.grid(axis="x", alpha=0.23)
    ax.scatter([], [], marker="o", color="#555555", label="Episode completion")
    ax.scatter(
        [],
        [],
        marker="s",
        color="#555555",
        alpha=0.55,
        label="Operation completion",
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
    )
    save_figure(fig, output_dir, "routing_completion_rates")


def write_summary(points: list[dict], output_dir: Path, metadata: dict):
    summary = {
        "metadata": metadata,
        "configurations": points,
        "pareto_nondominated": [
            point["configuration"]
            for point in points
            if point["pareto_nondominated"]
        ],
        "reliable_pareto_nondominated": [
            point["configuration"]
            for point in points
            if point["reliable_pareto_nondominated"]
        ],
    }
    (output_dir / "pareto_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )

    fields = [
        "configuration",
        "family",
        "episodes",
        "maps",
        "paired_units",
        "query_time_mean_s",
        "query_time_ci_low_s",
        "query_time_ci_high_s",
        "solver_runtime_mean_s",
        "completion_mean",
        "completion_ci_low",
        "completion_ci_high",
        "capped_makespan_mean",
        "capped_makespan_ci_low",
        "capped_makespan_ci_high",
        "failure_count",
        "episode_error_count",
        "pareto_nondominated",
        "reliable_pareto_nondominated",
    ]
    with (output_dir / "pareto_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for point in points:
            query = point["query_time_seconds"] or {}
            solver_runtime = point["solver_runtime_seconds"] or {}
            writer.writerow(
                {
                    "configuration": point["configuration"],
                    "family": point["family"],
                    "episodes": point["episodes"],
                    "maps": point["maps"],
                    "paired_units": point["paired_units"],
                    "query_time_mean_s": query.get("mean"),
                    "query_time_ci_low_s": query.get("ci_low"),
                    "query_time_ci_high_s": query.get("ci_high"),
                    "solver_runtime_mean_s": solver_runtime.get("mean"),
                    "completion_mean": point["completion"]["mean"],
                    "completion_ci_low": point["completion"]["ci_low"],
                    "completion_ci_high": point["completion"]["ci_high"],
                    "capped_makespan_mean": point["capped_makespan"]["mean"],
                    "capped_makespan_ci_low": point["capped_makespan"]["ci_low"],
                    "capped_makespan_ci_high": point["capped_makespan"]["ci_high"],
                    "failure_count": point["failure_count"],
                    "episode_error_count": point["episode_error_count"],
                    "pareto_nondominated": point["pareto_nondominated"],
                    "reliable_pareto_nondominated": point[
                        "reliable_pareto_nondominated"
                    ],
                }
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Result JSON files or directories containing result JSON files",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--min-completion", type=float, default=0.95)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.inputs)
    points = mark_pareto(
        summarize(rows, args.bootstrap_samples, args.seed),
        args.min_completion,
    )
    metadata = {
        "episodes": len(rows),
        "configurations": len(points),
        "maps": sorted({row.get("map") for row in rows}),
        "seeds": sorted({row.get("seed") for row in rows}),
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_unit": "(map, seed) episode",
        "reliable_frontier_min_completion": args.min_completion,
        "pareto_objectives": [
            "minimize mean MAPF query time",
            "minimize mean capped makespan",
            "maximize episode completion",
        ],
    }
    write_summary(points, args.output_dir, metadata)
    plot_completion(points, args.output_dir)
    plot_pareto(points, args.output_dir)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
