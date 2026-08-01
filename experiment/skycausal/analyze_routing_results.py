#!/usr/bin/env python3
"""Generate paper figures from routing benchmark JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METHODS = {
    "astar": "Local A*",
    "rolling_lacam_http": "Rolling LaCAM",
    "adaptive_lacam_refine_500": "Adaptive LaCAM",
}
COLORS = {
    "astar": "#7f8c8d",
    "rolling_lacam_http": "#3498db",
    "adaptive_lacam_refine_500": "#e67e22",
}


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def summarize(rows: list[dict]) -> dict:
    return {
        "episodes": len(rows),
        "success_rate": np.mean([row["done"] for row in rows]),
        "job_completion_rate": np.mean(
            [row["job_completion_rate"] for row in rows]
        ),
        "operation_completion_rate": np.mean(
            [row["operation_completion_rate"] for row in rows]
        ),
        "capped_makespan_mean": np.mean([row["capped_makespan"] for row in rows]),
        "capped_makespan_median": np.median(
            [row["capped_makespan"] for row in rows]
        ),
        "stationary_mean": np.mean(
            [row["tasked_stationary_total"] for row in rows]
        ),
        "query_time_mean": np.mean(
            [row.get("mapf_query_time_seconds", 0.0) for row in rows]
        ),
        "wall_time_mean": np.mean([row["wall_time_seconds"] for row in rows]),
    }


def save_figure(fig, output_dir: Path, name: str):
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}.png", dpi=240, bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_completion(data: dict[str, list[dict]], output_dir: Path):
    methods = list(METHODS)
    labels = [METHODS[method] for method in methods]
    success = [
        100 * np.mean([row["done"] for row in data[method]]) for method in methods
    ]
    operations = [
        100
        * np.mean([row["operation_completion_rate"] for row in data[method]])
        for method in methods
    ]

    x = np.arange(len(methods))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(
        x - width / 2,
        success,
        width,
        label="Episode success",
        color=[COLORS[method] for method in methods],
    )
    ax.bar(
        x + width / 2,
        operations,
        width,
        label="Operation completion",
        color=[COLORS[method] for method in methods],
        alpha=0.48,
        hatch="//",
    )
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 108)
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    for xpos, value in zip(x - width / 2, success):
        ax.text(xpos, value + 2, f"{value:.1f}", ha="center", fontsize=9)
    for xpos, value in zip(x + width / 2, operations):
        ax.text(xpos, value + 2, f"{value:.1f}", ha="center", fontsize=9)
    save_figure(fig, output_dir, "routing_completion_rates")


def plot_pareto(data: dict[str, list[dict]], output_dir: Path):
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for method in METHODS:
        rows = data[method]
        query_time = np.mean(
            [row.get("mapf_query_time_seconds", 0.0) for row in rows]
        )
        success = 100 * np.mean([row["done"] for row in rows])
        capped_makespan = np.mean([row["capped_makespan"] for row in rows])
        ax.scatter(
            query_time,
            success,
            s=80 + (500 - capped_makespan) * 0.9,
            color=COLORS[method],
            edgecolor="white",
            linewidth=1.2,
            zorder=3,
        )
        ax.annotate(
            METHODS[method],
            (query_time, success),
            xytext=(7, -12 if method == "adaptive_lacam_refine_500" else 7),
            textcoords="offset points",
        )
    ax.set_xlabel("Mean MAPF query time per episode (s)")
    ax.set_ylabel("Episode success (%)")
    ax.set_xlim(left=-0.08)
    ax.set_ylim(0, 106)
    ax.grid(alpha=0.25)
    ax.text(
        0.98,
        0.04,
        "Marker size: lower capped makespan",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color="#555555",
    )
    save_figure(fig, output_dir, "routing_query_success_pareto")


def plot_paired_heatmap(
    astar_rows: list[dict],
    adaptive_rows: list[dict],
    output_dir: Path,
):
    maps = sorted({row["map"] for row in astar_rows})
    seeds = sorted({row["seed"] for row in astar_rows})
    astar = {(row["map"], row["seed"]): row for row in astar_rows}
    adaptive = {(row["map"], row["seed"]): row for row in adaptive_rows}
    improvement = np.array(
        [
            [
                astar[(map_name, seed)]["capped_makespan"]
                - adaptive[(map_name, seed)]["capped_makespan"]
                for seed in seeds
            ]
            for map_name in maps
        ]
    )

    fig, ax = plt.subplots(figsize=(5.7, 6.0))
    image = ax.imshow(improvement, cmap="YlGnBu", aspect="auto", vmin=0)
    ax.set_xticks(range(len(seeds)), [str(seed) for seed in seeds])
    ax.set_yticks(
        range(len(maps)),
        [name.rsplit("-", 1)[-1] for name in maps],
    )
    ax.set_xlabel("System seed")
    ax.set_ylabel("Maze seed")
    for row in range(improvement.shape[0]):
        for col in range(improvement.shape[1]):
            value = int(improvement[row, col])
            ax.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > improvement.max() * 0.55 else "#222222",
                fontsize=8,
            )
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Capped makespan reduction vs. A*")
    save_figure(fig, output_dir, "routing_paired_makespan_heatmap")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--astar", type=Path, required=True)
    parser.add_argument("--lacam", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_rows = load(args.astar)
    astar_rows = [row for row in baseline_rows if row["solver"] == "astar"]
    lacam_rows = load(args.lacam)
    adaptive_rows = load(args.adaptive)
    data = {
        "astar": astar_rows,
        "rolling_lacam_http": lacam_rows,
        "adaptive_lacam_refine_500": adaptive_rows,
    }

    summary = {method: summarize(rows) for method, rows in data.items()}
    summary["adaptive_refinement"] = {
        "episodes_triggered": sum(
            row.get("mapf_refinement_count", 0) > 0 for row in adaptive_rows
        ),
        "queries": sum(
            row.get("mapf_refinement_count", 0) for row in adaptive_rows
        ),
        "improved_queries": sum(
            row.get("mapf_refinement_improved_count", 0) for row in adaptive_rows
        ),
    }
    (args.output_dir / "routing_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )

    plot_completion(data, args.output_dir)
    plot_pareto(data, args.output_dir)
    plot_paired_heatmap(astar_rows, adaptive_rows, args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
