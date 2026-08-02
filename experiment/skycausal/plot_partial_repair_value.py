#!/usr/bin/env python3
"""Render paired value and nervousness figures for partial schedule repair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


COLORS = {
    "low": "#4C78A8",
    "medium": "#F2A541",
    "high": "#D1495B",
}


def _save(fig, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(
            output_dir / f"{stem}.{suffix}",
            dpi=240,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_paired_value(payload: dict, output_dir: Path) -> None:
    records = sorted(
        payload["paired_records"],
        key=lambda row: (
            float(row["makespan_improvement"]),
            row["family"],
            row["topology"],
            int(row["seed"]),
            row["severity"],
        ),
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.8, 5.4),
        gridspec_kw={"width_ratios": [1.5, 1.0]},
    )

    ax = axes[0]
    ax.axvline(0, color="#343A40", linewidth=1.1, linestyle="--")
    for index, row in enumerate(records):
        ax.scatter(
            row["makespan_improvement"],
            index,
            color=COLORS[row["severity"]],
            s=30,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.4,
        )
    ax.set_yticks([])
    ax.set_xlabel(
        "Paired capped-makespan improvement\n"
        "(Recovery Level 3 vs 1; positive is better)"
    )
    ax.set_title("All preregistered paired units", pad=12)
    ax.grid(axis="x", color="#DEE2E6", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    for severity, color in COLORS.items():
        ax.scatter([], [], color=color, label=severity.capitalize(), s=35)
    ax.legend(frameon=False, loc="lower right")

    subgroup_rows = []
    for group_type in ("severity", "family", "topology"):
        for name, row in payload["subgroups"][group_type].items():
            subgroup_rows.append((f"{group_type}: {name}", row))
    subgroup_rows.append(
        ("overall", payload["comparisons"]["level3_vs_level1"])
    )
    ax = axes[1]
    positions = list(range(len(subgroup_rows)))
    ax.axvline(0, color="#343A40", linewidth=1.1, linestyle="--")
    for position, (label, row) in enumerate(subgroup_rows):
        mean = float(row["mean_makespan_improvement"])
        low, high = (
            float(value) for value in row["bootstrap_95_ci"]
        )
        color = "#2A9D8F" if low > 0 else "#D1495B"
        ax.errorbar(
            mean,
            position,
            xerr=([mean - low], [high - mean]),
            fmt="o",
            color=color,
            ecolor=color,
            markersize=6.5,
            capsize=4,
            linewidth=1.8,
        )
    ax.set_yticks(positions, [row[0] for row in subgroup_rows])
    ax.invert_yaxis()
    ax.set_xlabel("Mean paired improvement with cluster bootstrap 95% CI")
    ax.set_title("Overall and subgroup effects", pad=12)
    ax.grid(axis="x", color="#DEE2E6", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)

    summary = payload["comparisons"]["level3_vs_level1"]
    fig.suptitle(
        "Conservative partial schedule repair: terminal value screening\n"
        f"{summary['win_count']} wins / {summary['tie_count']} ties / "
        f"{summary['loss_count']} losses",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    _save(fig, output_dir, "paired_value")


def plot_nervousness(payload: dict, output_dir: Path) -> None:
    improvement = {
        (
            row["family"],
            row["topology"],
            int(row["seed"]),
            row["severity"],
        ): float(row["makespan_improvement"])
        for row in payload["paired_records"]
    }
    rows = []
    for row in payload["nervousness_records"]:
        key = (
            row["family"],
            row["topology"],
            int(row["seed"]),
            row["severity"],
        )
        if key in improvement:
            rows.append({**row, "makespan_improvement": improvement[key]})

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    for ax, x_key, x_label in (
        (
            axes[0],
            "changed_operation_count",
            "Changed operations",
        ),
        (
            axes[1],
            "start_time_shift_total",
            "Total planned start-time shift",
        ),
    ):
        ax.axhline(0, color="#343A40", linewidth=1.1, linestyle="--")
        for row in rows:
            ax.scatter(
                row[x_key],
                row["makespan_improvement"],
                color=COLORS[row["severity"]],
                s=24 + 8 * row["repair_scope_size"],
                alpha=0.72,
                edgecolor="white",
                linewidth=0.5,
            )
        ax.set_xlabel(x_label)
        ax.set_ylabel(
            "Paired capped-makespan improvement"
            if ax is axes[0]
            else ""
        )
        ax.grid(color="#E9ECEF", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    for severity, color in COLORS.items():
        axes[1].scatter(
            [],
            [],
            color=color,
            label=severity.capitalize(),
            s=38,
        )
    axes[1].legend(frameon=False)
    fig.suptitle(
        "Repair value versus schedule nervousness\n"
        "Marker size encodes repair-scope size",
        fontsize=13,
    )
    fig.tight_layout()
    _save(fig, output_dir, "nervousness_tradeoff")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    payload = json.loads(args.analysis.read_text(encoding="utf-8"))
    plot_paired_value(payload, args.output_dir)
    plot_nervousness(payload, args.output_dir)
    print(f"WROTE figures to {args.output_dir}")


if __name__ == "__main__":
    main()
