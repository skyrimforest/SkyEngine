#!/usr/bin/env python3
"""Plot preregistered R1 hierarchical-action comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


ORDER = [
    ("temporary_obstacle", "Road: U1 - U0"),
    ("agv_breakdown", "AGV: U2 - U1"),
    ("machine_breakdown", "Machine: U3 - U2"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    payload = json.loads(args.analysis.read_text(encoding="utf-8"))

    labels = []
    means = []
    lower_errors = []
    upper_errors = []
    colors = []
    annotations = []
    for event_type, label in ORDER:
        row = payload["hierarchical_comparisons"][event_type]
        mean = float(row["mean_makespan_improvement"])
        low, high = (float(value) for value in row["bootstrap_95_ci"])
        labels.append(label)
        means.append(mean)
        lower_errors.append(mean - low)
        upper_errors.append(high - mean)
        colors.append("#2A9D8F" if low > 0 else "#D1495B")
        annotations.append(
            f"{row['win_count']}W/{row['tie_count']}T/{row['loss_count']}L"
        )

    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    positions = list(range(len(labels)))
    ax.axvline(0, color="#343A40", linewidth=1.2, linestyle="--")
    for index, position in enumerate(positions):
        ax.errorbar(
            means[index],
            position,
            xerr=(
                [lower_errors[index]],
                [upper_errors[index]],
            ),
            fmt="o",
            color=colors[index],
            ecolor=colors[index],
            markersize=8,
            capsize=5,
            linewidth=2,
        )
        offset = 0.25 if means[index] >= 0 else -0.25
        alignment = "left" if offset > 0 else "right"
        ax.text(
            means[index] + offset,
            position + 0.16,
            f"{means[index]:+.2f} steps; {annotations[index]}",
            va="center",
            ha=alignment,
            fontsize=9,
            color=colors[index],
        )
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Paired makespan improvement (positive is better)")
    ax.set_title("R1 fixed recovery escalation is not monotonic")
    ax.grid(axis="x", color="#DEE2E6", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(
            args.output_dir / f"r1_hierarchical_recovery_ci.{suffix}",
            dpi=220,
            bbox_inches="tight",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
