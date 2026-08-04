#!/usr/bin/env python3
"""Plot global-makespan projection screening results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "k2.json": "#00897b",
    "mfjs01.json": "#5c6bc0",
    "mfjs02.json": "#f9a825",
    "mk01.json": "#c62828",
}


def plot(v1_path: Path, v2_path: Path, output_dir: Path) -> None:
    v1 = json.loads(v1_path.read_text(encoding="utf-8"))
    v2 = json.loads(v2_path.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.7))

    labels = ["Coverage", "Pearson", "Sign accuracy"]
    v1_values = [
        v1["coverage_rate"],
        v1["calibration"]["overall"]["pearson_correlation"],
        v1["calibration"]["overall"]["sign_accuracy"],
    ]
    v2_values = [
        v2["coverage_rate"],
        v2["calibration"]["overall"]["pearson_correlation"],
        v2["calibration"]["overall"]["sign_accuracy"],
    ]
    positions = np.arange(len(labels))
    width = 0.36
    axes[0].bar(
        positions - width / 2,
        v1_values,
        width,
        label="projection v1",
        color="#9e9e9e",
    )
    axes[0].bar(
        positions + width / 2,
        v2_values,
        width,
        label="projection v2",
        color="#5c6bc0",
    )
    thresholds = [0.95, 0.30, 0.65]
    for index, threshold in enumerate(thresholds):
        axes[0].hlines(
            threshold,
            index - 0.42,
            index + 0.42,
            color="#c62828",
            linestyle="--",
            linewidth=1.4,
        )
    axes[0].set_xticks(positions, labels, rotation=14)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_title("Frozen estimator Gates")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    by_instance = v2["calibration"]["by_instance"]
    instances = sorted(by_instance)
    sign_values = [
        by_instance[name]["sign_accuracy"] for name in instances
    ]
    pearson_values = [
        by_instance[name]["pearson_correlation"]
        for name in instances
    ]
    positions = np.arange(len(instances))
    axes[1].bar(
        positions - width / 2,
        pearson_values,
        width,
        label="Pearson",
        color="#5c6bc0",
    )
    axes[1].bar(
        positions + width / 2,
        sign_values,
        width,
        label="Sign accuracy",
        color="#00897b",
    )
    axes[1].axhline(0, color="#333333", linewidth=1)
    axes[1].set_xticks(
        positions,
        [name.removesuffix(".json") for name in instances],
        rotation=18,
    )
    axes[1].set_title("projection v2 by instance")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.25)

    for instance in instances:
        rows = [
            row
            for row in v2["calibration"]["records"]
            if row["instance"] == instance
        ]
        axes[2].scatter(
            [row["estimated_advantage"] for row in rows],
            [row["realized_improvement"] for row in rows],
            label=instance.removesuffix(".json"),
            color=COLORS.get(instance, "#616161"),
            alpha=0.75,
            s=30,
        )
    axes[2].axhline(0, color="#333333", linewidth=1)
    axes[2].axvline(0, color="#333333", linewidth=1)
    axes[2].set_xlabel("Projected global advantage")
    axes[2].set_ylabel("Realized makespan improvement")
    axes[2].set_title("Cross-instance calibration remains weak")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.suptitle(
        "Global makespan projection screening",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(
            output_dir / f"machine_global_makespan_screen.{extension}",
            dpi=220,
            bbox_inches="tight",
        )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1", required=True, type=Path)
    parser.add_argument("--v2", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    plot(args.v1, args.v2, args.output_dir)
    print(f"WROTE figures to {args.output_dir}")


if __name__ == "__main__":
    main()
