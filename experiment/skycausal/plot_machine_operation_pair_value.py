#!/usr/bin/env python3
"""Plot terminal value of operation-machine pair ranking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "k2.json": "#00897b",
    "mk01.json": "#c62828",
}


def _effect(ax, labels, summaries, title):
    means = np.asarray(
        [summary["mean_makespan_improvement"] for summary in summaries]
    )
    lower = np.asarray(
        [summary["bootstrap_95_ci"][0] for summary in summaries]
    )
    upper = np.asarray(
        [summary["bootstrap_95_ci"][1] for summary in summaries]
    )
    positions = np.arange(len(labels))
    colors = [
        "#00897b" if mean > 0 else "#c62828" for mean in means
    ]
    for index in positions:
        ax.errorbar(
            means[index],
            index,
            xerr=np.asarray(
                [[
                    means[index] - lower[index],
                    upper[index] - means[index],
                ]]
            ).T,
            fmt="o",
            color=colors[index],
            ecolor=colors[index],
            capsize=4,
            markersize=7,
        )
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Makespan improvement (95% cluster CI)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)


def plot(analysis_path: Path, output_dir: Path) -> None:
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    pair = analysis["pair_vs_machine"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))

    _effect(
        axes[0, 0],
        ["All units", "Operation disagreement", "Agreement"],
        [pair["all"], pair["disagreement"], pair["agreement"]],
        "Pair selection vs fixed-operation v3",
    )

    instances = sorted(pair["by_instance"])
    _effect(
        axes[0, 1],
        [name.removesuffix(".json") for name in instances],
        [pair["by_instance"][name] for name in instances],
        "Disagreement effect by FJSP instance",
    )

    disagreement = [
        row for row in pair["records"] if row["operation_disagreement"]
    ]
    for instance in instances:
        rows = [
            row for row in disagreement if row["instance"] == instance
        ]
        axes[1, 0].scatter(
            [row["predicted_pair_gain"] for row in rows],
            [row["makespan_improvement"] for row in rows],
            label=instance.removesuffix(".json"),
            color=COLORS.get(instance, "#5c6bc0"),
            alpha=0.8,
            s=38,
        )
    axes[1, 0].axhline(0, color="#333333", linewidth=1)
    axes[1, 0].set_xlabel("Predicted pair gain")
    axes[1, 0].set_ylabel("Realized makespan improvement")
    axes[1, 0].set_title("Prediction does not transfer across instances")
    axes[1, 0].legend(frameon=False)
    axes[1, 0].grid(alpha=0.25)

    _effect(
        axes[1, 1],
        ["Fixed-operation v3", "Operation-machine pair"],
        [analysis["machine_vs_wait"], analysis["pair_vs_wait"]],
        "Reassignment actions vs wait",
    )

    fig.suptitle(
        "Machine breakdown operation-machine pair value Gate",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(
            output_dir / f"machine_operation_pair_value.{extension}",
            dpi=220,
            bbox_inches="tight",
        )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    plot(args.analysis, args.output_dir)
    print(f"WROTE figures to {args.output_dir}")


if __name__ == "__main__":
    main()
