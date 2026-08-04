#!/usr/bin/env python3
"""Plot v1/v3 candidate-machine ranking coverage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


INSTANCE_LABELS = {
    "mfjs01.json": "Fattahi mfjs01",
    "mk01.json": "Brandimarte mk01",
    "mfjs02.json": "Fattahi mfjs02",
    "k2.json": "Kacem k2",
}


def plot(analysis_path: Path, output_dir: Path) -> None:
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    by_instance = analysis["subgroups"]["instance"]
    instances = [
        name for name in INSTANCE_LABELS if name in by_instance
    ]
    positions = np.arange(len(instances))
    multi = [
        by_instance[name]["multi_alternative_unit_count"] / 3
        for name in instances
    ]
    disagreement = [
        by_instance[name]["disagreement_cluster_count"]
        for name in instances
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))
    width = 0.36
    axes[0].bar(
        positions - width / 2,
        multi,
        width,
        label="Multi-alternative clusters",
        color="#5c6bc0",
    )
    axes[0].bar(
        positions + width / 2,
        disagreement,
        width,
        label="v1/v3 disagreement clusters",
        color="#00897b",
    )
    axes[0].set_xticks(
        positions,
        [INSTANCE_LABELS[name] for name in instances],
        rotation=18,
    )
    axes[0].set_ylabel("Independent clusters")
    axes[0].set_title("Candidate coverage by FJSP instance")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    categories = ["All", "Multi-candidate", "Disagreement"]
    counts = [
        analysis["cluster_count"],
        analysis["multi_alternative"]["cluster_count"],
        analysis["disagreement"]["cluster_count"],
    ]
    colors = ["#9e9e9e", "#5c6bc0", "#c62828"]
    axes[1].bar(categories, counts, color=colors)
    axes[1].axhline(
        10,
        color="#333333",
        linestyle="--",
        linewidth=1.3,
        label="Disagreement Gate = 10",
    )
    for index, count in enumerate(counts):
        axes[1].text(
            index,
            count + 0.8,
            str(count),
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    axes[1].set_ylim(0, 45)
    axes[1].set_ylabel("Independent clusters")
    axes[1].set_title("Eligibility-only screening Gate")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Machine reassignment candidate ranking screen",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(
            output_dir / f"machine_candidate_ranking_screen.{extension}",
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
