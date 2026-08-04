#!/usr/bin/env python3
"""Plot the independent machine scope-selector validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _effect_row(label: str, summary: dict) -> tuple:
    mean = float(summary["mean_makespan_improvement"])
    lower, upper = map(float, summary["bootstrap_95_ci"])
    return label, mean, lower, upper


def plot(analysis_path: Path, output_dir: Path) -> None:
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    threshold = int(analysis["frozen_rule"]["threshold"])
    diagnostics = analysis["diagnostics"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1))

    scope_distribution = diagnostics["scope_distribution"]
    families = sorted(scope_distribution)
    scopes = sorted(
        {
            int(scope)
            for counts in scope_distribution.values()
            for scope in counts
        }
    )
    offsets = np.linspace(-0.18, 0.18, max(len(families), 1))
    width = 0.34 if len(families) == 2 else 0.7 / len(families)
    for offset, family in zip(offsets, families):
        values = [
            int(scope_distribution[family].get(str(scope), 0))
            for scope in scopes
        ]
        axes[0].bar(
            np.asarray(scopes) + offset,
            values,
            width=width,
            label=family.capitalize(),
        )
    axes[0].axvline(
        threshold,
        color="#c62828",
        linestyle="--",
        linewidth=2,
        label=f"Frozen threshold = {threshold}",
    )
    axes[0].set_xlabel("Repair scope size at branch point")
    axes[0].set_ylabel("Validation units")
    axes[0].set_title("Frozen threshold does not cover validation scopes")
    axes[0].set_xlim(0, max(threshold + 2, max(scopes) + 2))
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    fixed = diagnostics["fixed_reassignment_vs_wait"]
    subgroups = diagnostics["fixed_reassignment_subgroups"]
    effect_rows = [
        _effect_row("Frozen scope selector", analysis["summary"]),
        _effect_row("Always reassign", fixed),
        _effect_row("Reassign: Fattahi", subgroups["family"]["fattahi"]),
        _effect_row("Reassign: Kacem", subgroups["family"]["kacem"]),
        _effect_row("Reassign: low duration", subgroups["severity"]["low"]),
        _effect_row(
            "Reassign: medium duration",
            subgroups["severity"]["medium"],
        ),
        _effect_row("Reassign: high duration", subgroups["severity"]["high"]),
    ]
    labels = [row[0] for row in effect_rows]
    means = np.asarray([row[1] for row in effect_rows])
    lower = np.asarray([row[2] for row in effect_rows])
    upper = np.asarray([row[3] for row in effect_rows])
    y = np.arange(len(effect_rows))
    colors = ["#c62828"] + ["#1565c0"] * (len(effect_rows) - 1)
    for index, color in enumerate(colors):
        axes[1].errorbar(
            means[index],
            y[index],
            xerr=np.asarray(
                [[
                    means[index] - lower[index],
                    upper[index] - means[index],
                ]]
            ).T,
            fmt="none",
            ecolor=color,
            elinewidth=2,
            capsize=4,
        )
    axes[1].scatter(means, y, c=colors, s=54, zorder=3)
    axes[1].axvline(0, color="#333333", linewidth=1)
    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Makespan improvement vs wait (95% cluster CI)")
    axes[1].set_title("Selector fails; reassignment remains heterogeneous")
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Independent validation of repair-scope machine response selector",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(
            output_dir / f"machine_scope_selector_validation.{extension}",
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
