#!/usr/bin/env python3
"""Plot v1/v2/v3 machine reassignment estimator diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ESTIMATOR_ORDER = ("v1", "v2", "v3", "v3_cross")
ESTIMATOR_LABELS = {
    "v1": "v1 operation",
    "v2": "v2 local E2E",
    "v3": "v3 physical",
    "v3_cross": "v3 LOIO ridge",
}
COLORS = {
    "v1": "#9e9e9e",
    "v2": "#5c6bc0",
    "v3": "#00897b",
    "v3_cross": "#c62828",
}


def _estimator_payloads(analysis: dict) -> dict:
    return {
        "v1": analysis["estimators"]["v1"],
        "v2": analysis["estimators"]["v2"],
        "v3": analysis["estimators"]["v3"],
        "v3_cross": analysis["v3_cross_instance_calibration"],
    }


def plot(analysis_path: Path, output_dir: Path) -> None:
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    payloads = _estimator_payloads(analysis)
    labels = [ESTIMATOR_LABELS[name] for name in ESTIMATOR_ORDER]
    colors = [COLORS[name] for name in ESTIMATOR_ORDER]
    positions = np.arange(len(ESTIMATOR_ORDER))

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.4))

    correlations = [
        payloads[name]["overall"]["pearson_correlation"]
        for name in ESTIMATOR_ORDER
    ]
    axes[0, 0].bar(positions, correlations, color=colors)
    axes[0, 0].axhline(
        0.30,
        color="#333333",
        linestyle="--",
        linewidth=1.5,
        label="Gate = 0.30",
    )
    axes[0, 0].axhline(0, color="#333333", linewidth=0.8)
    axes[0, 0].set_xticks(positions, labels, rotation=18)
    axes[0, 0].set_ylabel("Pearson correlation")
    axes[0, 0].set_title("Calibration correlation")
    axes[0, 0].legend(frameon=False)
    axes[0, 0].grid(axis="y", alpha=0.25)

    sign_accuracy = [
        100.0 * payloads[name]["overall"]["sign_accuracy"]
        for name in ESTIMATOR_ORDER
    ]
    axes[0, 1].bar(positions, sign_accuracy, color=colors)
    axes[0, 1].axhline(
        65.0,
        color="#333333",
        linestyle="--",
        linewidth=1.5,
        label="Gate = 65%",
    )
    axes[0, 1].set_xticks(positions, labels, rotation=18)
    axes[0, 1].set_ylabel("Sign accuracy (%)")
    axes[0, 1].set_ylim(0, 100)
    axes[0, 1].set_title("Benefit direction accuracy")
    axes[0, 1].legend(frameon=False)
    axes[0, 1].grid(axis="y", alpha=0.25)

    means = []
    lowers = []
    uppers = []
    for name in ESTIMATOR_ORDER:
        summary = payloads[name]["positive_advantage_policy"]["summary"]
        means.append(float(summary["mean_makespan_improvement"]))
        lowers.append(float(summary["bootstrap_95_ci"][0]))
        uppers.append(float(summary["bootstrap_95_ci"][1]))
    means = np.asarray(means)
    lowers = np.asarray(lowers)
    uppers = np.asarray(uppers)
    for index, color in enumerate(colors):
        axes[1, 0].errorbar(
            means[index],
            index,
            xerr=np.asarray(
                [[
                    means[index] - lowers[index],
                    uppers[index] - means[index],
                ]]
            ).T,
            fmt="o",
            color=color,
            ecolor=color,
            capsize=4,
            markersize=7,
        )
    axes[1, 0].axvline(0, color="#333333", linewidth=1)
    axes[1, 0].set_yticks(positions, labels)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlabel(
        "Makespan improvement vs wait (95% cluster CI)"
    )
    axes[1, 0].set_title("Positive-advantage policy value")
    axes[1, 0].grid(axis="x", alpha=0.25)

    component_payload = analysis["v3_component_diagnostics"]
    component_names = [
        "job_completion_advantage",
        "failed_machine_externality_advantage",
        "alternative_machine_externality_avoidance",
        "loaded_route_congestion_advantage",
        "transport_duration_advantage",
    ]
    component_labels = [
        "Job completion",
        "Failed-machine relief",
        "Alternative-machine cost",
        "Loaded-route congestion",
        "Transport duration",
    ]
    component_correlations = [
        component_payload[name]["pearson_correlation"]
        for name in component_names
    ]
    component_colors = [
        "#00897b" if value >= 0 else "#c62828"
        for value in component_correlations
    ]
    component_positions = np.arange(len(component_names))
    axes[1, 1].barh(
        component_positions,
        component_correlations,
        color=component_colors,
    )
    axes[1, 1].axvline(0, color="#333333", linewidth=0.8)
    axes[1, 1].axvline(
        0.30,
        color="#333333",
        linestyle="--",
        linewidth=1.2,
    )
    axes[1, 1].set_yticks(component_positions, component_labels)
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_xlabel("Pearson correlation with realized improvement")
    axes[1, 1].set_title("v3 physical component signal")
    axes[1, 1].grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Machine reassignment estimator v3: cross-instance diagnosis",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(
            output_dir / f"machine_reassignment_estimator_v3.{extension}",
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
