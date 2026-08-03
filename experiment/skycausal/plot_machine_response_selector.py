#!/usr/bin/env python3
"""Plot retrospective machine-response selector screening evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


POLICY_ORDER = (
    "estimated_advantage_positive",
    "fitted_reassignment_threshold",
    "fitted_reassignment_scope",
    "fitted_partial_scope_duration",
    "fitted_joint_threshold",
)
POLICY_LABELS = {
    "estimated_advantage_positive": "Estimated advantage > 0",
    "fitted_reassignment_threshold": "Fitted reassign threshold",
    "fitted_reassignment_scope": "Fitted reassign scope",
    "fitted_partial_scope_duration": "Fitted scope/duration",
    "fitted_joint_threshold": "Fitted joint threshold",
}
FAMILY_COLORS = {
    "fattahi": "#4C78A8",
    "brandimarte": "#D1495B",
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


def plot_screen(payload: dict, output_dir: Path) -> None:
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.2, 5.3),
        gridspec_kw={"width_ratios": [1.05, 1.15]},
    )

    policies = payload["cross_fitted_screen"]["policies"]
    ax = axes[0]
    ax.axvline(0, color="#343A40", linestyle="--", linewidth=1.1)
    for position, name in enumerate(POLICY_ORDER):
        summary = policies[name]["summary"]
        mean = float(summary["mean_makespan_improvement"])
        low, high = [
            float(value) for value in summary["bootstrap_95_ci"]
        ]
        ax.errorbar(
            mean,
            position,
            xerr=([mean - low], [high - mean]),
            fmt="o",
            color="#D1495B",
            ecolor="#D1495B",
            markersize=7,
            capsize=4,
            linewidth=1.8,
        )
        ax.text(
            high + 0.7,
            position,
            (
                f"{summary['win_count']}/"
                f"{summary['tie_count']}/"
                f"{summary['loss_count']}"
            ),
            va="center",
            fontsize=9,
            color="#495057",
        )
    ax.set_yticks(
        range(len(POLICY_ORDER)),
        [POLICY_LABELS[name] for name in POLICY_ORDER],
    )
    ax.invert_yaxis()
    ax.set_xlabel(
        "Cross-fitted capped-makespan improvement\n"
        "with cluster-bootstrap 95% CI"
    )
    ax.set_title("Transparent selector screen", pad=12)
    ax.grid(axis="x", color="#DEE2E6", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)

    comparison = payload.get(
        "reassignment_estimator_comparison",
        {},
    )
    calibration = comparison.get(
        "v2_end_to_end_diagnostic",
        payload["reassignment_estimator_calibration"],
    )
    v1_calibration = payload["reassignment_estimator_calibration"]
    records = calibration["records"]
    ax = axes[1]
    estimates = [float(row["estimated_advantage"]) for row in records]
    realized = [float(row["realized_improvement"]) for row in records]
    limit = max(
        max(abs(value) for value in estimates + realized),
        1.0,
    )
    ax.axhline(0, color="#ADB5BD", linewidth=0.9)
    ax.axvline(0, color="#ADB5BD", linewidth=0.9)
    ax.plot(
        [-limit, limit],
        [-limit, limit],
        color="#343A40",
        linestyle="--",
        linewidth=1.0,
        label="Perfect calibration",
    )
    for family in sorted({row["family"] for row in records}):
        family_rows = [
            row for row in records if row["family"] == family
        ]
        ax.scatter(
            [row["estimated_advantage"] for row in family_rows],
            [row["realized_improvement"] for row in family_rows],
            color=FAMILY_COLORS.get(family, "#6C757D"),
            label=family.capitalize(),
            s=36,
            alpha=0.78,
            edgecolor="white",
            linewidth=0.5,
        )
    overall = calibration["overall"]
    ax.set_xlabel("Estimated reassignment advantage")
    ax.set_ylabel("Realized improvement versus wait")
    ax.set_title(
        f"{calibration['estimator_version']} calibration failed\n"
        f"Pearson {overall['pearson_correlation']:.2f}, "
        f"sign accuracy {100 * overall['sign_accuracy']:.0f}%, "
        f"MAE {overall['mean_absolute_error']:.1f} "
        f"(v1 Pearson "
        f"{v1_calibration['overall']['pearson_correlation']:.2f})",
        pad=12,
    )
    ax.set_xlim(-limit * 1.05, limit * 1.05)
    ax.set_ylim(-limit * 1.05, limit * 1.05)
    ax.grid(color="#E9ECEF", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")

    fig.suptitle(
        "Machine-response selector: retrospective screen NOT PASSED",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    _save(fig, output_dir, "machine_response_selector_screen")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    payload = json.loads(args.analysis.read_text(encoding="utf-8"))
    plot_screen(payload, args.output_dir)
    print(f"WROTE figures to {args.output_dir}")


if __name__ == "__main__":
    main()
