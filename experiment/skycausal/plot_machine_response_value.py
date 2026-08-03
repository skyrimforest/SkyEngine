#!/usr/bin/env python3
"""Render machine-breakdown primitive-action value figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PAIR_ORDER = (
    "source_hold_vs_wait",
    "single_reassignment_vs_wait",
    "partial_rescheduling_vs_wait",
    "single_reassignment_vs_partial_rescheduling",
)
PAIR_LABELS = {
    "source_hold_vs_wait": "Source hold vs wait",
    "single_reassignment_vs_wait": "Single reassignment vs wait",
    "partial_rescheduling_vs_wait": "Partial rescheduling vs wait",
    "single_reassignment_vs_partial_rescheduling": (
        "Single reassignment vs partial"
    ),
}
ACTION_LABELS = {
    "wait_for_repair": "Wait",
    "hold_unpicked_material_at_source": "Source hold",
    "single_operation_reassignment": "Single reassign",
    "affected_job_partial_rescheduling": "Partial reschedule",
}
ACTION_COLORS = {
    "wait_for_repair": "#6C757D",
    "hold_unpicked_material_at_source": "#4C78A8",
    "single_operation_reassignment": "#F2A541",
    "affected_job_partial_rescheduling": "#D1495B",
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


def plot_value_screen(payload: dict, output_dir: Path) -> None:
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.2, 5.3),
        gridspec_kw={"width_ratios": [1.65, 1.0]},
    )

    ax = axes[0]
    ax.axvline(0, color="#343A40", linestyle="--", linewidth=1.2)
    for position, pair in enumerate(PAIR_ORDER):
        summary = payload["comparisons"][pair]
        mean = float(summary["mean_makespan_improvement"])
        low, high = (
            float(value) for value in summary["bootstrap_95_ci"]
        )
        color = "#2A9D8F" if low > 0 else "#D1495B"
        ax.errorbar(
            mean,
            position,
            xerr=([mean - low], [high - mean]),
            fmt="o",
            markersize=7,
            capsize=4,
            linewidth=2,
            color=color,
            ecolor=color,
        )
        ax.text(
            high + 1.5,
            position,
            (
                f"n={summary['paired_count']}  "
                f"{summary['win_count']}/"
                f"{summary['tie_count']}/"
                f"{summary['loss_count']}"
            ),
            va="center",
            fontsize=9,
            color="#495057",
        )
    ax.set_yticks(
        range(len(PAIR_ORDER)),
        [PAIR_LABELS[pair] for pair in PAIR_ORDER],
    )
    ax.invert_yaxis()
    ax.set_xlabel(
        "Mean capped-makespan improvement with cluster-bootstrap 95% CI\n"
        "(positive favors the first action)"
    )
    ax.set_title("Fixed primitive-action effects", pad=12)
    ax.grid(axis="x", color="#DEE2E6", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)

    ax = axes[1]
    selection = payload["oracle"]["selection_count"]
    actions = tuple(ACTION_LABELS)
    counts = [int(selection.get(action, 0)) for action in actions]
    bars = ax.bar(
        range(len(actions)),
        counts,
        color=[ACTION_COLORS[action] for action in actions],
        width=0.7,
    )
    ax.bar_label(bars, padding=3, fontsize=10)
    ax.set_xticks(
        range(len(actions)),
        [ACTION_LABELS[action] for action in actions],
        rotation=22,
        ha="right",
    )
    ax.set_ylabel("Selected paired units")
    ax.set_ylim(0, max(counts) * 1.25)
    oracle = payload["oracle"]["summary"]
    low, high = oracle["bootstrap_95_ci"]
    ax.set_title(
        "Post-hoc oracle upper bound\n"
        f"mean +{oracle['mean_makespan_improvement']:.2f}, "
        f"95% CI [{low:.2f}, {high:.2f}]",
        pad=12,
    )
    ax.grid(axis="y", color="#E9ECEF", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Machine-breakdown response screen: infrastructure passed, "
        "fixed-action value did not pass",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    _save(fig, output_dir, "machine_response_value_screen")


def plot_family_effects(payload: dict, output_dir: Path) -> None:
    pairs = (
        "source_hold_vs_wait",
        "single_reassignment_vs_wait",
        "partial_rescheduling_vs_wait",
    )
    families = sorted(
        payload["subgroups"]["single_reassignment_vs_wait"][
            "family"
        ]
    )
    values = np.array(
        [
            [
                payload["subgroups"][pair]["family"][family][
                    "mean_makespan_improvement"
                ]
                for pair in pairs
            ]
            for family in families
        ],
        dtype=float,
    )
    limit = max(1.0, float(np.abs(values).max()))
    fig, ax = plt.subplots(figsize=(8.8, 3.7))
    image = ax.imshow(
        values,
        cmap="RdBu",
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )
    for row, family in enumerate(families):
        for column, pair in enumerate(pairs):
            summary = payload["subgroups"][pair]["family"][family]
            ax.text(
                column,
                row,
                (
                    f"{summary['mean_makespan_improvement']:+.1f}\n"
                    f"n={summary['paired_count']}"
                ),
                ha="center",
                va="center",
                fontsize=10,
                color=(
                    "white"
                    if abs(values[row, column]) > 0.55 * limit
                    else "#212529"
                ),
            )
    ax.set_xticks(
        range(len(pairs)),
        ("Source hold", "Single reassign", "Partial reschedule"),
    )
    ax.set_yticks(
        range(len(families)),
        [family.capitalize() for family in families],
    )
    ax.set_title(
        "Family subgroup mean improvement versus wait\n"
        "Descriptive only; subgroup confidence intervals cross zero "
        "for positive cells",
        pad=12,
    )
    colorbar = fig.colorbar(image, ax=ax, shrink=0.85)
    colorbar.set_label("Capped-makespan improvement")
    fig.tight_layout()
    _save(fig, output_dir, "machine_response_family_effects")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    payload = json.loads(args.analysis.read_text(encoding="utf-8"))
    plot_value_screen(payload, args.output_dir)
    plot_family_effects(payload, args.output_dir)
    print(f"WROTE figures to {args.output_dir}")


if __name__ == "__main__":
    main()
