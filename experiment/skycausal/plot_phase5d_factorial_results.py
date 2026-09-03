"""Render the four preregistered Phase 5D diagnostic figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = (
    REPO_ROOT
    / "experiment/skycausal/results/"
    "phase5d_factorial_causal_pilot_20260814"
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _short_state(state_id: str) -> str:
    value = state_id.removeprefix("development:phase6-")
    value = value.replace(":periodic30_mcts_b8:", ":p30:")
    value = value.replace(":never:", ":never:")
    return value.replace("_", "-")


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _effect_heatmap(analysis: dict[str, Any], output: Path) -> None:
    wanted = (
        "main:assigner:nearest_to_urgency",
        "main:mapf:reservation_astar_to_liveness_guard",
        "interaction:assigner=urgency*mapf=liveness_guard",
    )
    labels = (
        "Assigner\nNearest -> Urgency",
        "MAPF\nReservation -> Liveness",
        "Urgency x Liveness\ninteraction",
    )
    rows = analysis["paired_effects"]
    states = sorted({row["state_id"] for row in rows})
    by_key = {
        (row["state_id"], row["effect_name"]): row["mean_effect"]
        for row in rows
    }
    values = np.asarray(
        [
            [by_key[(state_id, effect_name)] for effect_name in wanted]
            for state_id in states
        ],
        dtype=float,
    )
    limit = max(abs(values.min()), abs(values.max()), 1.0)
    fig, axis = plt.subplots(figsize=(9, 7))
    image = axis.imshow(
        values,
        cmap="RdBu",
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )
    axis.set_xticks(range(len(labels)), labels)
    axis.set_yticks(
        range(len(states)),
        [_short_state(state_id) for state_id in states],
        fontsize=7,
    )
    axis.set_title("State-Conditional Component Effects")
    colorbar = fig.colorbar(image, ax=axis)
    colorbar.set_label("Effect on terminal makespan (positive is better)")
    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            axis.text(
                column_index,
                row_index,
                f"{values[row_index, column_index]:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color=(
                    "white"
                    if abs(values[row_index, column_index]) > limit * 0.55
                    else "black"
                ),
            )
    _save(fig, output / "state_component_effect_heatmap.png")


def _oracle_figure(
    analysis: dict[str, Any],
    dataset: dict[str, Any],
    output: Path,
) -> None:
    oracle = analysis["state_aware_oracle"]
    global_recipe = oracle["global_best_recipe"]
    state_best = oracle["state_best_recipes"]
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in dataset["records"]:
        grouped.setdefault(
            (row["state_id"], row["recipe_id"]),
            [],
        ).append(float(row["terminal_makespan"]))
    states = sorted(state_best)
    global_cost = [
        float(np.mean(grouped[(state_id, global_recipe)]))
        for state_id in states
    ]
    oracle_cost = [
        float(np.mean(grouped[(state_id, state_best[state_id])]))
        for state_id in states
    ]
    x = np.arange(len(states))
    fig, axis = plt.subplots(figsize=(11, 5))
    axis.plot(
        x,
        global_cost,
        marker="o",
        color="#3B5B92",
        label="Global best",
    )
    axis.plot(
        x,
        oracle_cost,
        marker="s",
        color="#B33B36",
        label="State-aware factorial oracle",
    )
    axis.set_xticks(
        x,
        [_short_state(state_id) for state_id in states],
        rotation=60,
        ha="right",
        fontsize=7,
    )
    axis.set_ylabel("Mean terminal makespan")
    axis.set_title("Global Best vs State-Aware Best")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    _save(fig, output / "global_vs_state_aware_best.png")


def _interaction_figure(analysis: dict[str, Any], output: Path) -> None:
    utility = analysis["interaction_utility"]
    metrics = (
        ("MAE", utility["additive_mae"], utility["interaction_mae"]),
        (
            "Ranking accuracy",
            utility["additive_ranking_accuracy"],
            utility["interaction_ranking_accuracy"],
        ),
        (
            "Best-config recovery",
            utility["additive_best_recovery"],
            utility["interaction_best_recovery"],
        ),
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for axis, (label, additive, interaction) in zip(axes, metrics):
        axis.bar(
            [0, 1],
            [additive, interaction],
            color=("#777777", "#2E7D5B"),
            width=0.65,
        )
        axis.set_xticks([0, 1], ["Main only", "Main + interaction"])
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.2)
        for index, value in enumerate((additive, interaction)):
            axis.text(
                index,
                value,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.suptitle("Interaction Utility on Held-Out Tapes")
    _save(fig, output / "interaction_importance.png")


def _tape_recovery_figure(
    analysis: dict[str, Any],
    robustness: dict[str, Any] | None,
    output: Path,
) -> None:
    rows = analysis["tape_recovery"]
    x = [row["tape_count"] for row in rows]
    fig, axis = plt.subplots(figsize=(8, 4.5))
    if robustness is None:
        series = (
            ("Effect correlation", "effect_correlation", "o"),
            ("Effect sign accuracy", "sign_accuracy", "s"),
            (
                "Interaction sign accuracy",
                "interaction_sign_accuracy",
                "^",
            ),
            (
                "Best-config recovery",
                "best_configuration_recovery",
                "D",
            ),
        )
        for label, key, marker in series:
            axis.plot(
                x,
                [row[key] for row in rows],
                marker=marker,
                label=label,
            )
        title = "Frozen-Prefix Causal-Structure Recovery"
    else:
        robust_rows = robustness["rows"]
        x = [row["tape_count"] for row in robust_rows]
        series = (
            ("Effect correlation", "effect_correlation", "o"),
            ("Effect sign accuracy", "sign_accuracy", "s"),
            (
                "Interaction sign accuracy",
                "interaction_sign_accuracy",
                "^",
            ),
            (
                "Best-config recovery",
                "best_configuration_recovery",
                "D",
            ),
        )
        for label, key, marker in series:
            means = [row[key]["mean"] for row in robust_rows]
            minimums = [row[key]["minimum"] for row in robust_rows]
            axis.plot(x, means, marker=marker, label=label)
            axis.fill_between(x, minimums, means, alpha=0.08)
        title = "All-Subset Causal-Structure Recovery"
    axis.set_xticks(x)
    axis.set_ylim(0.9, 1.005)
    axis.set_xlabel("Number of Tapes")
    axis.set_ylabel("Recovery against K=10")
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    _save(fig, output / "tape_effect_recovery.png")


def run(results: Path) -> None:
    analysis = _load(results / "analysis.json")
    dataset = _load(results / "raw_outcomes.json")
    robustness_path = results / "tape_subset_robustness.json"
    robustness = _load(robustness_path) if robustness_path.exists() else None
    output = results / "figures"
    _effect_heatmap(analysis, output)
    _oracle_figure(analysis, dataset, output)
    _interaction_figure(analysis, output)
    _tape_recovery_figure(analysis, robustness, output)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args().results.resolve())
