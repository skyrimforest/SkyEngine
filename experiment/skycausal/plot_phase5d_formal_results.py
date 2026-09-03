"""Generate preregistered Phase 5D-Formal diagnostic figures."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = (
    REPO_ROOT
    / "experiment/skycausal/results/"
    "phase5d_factorial_causal_formal_20260814"
)
DEFAULT_DEVELOPMENT = (
    REPO_ROOT
    / "experiment/skycausal/results/"
    "phase5d_factorial_causal_pilot_20260814"
)


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _effect_label(name: str) -> str:
    replacements = {
        "main:assigner:nearest_to_hungarian": "N to H",
        "main:assigner:nearest_to_urgency": "N to U",
        "main:mapf:reservation_astar_to_liveness_guard": "R to L",
        "interaction:assigner=hungarian*mapf=liveness_guard": "H x L",
        "interaction:assigner=urgency*mapf=liveness_guard": "U x L",
    }
    return replacements.get(name, name)


def _primary_effects(records):
    return [
        record
        for record in records
        if record["effect_name"].startswith(("main:", "interaction:"))
    ]


def plot_effect_shift(development, formal, output: Path) -> None:
    development_records = _primary_effects(development["records"])
    formal_records = _primary_effects(formal["records"])
    effects = sorted(
        {
            record["effect_name"]
            for record in development_records + formal_records
        }
    )
    matrix = []
    for effect in effects:
        dev = [
            float(record["mean_effect"])
            for record in development_records
            if record["effect_name"] == effect
        ]
        held_out = [
            float(record["mean_effect"])
            for record in formal_records
            if record["effect_name"] == effect
        ]
        matrix.append(
            [
                float(np.mean(dev)),
                float(np.std(dev)),
                float(np.mean(held_out)),
                float(np.std(held_out)),
            ]
        )
    values = np.asarray(matrix)
    limit = max(1.0, float(np.max(np.abs(values))))
    figure, axis = plt.subplots(figsize=(9.2, 4.8))
    image = axis.imshow(
        values,
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )
    axis.set_xticks(range(4))
    axis.set_xticklabels(
        ["Dev mean", "Dev std", "Formal mean", "Formal std"]
    )
    axis.set_yticks(range(len(effects)))
    axis.set_yticklabels([_effect_label(effect) for effect in effects])
    axis.set_title("Development vs Held-Out Formal Effect Structure")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(
                column,
                row,
                f"{values[row, column]:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color=(
                    "white"
                    if abs(values[row, column]) > 0.55 * limit
                    else "black"
                ),
            )
    figure.colorbar(image, ax=axis, label="Makespan effect")
    figure.tight_layout()
    _save(figure, output / "development_vs_formal_effect_heatmap.png")


def plot_global_vs_state_aware(state_aware, output: Path) -> None:
    advantages = state_aware["state_advantages"]
    states = sorted(advantages)
    values = [float(advantages[state]) for state in states]
    figure, axis = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(states))
    axis.bar(
        x,
        values,
        color=["#1f7a5b" if value >= 2.0 else "#7f8c8d" for value in values],
    )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.axhline(2.0, color="#b04a3a", linewidth=1.0, linestyle="--")
    axis.set_xticks(x)
    axis.set_xticklabels(
        [state.replace("formal:", "").replace(":step", "\nstep") for state in states],
        rotation=55,
        ha="right",
        fontsize=7,
    )
    axis.set_ylabel("Global-best cost minus state-wise best cost")
    axis.set_title("Global Best vs State-Aware Best")
    figure.tight_layout()
    _save(figure, output / "global_vs_state_aware_best.png")


def plot_interaction_utility(interaction, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    axes[0].bar(
        ["Main only", "Main + interaction"],
        [
            interaction["additive_mae"],
            interaction["interaction_mae"],
        ],
        color=["#7f8c8d", "#1f7a5b"],
    )
    axes[0].set_ylabel("Held-out Tape MAE")
    axes[0].set_title("Reconstruction Error")
    axes[1].bar(
        ["Main only", "Main + interaction"],
        [
            interaction["additive_best_recovery"],
            interaction["interaction_best_recovery"],
        ],
        color=["#7f8c8d", "#1f7a5b"],
    )
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Best-config recovery")
    axes[1].set_title("Decision Recovery")
    figure.suptitle("Interaction Utility on Held-Out Formal States")
    figure.tight_layout()
    _save(figure, output / "interaction_utility.png")


def plot_probe_recovery(tape_efficiency, output: Path) -> None:
    rows = tape_efficiency["rows"]
    x = [int(row["tape_count"]) for row in rows]
    metrics = (
        ("best_configuration_recovery", "Best config"),
        ("effect_sign_accuracy", "Effect sign"),
        ("interaction_sign_accuracy", "Interaction sign"),
    )
    figure, axis = plt.subplots(figsize=(8.4, 4.8))
    colors = ("#1f7a5b", "#315f8c", "#b04a3a")
    for (metric, label), color in zip(metrics, colors):
        mean = [float(row[metric]["mean"]) for row in rows]
        p05 = [float(row[metric]["p05"]) for row in rows]
        axis.plot(x, mean, marker="o", label=f"{label} mean", color=color)
        axis.plot(
            x,
            p05,
            marker=".",
            linestyle="--",
            label=f"{label} p05",
            color=color,
            alpha=0.65,
        )
    axis.axhline(0.85, color="#555555", linewidth=0.8, linestyle=":")
    axis.axhline(0.90, color="#555555", linewidth=0.8, linestyle=":")
    axis.set_xticks(x)
    axis.set_ylim(0, 1.03)
    axis.set_xlabel("Probe Tape count")
    axis.set_ylabel("Recovery")
    axis.set_title("Probe Budget to Causal Structure Recovery")
    axis.legend(ncol=2, fontsize=8)
    figure.tight_layout()
    _save(figure, output / "probe_budget_recovery.png")


def plot_state_gain_distribution(state_aware, output: Path) -> None:
    values = sorted(
        (
            (state, float(value))
            for state, value in state_aware["state_advantages"].items()
        ),
        key=lambda item: (item[1], item[0]),
    )
    figure, axis = plt.subplots(figsize=(8.8, 4.6))
    axis.bar(
        np.arange(len(values)),
        [value for _state, value in values],
        color=[
            "#1f7a5b" if value >= 2.0 else "#7f8c8d"
            for _state, value in values
        ],
    )
    axis.axhline(2.0, color="#b04a3a", linestyle="--", linewidth=1.0)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("Formal states sorted by gain")
    axis.set_ylabel("State-aware advantage")
    axis.set_title("State-Aware Gain Distribution")
    figure.tight_layout()
    _save(figure, output / "state_aware_gain_distribution.png")


def plot_continuity_vs_component(
    continuity,
    raw_outcomes,
    output: Path,
) -> None:
    costs: dict[tuple[str, str], list[float]] = defaultdict(list)
    for record in raw_outcomes["records"]:
        costs[(record["state_id"], record["recipe_id"])].append(
            float(record["terminal_makespan"])
        )
    x = []
    y = []
    topologies = []
    for row in continuity["state_effects"]:
        state_id = row["state_id"]
        active = row["recipe_id"]
        active_cost = float(np.mean(costs[(state_id, active)]))
        best_cost = min(
            float(np.mean(values))
            for (candidate_state, _recipe), values in costs.items()
            if candidate_state == state_id
        )
        x.append(active_cost - best_cost)
        y.append(float(row["mean_effect"]))
        topologies.append(state_id.split(":")[1])
    figure, axis = plt.subplots(figsize=(7.2, 5.2))
    palette = {
        "dual_corridor": "#315f8c",
        "single_bottleneck": "#b04a3a",
        "wide_open": "#1f7a5b",
    }
    for topology in sorted(set(topologies)):
        indices = [
            index
            for index, candidate in enumerate(topologies)
            if candidate == topology
        ]
        axis.scatter(
            [x[index] for index in indices],
            [y[index] for index in indices],
            color=palette[topology],
            edgecolor="white",
            label=topology.replace("_", " "),
            s=60,
        )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.axvline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("Cold component opportunity vs active recipe")
    axis.set_ylabel("Cold restart cost minus warm KEEP cost")
    axis.set_title("Continuity vs Component Effect")
    axis.legend(title="Topology", frameon=False)
    figure.tight_layout()
    _save(figure, output / "continuity_vs_component_effect.png")


def run(results: Path, development: Path) -> None:
    figures = results / "figures"
    formal_effects = _load(results / "paired_effects.json")
    development_effects = _load(development / "paired_effects.json")
    state_aware = _load(results / "state_aware_advantage.json")
    interaction = _load(results / "interaction_utility.json")
    tape_efficiency = _load(results / "tape_efficiency.json")
    continuity = _load(results / "continuity_effects.json")
    raw_outcomes = _load(results / "raw_outcomes.json")
    plot_effect_shift(
        development_effects,
        formal_effects,
        figures,
    )
    plot_global_vs_state_aware(state_aware, figures)
    plot_interaction_utility(interaction, figures)
    plot_probe_recovery(tape_efficiency, figures)
    plot_state_gain_distribution(state_aware, figures)
    plot_continuity_vs_component(continuity, raw_outcomes, figures)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--development",
        type=Path,
        default=DEFAULT_DEVELOPMENT,
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    run(args.results.resolve(), args.development.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
