"""Generate the six primary Phase 7 paper figures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from experiment.skycausal.phase7.analysis import (
    FORMAL_CAUSAL_DIR,
    PHASE7_PROPOSED_POLICY_ID,
)
from experiment.skycausal.phase7.integrity import atomic_json


COLORS = {
    "ink": "#1f2933",
    "blue": "#2f6b9a",
    "green": "#2f7d5c",
    "red": "#b5483a",
    "amber": "#b27719",
    "gray": "#7b8794",
    "light": "#edf1f4",
}


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig, output: Path, stem: str) -> list[Path]:
    paths = []
    for suffix in (".png", ".pdf"):
        path = output / f"{stem}{suffix}"
        fig.savefig(
            path,
            dpi=220 if suffix == ".png" else None,
            bbox_inches="tight",
        )
        paths.append(path)
    plt.close(fig)
    return paths


def system_overview(output: Path) -> list[Path]:
    labels = (
        "Physical system",
        "Immutable snapshot",
        "Counterfactual branches",
        "Budgeted depth-2 search",
        "KEEP / SWITCH",
        "Commit first action\nand reobserve",
    )
    colors = (
        COLORS["ink"],
        COLORS["blue"],
        COLORS["amber"],
        COLORS["green"],
        COLORS["red"],
        COLORS["ink"],
    )
    fig, ax = plt.subplots(figsize=(12.5, 2.7))
    ax.set_xlim(0, len(labels))
    ax.set_ylim(0, 1)
    ax.axis("off")
    for index, (label, color) in enumerate(zip(labels, colors)):
        x = index + 0.08
        box = FancyBboxPatch(
            (x, 0.28),
            0.84,
            0.44,
            boxstyle="round,pad=0.015,rounding_size=0.03",
            facecolor=color,
            edgecolor="none",
        )
        ax.add_patch(box)
        ax.text(
            x + 0.42,
            0.5,
            label,
            ha="center",
            va="center",
            color="white",
            fontsize=9.5,
            weight="semibold",
        )
        if index < len(labels) - 1:
            ax.annotate(
                "",
                xy=(index + 1.05, 0.5),
                xytext=(index + 0.94, 0.5),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": COLORS["gray"],
                    "lw": 1.5,
                },
            )
    ax.set_title(
        "Budgeted Sequential Counterfactual Orchestration",
        fontsize=13,
        weight="semibold",
        color=COLORS["ink"],
        pad=12,
    )
    return _save(fig, output, "figure1_system_overview")


def makespan_compute(output: Path, frequency: dict) -> list[Path]:
    points = frequency["pareto"]["points"]
    labels = {
        "never_current": "Never",
        "periodic40_mcts_b8": "P40",
        PHASE7_PROPOSED_POLICY_ID: "P30",
        "periodic20_mcts_b8": "P20",
        "periodic10_mcts_b8": "P10",
        "always_mcts_b8": "Always",
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for policy_id, point in points.items():
        is_proposed = policy_id == PHASE7_PROPOSED_POLICY_ID
        ax.scatter(
            point["mean_simulated_steps"],
            point["mean_closed_loop_cost"],
            s=95 if is_proposed else 58,
            color=COLORS["red"] if is_proposed else COLORS["blue"],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.annotate(
            labels.get(policy_id, policy_id),
            (
                point["mean_simulated_steps"],
                point["mean_closed_loop_cost"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )
    frontier = [
        (points[item]["mean_simulated_steps"], points[item][
            "mean_closed_loop_cost"
        ])
        for item in frequency["pareto"]["pareto_efficient"]
    ]
    frontier.sort()
    if len(frontier) > 1:
        ax.plot(
            [item[0] for item in frontier],
            [item[1] for item in frontier],
            color=COLORS["green"],
            lw=1.6,
            label="Empirical Pareto frontier",
        )
        ax.legend(frameon=False)
    ax.set_xlabel("Counterfactual simulated physical steps")
    ax.set_ylabel("Mean closed-loop cost (lower is better)")
    ax.set_title("Closed-loop cost-compute frontier")
    ax.grid(alpha=0.2)
    return _save(fig, output, "figure2_makespan_vs_compute")


def depth_ablation(output: Path, depth: dict) -> list[Path]:
    order = (
        "best_fixed",
        "one_shot_mcts_b8",
        "periodic30_depth1_mcts_b8",
        "periodic30_uniform_b8",
        PHASE7_PROPOSED_POLICY_ID,
        "always_mcts_b8",
    )
    labels = ("Fixed", "One-shot", "Depth-1", "D2 Uniform", "D2 MCTS", "Always")
    aggregate = depth["aggregate"]
    closed_loop_cost = [
        aggregate[key]["closed_loop_cost"]["mean"] for key in order
    ]
    compute = [
        aggregate[key]["mean_simulated_steps"] for key in order
    ]
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(
        x,
        closed_loop_cost,
        color=[
            COLORS["gray"],
            COLORS["amber"],
            COLORS["blue"],
            COLORS["green"],
            COLORS["red"],
            COLORS["ink"],
        ],
    )
    axes[0].set_ylabel("Mean closed-loop cost")
    axes[0].set_title("Scheduling quality")
    axes[1].bar(
        x,
        compute,
        color=[
            COLORS["gray"],
            COLORS["amber"],
            COLORS["blue"],
            COLORS["green"],
            COLORS["red"],
            COLORS["ink"],
        ],
    )
    axes[1].set_ylabel("Mean simulated physical steps")
    axes[1].set_title("Counterfactual compute")
    for ax in axes:
        ax.set_xticks(x, labels, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Sequential depth and search ablation", fontsize=13)
    fig.tight_layout()
    return _save(fig, output, "figure3_sequential_depth_ablation")


def component_effects(output: Path) -> list[Path]:
    paired = _load(FORMAL_CAUSAL_DIR / "paired_effects.json")
    names = (
        "main:assigner:nearest_to_urgency",
        "main:mapf:reservation_astar_to_liveness_guard",
    )
    titles = (
        "Assigner: Nearest → Urgency",
        "MAPF: Reservation A* → Liveness",
    )
    state_ids = sorted(
        {
            row["state_id"]
            for row in paired["records"]
            if row["effect_name"] in names
        }
    )
    by_key = {
        (row["effect_name"], row["state_id"]): float(row["mean_effect"])
        for row in paired["records"]
        if row["effect_name"] in names
    }
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.5, 7.3),
        sharey=True,
    )
    for ax, name, title in zip(axes, names, titles):
        values = np.asarray(
            [[by_key[(name, state_id)]] for state_id in state_ids]
        )
        limit = max(abs(float(values.min())), abs(float(values.max())))
        image = ax.imshow(
            values,
            cmap="coolwarm",
            aspect="auto",
            vmin=-limit,
            vmax=limit,
        )
        ax.set_title(title)
        ax.set_xticks([0], ["Paired effect"])
        fig.colorbar(image, ax=ax, fraction=0.06, pad=0.04)
    short_labels = [
        state_id.replace("formal:", "").replace(":step", " @")
        for state_id in state_ids
    ]
    axes[0].set_yticks(np.arange(len(state_ids)), short_labels, fontsize=7)
    axes[0].set_ylabel("Formal simulator state")
    fig.suptitle(
        "State-dependent component effects (lower is better)",
        fontsize=13,
    )
    fig.tight_layout()
    return _save(fig, output, "figure4_state_dependent_effects")


def continuity_effect(output: Path) -> list[Path]:
    continuity = _load(FORMAL_CAUSAL_DIR / "continuity_effects.json")
    paired = _load(FORMAL_CAUSAL_DIR / "paired_effects.json")
    continuity_values = [
        abs(float(row["mean_effect"]))
        for row in continuity["state_effects"]
    ]
    component_values = [
        abs(float(row["mean_effect"]))
        for row in paired["records"]
        if row["effect_type"] == "main"
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    boxes = ax.boxplot(
        [component_values, continuity_values],
        tick_labels=["Component identity", "Runtime continuity"],
        patch_artist=True,
        showfliers=True,
    )
    boxes["boxes"][0].set_facecolor(COLORS["blue"])
    boxes["boxes"][1].set_facecolor(COLORS["red"])
    for box in boxes["boxes"]:
        box.set_alpha(0.75)
    ax.scatter(
        [1, 2],
        [
            continuity["mean_absolute_component_effect"],
            continuity["mean_absolute_continuity_effect"],
        ],
        color=COLORS["ink"],
        marker="D",
        s=40,
        label="Mean absolute effect",
        zorder=3,
    )
    ax.set_ylabel("Absolute makespan effect")
    ax.set_title("Runtime state dominates component-only identity")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    return _save(fig, output, "figure5_runtime_continuity_effect")


def trajectory(output: Path, explanations: dict) -> list[Path]:
    case = explanations["cases"][0]
    episode_id = case["episode_id"]
    run_dir = (
        output
        / "episodes"
        / episode_id
        / PHASE7_PROPOSED_POLICY_ID
    )
    samples = _load(run_dir / "trajectory_metrics.json")["rows"]
    decisions = _load(run_dir / "decision_log.json")["rows"]
    steps = [int(row["step"]) for row in samples]
    remaining = [float(row["remaining_work"]) for row in samples]
    agv_wait = [
        float((row.get("metrics") or {}).get(
            "agv_waiting_time_total",
            0.0,
        ))
        for row in samples
    ]
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10.2, 6.0),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )
    left = axes[0]
    right = left.twinx()
    left.plot(
        steps,
        remaining,
        color=COLORS["blue"],
        lw=2,
        label="Remaining work",
    )
    right.plot(
        steps,
        agv_wait,
        color=COLORS["amber"],
        lw=1.5,
        label="AGV waiting time",
    )
    for decision in decisions:
        step = int(decision["physical_step"])
        invocation = decision.get("optimization_invocation_decision")
        if invocation and invocation.get("invoke"):
            left.axvline(step, color=COLORS["gray"], alpha=0.3, lw=0.8)
        if decision["selected_first_action"]["action_type"] in {
            "SWITCH",
            "RESTART",
        }:
            left.scatter(
                [step],
                [
                    np.interp(
                        step,
                        np.asarray(steps),
                        np.asarray(remaining),
                    )
                ],
                color=COLORS["red"],
                marker="v",
                s=55,
                zorder=4,
            )
    left.set_ylabel("Remaining processing work")
    right.set_ylabel("Cumulative AGV waiting")
    left.set_title(f"Representative closed-loop trajectory: {episode_id}")
    left.grid(alpha=0.2)
    decision_steps = [int(row["physical_step"]) for row in decisions]
    recipe_ids = [row["active_recipe"] for row in decisions]
    unique = sorted(set(recipe_ids))
    encoded = [unique.index(value) for value in recipe_ids]
    axes[1].step(
        decision_steps,
        encoded,
        where="post",
        color=COLORS["green"],
        lw=2,
    )
    axes[1].set_yticks(
        np.arange(len(unique)),
        [value.replace("recipe.greedy_", "") for value in unique],
        fontsize=8,
    )
    axes[1].set_ylabel("Recipe")
    axes[1].set_xlabel("Physical step")
    axes[1].grid(axis="x", alpha=0.2)
    fig.tight_layout()
    return _save(fig, output, "figure6_closed_loop_trajectory")


def plot_all(output: Path) -> dict:
    output = Path(output).resolve()
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    frequency = _load(output / "frequency_frontier.json")
    depth = _load(output / "depth_ablation.json")
    explanations = _load(output / "explanation_cases.json")
    paths = []
    paths.extend(system_overview(figure_dir))
    paths.extend(makespan_compute(figure_dir, frequency))
    paths.extend(depth_ablation(figure_dir, depth))
    paths.extend(component_effects(figure_dir))
    paths.extend(continuity_effect(figure_dir))
    paths.extend(trajectory(output, explanations))
    manifest = {
        "schema_version": "skycausal.phase7-figure-manifest.v1",
        "figure_count": 6,
        "files": {
            str(path.relative_to(output)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in paths
        },
    }
    atomic_json(output / "figure_manifest.json", manifest)
    return manifest


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    value = plot_all(parse_args().output)
    print(json.dumps(value, indent=2, sort_keys=True))
