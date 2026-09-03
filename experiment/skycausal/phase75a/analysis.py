"""Paper-grade analysis for Phase 7.5A root-headroom closure."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment.skycausal.phase7.integrity import (
    atomic_json,
    semantic_value,
)
from experiment.skycausal.phase75.protocol import phase75_pilot_episode_ids
from experiment.skycausal.phase75a.protocol import (
    PHASE75A_BOOTSTRAP_SAMPLES,
    PHASE75A_BOOTSTRAP_SEED,
    PHASE75A_DEFAULT_OUTPUT,
    PHASE75A_PRACTICAL_THRESHOLD,
    PHASE75A_SENSITIVITY_THRESHOLD,
    PHASE75_RESULT_ROOT,
    protocol_payload,
)
from experiment.skycausal.phase75a.stage0 import build_root_inventory
from experiment.skycausal.solver_recipe import canonical_hash


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact_bytes(path: Path) -> int:
    return sum(
        item.stat().st_size
        for item in path.rglob("*")
        if item.is_file()
    )


def _hashed(payload: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(payload))
    value["semantic_hash"] = canonical_hash(semantic_value(value))
    return value


def _quantile(values: Sequence[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q))


def _bootstrap_mean(
    values: Sequence[float],
    *,
    label: str,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    if not len(array):
        return {
            "mean": None,
            "median": None,
            "bootstrap_95_ci": [None, None],
            "bootstrap_samples": PHASE75A_BOOTSTRAP_SAMPLES,
        }
    pair_seed = (
        int(
            canonical_hash(
                {
                    "base_seed": PHASE75A_BOOTSTRAP_SEED,
                    "label": label,
                    "count": len(array),
                }
            )[:16],
            16,
        )
        % (2**63 - 1)
    )
    rng = np.random.default_rng(pair_seed)
    indices = rng.integers(
        0,
        len(array),
        size=(PHASE75A_BOOTSTRAP_SAMPLES, len(array)),
    )
    means = array[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std()),
        "bootstrap_95_ci": [float(low), float(high)],
        "bootstrap_samples": PHASE75A_BOOTSTRAP_SAMPLES,
        "bootstrap_seed": pair_seed,
    }


def _wilson(successes: int, total: int) -> list[float | None]:
    if total <= 0:
        return [None, None]
    z = 1.959963984540054
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            p * (1.0 - p) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _counts(values: Sequence[float]) -> dict[str, Any]:
    total = len(values)
    return {
        str(threshold): {
            "count": sum(float(item) >= threshold for item in values),
            "rate": (
                sum(float(item) >= threshold for item in values) / total
                if total
                else None
            ),
        }
        for threshold in (0.01, 0.03, 0.05, 0.10)
    }


def _stratify(
    rows: Sequence[Mapping[str, Any]],
    key: str,
) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)
    return {
        group: {
            "episode_count": len(values),
            "mean_context_best_cost": mean(
                float(item["J_context_best"]) for item in values
            ),
            "mean_root_exact_cost": mean(
                float(item["J_root_exact"]) for item in values
            ),
            "mean_difference_root_minus_context": mean(
                float(item["paired_difference"]) for item in values
            ),
            "mean_relative_gain": mean(
                float(item["relative_gain"]) for item in values
            ),
            "relative_gain_ge_3pct_count": sum(
                float(item["relative_gain"])
                >= PHASE75A_PRACTICAL_THRESHOLD
                for item in values
            ),
        }
        for group, values in sorted(grouped.items())
    }


def root_episode_outcomes(
    inventory: Mapping[str, Any],
) -> dict[str, Any]:
    rows = []
    for item in inventory["rows"]:
        if not item["paired_complete"]:
            continue
        context = float(item["context_best_cost"])
        root = float(item["root_once_cost"])
        difference = root - context
        rows.append(
            {
                "episode_index": item["episode_index"],
                "episode_id": item["episode_id"],
                "workload_family": item["workload_family"],
                "topology_family": item["topology_family"],
                "tape_family": item["tape_family"],
                "J_context_best": context,
                "J_root_exact": root,
                "paired_difference": difference,
                "absolute_gain": context - root,
                "relative_gain": (
                    (context - root) / context if context > 0 else 0.0
                ),
                "better_tie_worse": (
                    "better"
                    if difference < -1e-9
                    else ("worse" if difference > 1e-9 else "tie")
                ),
                "context_best_status": item["context_best_status"],
                "root_once_status": item["root_once_status"],
                "root_outcome_source": item["root_outcome"]["source"],
            }
        )
    rows.sort(key=lambda item: int(item["episode_index"]))
    return _hashed(
        {
            "schema_version": (
                "skycausal.phase75a-root-episode-outcomes.v1"
            ),
            "episode_count": len(rows),
            "complete": len(rows) == int(inventory["episode_count"]),
            "rows": rows,
        }
    )


def root_action_outcomes(
    inventory: Mapping[str, Any],
) -> dict[str, Any]:
    rows = []
    for item in inventory["rows"]:
        root = item["root_outcome"]
        if root is None:
            continue
        rows.append(
            {
                "episode_index": item["episode_index"],
                "episode_id": item["episode_id"],
                "workload_family": item["workload_family"],
                "topology_family": item["topology_family"],
                "tape_family": item["tape_family"],
                "source": root["source"],
                "selected_action_id": root["selected_action_id"],
                "closed_loop_status": root["closed_loop_status"],
                "closed_loop_cost": root["closed_loop_cost"],
                "root_action_count": root["root_action_count"],
                "root_exact_converged": root[
                    "root_exact_converged"
                ],
                "root_search_regret": root["root_search_regret"],
                "root_best_cost": root["root_best_cost"],
                "root_keep_cost": root["root_keep_cost"],
                "root_delta": root["root_delta"],
                "root_relative_delta": root[
                    "root_relative_delta"
                ],
                "root_action_margin": root["root_action_margin"],
                "root_optimal_action_ids": root[
                    "root_optimal_action_ids"
                ],
                "root_tie_structure": root["root_tie_structure"],
                "action_outcomes": root["action_outcomes"],
                "root_file_sha256": root["root_file_sha256"],
                "root_state_hash": root["root_state_hash"],
                "physical_snapshot_hash": root[
                    "physical_snapshot_hash"
                ],
                "runtime_snapshot_hash": root[
                    "runtime_snapshot_hash"
                ],
                "tape_hash": root["tape_hash"],
                "tape_offset": root["tape_offset"],
                "outcome_semantic_hash": root["semantic_hash"],
            }
        )
    rows.sort(key=lambda item: int(item["episode_index"]))
    return _hashed(
        {
            "schema_version": (
                "skycausal.phase75a-root-action-outcomes.v1"
            ),
            "episode_count": len(rows),
            "action_evaluation_count": sum(
                len(item["action_outcomes"]) for item in rows
            ),
            "all_exact": all(
                item["root_exact_converged"] for item in rows
            ),
            "all_zero_search_regret": all(
                math.isclose(
                    float(item["root_search_regret"]),
                    0.0,
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
                for item in rows
            ),
            "rows": rows,
        }
    )


def root_headroom_statistics(
    episode_outcomes: Mapping[str, Any],
) -> dict[str, Any]:
    rows = episode_outcomes["rows"]
    differences = [float(item["paired_difference"]) for item in rows]
    relative = [float(item["relative_gain"]) for item in rows]
    absolute_summary = _bootstrap_mean(
        differences,
        label="root_exact_minus_context_best",
    )
    relative_summary = _bootstrap_mean(
        relative,
        label="root_relative_gain",
    )
    upper = relative_summary["bootstrap_95_ci"][1]
    lower = relative_summary["bootstrap_95_ci"][0]
    if (
        relative_summary["mean"] < PHASE75A_PRACTICAL_THRESHOLD
        and upper < PHASE75A_PRACTICAL_THRESHOLD
    ):
        verdict = "NO_MATERIAL_ROOT_HEADROOM"
        root_headroom = "NO-GO"
    elif (
        relative_summary["mean"] >= PHASE75A_PRACTICAL_THRESHOLD
        or lower >= PHASE75A_PRACTICAL_THRESHOLD
    ):
        verdict = "ROOT_LOCAL_HEADROOM"
        root_headroom = "GO"
    else:
        verdict = "INCONCLUSIVE"
        root_headroom = "INCONCLUSIVE"
    return _hashed(
        {
            "schema_version": (
                "skycausal.phase75a-root-headroom-statistics.v1"
            ),
            "episode_count": len(rows),
            "statistical_unit": "paired_episode",
            "difference_convention": (
                "RootExact_minus_ContextBest_negative_is_better"
            ),
            "absolute_difference": {
                **absolute_summary,
                "better_count": sum(
                    item["better_tie_worse"] == "better"
                    for item in rows
                ),
                "tie_count": sum(
                    item["better_tie_worse"] == "tie" for item in rows
                ),
                "worse_count": sum(
                    item["better_tie_worse"] == "worse"
                    for item in rows
                ),
            },
            "relative_gain": {
                **relative_summary,
                "thresholds": _counts(relative),
                "negative_gain_episode_count": sum(
                    value < 0 for value in relative
                ),
                "negative_gain_episode_rate": (
                    sum(value < 0 for value in relative) / len(relative)
                ),
            },
            "stratified": {
                "workload": _stratify(rows, "workload_family"),
                "topology": _stratify(rows, "topology_family"),
                "tape_family": _stratify(rows, "tape_family"),
            },
            "mpig": PHASE75A_PRACTICAL_THRESHOLD,
            "sensitivity": PHASE75A_SENSITIVITY_THRESHOLD,
            "verdict_case": verdict,
            "ROOT_HEADROOM": root_headroom,
        }
    )


def root_opportunity_distribution(
    action_outcomes: Mapping[str, Any],
) -> dict[str, Any]:
    root_rows = action_outcomes["rows"]
    root_relative = [
        float(item["root_relative_delta"]) for item in root_rows
    ]
    root_thresholds = _counts(root_relative)
    later_payload = _load_json(
        PHASE75_RESULT_ROOT / "phase75_opportunity_outcomes.json"
    )
    later_rows = later_payload["rows"]
    later_relative = [
        float(item["relative_delta"]) for item in later_rows
    ]
    later_thresholds = _counts(later_relative)
    root_success = root_thresholds["0.03"]["count"]
    later_success = later_thresholds["0.03"]["count"]
    root_ci = _wilson(root_success, len(root_relative))
    later_ci = _wilson(later_success, len(later_relative))
    early = (
        root_ci[0] is not None
        and later_ci[1] is not None
        and root_ci[0] > later_ci[1]
    )
    tie_counts = Counter(
        item["root_tie_structure"] for item in root_rows
    )
    return _hashed(
        {
            "schema_version": (
                "skycausal.phase75a-root-opportunity-distribution.v1"
            ),
            "root": {
                "state_count": len(root_rows),
                "delta_zero_count": sum(
                    math.isclose(
                        float(item["root_delta"]),
                        0.0,
                        rel_tol=0.0,
                        abs_tol=1e-9,
                    )
                    for item in root_rows
                ),
                "delta_zero_rate": sum(
                    math.isclose(
                        float(item["root_delta"]),
                        0.0,
                        rel_tol=0.0,
                        abs_tol=1e-9,
                    )
                    for item in root_rows
                )
                / len(root_rows),
                "relative_thresholds": root_thresholds,
                "relative_delta_mean": mean(root_relative),
                "relative_delta_median": median(root_relative),
                "tie_structure_counts": dict(sorted(tie_counts.items())),
                "opportunity_ge_3pct_wilson_95_ci": root_ci,
            },
            "context_best_p30": {
                "state_count": len(later_rows),
                "relative_thresholds": later_thresholds,
                "relative_delta_mean": mean(later_relative),
                "relative_delta_median": median(later_relative),
                "opportunity_ge_3pct_wilson_95_ci": later_ci,
                "source_semantic_hash": later_payload[
                    "semantic_hash"
                ],
            },
            "core_contrast": {
                "root_opportunity_ge_3pct_rate": root_thresholds[
                    "0.03"
                ]["rate"],
                "later_opportunity_ge_3pct_rate": later_thresholds[
                    "0.03"
                ]["rate"],
                "rate_difference": (
                    root_thresholds["0.03"]["rate"]
                    - later_thresholds["0.03"]["rate"]
                ),
                "EARLY_OPPORTUNITY_CONCENTRATION": early,
                "criterion": (
                    "root Wilson lower bound exceeds later Wilson "
                    "upper bound"
                ),
            },
        }
    )


def _policy_cost(
    episode_id: str,
    policy_id: str,
    *,
    output: Path,
) -> float | None:
    candidates = (
        output / "episodes" / episode_id / policy_id / "episode.json",
        (
            PHASE75_RESULT_ROOT
            / "episodes"
            / episode_id
            / policy_id
            / "episode.json"
        ),
    )
    for path in candidates:
        if path.exists():
            return float(_load_json(path)["result"]["evaluation_makespan"])
    return None


def _paired_control(
    rows: Sequence[Mapping[str, Any]],
    left: str,
    right: str,
    *,
    label: str,
) -> dict[str, Any]:
    selected = [
        {
            "episode_id": row["episode_id"],
            "left_cost": row[left],
            "right_cost": row[right],
            "difference": float(row[left]) - float(row[right]),
        }
        for row in rows
        if row[left] is not None and row[right] is not None
    ]
    values = [item["difference"] for item in selected]
    summary = _bootstrap_mean(values, label=label)
    return {
        "definition": f"{left} - {right}",
        "episode_count": len(selected),
        **summary,
        "better_count": sum(value < -1e-9 for value in values),
        "tie_count": sum(abs(value) <= 1e-9 for value in values),
        "worse_count": sum(value > 1e-9 for value in values),
        "rows": selected,
    }


def root_timing_analysis(
    output: Path = PHASE75A_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    policies = (
        "phase75_root_once_exact_d1",
        "phase75_step30_once_exact_d1",
        "phase75_root_plus_p30_exact_d1",
        "phase75_p30_exact_d1",
    )
    rows = [
        {
            "episode_id": episode_id,
            **{
                policy_id: _policy_cost(
                    episode_id,
                    policy_id,
                    output=output,
                )
                for policy_id in policies
            },
        }
        for episode_id in phase75_pilot_episode_ids()
    ]
    root_timing = _paired_control(
        rows,
        "phase75_root_once_exact_d1",
        "phase75_step30_once_exact_d1",
        label="root_once_minus_step30_once",
    )
    repetition_after_root = _paired_control(
        rows,
        "phase75_root_plus_p30_exact_d1",
        "phase75_root_once_exact_d1",
        label="root_plus_p30_minus_root_once",
    )
    repetition_after_step30 = _paired_control(
        rows,
        "phase75_p30_exact_d1",
        "phase75_step30_once_exact_d1",
        label="p30_minus_step30_once",
    )
    early_signal = (
        root_timing["episode_count"] == 12
        and root_timing["mean"] < 0
        and root_timing["bootstrap_95_ci"][1] < 0
    )
    post_root_low = (
        repetition_after_root["episode_count"] >= 11
        and math.isclose(
            repetition_after_root["mean"],
            0.0,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
    )
    return _hashed(
        {
            "schema_version": (
                "skycausal.phase75a-root-timing-analysis.v1"
            ),
            "rows": rows,
            "root_timing": root_timing,
            "repetition_after_root": repetition_after_root,
            "repetition_after_step30": repetition_after_step30,
            "EARLY_INTERVENTION_SIGNAL": early_signal,
            "POST_ROOT_RESEARCH_VALUE": (
                "LOW" if post_root_low else "UNRESOLVED"
            ),
            "repetition_completeness_note": (
                "Repeated-policy matrix was not expanded; the "
                "Root+P30 contrast uses the 11 committed pilot pairs."
            ),
        }
    )


def _plot(
    output: Path,
    *,
    episode_outcomes: Mapping[str, Any],
    action_outcomes: Mapping[str, Any],
    timing: Mapping[str, Any],
) -> list[str]:
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    root_values = [
        float(item["root_relative_delta"])
        for item in action_outcomes["rows"]
    ]
    later_values = [
        float(item["relative_delta"])
        for item in _load_json(
            PHASE75_RESULT_ROOT / "phase75_opportunity_outcomes.json"
        )["rows"]
    ]
    fig, axis = plt.subplots(figsize=(7.0, 5.0))
    axis.boxplot(
        [root_values, later_values],
        labels=["Root", "Context-Best P30"],
        showfliers=False,
    )
    for x, values, color in (
        (1, root_values, "#276749"),
        (2, later_values, "#2b6cb0"),
    ):
        offsets = np.linspace(-0.12, 0.12, len(values))
        axis.scatter(
            np.full(len(values), x) + offsets,
            values,
            s=16,
            alpha=0.55,
            color=color,
        )
    axis.axhline(
        PHASE75A_PRACTICAL_THRESHOLD,
        color="#c53030",
        linestyle="--",
        label="3% MPIG",
    )
    axis.set_ylabel("RelativeDelta")
    axis.set_title("Root vs late solver opportunity")
    axis.legend()
    fig.tight_layout()
    path = figure_dir / "figure1_root_vs_late_opportunity.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(str(path.relative_to(output)))

    fig, axis = plt.subplots(figsize=(8.5, 5.0))
    for index, row in enumerate(episode_outcomes["rows"]):
        axis.plot(
            [0, 1],
            [row["J_context_best"], row["J_root_exact"]],
            color=(
                "#2f855a"
                if row["J_root_exact"] < row["J_context_best"]
                else (
                    "#c53030"
                    if row["J_root_exact"] > row["J_context_best"]
                    else "#a0aec0"
                )
            ),
            alpha=0.5,
            linewidth=1,
        )
        axis.scatter(
            [0, 1],
            [row["J_context_best"], row["J_root_exact"]],
            s=10,
            color="#2d3748",
        )
    axis.set_xticks([0, 1], ["Context-Best", "Root-Exact"])
    axis.set_ylabel("Closed-loop evaluation cost")
    axis.set_title("Paired Root-Exact vs Context-Best")
    fig.tight_layout()
    path = figure_dir / "figure2_root_exact_vs_context_best.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(str(path.relative_to(output)))

    relative_gain = [
        float(item["relative_gain"])
        for item in episode_outcomes["rows"]
    ]
    fig, axis = plt.subplots(figsize=(7.5, 4.8))
    axis.hist(
        relative_gain,
        bins=20,
        color="#4a5568",
        edgecolor="white",
    )
    for value, label, color in (
        (0.0, "0%", "#1a202c"),
        (PHASE75A_PRACTICAL_THRESHOLD, "3% MPIG", "#c53030"),
        (PHASE75A_SENSITIVITY_THRESHOLD, "5%", "#d69e2e"),
    ):
        axis.axvline(value, linestyle="--", color=color, label=label)
    axis.set_xlabel("Root-Exact relative gain over Context-Best")
    axis.set_ylabel("Episodes")
    axis.set_title("Root relative gain distribution")
    axis.legend()
    fig.tight_layout()
    path = figure_dir / "figure3_root_relative_gain.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(str(path.relative_to(output)))

    policy_ids = (
        "phase75_root_once_exact_d1",
        "phase75_step30_once_exact_d1",
        "phase75_root_plus_p30_exact_d1",
        "phase75_p30_exact_d1",
    )
    labels = ("Root-Once", "Step30-Once", "Root+P30", "P30")
    series = [
        [
            float(row[policy_id])
            for row in timing["rows"]
            if row[policy_id] is not None
        ]
        for policy_id in policy_ids
    ]
    fig, axis = plt.subplots(figsize=(8.0, 4.8))
    axis.boxplot(series, labels=labels, showfliers=False)
    for x, values in enumerate(series, start=1):
        axis.scatter(
            np.full(len(values), x)
            + np.linspace(-0.10, 0.10, len(values)),
            values,
            s=20,
            alpha=0.6,
            color="#2b6cb0",
        )
    axis.set_ylabel("Closed-loop evaluation cost")
    axis.set_title("Root timing and repetition controls")
    fig.tight_layout()
    path = figure_dir / "figure4_root_timing.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(str(path.relative_to(output)))
    return paths


def cost_report(
    output: Path = PHASE75A_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    episodes = list((output / "episodes").glob("*/phase75_*/episode.json"))
    telemetry = [
        _load_json(path)
        for path in sorted((output / "unit_telemetry").glob("*.json"))
    ]
    root_episodes = [
        path
        for path in episodes
        if path.parent.name == "phase75_root_once_exact_d1"
    ]
    step30_episodes = [
        path
        for path in episodes
        if path.parent.name == "phase75_step30_once_exact_d1"
    ]
    replay_cases = [
        _load_json(path)
        for path in sorted((output / "replay_seed29").glob("*.json"))
    ]
    return _hashed(
        {
            "schema_version": "skycausal.phase75a-cost-report.v1",
            "reused_context_best_outcomes": 72,
            "reused_root_once_outcomes": 11,
            "new_root_once_outcomes": len(root_episodes),
            "new_step30_outcomes": len(step30_episodes),
            "new_simulated_steps": sum(
                int(_load_json(path)["result"]["simulated_steps"])
                for path in episodes
            ),
            "replay_case_count": len(replay_cases),
            "replay_simulated_steps": sum(
                int(item["simulated_steps"]) for item in replay_cases
            ),
            "measured_unit_wall_seconds": sum(
                float(item["wall_seconds"]) for item in telemetry
            ),
            "unit_telemetry_count": len(telemetry),
            "artifact_bytes": _artifact_bytes(output),
            "workers": 1,
            "eta_gate": _load_json(
                output / "phase75a_eta_cost_gate.json"
            ),
            "within_guardrails": (
                _artifact_bytes(output)
                <= protocol_payload()["compute_guardrail"][
                    "max_projected_artifact_bytes"
                ]
            ),
        }
    )


def run_analysis(
    output: Path = PHASE75A_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    inventory = build_root_inventory(output)
    if inventory["paired_complete_count"] != 72:
        raise RuntimeError("Phase 7.5A paired root matrix is incomplete")
    atomic_json(output / "phase75a_root_inventory.json", inventory)
    action_outcomes = root_action_outcomes(inventory)
    episode_outcomes = root_episode_outcomes(inventory)
    statistics = root_headroom_statistics(episode_outcomes)
    opportunity = root_opportunity_distribution(action_outcomes)
    timing = root_timing_analysis(output)
    costs = cost_report(output)
    figures = _plot(
        output,
        episode_outcomes=episode_outcomes,
        action_outcomes=action_outcomes,
        timing=timing,
    )
    outputs = {
        "phase75a_root_action_outcomes.json": action_outcomes,
        "phase75a_root_episode_outcomes.json": episode_outcomes,
        "phase75a_root_headroom_statistics.json": statistics,
        "phase75a_root_opportunity_distribution.json": opportunity,
        "phase75a_root_timing_analysis.json": timing,
        "phase75a_cost_report.json": costs,
    }
    for name, payload in outputs.items():
        atomic_json(output / name, payload)
    summary = {
        "schema_version": "skycausal.phase75a-analysis-run.v1",
        "ROOT_HEADROOM": statistics["ROOT_HEADROOM"],
        "verdict_case": statistics["verdict_case"],
        "EARLY_OPPORTUNITY_CONCENTRATION": opportunity[
            "core_contrast"
        ]["EARLY_OPPORTUNITY_CONCENTRATION"],
        "EARLY_INTERVENTION_SIGNAL": timing[
            "EARLY_INTERVENTION_SIGNAL"
        ],
        "POST_ROOT_RESEARCH_VALUE": timing[
            "POST_ROOT_RESEARCH_VALUE"
        ],
        "figures": figures,
        "output_hashes": {
            name: payload["semantic_hash"]
            for name, payload in outputs.items()
        },
    }
    atomic_json(output / "phase75a_analysis_run.json", summary)
    return summary
