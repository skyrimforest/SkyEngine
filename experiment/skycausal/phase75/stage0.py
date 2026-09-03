"""Freeze Phase 7.5 roots and render the artifact-only Stage 0 report."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import pickle
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment.skycausal.analyze_phase75_existing_artifacts import analyze
from experiment.skycausal.phase7.integrity import atomic_json
from experiment.skycausal.phase75.protocol import (
    PHASE7_RESULT_ROOT,
    PHASE75_DEFAULT_OUTPUT,
    phase75_pilot_episode_ids,
    protocol_payload,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_recipe import canonical_hash


ROOT_CATEGORIES = {
    "context_best_trajectory": "context_best_fixed",
    "p30_mcts_trajectory": "periodic30_mcts_b8",
    "one_shot_trajectory": "one_shot_mcts_b8",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _root_row(
    *,
    phase7_root: Path,
    episode_id: str,
    policy_id: str,
    category: str,
    physical_step: int,
    path: Path,
    expected_sha256: str,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    observed_sha = _sha256(path)
    if observed_sha != expected_sha256:
        raise ValueError(f"root file hash mismatch: {path}")
    state = SearchNodeState.from_artifact(
        pickle.loads(path.read_bytes())
    )
    if state.physical_step != physical_step:
        raise ValueError(f"root physical step mismatch: {path}")
    if state.tape_hash != metadata["tape_hash"]:
        raise ValueError(f"root Tape hash mismatch: {path}")
    return {
        "category": category,
        "episode_id": episode_id,
        "policy_id": policy_id,
        "physical_step": physical_step,
        "root_path": str(path.relative_to(phase7_root)),
        "root_file_sha256": observed_sha,
        "search_state_hash": state.search_state_hash,
        "physical_snapshot_hash": state.env_snapshot_hash,
        "physical_snapshot_artifact_hash": state.env_artifact_hash,
        "runtime_snapshot_hash": (
            state.runtime_snapshot.digest
            if state.runtime_snapshot is not None
            else None
        ),
        "runtime_snapshot_artifact_hash": (
            state.runtime_snapshot.artifact_digest
            if state.runtime_snapshot is not None
            else None
        ),
        "active_recipe": (
            state.active_recipe.recipe_id
            if state.active_recipe is not None
            else None
        ),
        "tape_hash": state.tape_hash,
        "tape_offset": state.tape_offset,
        "workload_family": metadata["workload_family"],
        "topology_family": metadata["topology_family"],
        "tape_family": metadata["tape_profile"]["tape_family"],
    }


def _sampled_proxy(call: Mapping[str, Any]) -> float:
    overall = math.inf
    keep = math.inf
    for node in call["tree"]["nodes"]:
        for evaluation in node.get("terminal_evaluations") or ():
            cost = float(evaluation["terminal_cost"])
            path_id = str(evaluation["path_id"])
            overall = min(overall, cost)
            if path_id == "KEEP" or path_id.startswith("KEEP ->"):
                keep = min(keep, cost)
    if not math.isfinite(overall):
        raise ValueError("search call has no terminal path evaluations")
    return 0.0 if not math.isfinite(keep) else keep - overall


def build_root_manifest(phase7_root: Path) -> dict[str, Any]:
    episode_manifest = _load_json(
        phase7_root / "phase7_episode_manifest.json"
    )
    metadata = {
        row["episode_id"]: row for row in episode_manifest["episodes"]
    }
    rows = []
    for category, policy_id in ROOT_CATEGORIES.items():
        for decision_path in sorted(
            phase7_root.glob(f"episodes/*/{policy_id}/decision_log.json")
        ):
            episode_id = decision_path.parents[1].name
            run_dir = decision_path.parent
            for item in _load_json(decision_path)["rows"]:
                rows.append(
                    _root_row(
                        phase7_root=phase7_root,
                        episode_id=episode_id,
                        policy_id=policy_id,
                        category=category,
                        physical_step=int(item["physical_step"]),
                        path=run_dir / item["root_snapshot_path"],
                        expected_sha256=item["root_snapshot_sha256"],
                        metadata=metadata[episode_id],
                    )
                )
                if (
                    category == "context_best_trajectory"
                    and int(item["physical_step"]) % 30 == 0
                ):
                    rows.append(
                        {**rows[-1], "category": "context_best_p30_aligned"}
                    )

    for policy_id, category in (
        ("periodic30_mcts_b8", "p30_mcts_search"),
        ("periodic30_depth1_mcts_b8", "depth1_exact_search"),
    ):
        for call_path in sorted(
            phase7_root.glob(
                f"episodes/*/{policy_id}/search_calls/[0-9][0-9][0-9][0-9].json"
            )
        ):
            call = _load_json(call_path)
            episode_id = call_path.parents[2].name
            root_path = call_path.parent.parent / call["root_snapshot_path"]
            rows.append(
                _root_row(
                    phase7_root=phase7_root,
                    episode_id=episode_id,
                    policy_id=policy_id,
                    category=category,
                    physical_step=int(call["step"]),
                    path=root_path,
                    expected_sha256=call["root_snapshot_sha256"],
                    metadata=metadata[episode_id],
                )
            )

    selected_depth2 = []
    pilot_ids = set(phase75_pilot_episode_ids())
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for call_path in sorted(
        phase7_root.glob(
            "episodes/*/periodic30_mcts_b8/"
            "search_calls/[0-9][0-9][0-9][0-9].json"
        )
    ):
        episode_id = call_path.parents[2].name
        if episode_id not in pilot_ids:
            continue
        call = _load_json(call_path)
        candidates[episode_id].append(
            {
                "episode_id": episode_id,
                "physical_step": int(call["step"]),
                "proxy_opportunity": _sampled_proxy(call),
                "root_path": str(
                    (
                        call_path.parent.parent
                        / call["root_snapshot_path"]
                    ).relative_to(phase7_root)
                ),
                "root_file_sha256": call["root_snapshot_sha256"],
                "source_call_path": str(
                    call_path.relative_to(phase7_root)
                ),
                "source_result_digest": call["result"]["result_digest"],
            }
        )
    for index, episode_id in enumerate(phase75_pilot_episode_ids()):
        ordered = sorted(
            candidates[episode_id],
            key=lambda row: (
                row["proxy_opportunity"],
                row["physical_step"],
            ),
        )
        selected = ordered[0] if index % 2 == 0 else ordered[-1]
        selected_depth2.append(
            {
                **selected,
                "selection_stratum": (
                    "low_proxy" if index % 2 == 0 else "high_proxy"
                ),
            }
        )

    category_counts = defaultdict(int)
    for row in rows:
        category_counts[row["category"]] += 1
    payload = {
        "schema_version": "skycausal.phase75-root-manifest.v1",
        "source_phase7_fingerprint": (
            episode_manifest.get("experiment_fingerprint")
            or _load_json(phase7_root / "phase7_run_report.json")[
                "experiment_fingerprint"
            ]
        ),
        "category_counts": dict(sorted(category_counts.items())),
        "rows": rows,
        "selected_depth2_roots": selected_depth2,
    }
    payload["manifest_hash"] = canonical_hash(payload)
    return payload


def _plot_stage0(diagnosis: Mapping[str, Any], output: Path) -> list[str]:
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    opportunity_rows = diagnosis["opportunity"]["rows"]
    deltas = [float(row["delta"]) for row in opportunity_rows]
    relative = sorted(
        (float(row["relative_delta"]) for row in opportunity_rows),
        reverse=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(deltas, bins=24, color="#3478a8", edgecolor="white")
    axes[0].set_title("Absolute opportunity")
    axes[0].set_xlabel("Delta")
    axes[0].set_ylabel("Decision states")
    survival_x = sorted(set([0.0, *relative]))
    survival_y = [
        sum(value >= threshold for value in relative) / len(relative)
        for threshold in survival_x
    ]
    axes[1].step(survival_x, survival_y, where="post", color="#c84b31")
    for threshold in (0.01, 0.03, 0.05, 0.10):
        axes[1].axvline(threshold, color="#777777", linestyle=":", linewidth=1)
    axes[1].set_title("RelativeDelta survival")
    axes[1].set_xlabel("RelativeDelta")
    axes[1].set_ylabel("Fraction >= threshold")
    fig.tight_layout()
    first = figure_dir / "stage0_figure_a_delta_distribution.png"
    fig.savefig(first, dpi=180)
    plt.close(fig)

    ordered = sorted(deltas, reverse=True)
    total = sum(value for value in ordered if value > 0)
    cumulative = []
    running = 0.0
    for value in ordered:
        running += max(0.0, value)
        cumulative.append(running / total if total else 0.0)
    fig, axis = plt.subplots(figsize=(6.5, 4.5))
    axis.plot(
        [(index + 1) / len(ordered) for index in range(len(ordered))],
        cumulative,
        color="#2f855a",
    )
    axis.axvline(0.30, color="#777777", linestyle=":")
    axis.axhline(0.70, color="#777777", linestyle=":")
    axis.set_xlabel("Top fraction of all decision states")
    axis.set_ylabel("Cumulative positive opportunity")
    axis.set_title("Opportunity concentration")
    fig.tight_layout()
    second = figure_dir / "stage0_figure_b_opportunity_concentration.png"
    fig.savefig(second, dpi=180)
    plt.close(fig)

    episodes = diagnosis["hindsight_portfolio"]["episode_rows"]
    gains = sorted(float(row["gain"]) for row in episodes)
    fig, axis = plt.subplots(figsize=(8.5, 4.5))
    colors = ["#3478a8" if value > 0 else "#b8b8b8" for value in gains]
    axis.bar(range(len(gains)), gains, color=colors, width=0.9)
    axis.axhline(0.0, color="#222222", linewidth=1)
    axis.set_xlabel("Episodes sorted by hindsight gain")
    axis.set_ylabel("Context-Best cost - portfolio cost")
    axis.set_title("Episode-level hindsight policy-portfolio gain")
    fig.tight_layout()
    third = figure_dir / "stage0_figure_c_hindsight_gain.png"
    fig.savefig(third, dpi=180)
    plt.close(fig)
    return [
        str(path.relative_to(output))
        for path in (first, second, third)
    ]


def _stage0_report(
    *,
    diagnosis: Mapping[str, Any],
    manifest: Mapping[str, Any],
    figures: list[str],
) -> str:
    opportunity = diagnosis["opportunity"]
    portfolio = diagnosis["hindsight_portfolio"]
    route = diagnosis["preliminary_route"]
    return f"""# Phase 7.5 Stage 0 Report

## Status

```text
Simulator calls:                 0
New counterfactual outcomes:     0
Root manifest integrity:         PASS
Stage 0 semantic hash:           {diagnosis["semantic_hash"]}
SPARSE_OPPORTUNITY_SIGNAL:       {str(route["sparse_opportunity_signal"]).upper()}
```

## Root Inventory

```text
Context-Best trajectory roots:   {manifest["category_counts"]["context_best_trajectory"]}
Context-Best P30 roots:          {manifest["category_counts"]["context_best_p30_aligned"]}
P30 MCTS trajectory roots:       {manifest["category_counts"]["p30_mcts_trajectory"]}
P30 MCTS search roots:           {manifest["category_counts"]["p30_mcts_search"]}
One-Shot trajectory roots:       {manifest["category_counts"]["one_shot_trajectory"]}
Depth-1 exact search roots:      {manifest["category_counts"]["depth1_exact_search"]}
```

Every listed root passed file SHA, SearchNodeState artifact, runtime snapshot,
physical snapshot, Tape hash and physical-step validation.

## Opportunity

```text
Exact states:                    {opportunity["search_call_count"]}
Action evaluations:              {opportunity["action_evaluation_count"]}
Median Delta:                    {opportunity["delta_summary"]["median"]:.3f}
P90 Delta:                       {opportunity["delta_summary"]["p90"]:.3f}
Maximum Delta:                   {opportunity["delta_summary"]["max"]:.3f}
SWITCH strictly optimal:         {opportunity["action_structure"]["switch_opportunity"]}
Nonzero search regret:           {opportunity["selected_search_regret"]["nonzero_count"]}
RelativeDelta < 3%:              {route["relative_delta_below_3pct_rate"]:.2%}
Top 30% all-state gain share:    {route["top_30pct_all_state_gain_share"]:.2%}
```

The sparse signal is present on the existing Depth-1 policy-induced state
distribution. It is not yet a Context-Best-anchor conclusion.

## Hindsight Portfolio

```text
Context-Best mean cost:          {portfolio["mean_context_best_cost"]:.3f}
Hindsight portfolio mean cost:   {portfolio["mean_hindsight_best_cost"]:.3f}
Mean gain:                       {portfolio["mean_gain"]:.3f}
Median gain:                     {portfolio["median_gain"]:.3f}
Positive episodes:               {portfolio["positive_gain_count"]} / {portfolio["episode_count"]}
```

This is a clairvoyant policy-portfolio bound, not a dynamic oracle.

## Existing Control Evidence

```text
One-Shot mean switches:          {diagnosis["policy_summary"]["one_shot_mcts_b8"]["mean_switch_count"]:.3f}
P30 Depth-1 mean switches:       {diagnosis["policy_summary"]["periodic30_depth1_mcts_b8"]["mean_switch_count"]:.3f}
P30 Depth-1 mean cost:           {diagnosis["policy_summary"]["periodic30_depth1_mcts_b8"]["mean_closed_loop_cost"]:.3f}
One-Shot mean cost:              {diagnosis["policy_summary"]["one_shot_mcts_b8"]["mean_closed_loop_cost"]:.3f}
```

Switch count does not support a simple churn explanation. Root timing and
repetition remain confounded in Phase 7 and require the pilot factorial.

## Preliminary Route

```text
Route A: {route["route_a"]}
Route B: {route["route_b"]}
Route C: {route["route_c"]}
Route D: {route["route_d"]}
```

## Figures

{chr(10).join(f"- `{path}`" for path in figures)}

## Gate

Stage 0 is complete. Only the frozen 12-episode pilot is authorized next.
Stage 2, Phase 8, learning, RL and MCTS rescue remain forbidden.
"""


def run_stage0(
    *,
    phase7_root: Path = PHASE7_RESULT_ROOT,
    output: Path = PHASE75_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    protocol = protocol_payload()
    atomic_json(output / "phase75_protocol.json", protocol)
    manifest = build_root_manifest(phase7_root)
    atomic_json(output / "phase75_root_manifest.json", manifest)
    diagnosis = analyze(phase7_root)
    atomic_json(output / "phase75_preliminary_diagnosis.json", diagnosis)
    figures = _plot_stage0(diagnosis, output)
    report = _stage0_report(
        diagnosis=diagnosis,
        manifest=manifest,
        figures=figures,
    )
    (output / "PHASE7_5_STAGE0_REPORT.md").write_text(report)
    return {
        "protocol_fingerprint": protocol["protocol_fingerprint"],
        "root_manifest_hash": manifest["manifest_hash"],
        "diagnosis_semantic_hash": diagnosis["semantic_hash"],
        "figure_paths": figures,
        "output": str(output),
    }
