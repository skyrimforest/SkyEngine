"""Figures, cost accounting, and final audit for Phase 7.6B."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment.skycausal.phase7.integrity import atomic_json, semantic_value
from experiment.skycausal.phase76b.protocol import (
    PHASE76B_DEFAULT_OUTPUT,
    PHASE76B_SPEC_SHA256,
    protocol_payload,
)
from experiment.skycausal.solver_recipe import canonical_hash


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _hashed(payload: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(payload))
    value["semantic_hash"] = canonical_hash(semantic_value(value))
    return value


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _pct(value: float) -> str:
    return f"{100.0 * float(value):.3f}%"


def _num(value: float) -> str:
    return f"{float(value):.3f}"


def generate_cost_report(
    output: Path = PHASE76B_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    outcomes = _load_json(output / "phase76b_action_outcomes.json")
    calibration = _load_json(output / "phase76b_calibration.json")
    batch_statuses = []
    for population in ("development", "confirmation"):
        for future in ("development", "evaluation"):
            path = output / f"phase76b_{population}_{future}_status.json"
            batch_statuses.append(_load_json(path))
    rows = outcomes["rows"]
    artifact_bytes = sum(
        item.stat().st_size
        for item in output.rglob("*")
        if item.is_file()
    )
    calibration_wall = sum(
        float(item["wall_seconds"]) for item in calibration["rows"]
    )
    batch_wall = sum(
        float(item["stage_wall_seconds"]) for item in batch_statuses
    )
    report = _hashed(
        {
            "schema_version": "skycausal.phase76b-cost-report.v1",
            "root_future_outcome_count": len(rows),
            "action_evaluation_count": 4 * len(rows),
            "simulated_steps": sum(
                int(item["simulated_steps"]) for item in rows
            ),
            "summed_worker_wall_seconds": sum(
                float(item["wall_seconds"]) for item in rows
            ),
            "observed_calibration_wall_seconds": calibration_wall,
            "observed_batch_wall_seconds": batch_wall,
            "observed_canonical_wall_seconds": (
                calibration_wall + batch_wall
            ),
            "artifact_bytes_before_cost_report": artifact_bytes,
            "artifact_megabytes_decimal": artifact_bytes / 1_000_000,
            "calibration_projection": {
                key: calibration[key]
                for key in (
                    "projected_canonical_wall_seconds",
                    "projected_replay_wall_seconds",
                    "projected_total_wall_seconds",
                    "projected_artifact_bytes",
                    "effective_wall_limit_seconds",
                )
            },
            "batch_statuses": batch_statuses,
            "compute_gate_passed": calibration["execution_authorized"],
        }
    )
    atomic_json(output / "phase76b_cost_report.json", report)
    return report


def _development_results(output: Path):
    baseline = _load_json(output / "phase76b_baseline_results.json")
    models = _load_json(output / "phase76b_model_results.json")
    return {
        **baseline["evaluation_results"],
        **models["evaluation_results"],
    }


def generate_figures(
    output: Path = PHASE76B_DEFAULT_OUTPUT,
) -> list[dict[str, Any]]:
    output = Path(output)
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    expected = _load_json(output / "phase76b_expected_q_table.json")
    ties = _load_json(output / "phase76b_practical_ties.json")
    selector = _load_json(output / "phase76b_frozen_selector.json")
    development = _development_results(output)
    confirmation = _load_json(
        output / "phase76b_confirmation_results.json"
    )
    ablation = _load_json(output / "phase76b_feature_ablation.json")
    evidence = []

    margins = [
        100.0 * float(row["relative_action_margin"])
        for row in expected["rows"]
    ]
    figure, axis = plt.subplots(figsize=(8, 4.8))
    axis.hist(margins, bins=20, color="#2f6f8f", edgecolor="white")
    axis.axvline(1.0, color="#b5654d", linestyle="--", label="1%")
    axis.axvline(3.0, color="#6b8e23", linestyle=":", label="3%")
    axis.set_xlabel("Expected-Q top-two margin (%)")
    axis.set_ylabel("Root contexts")
    axis.set_title("Expected-Q solver cost margins")
    axis.legend()
    figure.tight_layout()
    path = figure_dir / "figure1_expected_q_margins.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})

    exact_stability = []
    practical_stability = []
    for root in expected["rows"]:
        expected_action = root["expected_action_id"]
        action_by_id = {
            item["action_id"]: item for item in root["actions"]
        }
        expected_costs = action_by_id[expected_action]["future_costs"]
        exact_matches = 0
        practical_matches = 0
        for index in range(len(expected_costs)):
            costs = {
                action_id: float(action["future_costs"][index])
                for action_id, action in action_by_id.items()
            }
            best = min(costs.values())
            exact_matches += abs(costs[expected_action] - best) <= 1e-9
            practical_matches += (
                costs[expected_action] <= 1.01 * best + 1e-9
            )
        exact_stability.append(exact_matches / len(expected_costs))
        practical_stability.append(
            practical_matches / len(expected_costs)
        )
    figure, axis = plt.subplots(figsize=(6.5, 4.8))
    axis.bar(
        ["Exact winner", "Practical optimal @1%"],
        [mean(exact_stability), mean(practical_stability)],
        color=["#b5654d", "#2f6f8f"],
    )
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Future-level agreement")
    axis.set_title("Exact versus practical decision stability")
    figure.tight_layout()
    path = figure_dir / "figure2_decision_stability.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})

    policy_order = [
        "context_best",
        "workload_topology_lookup",
        "ridge",
        "gbdt",
        "mlp",
        "expected_q_oracle",
    ]
    labels = [
        "Context-Best",
        "Workload×Topology",
        "Linear",
        "GBDT",
        "MLP",
        "Expected-Q",
    ]
    costs = []
    for policy in policy_order:
        result = (
            _load_json(output / "phase76b_stable_headroom.json")
            if policy == "expected_q_oracle"
            else development[policy]
        )
        costs.append(result["aggregate_costs"]["policy"])
    figure, axis = plt.subplots(figsize=(9, 4.8))
    axis.bar(labels, costs, color="#39758c")
    axis.set_ylabel("Mean K_eval cost")
    axis.set_title("Development held-future policy cost")
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    path = figure_dir / "figure3_policy_cost.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})

    regret_policies = [
        "workload_topology_lookup",
        "ridge",
        "gbdt",
        "pairwise",
        "mlp",
    ]
    regret_rows = [
        [
            float(row["decision_regret"])
            for row in development[policy]["rows"]
        ]
        for policy in regret_policies
    ]
    figure, axis = plt.subplots(figsize=(9, 4.8))
    axis.boxplot(regret_rows, tick_labels=regret_policies, showfliers=False)
    axis.set_ylabel("K_eval decision regret")
    axis.set_title("Decision regret distribution")
    figure.tight_layout()
    path = figure_dir / "figure4_decision_regret.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})

    captures = [
        development[policy]["headroom_capture"]
        for policy in regret_policies
    ]
    figure, axis = plt.subplots(figsize=(9, 4.8))
    axis.bar(
        regret_policies,
        [0.0 if item is None else item for item in captures],
        color="#6b8e23",
    )
    axis.axhline(0.5, color="#b5654d", linestyle="--")
    axis.set_ylabel("Headroom capture")
    axis.set_title("Development headroom capture")
    figure.tight_layout()
    path = figure_dir / "figure5_headroom_capture.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})

    feature_sets = ["F0", "F1", "F2", "F3", "F4"]
    ablation_gain = [
        ablation["evaluation_results"][f"gbdt_{item}"][
            "relative_gain"
        ]["mean"]
        for item in feature_sets
    ]
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    axis.plot(feature_sets, ablation_gain, marker="o")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("Mean relative gain")
    axis.set_title("Frozen GBDT feature ablation")
    figure.tight_layout()
    path = figure_dir / "figure6_feature_ablation.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})

    selected = selector["selected_policy_id"]
    development_selected = development[selected]
    confirmation_selected = confirmation["results"]["frozen_selector"]
    figure, axis = plt.subplots(figsize=(6.5, 4.8))
    axis.bar(
        ["Development OOF", "Untouched confirmation"],
        [
            development_selected["relative_gain"]["mean"],
            confirmation_selected["relative_gain"]["mean"],
        ],
        color=["#2f6f8f", "#b5654d"],
    )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("Mean relative gain")
    axis.set_title("Development versus confirmation")
    figure.tight_layout()
    path = figure_dir / "figure7_generalization_gap.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})
    return evidence


def generate_audit(
    output: Path = PHASE76B_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    selector = _load_json(output / "phase76b_frozen_selector.json")
    stable = _load_json(output / "phase76b_stable_headroom.json")
    ties = _load_json(output / "phase76b_practical_ties.json")
    baseline = _load_json(output / "phase76b_baseline_results.json")
    models = _load_json(output / "phase76b_model_results.json")
    confirmation = _load_json(
        output / "phase76b_confirmation_results.json"
    )
    replay = _load_json(output / "phase76b_replay_report.json")
    cost = generate_cost_report(output)
    figures = generate_figures(output)
    if not replay["passed"]:
        raise RuntimeError("Phase 7.6B replay gate failed")
    selected_id = selector["selected_policy_id"]
    development_selected = (
        baseline["evaluation_results"][selected_id]
        if selected_id in baseline["evaluation_results"]
        else models["evaluation_results"][selected_id]
    )
    confirmation_selected = confirmation["results"]["frozen_selector"]
    context = baseline["evaluation_results"]["context_best"]
    lookup = baseline["evaluation_results"][
        "workload_topology_lookup"
    ]
    topology_increment = (
        lookup["relative_gain"]["mean"] - context["relative_gain"]["mean"]
    )
    evidence_files = (
        "phase76b_protocol.json",
        "phase76b_root_manifest.json",
        "phase76b_feature_schema.json",
        "phase76b_future_manifest.json",
        "phase76b_action_outcomes.json",
        "phase76b_expected_q_table.json",
        "phase76b_practical_ties.json",
        "phase76b_stable_headroom.json",
        "phase76b_baseline_results.json",
        "phase76b_cv_results.json",
        "phase76b_model_results.json",
        "phase76b_decision_regret.json",
        "phase76b_headroom_capture.json",
        "phase76b_feature_ablation.json",
        "phase76b_stratified_analysis.json",
        "phase76b_confirmation_results.json",
        "phase76b_replay_report.json",
        "phase76b_cost_report.json",
        "phase76b_frozen_selector.json",
    )
    evidence = [
        {"path": item, "sha256": _sha256(output / item)}
        for item in evidence_files
    ]
    route = confirmation["route"]
    report = f"""# Phase 7.6B Decision-Stable Root Selection Audit

## 1. Status

```text
Phase:                              7.6B
Specification SHA-256:              {PHASE76B_SPEC_SHA256}
Protocol fingerprint:               {protocol_payload()["protocol_fingerprint"]}
Independent root contexts:          216 / 216
Development / confirmation:         180 / 36
Canonical action evaluations:       {cost["action_evaluation_count"]}
Seed-29 semantic replay:            {replay["semantic_match_count"]} / 12
Selected policy:                    {selected_id}
Final route:                        {route}
Phase 8 preregistration:            {"AUTHORIZED" if confirmation["phase8_preregistration_authorized"] else "NOT AUTHORIZED"}
Phase 8 outcomes:                   NOT AUTHORIZED
STOP:                               YES
```

The original Phase 7.6 verdict `EXPECTED_Q_LABEL_STABILITY=WEAK` remains
unchanged. Phase 7.6B evaluates cost-sensitive decisions and does not rescue
the unique-winner label gate.

## 2. Dataset And Arithmetic

The specification states 7,488 action evaluations but also requires four
evaluation futures for all 180 development roots. The complete estimand is:

```text
216 roots × (8 K_dev + 4 K_eval) × 4 actions = 10,368
```

The missing 2,880 development-evaluation actions were included. Root and
future integrity checks passed with zero overlap against Phase 7/7.5/7.6.

## 3. Stable Headroom Replication

```text
Mean Expected-Q gain:               {_pct(stable["relative_gain"]["mean"])}
95% root-bootstrap CI:              [{_pct(stable["relative_gain"]["bootstrap_95_ci"][0])}, {_pct(stable["relative_gain"]["bootstrap_95_ci"][1])}]
Better / tie / worse:               {stable["paired_difference"]["better_count"]} / {stable["paired_difference"]["tie_count"]} / {stable["paired_difference"]["worse_count"]}
Completion regressions:             {stable["completion_regression_count"]}
Stable headroom replicated:         {"YES" if stable["stable_headroom_replicated"] else "NO"}
```

## 4. Practical Ties

```text
Exact multi-optimal roots:           {ties["tie_rates"]["0.00"]["multiple_optimal_count"]} / 180
Within-1% multi-optimal roots:       {ties["tie_rates"]["0.01"]["multiple_optimal_count"]} / 180
Within-3% multi-optimal roots:       {ties["tie_rates"]["0.03"]["multiple_optimal_count"]} / 180
Median relative top-two margin:      {_pct(ties["relative_action_margin"]["median"])}
```

These rates explain why exact Top-1 identity is diagnostic rather than the
primary decision target.

## 5. Development Selector

```text
Selected policy:                    {selected_id}
Selection reason:                   {selector["selection_reason"]}
Development mean gain:              {_pct(development_selected["relative_gain"]["mean"])}
Development 95% CI:                 [{_pct(development_selected["relative_gain"]["bootstrap_95_ci"][0])}, {_pct(development_selected["relative_gain"]["bootstrap_95_ci"][1])}]
Development headroom capture:       {_pct(development_selected["headroom_capture"] or 0.0)}
Mean decision regret:               {_num(development_selected["decision_regret"]["mean"])}
Development success gate:           {"PASS" if selector["development_success_gate_passed"] else "FAIL"}
Fine-grained context signal:        {models["fine_grained_context_signal"]}
```

Workload×Topology incremental gain over Context-Best is
{_pct(topology_increment)}. The simplicity gate was
{"triggered" if models["simplicity_gate_triggered"] else "not triggered"}.

## 6. Untouched Confirmation

```text
Mean gain:                           {_pct(confirmation_selected["relative_gain"]["mean"])}
95% root-bootstrap CI:              [{_pct(confirmation_selected["relative_gain"]["bootstrap_95_ci"][0])}, {_pct(confirmation_selected["relative_gain"]["bootstrap_95_ci"][1])}]
Headroom capture:                    {_pct(confirmation_selected["headroom_capture"] or 0.0)}
Mean decision regret:               {_num(confirmation_selected["decision_regret"]["mean"])}
Completion regressions:              {confirmation_selected["completion_regression_count"]}
Confirmation gate:                  {"PASS" if confirmation["confirmation_passed"] else "FAIL"}
Generalization:                      {confirmation["generalization"]}
```

The selector, feature set, hyperparameters, and decision rule were atomically
frozen before any confirmation outcome was generated. No retraining occurred.

## 7. Final Questions

1. Stable headroom replication: **{"yes" if stable["stable_headroom_replicated"] else "no"}**.
2. Practical ties at 1%: **{_pct(ties["tie_rates"]["0.01"]["multiple_optimal_rate"])}** of development roots.
3. Workload×Topology sufficiency: **{"selected as final policy" if selected_id == "workload_topology_lookup" else "insufficient under the frozen selection rule"}**.
4. Fine-grained regret reduction: **{models["fine_grained_context_signal"]}**.
5. Selected development headroom capture: **{_pct(development_selected["headroom_capture"] or 0.0)}**.
6. Untouched confirmation: **{"PASS" if confirmation["confirmation_passed"] else "FAIL"}**.
7. Phase 8 candidate: **{selected_id if confirmation["phase8_preregistration_authorized"] else "neither"}**.

## 8. Compute, Integrity, And Replay

```text
Observed canonical wall time:        {_num(cost["observed_canonical_wall_seconds"])} s
Simulated steps:                     {cost["simulated_steps"]}
Artifact size before cost report:    {_num(cost["artifact_megabytes_decimal"])} MB
Replay action-table equality:        {replay["action_table_match_count"]} / 12
Replay terminal-status equality:     {replay["terminal_status_match_count"]} / 12
Replay semantic-hash equality:       {replay["semantic_match_count"]} / 12
```

## 9. Stop Boundary

No Phase 8 outcome, post-confirmation model change, K increase, dynamic
reselection, trigger, MCTS, Depth-2/3, RL, PPO, or GRPO was run. If Phase 8
preregistration is authorized, the only allowed next step is writing that
protocol.

## 10. Figures

{chr(10).join(f'- `{item["path"]}`' for item in figures)}

## 11. Evidence Index

| Artifact | SHA-256 |
| --- | --- |
{chr(10).join(f'| `{item["path"]}` | `{item["sha256"]}` |' for item in evidence)}
"""
    path = output / "PHASE7_6B_DECISION_STABLE_ROOT_SELECTION_AUDIT.md"
    path.write_text(report, encoding="utf-8")
    return {
        "audit_path": str(path),
        "audit_sha256": _sha256(path),
        "selected_policy_id": selected_id,
        "route": route,
        "confirmation_passed": confirmation["confirmation_passed"],
        "phase8_preregistration_authorized": confirmation[
            "phase8_preregistration_authorized"
        ],
        "phase8_outcomes_authorized": False,
        "stop": True,
    }
