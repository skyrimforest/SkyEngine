"""Figures and final audit for Phase 7.7."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment.skycausal.phase77.protocol import (
    PHASE77_DEFAULT_OUTPUT,
    PHASE77_SPEC_SHA256,
    protocol_payload,
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _pct(value: float | None) -> str:
    return "NA" if value is None else f"{100.0 * float(value):.3f}%"


def _num(value: float | None) -> str:
    return "NA" if value is None else f"{float(value):.4f}"


def generate_figures(
    output: Path = PHASE77_DEFAULT_OUTPUT,
) -> list[dict[str, str]]:
    output = Path(output)
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    table = _load_json(output / "phase77_root_diagnosis_table.json")
    calibration = _load_json(output / "phase77_gain_calibration.json")
    coverage = _load_json(output / "phase77_coverage_gain.json")
    concentration = _load_json(
        output / "phase77_opportunity_concentration.json"
    )
    errors = _load_json(
        output / "phase77_override_error_decomposition.json"
    )
    neighbors = _load_json(
        output / "phase77_nearest_neighbor_analysis.json"
    )
    features = _load_json(
        output / "phase77_feature_group_analysis.json"
    )
    evidence = []

    figure, axis = plt.subplots(figsize=(8.5, 5.2))
    axis.scatter(
        [
            item["predicted_override_gain"]
            for item in table["rows"]
        ],
        [
            item["relative_realized_override_gain"]
            for item in table["rows"]
        ],
        alpha=0.45,
        s=22,
        color="#2f6f8f",
        label="Roots",
    )
    axis.plot(
        [
            item["mean_predicted_gain"]
            for item in calibration["deciles"]
        ],
        [
            item["mean_realized_gain"]
            for item in calibration["deciles"]
        ],
        marker="o",
        color="#b5654d",
        linewidth=2,
        label="Decile mean",
    )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("OOF predicted override gain")
    axis.set_ylabel("K_eval realized relative gain")
    axis.set_title("Predicted versus realized override gain")
    axis.legend()
    figure.tight_layout()
    path = figure_dir / "figure1_predicted_vs_realized_gain.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})

    ordered_coverage = sorted(
        coverage["results"],
        key=lambda item: item["target_coverage"],
    )
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    x = [item["target_coverage"] for item in ordered_coverage]
    axes[0].plot(
        x,
        [item["mean_relative_gain"] for item in ordered_coverage],
        marker="o",
        color="#2f6f8f",
    )
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xlabel("Target model coverage")
    axes[0].set_ylabel("Mean gain vs Context-Best")
    axes[0].set_title("Coverage versus held gain")
    axes[1].plot(
        x,
        [
            0.0
            if item["headroom_capture"] is None
            else item["headroom_capture"]
            for item in ordered_coverage
        ],
        marker="o",
        color="#6b8e23",
    )
    axes[1].axhline(0.5, color="#b5654d", linestyle="--")
    axes[1].set_xlabel("Target model coverage")
    axes[1].set_ylabel("Headroom capture")
    axes[1].set_title("Coverage versus headroom capture")
    figure.tight_layout()
    path = figure_dir / "figure2_coverage_gain_curve.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})

    curve = concentration["curve"]
    figure, axis = plt.subplots(figsize=(7.5, 5.0))
    axis.plot(
        [item["root_fraction"] for item in curve],
        [
            item["cumulative_positive_headroom_share"]
            for item in curve
        ],
        color="#2f6f8f",
        linewidth=2,
    )
    axis.plot([0, 1], [0, 1], linestyle="--", color="#888888")
    axis.set_xlabel("Fraction of roots, highest opportunity first")
    axis.set_ylabel("Cumulative positive oracle headroom")
    axis.set_title("Oracle opportunity concentration")
    figure.tight_layout()
    path = figure_dir / "figure3_oracle_headroom_concentration.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})

    pair_rows = neighbors["pairs"]
    figure, axis = plt.subplots(figsize=(8.0, 5.0))
    axis.scatter(
        [item["feature_distance"] for item in pair_rows],
        [item["relative_cross_policy_regret"] for item in pair_rows],
        alpha=0.3,
        s=15,
        color="#39758c",
    )
    axis.axhline(0.01, color="#b5654d", linestyle="--")
    axis.set_xlabel("Standardized feature distance")
    axis.set_ylabel("Relative cross-policy regret")
    axis.set_title("Feature distance versus decision difference")
    figure.tight_layout()
    path = figure_dir / "figure4_feature_distance_vs_cross_regret.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})

    groups = errors["thresholds"]["0.01"]["groups"]
    labels = [
        "safe_keep",
        "captured_opportunity",
        "missed_opportunity",
        "harmful_override",
        "uncaptured_opportunity_override",
        "benign_nonopportunity_override",
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(
        labels,
        [groups[item]["count"] for item in labels],
        color="#2f6f8f",
    )
    axes[0].set_ylabel("Root count")
    axes[0].set_title("Override error groups @1%")
    axes[0].tick_params(axis="x", rotation=35)
    axes[1].bar(
        labels,
        [groups[item]["total_regret_contribution"] for item in labels],
        color="#b5654d",
    )
    axes[1].set_ylabel("Total decision regret")
    axes[1].set_title("Regret contribution @1%")
    axes[1].tick_params(axis="x", rotation=35)
    figure.tight_layout()
    path = figure_dir / "figure5_override_error_decomposition.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})

    feature_sets = ["F0", "F1", "F2", "F3", "F4"]
    group_rows = features["feature_sets"]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    axes[0].plot(
        feature_sets,
        [
            group_rows[item]["aggregate_cross_fitted_r2"]
            for item in feature_sets
        ],
        marker="o",
        color="#2f6f8f",
    )
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Cross-fitted DeltaQ R²")
    axes[0].set_title("Feature-group explainability")
    axes[1].plot(
        feature_sets,
        [
            group_rows[item]["mean_evaluation_decision_regret"]
            for item in feature_sets
        ],
        marker="o",
        color="#b5654d",
    )
    axes[1].set_ylabel("K_eval decision regret")
    axes[1].set_title("Feature-group decision regret")
    figure.tight_layout()
    path = figure_dir / "figure6_feature_group_predictability.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})
    return evidence


def generate_audit(
    output: Path = PHASE77_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    table = _load_json(output / "phase77_root_diagnosis_table.json")
    calibration = _load_json(output / "phase77_gain_calibration.json")
    coverage = _load_json(output / "phase77_coverage_gain.json")
    concentration = _load_json(
        output / "phase77_opportunity_concentration.json"
    )
    errors = _load_json(
        output / "phase77_override_error_decomposition.json"
    )
    confidence = _load_json(
        output / "phase77_confidence_analysis.json"
    )
    neighbors = _load_json(
        output / "phase77_nearest_neighbor_analysis.json"
    )
    observability = _load_json(
        output / "phase77_observability_analysis.json"
    )
    features = _load_json(
        output / "phase77_feature_group_analysis.json"
    )
    verdict = _load_json(output / "phase77_route_verdict.json")
    figures = generate_figures(output)

    full = next(
        item
        for item in coverage["results"]
        if item["target_coverage"] == 1.0
    )
    best = next(
        item
        for item in coverage["results"]
        if item["target_coverage"]
        == coverage["best_coverage_at_or_below_50pct"]
    )
    error_1 = errors["thresholds"]["0.01"]
    shares = concentration["concentration_shares"]
    f4 = features["feature_sets"]["F4"]
    evidence_files = (
        "phase77_protocol.json",
        "phase77_root_diagnosis_table.json",
        "phase77_gain_calibration.json",
        "phase77_coverage_gain.json",
        "phase77_opportunity_concentration.json",
        "phase77_override_error_decomposition.json",
        "phase77_confidence_analysis.json",
        "phase77_nearest_neighbor_analysis.json",
        "phase77_observability_analysis.json",
        "phase77_feature_group_analysis.json",
        "phase77_route_verdict.json",
    )
    evidence = [
        {"path": item, "sha256": _sha256(output / item)}
        for item in evidence_files
    ]
    report = f"""# Phase 7.7 Observability & Selective Override Audit

## 1. Status

```text
Phase:                              7.7 artifact-only diagnosis
Specification SHA-256:              {PHASE77_SPEC_SHA256}
Protocol fingerprint:               {protocol_payload()["protocol_fingerprint"]}
Development roots analyzed:         {table["root_count"]} / 180
Confirmation outcomes used:         NO
New simulator outcomes:             0
New selector trained:               NO
Route:                              {verdict["route"]}
Phase 8 authorized:                 NO
STOP AND REVIEW:                    YES
```

## 2. Gain Calibration

```text
Root-level Spearman:                {_num(calibration["root_level_spearman"])}
Decile-mean Spearman:               {_num(calibration["decile_mean_spearman"])}
Verdict:                            {calibration["verdict"]}
```

The preregistered decile-level calibration rule
{"passes" if calibration["verdict"] == "GAIN_CALIBRATION=POSITIVE" else "fails"}.
However, the root-level Spearman is {_num(calibration["root_level_spearman"])};
combined with the selective-signal result below, this is not usable
per-root confidence.

## 3. Selective Override

```text
100% selector mean gain:            {_pct(full["mean_relative_gain"])}
100% harmful override/root rate:    {_pct(full["harmful_override_rate_per_root"])}
Best <=50% target coverage:         {_pct(best["target_coverage"])}
Best <=50% actual override rate:    {_pct(best["actual_override_rate"])}
Best <=50% mean gain:               {_pct(best["mean_relative_gain"])}
Best <=50% harmful override rate:   {_pct(best["harmful_override_rate_per_root"])}
Selective signal:                   {coverage["selective_signal_verdict"]}
```

All coverage thresholds were selected from OOF predicted-gain quantiles in
the other four folds. Validation-fold outcomes were not used to choose them.

## 4. Opportunity Concentration

```text
Top 5% headroom share:              {_pct(shares["0.05"]["positive_headroom_share"])}
Top 10% headroom share:             {_pct(shares["0.10"]["positive_headroom_share"])}
Top 20% headroom share:             {_pct(shares["0.20"]["positive_headroom_share"])}
Top 30% headroom share:             {_pct(shares["0.30"]["positive_headroom_share"])}
Top 50% headroom share:             {_pct(shares["0.50"]["positive_headroom_share"])}
Gini-style concentration:           {_num(concentration["gini_style_concentration"])}
```

## 5. Override Error Decomposition

At the 1% material-opportunity threshold:

| Group | Count | Rate | Total regret |
| --- | ---: | ---: | ---: |
{chr(10).join(f'| `{name}` | {item["count"]} | {_pct(item["rate"])} | {_num(item["total_regret_contribution"])} |' for name, item in error_1["groups"].items())}

```text
Dominant primary failure:           {error_1["dominant_primary_failure"]}
Missed positive-headroom share:     {_pct(error_1["missed_opportunity_positive_headroom_share"])}
Large missed-opportunity mass:      {error_1["large_missed_opportunity_mass"]}
```

Among the two preregistered primary alternatives, harmful override dominates
missed opportunity. The residual `uncaptured_opportunity_override` group is
reported separately and carries substantial regret; it is not silently
reclassified as either primary category.

## 6. Observability And Aliasing

```text
NN contradiction @1%:              {_pct(neighbors["contradiction_rate_1pct"])}
NN contradiction @3%:              {_pct(neighbors["contradiction_rate_3pct"])}
NN p90 relative cross-regret:       {_pct(neighbors["p90_relative_cross_regret"])}
Aliasing verdict:                   {neighbors["verdict"]}

F4 cross-fitted DeltaQ R²:          {_num(observability["aggregate_cross_fitted_r2"])}
F4 rank correlation:                {_num(observability["aggregate_rank_correlation"])}
F4 unexplained residual variance:   {_num(observability["unexplained_residual_variance"])}
Current observability:              {observability["current_observability"]}
F4 diagnostic decision regret:      {_num(f4["mean_evaluation_decision_regret"])}
F4 high-confidence precision:       {_pct(f4["high_confidence_override_precision"])}
```

The diagnostic per-action ridge and F0–F4 attribution are mechanisms only.
They do not define or authorize a replacement policy.

## 7. Final Questions

1. Predicted gain monotonicity: **{calibration["verdict"]}**.
2. High-confidence override advantage: **{coverage["selective_signal_verdict"]}**.
3. Oracle opportunity concentration: top 20% captures **{_pct(shares["0.20"]["positive_headroom_share"])}**.
4. Main failure contribution: **{error_1["dominant_primary_failure"]}**.
5. Observation aliasing: **{neighbors["verdict"]}**.
6. Current-feature explained variance: **{_num(observability["aggregate_cross_fitted_r2"])} R²**.
7. Next route: **{verdict["route"]}**.

## 8. Route Decision

```text
Selective signal:                   {coverage["selective_signal_verdict"]}
Material representation issue:      {verdict["material_representation_issue"]}
Representation bottleneck:          {verdict["representation_bottleneck"]}
Large missed-opportunity mass:      {verdict["large_missed_opportunity_mass"]}
Final route:                        {verdict["route"]}
Next direction:                     {verdict["next_direction"]}
```

Candidate missing observables remain hypotheses only. No feature was added
and no model was retrained.

## 9. Stop Boundary

No confirmation threshold selection, confirmation feature selection, new
simulator matrix, Phase 8, new feature, new selector, GNN, Transformer,
MCTS, dynamic search, RL, PPO, or GRPO was run.

## 10. Figures

{chr(10).join(f'- `{item["path"]}`' for item in figures)}

## 11. Evidence Index

| Artifact | SHA-256 |
| --- | --- |
{chr(10).join(f'| `{item["path"]}` | `{item["sha256"]}` |' for item in evidence)}
"""
    path = output / "PHASE7_7_OBSERVABILITY_SELECTIVE_OVERRIDE_AUDIT.md"
    path.write_text(report, encoding="utf-8")
    return {
        "audit_path": str(path),
        "audit_sha256": _sha256(path),
        "route": verdict["route"],
        "selective_signal": coverage["selective_signal_verdict"],
        "observation_aliasing": neighbors["verdict"],
        "f4_cross_fitted_r2": observability[
            "aggregate_cross_fitted_r2"
        ],
        "phase8_authorized": False,
        "stop_and_review": True,
    }
