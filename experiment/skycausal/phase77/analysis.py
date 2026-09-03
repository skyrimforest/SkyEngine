"""Artifact-only Phase 7.7 diagnosis over 180 development roots."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any, Mapping, Sequence

import numpy as np

from experiment.skycausal.phase7.integrity import atomic_json, semantic_value
from experiment.skycausal.phase76b.analysis import load_population_outcomes
from experiment.skycausal.phase76b.model_core import encode, predict_model
from experiment.skycausal.phase76b.modeling import _fit_fold_model
from experiment.skycausal.phase76b.protocol import (
    PHASE76B_DEFAULT_OUTPUT,
)
from experiment.skycausal.phase77.protocol import (
    PHASE77_BOOTSTRAP_SAMPLES,
    PHASE77_BOOTSTRAP_SEED,
    PHASE77_COVERAGES,
    PHASE77_DECILES,
    PHASE77_DEFAULT_OUTPUT,
    PHASE77_DIAGNOSTIC_RIDGE_ALPHA,
    PHASE77_HIGH_CONFIDENCE_COVERAGE,
    PHASE77_MATERIAL_OPPORTUNITY_FRACTIONS,
    PHASE77_NN_K,
    PHASE77_PRACTICAL_TIE_FRACTIONS,
    PHASE77_ROOT_COUNT,
    PHASE77_TOLERANCE,
    protocol_payload,
)
from experiment.skycausal.phase76b.protocol import PHASE76B_FEATURE_SETS
from experiment.skycausal.solver_recipe import canonical_hash


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _hashed(payload: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(payload))
    value["semantic_hash"] = canonical_hash(semantic_value(value))
    return value


def _bootstrap_mean(
    values: Sequence[float],
    *,
    label: str,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    seed = (
        int(
            canonical_hash(
                {
                    "base_seed": PHASE77_BOOTSTRAP_SEED,
                    "label": label,
                    "count": len(array),
                }
            )[:16],
            16,
        )
        % (2**63 - 1)
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        len(array),
        size=(PHASE77_BOOTSTRAP_SAMPLES, len(array)),
    )
    samples = array[indices].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std()),
        "bootstrap_95_ci": [float(low), float(high)],
        "bootstrap_samples": PHASE77_BOOTSTRAP_SAMPLES,
        "bootstrap_seed": seed,
    }


def _ranks(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    order = np.argsort(array, kind="mergesort")
    result = np.empty(len(array), dtype=float)
    start = 0
    while start < len(array):
        end = start + 1
        while end < len(array) and array[order[end]] == array[order[start]]:
            end += 1
        result[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return result


def _pearson(left: Sequence[float], right: Sequence[float]) -> float | None:
    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    if len(x) < 2 or x.std() <= 1e-12 or y.std() <= 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(left: Sequence[float], right: Sequence[float]) -> float | None:
    return _pearson(_ranks(left), _ranks(right))


def _flatten_root_features(
    root: Mapping[str, Any],
    *,
    feature_set: str,
) -> tuple[list[str], np.ndarray]:
    schema = _load_json(
        PHASE76B_DEFAULT_OUTPUT / "phase76b_feature_schema.json"
    )
    entries = schema["feature_ablation"][feature_set]
    features = root["features"]
    names = []
    values = []
    if "categorical.workload_family" in entries:
        families = sorted(
            {
                row["features"]["categorical"]["workload_family"]
                for row in _development_root_rows()
            }
        )
        for family in families:
            names.append(f"workload={family}")
            values.append(
                float(features["categorical"]["workload_family"] == family)
            )
    if "categorical.topology_family" in entries:
        families = sorted(
            {
                row["features"]["categorical"]["topology_family"]
                for row in _development_root_rows()
            }
        )
        for family in families:
            names.append(f"topology={family}")
            values.append(
                float(features["categorical"]["topology_family"] == family)
            )
    for group in entries:
        if group.startswith("categorical."):
            continue
        for name, value in sorted(features[group].items()):
            names.append(f"{group}.{name}")
            values.append(float(value))
    return names, np.asarray(values, dtype=float)


_ROOT_ROWS_CACHE: list[dict[str, Any]] | None = None


def _development_root_rows() -> list[dict[str, Any]]:
    global _ROOT_ROWS_CACHE
    if _ROOT_ROWS_CACHE is None:
        manifest = _load_json(
            PHASE76B_DEFAULT_OUTPUT / "phase76b_root_manifest.json"
        )
        _ROOT_ROWS_CACHE = sorted(
            (
                row
                for row in manifest["rows"]
                if row["population_split"] == "development"
            ),
            key=lambda row: int(row["context_index"]),
        )
    return _ROOT_ROWS_CACHE


def _verify_report(path: Path) -> dict[str, Any]:
    value = _load_json(path)
    observed = value.get("semantic_hash")
    if observed is None:
        return value
    unhashed = {
        key: deepcopy(item)
        for key, item in value.items()
        if key != "semantic_hash"
    }
    if canonical_hash(semantic_value(unhashed)) != observed:
        raise ValueError(f"source report semantic hash mismatch: {path}")
    return value


def _evaluation_action_table(
    evaluation: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for outcome in evaluation:
        grouped[str(outcome["context_id"])].append(outcome)
    result = {}
    for context_id, outcomes in grouped.items():
        costs: dict[str, list[float]] = defaultdict(list)
        statuses: dict[str, list[str]] = defaultdict(list)
        for outcome in outcomes:
            for action in outcome["action_outcomes"]:
                costs[action["action_id"]].append(
                    float(action["evaluation_cost"])
                )
                statuses[action["action_id"]].append(
                    str(action["terminal_status"])
                )
        result[context_id] = {
            action_id: {
                "mean_cost": mean(values),
                "future_costs": values,
                "terminal_count": sum(
                    item == "TERMINAL" for item in statuses[action_id]
                ),
            }
            for action_id, values in sorted(costs.items())
        }
    return result


def _oof_ridge_predictions(
    *,
    expected_q: Mapping[str, Any],
    root_by_id: Mapping[str, Mapping[str, Any]],
    action_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    result = {}
    for fold in range(5):
        predictions, artifact = _fit_fold_model(
            kind="ridge",
            config={"alpha": 0.0},
            feature_set="F4",
            fold=fold,
            expected_q=expected_q,
            root_by_id=root_by_id,
            action_ids=action_ids,
        )
        for context_id, selected_action in predictions.items():
            matrix = np.vstack(
                [
                    encode(
                        artifact["encoder"],
                        root_by_id[context_id],
                        action_id=action_id,
                    )
                    for action_id in action_ids
                ]
            )
            normalized = predict_model(artifact["model"], matrix)
            scores = (
                normalized * float(artifact["target_scale"])
                + float(artifact["target_center"])
            )
            by_action = {
                action_id: float(score)
                for action_id, score in zip(action_ids, scores)
            }
            ordered = sorted(
                action_ids,
                key=lambda action_id: (by_action[action_id], action_id),
            )
            if ordered[0] != selected_action:
                raise ValueError("OOF ridge action reconstruction drift")
            result[context_id] = {
                "fold": fold,
                "selected_action_id": selected_action,
                "predicted_delta_q": by_action,
                "top1_top2_margin": (
                    by_action[ordered[1]] - by_action[ordered[0]]
                ),
                "score_magnitude": max(
                    abs(value) for value in by_action.values()
                ),
            }
    if len(result) != PHASE77_ROOT_COUNT:
        raise ValueError("OOF ridge prediction count mismatch")
    return result


def _fold_training_distances(
    root_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, float]:
    names = None
    raw = {}
    for context_id, root in root_by_id.items():
        observed_names, vector = _flatten_root_features(
            root,
            feature_set="F4",
        )
        if names is None:
            names = observed_names
        elif names != observed_names:
            raise ValueError("root feature ordering drift")
        raw[context_id] = vector
    result = {}
    for fold in range(5):
        train_ids = sorted(
            context_id
            for context_id, root in root_by_id.items()
            if int(root["context_slot"]) != fold
        )
        validation_ids = sorted(
            context_id
            for context_id, root in root_by_id.items()
            if int(root["context_slot"]) == fold
        )
        train = np.vstack([raw[item] for item in train_ids])
        center = train.mean(axis=0)
        scale = train.std(axis=0)
        scale[scale < 1e-12] = 1.0
        train = (train - center) / scale
        for context_id in validation_ids:
            vector = (raw[context_id] - center) / scale
            distances = np.sqrt(
                np.mean((train - vector[None, :]) ** 2, axis=1)
            )
            result[context_id] = float(distances.min())
    return result


def build_root_diagnosis_table(
    source: Path = PHASE76B_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    source = Path(source)
    expected_q = _verify_report(source / "phase76b_expected_q_table.json")
    model_results = _verify_report(source / "phase76b_model_results.json")
    baseline_results = _verify_report(
        source / "phase76b_baseline_results.json"
    )
    selected_result = model_results["evaluation_results"]["ridge"]
    source_model_rows = {
        row["context_id"]: row for row in selected_result["rows"]
    }
    source_context_best_rows = {
        row["context_id"]: row
        for row in baseline_results["evaluation_results"][
            "context_best"
        ]["rows"]
    }
    roots = _development_root_rows()
    if len(roots) != PHASE77_ROOT_COUNT:
        raise ValueError("Phase 7.7 requires 180 development roots")
    root_by_id = {row["context_id"]: row for row in roots}
    development, evaluation = load_population_outcomes(
        source,
        population_split="development",
    )
    eval_by_context = _evaluation_action_table(evaluation)
    expected_by_context = {
        row["context_id"]: row for row in expected_q["rows"]
    }
    action_ids = sorted(
        item["action_id"] for item in expected_q["rows"][0]["actions"]
    )
    predictions = _oof_ridge_predictions(
        expected_q=expected_q,
        root_by_id=root_by_id,
        action_ids=action_ids,
    )
    training_distance = _fold_training_distances(root_by_id)
    rows = []
    for root in roots:
        context_id = root["context_id"]
        expected = expected_by_context[context_id]
        q_by_action = {
            item["action_id"]: float(item["mean_q"])
            for item in expected["actions"]
        }
        model_action = predictions[context_id]["selected_action_id"]
        context_best_action = source_context_best_rows[context_id][
            "policy_action_id"
        ]
        oracle_action = expected["expected_action_id"]
        if source_model_rows[context_id]["policy_action_id"] != model_action:
            raise ValueError(
                f"OOF ridge action mismatch with Phase 7.6B: {context_id}"
            )
        if (
            source_model_rows[context_id]["context_best_action_id"]
            != context_best_action
        ):
            raise ValueError(
                f"OOF Context-Best mismatch with model report: {context_id}"
            )
        eval_actions = eval_by_context[context_id]
        cb_cost = float(eval_actions[context_best_action]["mean_cost"])
        model_cost = float(eval_actions[model_action]["mean_cost"])
        oracle_cost = float(eval_actions[oracle_action]["mean_cost"])
        for observed, expected_cost, label in (
            (
                cb_cost,
                source_context_best_rows[context_id]["policy_cost"],
                "Context-Best",
            ),
            (
                model_cost,
                source_model_rows[context_id]["policy_cost"],
                "ridge",
            ),
            (
                oracle_cost,
                source_model_rows[context_id]["expected_oracle_cost"],
                "Expected-Q",
            ),
        ):
            if not math.isclose(
                observed,
                float(expected_cost),
                rel_tol=0.0,
                abs_tol=PHASE77_TOLERANCE,
            ):
                raise ValueError(
                    f"{label} K_eval cost mismatch: {context_id}"
                )
        predicted = predictions[context_id]["predicted_delta_q"]
        practical_sets = {
            f"{epsilon:.2f}": sorted(
                action_id
                for action_id, value in q_by_action.items()
                if value
                <= (1.0 + epsilon) * min(q_by_action.values())
                + PHASE77_TOLERANCE
            )
            for epsilon in PHASE77_PRACTICAL_TIE_FRACTIONS
        }
        realized_gain = cb_cost - model_cost
        oracle_headroom = cb_cost - oracle_cost
        rows.append(
            {
                "root_id": context_id,
                "context_index": int(root["context_index"]),
                "context_slot": int(root["context_slot"]),
                "fold": int(root["context_slot"]),
                "workload_family": root["workload_family"],
                "topology_family": root["topology_family"],
                "context_best_action": context_best_action,
                "model_action": model_action,
                "expected_q_action": oracle_action,
                "context_best_eval_cost": cb_cost,
                "model_eval_cost": model_cost,
                "expected_q_eval_cost": oracle_cost,
                "predicted_context_best_cost": predicted[
                    context_best_action
                ],
                "predicted_model_cost": predicted[model_action],
                "predicted_action_costs": predicted,
                "predicted_override_gain": (
                    predicted[context_best_action]
                    - predicted[model_action]
                ),
                "realized_override_gain": realized_gain,
                "relative_realized_override_gain": (
                    realized_gain / cb_cost if cb_cost > 0 else 0.0
                ),
                "oracle_headroom": oracle_headroom,
                "relative_oracle_headroom": (
                    oracle_headroom / cb_cost if cb_cost > 0 else 0.0
                ),
                "model_regret": model_cost - oracle_cost,
                "context_best_regret": cb_cost - oracle_cost,
                "model_overrode_context_best": (
                    model_action != context_best_action
                ),
                "oracle_prefers_override": (
                    oracle_action != context_best_action
                ),
                "practical_tie_1pct": (
                    len(practical_sets["0.01"]) > 1
                ),
                "practical_tie_3pct": (
                    len(practical_sets["0.03"]) > 1
                ),
                "practical_optimal_action_ids": practical_sets,
                "expected_q_action_costs": q_by_action,
                "top1_top2_predicted_margin": predictions[context_id][
                    "top1_top2_margin"
                ],
                "ridge_score_magnitude": predictions[context_id][
                    "score_magnitude"
                ],
                "distance_to_training_distribution": training_distance[
                    context_id
                ],
                "prediction_variance": None,
                "feature_vector": deepcopy(root["features"]),
            }
        )
    rows.sort(key=lambda item: int(item["context_index"]))
    input_files = [
        source / "phase76b_protocol.json",
        source / "phase76b_root_manifest.json",
        source / "phase76b_expected_q_table.json",
        source / "phase76b_cv_results.json",
        source / "phase76b_baseline_results.json",
        source / "phase76b_model_results.json",
        source / "phase76b_frozen_selector.json",
    ]
    development_outcome_hash = canonical_hash(
        {
            "kdev": sorted(
                outcome["semantic_hash"] for outcome in development
            ),
            "keval": sorted(
                outcome["semantic_hash"] for outcome in evaluation
            ),
        }
    )
    return _hashed(
        {
            "schema_version": "skycausal.phase77-root-diagnosis.v1",
            "protocol_fingerprint": protocol_payload()[
                "protocol_fingerprint"
            ],
            "source_population": "Phase 7.6B development only",
            "root_count": len(rows),
            "confirmation_outcomes_read": False,
            "prediction_mode": "five-fold OOF ridge reconstruction",
            "predicted_cost_semantics": protocol_payload()[
                "model_contract"
            ]["predicted_cost_semantics"],
            "source_file_sha256": {
                path.name: _sha256(path) for path in input_files
            },
            "development_outcome_semantic_hash": (
                development_outcome_hash
            ),
            "rows": rows,
        }
    )


def gain_calibration(table: Mapping[str, Any]) -> dict[str, Any]:
    ordered = sorted(
        table["rows"],
        key=lambda row: (
            float(row["predicted_override_gain"]),
            row["root_id"],
        ),
    )
    chunks = np.array_split(np.arange(len(ordered)), PHASE77_DECILES)
    deciles = []
    for index, indices in enumerate(chunks, start=1):
        rows = [ordered[int(item)] for item in indices]
        realized = [
            float(item["relative_realized_override_gain"])
            for item in rows
        ]
        deciles.append(
            {
                "decile": index,
                "root_count": len(rows),
                "mean_predicted_gain": mean(
                    float(item["predicted_override_gain"])
                    for item in rows
                ),
                "mean_realized_gain": mean(realized),
                "median_realized_gain": median(realized),
                "positive_realized_gain_rate": (
                    sum(item > PHASE77_TOLERANCE for item in realized)
                    / len(realized)
                ),
                "negative_realized_gain_rate": (
                    sum(item < -PHASE77_TOLERANCE for item in realized)
                    / len(realized)
                ),
                "mean_oracle_headroom": mean(
                    float(item["relative_oracle_headroom"])
                    for item in rows
                ),
            }
        )
    decile_correlation = _spearman(
        [item["decile"] for item in deciles],
        [item["mean_realized_gain"] for item in deciles],
    )
    checks = {
        "decile_mean_spearman_at_least_0_50": (
            decile_correlation is not None
            and decile_correlation >= 0.50
        ),
        "top_three_mean_exceeds_bottom_three": (
            mean(item["mean_realized_gain"] for item in deciles[-3:])
            > mean(item["mean_realized_gain"] for item in deciles[:3])
        ),
        "top_decile_positive_rate_exceeds_bottom_decile": (
            deciles[-1]["positive_realized_gain_rate"]
            > deciles[0]["positive_realized_gain_rate"]
        ),
    }
    return _hashed(
        {
            "schema_version": "skycausal.phase77-gain-calibration.v1",
            "root_count": len(ordered),
            "decile_count": len(deciles),
            "root_level_spearman": _spearman(
                [
                    float(item["predicted_override_gain"])
                    for item in ordered
                ],
                [
                    float(item["relative_realized_override_gain"])
                    for item in ordered
                ],
            ),
            "decile_mean_spearman": decile_correlation,
            "checks": checks,
            "verdict": (
                "GAIN_CALIBRATION=POSITIVE"
                if all(checks.values())
                else "GAIN_CALIBRATION=WEAK"
            ),
            "deciles": deciles,
        }
    )


def _coverage_threshold(
    training_rows: Sequence[Mapping[str, Any]],
    coverage: float,
) -> float:
    if coverage >= 1.0:
        return -math.inf
    if coverage <= 0.0:
        return math.inf
    values = np.asarray(
        [float(item["predicted_override_gain"]) for item in training_rows],
        dtype=float,
    )
    return float(np.quantile(values, 1.0 - coverage, method="higher"))


def coverage_gain_analysis(table: Mapping[str, Any]) -> dict[str, Any]:
    all_rows = list(table["rows"])
    denominator = (
        mean(float(item["context_best_eval_cost"]) for item in all_rows)
        - mean(float(item["expected_q_eval_cost"]) for item in all_rows)
    )
    results = []
    for coverage in PHASE77_COVERAGES:
        policy_rows = []
        fold_thresholds = {}
        for fold in range(5):
            training = [
                item for item in all_rows if int(item["fold"]) != fold
            ]
            validation = [
                item for item in all_rows if int(item["fold"]) == fold
            ]
            threshold = _coverage_threshold(training, coverage)
            displayed_threshold = (
                threshold if math.isfinite(threshold) else None
            )
            fold_thresholds[str(fold)] = displayed_threshold
            for row in validation:
                use_model = (
                    coverage >= 1.0
                    or (
                        coverage > 0.0
                        and float(row["predicted_override_gain"])
                        >= threshold
                    )
                )
                action = (
                    row["model_action"]
                    if use_model
                    else row["context_best_action"]
                )
                if action == row["model_action"]:
                    policy_cost = float(row["model_eval_cost"])
                else:
                    policy_cost = float(row["context_best_eval_cost"])
                cb_cost = float(row["context_best_eval_cost"])
                difference = policy_cost - cb_cost
                policy_rows.append(
                    {
                        "root_id": row["root_id"],
                        "fold": int(row["fold"]),
                        "threshold": displayed_threshold,
                        "model_selected_by_gate": use_model,
                        "policy_action": action,
                        "policy_overrode_context_best": (
                            action != row["context_best_action"]
                        ),
                        "difference_policy_minus_context_best": difference,
                        "relative_gain": (
                            -difference / cb_cost if cb_cost > 0 else 0.0
                        ),
                        "decision_regret": (
                            policy_cost
                            - float(row["expected_q_eval_cost"])
                        ),
                    }
                )
        policy_rows.sort(key=lambda item: item["root_id"])
        gains = [float(item["relative_gain"]) for item in policy_rows]
        differences = [
            float(item["difference_policy_minus_context_best"])
            for item in policy_rows
        ]
        overrides = [
            item
            for item in policy_rows
            if item["policy_overrode_context_best"]
        ]
        harmful = [
            item
            for item in overrides
            if float(item["difference_policy_minus_context_best"])
            > PHASE77_TOLERANCE
        ]
        better = sum(item < -PHASE77_TOLERANCE for item in differences)
        worse = sum(item > PHASE77_TOLERANCE for item in differences)
        aggregate_gain = -mean(differences)
        results.append(
            {
                "target_coverage": coverage,
                "actual_model_gate_rate": (
                    sum(
                        item["model_selected_by_gate"]
                        for item in policy_rows
                    )
                    / len(policy_rows)
                ),
                "actual_override_rate": len(overrides) / len(policy_rows),
                "fold_thresholds": fold_thresholds,
                "mean_relative_gain": mean(gains),
                "median_relative_gain": median(gains),
                "relative_gain_bootstrap": _bootstrap_mean(
                    gains,
                    label=f"coverage:{coverage:.2f}",
                ),
                "better_count": better,
                "tie_count": len(policy_rows) - better - worse,
                "worse_count": worse,
                "negative_override_count": len(harmful),
                "harmful_override_rate_per_root": (
                    len(harmful) / len(policy_rows)
                ),
                "harmful_override_rate_per_override": (
                    len(harmful) / len(overrides) if overrides else 0.0
                ),
                "mean_decision_regret": mean(
                    float(item["decision_regret"]) for item in policy_rows
                ),
                "headroom_capture": (
                    aggregate_gain / denominator
                    if denominator > PHASE77_TOLERANCE
                    else None
                ),
                "rows": policy_rows,
            }
        )
    full = next(
        item for item in results if item["target_coverage"] == 1.0
    )
    qualifying = [
        item
        for item in results
        if 0.0 < item["target_coverage"] <= 0.50
        and item["mean_relative_gain"]
        >= full["mean_relative_gain"] + 0.005
        and item["harmful_override_rate_per_root"]
        < full["harmful_override_rate_per_root"]
    ]
    best = max(
        (
            item
            for item in results
            if item["target_coverage"] <= 0.50
        ),
        key=lambda item: (
            item["mean_relative_gain"],
            -item["target_coverage"],
        ),
    )
    return _hashed(
        {
            "schema_version": "skycausal.phase77-coverage-gain.v1",
            "threshold_selection": (
                "cross-fitted training-fold predicted-gain quantiles"
            ),
            "outcome_used_for_threshold_selection": False,
            "root_count": len(all_rows),
            "selective_signal": bool(qualifying),
            "selective_signal_verdict": (
                "SELECTIVE_SIGNAL=GO"
                if qualifying
                else "SELECTIVE_SIGNAL=NO-GO"
            ),
            "qualifying_coverages": [
                item["target_coverage"] for item in qualifying
            ],
            "best_coverage_at_or_below_50pct": (
                best["target_coverage"]
            ),
            "results": results,
        }
    )


def opportunity_concentration(table: Mapping[str, Any]) -> dict[str, Any]:
    rows = sorted(
        table["rows"],
        key=lambda item: (
            -max(0.0, float(item["oracle_headroom"])),
            item["root_id"],
        ),
    )
    positive = np.asarray(
        [max(0.0, float(item["oracle_headroom"])) for item in rows],
        dtype=float,
    )
    total = float(positive.sum())
    cumulative = np.cumsum(positive)
    curve = [
        {
            "root_fraction": (index + 1) / len(rows),
            "cumulative_positive_headroom_share": (
                float(cumulative[index] / total) if total > 0 else None
            ),
        }
        for index in range(len(rows))
    ]
    shares = {}
    for fraction in (0.05, 0.10, 0.20, 0.30, 0.50):
        count = max(1, int(math.ceil(fraction * len(rows))))
        shares[f"{fraction:.2f}"] = {
            "root_count": count,
            "positive_headroom_share": (
                float(positive[:count].sum() / total)
                if total > 0
                else None
            ),
        }
    ascending = np.sort(positive)
    if total > 0:
        index = np.arange(1, len(ascending) + 1, dtype=float)
        gini = float(
            (
                2.0 * np.sum(index * ascending)
                / (len(ascending) * total)
            )
            - (len(ascending) + 1.0) / len(ascending)
        )
    else:
        gini = None
    return _hashed(
        {
            "schema_version": (
                "skycausal.phase77-opportunity-concentration.v1"
            ),
            "root_count": len(rows),
            "positive_oracle_headroom_total": total,
            "positive_headroom_root_count": int(
                np.sum(positive > PHASE77_TOLERANCE)
            ),
            "concentration_shares": shares,
            "gini_style_concentration": gini,
            "curve": curve,
        }
    )


def override_error_decomposition(
    table: Mapping[str, Any],
) -> dict[str, Any]:
    reports = {}
    for threshold in PHASE77_MATERIAL_OPPORTUNITY_FRACTIONS:
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in table["rows"]:
            opportunity = (
                float(row["relative_oracle_headroom"]) >= threshold
            )
            override = bool(row["model_overrode_context_best"])
            realized = float(row["realized_override_gain"])
            if not opportunity and not override:
                group = "safe_keep"
            elif (
                opportunity
                and override
                and realized > PHASE77_TOLERANCE
            ):
                group = "captured_opportunity"
            elif opportunity and not override:
                group = "missed_opportunity"
            elif (
                not opportunity
                and override
                and realized < -PHASE77_TOLERANCE
            ):
                group = "harmful_override"
            elif opportunity and override:
                group = "uncaptured_opportunity_override"
            else:
                group = "benign_nonopportunity_override"
            grouped[group].append(row)
        required = (
            "safe_keep",
            "captured_opportunity",
            "missed_opportunity",
            "harmful_override",
            "uncaptured_opportunity_override",
            "benign_nonopportunity_override",
        )
        summaries = {}
        for group in required:
            rows = grouped[group]
            summaries[group] = {
                "count": len(rows),
                "rate": len(rows) / len(table["rows"]),
                "mean_model_minus_context_best_cost": (
                    mean(
                        float(item["model_eval_cost"])
                        - float(item["context_best_eval_cost"])
                        for item in rows
                    )
                    if rows
                    else 0.0
                ),
                "total_override_cost_contribution": sum(
                    float(item["model_eval_cost"])
                    - float(item["context_best_eval_cost"])
                    for item in rows
                ),
                "mean_model_regret": (
                    mean(float(item["model_regret"]) for item in rows)
                    if rows
                    else 0.0
                ),
                "total_regret_contribution": sum(
                    float(item["model_regret"]) for item in rows
                ),
                "positive_oracle_headroom": sum(
                    max(0.0, float(item["oracle_headroom"]))
                    for item in rows
                ),
            }
        positive_oracle_total = sum(
            max(0.0, float(item["oracle_headroom"]))
            for item in table["rows"]
        )
        missed = summaries["missed_opportunity"]
        missed_share = (
            missed["positive_oracle_headroom"] / positive_oracle_total
            if positive_oracle_total > 0
            else None
        )
        reports[f"{threshold:.2f}"] = {
            "material_opportunity_fraction": threshold,
            "groups": summaries,
            "arithmetic_closure_count": sum(
                item["count"] for item in summaries.values()
            ),
            "missed_opportunity_positive_headroom_share": missed_share,
            "large_missed_opportunity_mass": (
                missed_share is not None and missed_share >= 0.30
            ),
            "dominant_primary_failure": (
                "missed_opportunity"
                if summaries["missed_opportunity"][
                    "total_regret_contribution"
                ]
                >= summaries["harmful_override"][
                    "total_regret_contribution"
                ]
                else "harmful_override"
            ),
        }
    return _hashed(
        {
            "schema_version": (
                "skycausal.phase77-override-error-decomposition.v1"
            ),
            "root_count": len(table["rows"]),
            "note": (
                "Two residual groups are retained so the four required "
                "definitions do not silently discard roots."
            ),
            "thresholds": reports,
        }
    )


def confidence_analysis(table: Mapping[str, Any]) -> dict[str, Any]:
    metrics = {
        "predicted_override_gain": [
            float(item["predicted_override_gain"])
            for item in table["rows"]
        ],
        "top1_top2_predicted_margin": [
            float(item["top1_top2_predicted_margin"])
            for item in table["rows"]
        ],
        "distance_to_training_distribution": [
            float(item["distance_to_training_distribution"])
            for item in table["rows"]
        ],
        "ridge_score_magnitude": [
            float(item["ridge_score_magnitude"])
            for item in table["rows"]
        ],
    }
    realized = [
        float(item["relative_realized_override_gain"])
        for item in table["rows"]
    ]
    regret = [float(item["model_regret"]) for item in table["rows"]]
    harmful = [
        float(
            item["model_overrode_context_best"]
            and float(item["realized_override_gain"])
            < -PHASE77_TOLERANCE
        )
        for item in table["rows"]
    ]
    reports = {}
    for name, values in metrics.items():
        reports[name] = {
            "spearman_with_realized_gain": _spearman(values, realized),
            "spearman_with_decision_regret": _spearman(values, regret),
            "spearman_with_harmful_override": _spearman(
                values,
                harmful,
            ),
        }
    return _hashed(
        {
            "schema_version": "skycausal.phase77-confidence-analysis.v1",
            "root_count": len(table["rows"]),
            "prediction_variance_available": False,
            "metrics": reports,
        }
    )


def nearest_neighbor_analysis(
    table: Mapping[str, Any],
) -> dict[str, Any]:
    rows = list(table["rows"])
    names = None
    vectors = []
    for row in rows:
        observed_names, vector = _flatten_root_features(
            {
                "features": row["feature_vector"],
            },
            feature_set="F4",
        )
        if names is None:
            names = observed_names
        elif names != observed_names:
            raise ValueError("nearest-neighbor feature ordering drift")
        vectors.append(vector)
    matrix = np.vstack(vectors)
    center = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale < 1e-12] = 1.0
    matrix = (matrix - center) / scale
    distances = np.sqrt(
        np.mean(
            (matrix[:, None, :] - matrix[None, :, :]) ** 2,
            axis=2,
        )
    )
    np.fill_diagonal(distances, np.inf)
    pair_rows = []
    contradiction_counts = {"0.01": 0, "0.03": 0}
    cross_regrets = []
    relative_cross_regrets = []
    for anchor_index, anchor in enumerate(rows):
        neighbor_indices = np.argsort(
            distances[anchor_index],
            kind="mergesort",
        )[:PHASE77_NN_K]
        anchor_q = anchor["expected_q_action_costs"]
        anchor_best = min(anchor_q.values())
        for neighbor_index in neighbor_indices:
            neighbor = rows[int(neighbor_index)]
            neighbor_q = neighbor["expected_q_action_costs"]
            neighbor_best = min(neighbor_q.values())
            neighbor_action = neighbor["expected_q_action"]
            anchor_action = anchor["expected_q_action"]
            cross_regret = (
                float(anchor_q[neighbor_action]) - float(anchor_best)
            )
            reverse_cross_regret = (
                float(neighbor_q[anchor_action])
                - float(neighbor_best)
            )
            contradictions = {}
            for epsilon in PHASE77_PRACTICAL_TIE_FRACTIONS:
                key = f"{epsilon:.2f}"
                contradiction = (
                    neighbor_action
                    not in anchor["practical_optimal_action_ids"][key]
                    and anchor_action
                    not in neighbor["practical_optimal_action_ids"][key]
                )
                contradictions[key] = contradiction
                contradiction_counts[key] += contradiction
            cross_regrets.append(cross_regret)
            relative_cross_regrets.append(
                cross_regret / anchor_best if anchor_best > 0 else 0.0
            )
            pair_rows.append(
                {
                    "anchor_root_id": anchor["root_id"],
                    "neighbor_root_id": neighbor["root_id"],
                    "feature_distance": float(
                        distances[anchor_index, neighbor_index]
                    ),
                    "anchor_action": anchor_action,
                    "neighbor_action": neighbor_action,
                    "cross_policy_regret": cross_regret,
                    "relative_cross_policy_regret": (
                        cross_regret / anchor_best
                        if anchor_best > 0
                        else 0.0
                    ),
                    "reverse_cross_policy_regret": reverse_cross_regret,
                    "contradiction": contradictions,
                }
            )
    pair_count = len(pair_rows)
    rate_1pct = contradiction_counts["0.01"] / pair_count
    p90_relative = float(np.quantile(relative_cross_regrets, 0.90))
    material_checks = {
        "contradiction_rate_at_1pct_at_least_20pct": (
            rate_1pct >= 0.20
        ),
        "p90_relative_cross_regret_at_least_1pct": (
            p90_relative >= 0.01
        ),
    }
    strong_checks = {
        "contradiction_rate_at_1pct_at_least_30pct": (
            rate_1pct >= 0.30
        ),
        "p90_relative_cross_regret_at_least_3pct": (
            p90_relative >= 0.03
        ),
    }
    return _hashed(
        {
            "schema_version": (
                "skycausal.phase77-nearest-neighbor-analysis.v1"
            ),
            "root_count": len(rows),
            "neighbors_per_root": PHASE77_NN_K,
            "directed_pair_count": pair_count,
            "feature_count": len(names),
            "distance": "RMS standardized Euclidean",
            "contradiction_rate_1pct": rate_1pct,
            "contradiction_rate_3pct": (
                contradiction_counts["0.03"] / pair_count
            ),
            "mean_cross_regret": mean(cross_regrets),
            "p90_cross_regret": float(np.quantile(cross_regrets, 0.90)),
            "p95_cross_regret": float(np.quantile(cross_regrets, 0.95)),
            "mean_relative_cross_regret": mean(relative_cross_regrets),
            "p90_relative_cross_regret": p90_relative,
            "p95_relative_cross_regret": float(
                np.quantile(relative_cross_regrets, 0.95)
            ),
            "material_aliasing_checks": material_checks,
            "material_aliasing": all(material_checks.values()),
            "strong_aliasing_checks": strong_checks,
            "strong_aliasing": all(strong_checks.values()),
            "verdict": (
                "OBSERVATION_ALIASING=STRONG"
                if all(strong_checks.values())
                else (
                    "OBSERVATION_ALIASING=MATERIAL"
                    if all(material_checks.values())
                    else "OBSERVATION_ALIASING=WEAK"
                )
            ),
            "pairs": pair_rows,
        }
    )


def _fit_ridge_prediction(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    center = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    train = (train_x - center) / scale
    validation = (validation_x - center) / scale
    design = np.column_stack([np.ones(len(train)), train])
    validation_design = np.column_stack(
        [np.ones(len(validation)), validation]
    )
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    weights = (
        np.linalg.pinv(design.T @ design + penalty)
        @ design.T
        @ train_y
    )
    return validation_design @ weights


def _feature_group_predictions(
    table: Mapping[str, Any],
    *,
    feature_set: str,
) -> dict[str, Any]:
    rows = list(table["rows"])
    action_ids = sorted(rows[0]["expected_q_action_costs"])
    names = None
    vectors = []
    for row in rows:
        observed_names, vector = _flatten_root_features(
            {"features": row["feature_vector"]},
            feature_set=feature_set,
        )
        if names is None:
            names = observed_names
        elif names != observed_names:
            raise ValueError("feature-group ordering drift")
        vectors.append(vector)
    matrix = np.vstack(vectors)
    targets = np.asarray(
        [
            [
                float(row["expected_q_action_costs"][action_id])
                - float(
                    row["expected_q_action_costs"][
                        row["context_best_action"]
                    ]
                )
                for action_id in action_ids
            ]
            for row in rows
        ],
        dtype=float,
    )
    predictions = np.empty_like(targets)
    for fold in range(5):
        train_indices = np.asarray(
            [
                index
                for index, row in enumerate(rows)
                if int(row["fold"]) != fold
            ],
            dtype=int,
        )
        validation_indices = np.asarray(
            [
                index
                for index, row in enumerate(rows)
                if int(row["fold"]) == fold
            ],
            dtype=int,
        )
        for action_index in range(len(action_ids)):
            predictions[validation_indices, action_index] = (
                _fit_ridge_prediction(
                    matrix[train_indices],
                    targets[train_indices, action_index],
                    matrix[validation_indices],
                    alpha=PHASE77_DIAGNOSTIC_RIDGE_ALPHA,
                )
            )
    per_action = {}
    for action_index, action_id in enumerate(action_ids):
        truth = targets[:, action_index]
        predicted = predictions[:, action_index]
        variance = float(np.var(truth))
        residual = float(np.mean((truth - predicted) ** 2))
        r2 = (
            1.0
            - float(np.sum((truth - predicted) ** 2))
            / float(np.sum((truth - truth.mean()) ** 2))
            if variance > 1e-12
            else None
        )
        per_action[action_id] = {
            "between_root_delta_q_variance": variance,
            "cross_fitted_r2": r2,
            "rank_correlation": _spearman(truth, predicted),
            "unexplained_residual_variance": residual,
        }
    flattened_truth = targets.ravel()
    flattened_predictions = predictions.ravel()
    aggregate_variance = float(np.var(flattened_truth))
    aggregate_r2 = (
        1.0
        - float(
            np.sum(
                (flattened_truth - flattened_predictions) ** 2
            )
        )
        / float(
            np.sum(
                (flattened_truth - flattened_truth.mean()) ** 2
            )
        )
        if aggregate_variance > 1e-12
        else None
    )
    selected_indices = np.argmin(predictions, axis=1)
    selected_actions = [
        action_ids[int(index)] for index in selected_indices
    ]
    expected_regret = []
    evaluation_regret = []
    predicted_gains = []
    realized_gains = []
    for row_index, (row, action_id) in enumerate(
        zip(rows, selected_actions)
    ):
        q = row["expected_q_action_costs"]
        expected_regret.append(
            float(q[action_id]) - min(float(item) for item in q.values())
        )
        policy_eval = (
            float(row["model_eval_cost"])
            if action_id == row["model_action"]
            else (
                float(row["context_best_eval_cost"])
                if action_id == row["context_best_action"]
                else None
            )
        )
        if policy_eval is None:
            # The unified table stores only three policy costs; recover the
            # diagnostic action's K_eval cost from its existing outcome table
            # in the caller and attach it before this function.
            policy_eval = float(row["evaluation_action_costs"][action_id])
        evaluation_regret.append(
            policy_eval - float(row["expected_q_eval_cost"])
        )
        cb_index = action_ids.index(row["context_best_action"])
        predicted_gains.append(
            float(
                predictions[row_index, cb_index]
                - predictions[row_index, selected_indices[row_index]]
            )
        )
        realized_gains.append(
            float(row["context_best_eval_cost"]) - policy_eval
        )
    high_confidence = []
    for fold in range(5):
        train_indices = [
            index
            for index, row in enumerate(rows)
            if int(row["fold"]) != fold
        ]
        validation_indices = [
            index
            for index, row in enumerate(rows)
            if int(row["fold"]) == fold
        ]
        threshold = float(
            np.quantile(
                [predicted_gains[index] for index in train_indices],
                1.0 - PHASE77_HIGH_CONFIDENCE_COVERAGE,
                method="higher",
            )
        )
        high_confidence.extend(
            index
            for index in validation_indices
            if predicted_gains[index] >= threshold
            and selected_actions[index]
            != rows[index]["context_best_action"]
        )
    high_confidence_positive = sum(
        realized_gains[index] > PHASE77_TOLERANCE
        for index in high_confidence
    )
    return {
        "feature_set": feature_set,
        "feature_count": len(names),
        "per_action": per_action,
        "aggregate_between_root_delta_q_variance": aggregate_variance,
        "aggregate_cross_fitted_r2": aggregate_r2,
        "aggregate_rank_correlation": _spearman(
            flattened_truth,
            flattened_predictions,
        ),
        "aggregate_unexplained_residual_variance": float(
            np.mean(
                (flattened_truth - flattened_predictions) ** 2
            )
        ),
        "mean_expected_q_decision_regret": mean(expected_regret),
        "mean_evaluation_decision_regret": mean(evaluation_regret),
        "high_confidence_override_count": len(high_confidence),
        "high_confidence_override_precision": (
            high_confidence_positive / len(high_confidence)
            if high_confidence
            else None
        ),
        "selected_action_frequency": dict(
            sorted(Counter(selected_actions).items())
        ),
    }


def observability_and_feature_groups(
    table: Mapping[str, Any],
    *,
    evaluation_action_costs: Mapping[str, Mapping[str, float]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    working = deepcopy(dict(table))
    for row in working["rows"]:
        row["evaluation_action_costs"] = dict(
            evaluation_action_costs[row["root_id"]]
        )
    groups = {
        feature_set: _feature_group_predictions(
            working,
            feature_set=feature_set,
        )
        for feature_set in PHASE76B_FEATURE_SETS
    }
    f4 = groups["F4"]
    observability = _hashed(
        {
            "schema_version": (
                "skycausal.phase77-observability-analysis.v1"
            ),
            "diagnostic_only": True,
            "new_policy_claim_authorized": False,
            "feature_set": "F4",
            "ridge_alpha": PHASE77_DIAGNOSTIC_RIDGE_ALPHA,
            "aggregate_cross_fitted_r2": f4[
                "aggregate_cross_fitted_r2"
            ],
            "aggregate_rank_correlation": f4[
                "aggregate_rank_correlation"
            ],
            "total_between_root_delta_q_variance": f4[
                "aggregate_between_root_delta_q_variance"
            ],
            "unexplained_residual_variance": f4[
                "aggregate_unexplained_residual_variance"
            ],
            "per_action": f4["per_action"],
            "current_observability": (
                "WEAK"
                if f4["aggregate_cross_fitted_r2"] is None
                or f4["aggregate_cross_fitted_r2"] < 0.20
                else "PARTIALLY_EXPLAINABLE"
            ),
        }
    )
    feature_groups = _hashed(
        {
            "schema_version": (
                "skycausal.phase77-feature-group-analysis.v1"
            ),
            "diagnostic_only": True,
            "ridge_alpha": PHASE77_DIAGNOSTIC_RIDGE_ALPHA,
            "high_confidence_coverage": (
                PHASE77_HIGH_CONFIDENCE_COVERAGE
            ),
            "feature_sets": groups,
        }
    )
    return observability, feature_groups


def route_verdict(
    *,
    calibration: Mapping[str, Any],
    coverage: Mapping[str, Any],
    errors: Mapping[str, Any],
    neighbors: Mapping[str, Any],
    observability: Mapping[str, Any],
) -> dict[str, Any]:
    selective = bool(coverage["selective_signal"])
    f4_r2 = observability["aggregate_cross_fitted_r2"]
    low_r2 = f4_r2 is None or f4_r2 < 0.20
    material_representation = bool(
        neighbors["material_aliasing"] or low_r2
    )
    representation_bottleneck = bool(
        neighbors["strong_aliasing"] and low_r2
    )
    missed = errors["thresholds"]["0.01"]
    large_missed = bool(missed["large_missed_opportunity_mass"])
    if selective and material_representation and large_missed:
        route = "77-C_BOTH"
        next_direction = (
            "1. conservative selective policy; "
            "2. separately preregister representation enrichment"
        )
    elif selective:
        route = "77-A_SELECTIVE_OVERRIDE"
        next_direction = (
            "preregister Context-Best plus confidence-gated root override"
        )
    elif representation_bottleneck:
        route = "77-B_REPRESENTATION_BOTTLENECK"
        next_direction = (
            "preregister richer deployable root observables; "
            "do not increase model complexity first"
        )
    else:
        route = "77-D_EXPLOITATION_NOT_WORTHWHILE"
        next_direction = "stop root-selector algorithm development"
    return _hashed(
        {
            "schema_version": "skycausal.phase77-route-verdict.v1",
            "gain_calibration": calibration["verdict"],
            "selective_override_signal": (
                coverage["selective_signal_verdict"]
            ),
            "material_representation_issue": material_representation,
            "representation_bottleneck": representation_bottleneck,
            "large_missed_opportunity_mass": large_missed,
            "observation_aliasing": neighbors["verdict"],
            "f4_cross_fitted_r2": f4_r2,
            "route": route,
            "next_direction": next_direction,
            "candidate_missing_observables": {
                "status": "hypotheses_only_not_tested",
                "candidates": [
                    "job_level_load_profile",
                    "origin_destination_transport_matrix",
                    "machine_compatibility_structure",
                ],
            },
            "new_preregistration_required": True,
            "phase8_authorized": False,
            "stop_and_review": True,
        }
    )


def run_analysis(
    output: Path = PHASE77_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    protocol = protocol_payload()
    protocol_path = output / "phase77_protocol.json"
    if protocol_path.exists():
        existing = _load_json(protocol_path)
        if existing != protocol:
            raise ValueError("Phase 7.7 protocol drift after freeze")
    else:
        atomic_json(protocol_path, protocol)
    table = build_root_diagnosis_table()
    calibration = gain_calibration(table)
    coverage = coverage_gain_analysis(table)
    concentration = opportunity_concentration(table)
    errors = override_error_decomposition(table)
    confidence = confidence_analysis(table)
    neighbors = nearest_neighbor_analysis(table)
    _development, evaluation = load_population_outcomes(
        PHASE76B_DEFAULT_OUTPUT,
        population_split="development",
    )
    evaluation_table = _evaluation_action_table(evaluation)
    evaluation_action_costs = {
        context_id: {
            action_id: float(value["mean_cost"])
            for action_id, value in actions.items()
        }
        for context_id, actions in evaluation_table.items()
    }
    observability, feature_groups = observability_and_feature_groups(
        table,
        evaluation_action_costs=evaluation_action_costs,
    )
    verdict = route_verdict(
        calibration=calibration,
        coverage=coverage,
        errors=errors,
        neighbors=neighbors,
        observability=observability,
    )
    artifacts = {
        "phase77_root_diagnosis_table.json": table,
        "phase77_gain_calibration.json": calibration,
        "phase77_coverage_gain.json": coverage,
        "phase77_opportunity_concentration.json": concentration,
        "phase77_override_error_decomposition.json": errors,
        "phase77_confidence_analysis.json": confidence,
        "phase77_nearest_neighbor_analysis.json": neighbors,
        "phase77_observability_analysis.json": observability,
        "phase77_feature_group_analysis.json": feature_groups,
        "phase77_route_verdict.json": verdict,
    }
    for name, payload in artifacts.items():
        atomic_json(output / name, payload)
    return {
        "protocol_fingerprint": protocol["protocol_fingerprint"],
        "root_count": table["root_count"],
        "gain_calibration": calibration["verdict"],
        "selective_signal": coverage["selective_signal_verdict"],
        "observation_aliasing": neighbors["verdict"],
        "f4_cross_fitted_r2": observability[
            "aggregate_cross_fitted_r2"
        ],
        "route": verdict["route"],
        "phase8_authorized": False,
        "stop_and_review": True,
    }
