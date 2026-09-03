"""Deterministic NumPy tabular models used by Phase 7.6B."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping, Sequence

import numpy as np

from experiment.skycausal.phase76b.features import feature_schema_payload
from experiment.skycausal.phase76b.protocol import (
    TOPOLOGY_FAMILIES,
    WORKLOAD_FAMILIES,
)
from experiment.skycausal.solver_recipe import canonical_hash


def _selected_groups(feature_set: str) -> list[str]:
    entries = feature_schema_payload()["feature_ablation"][feature_set]
    return [
        item for item in entries if not item.startswith("categorical.")
    ]


def raw_feature_vector(
    root_row: Mapping[str, Any],
    *,
    action_id: str,
    action_ids: Sequence[str],
    feature_set: str,
) -> tuple[list[str], np.ndarray]:
    features = root_row["features"]
    names = []
    values = []
    entries = feature_schema_payload()["feature_ablation"][feature_set]
    if "categorical.workload_family" in entries:
        for family in WORKLOAD_FAMILIES:
            names.append(f"workload={family}")
            values.append(
                float(features["categorical"]["workload_family"] == family)
            )
    if "categorical.topology_family" in entries:
        for family in TOPOLOGY_FAMILIES:
            names.append(f"topology={family}")
            values.append(
                float(features["categorical"]["topology_family"] == family)
            )
    for group in _selected_groups(feature_set):
        for name, value in sorted(features[group].items()):
            names.append(f"{group}.{name}")
            values.append(float(value))
    for candidate in action_ids:
        names.append(f"action={candidate}")
        values.append(float(candidate == action_id))
    return names, np.asarray(values, dtype=float)


def fit_encoder(
    root_by_id: Mapping[str, Mapping[str, Any]],
    context_ids: Sequence[str],
    *,
    action_ids: Sequence[str],
    feature_set: str,
) -> dict[str, Any]:
    rows = []
    names = None
    for context_id in sorted(context_ids):
        for action_id in action_ids:
            observed_names, vector = raw_feature_vector(
                root_by_id[context_id],
                action_id=action_id,
                action_ids=action_ids,
                feature_set=feature_set,
            )
            if names is None:
                names = observed_names
            elif names != observed_names:
                raise ValueError("Phase 7.6B feature ordering drift")
            rows.append(vector)
    matrix = np.vstack(rows)
    center = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return {
        "schema_version": "skycausal.phase76b-encoder.v1",
        "feature_set": feature_set,
        "feature_names": names,
        "action_ids": list(action_ids),
        "center": center.tolist(),
        "scale": scale.tolist(),
    }


def encode(
    encoder: Mapping[str, Any],
    root_row: Mapping[str, Any],
    *,
    action_id: str,
) -> np.ndarray:
    names, vector = raw_feature_vector(
        root_row,
        action_id=action_id,
        action_ids=encoder["action_ids"],
        feature_set=encoder["feature_set"],
    )
    if names != encoder["feature_names"]:
        raise ValueError("Phase 7.6B encoder feature contract drift")
    return (
        vector - np.asarray(encoder["center"], dtype=float)
    ) / np.asarray(encoder["scale"], dtype=float)


def _fit_ridge(
    x: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float,
) -> dict[str, Any]:
    design = np.column_stack([np.ones(len(x)), x])
    penalty = np.eye(design.shape[1]) * float(alpha)
    penalty[0, 0] = 0.0
    weights = np.linalg.pinv(design.T @ design + penalty) @ design.T @ y
    return {
        "kind": "ridge",
        "alpha": float(alpha),
        "weights": weights.tolist(),
    }


def _predict_ridge(model: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    weights = np.asarray(model["weights"], dtype=float)
    design = np.column_stack([np.ones(len(x)), x])
    return design @ weights


def _fit_tree(
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_depth: int,
    min_leaf: int,
) -> dict[str, Any]:
    def build(indices: np.ndarray, depth: int) -> dict[str, Any]:
        values = y[indices]
        leaf = {"value": float(values.mean()), "count": len(indices)}
        if depth >= max_depth or len(indices) < 2 * min_leaf:
            return {"leaf": leaf}
        best = None
        for feature in range(x.shape[1]):
            order = indices[np.argsort(x[indices, feature], kind="mergesort")]
            feature_values = x[order, feature]
            targets = y[order]
            cumulative = np.cumsum(targets)
            cumulative_sq = np.cumsum(targets * targets)
            total = cumulative[-1]
            total_sq = cumulative_sq[-1]
            positions = np.arange(min_leaf, len(order) - min_leaf + 1)
            if not len(positions):
                continue
            valid = feature_values[positions - 1] < feature_values[positions]
            positions = positions[valid]
            if not len(positions):
                continue
            left_n = positions.astype(float)
            right_n = len(order) - left_n
            left_sum = cumulative[positions - 1]
            left_sq = cumulative_sq[positions - 1]
            right_sum = total - left_sum
            right_sq = total_sq - left_sq
            loss = (
                left_sq - left_sum * left_sum / left_n
                + right_sq
                - right_sum * right_sum / right_n
            )
            local = int(np.argmin(loss))
            position = int(positions[local])
            candidate = (
                float(loss[local]),
                feature,
                float(
                    (
                        feature_values[position - 1]
                        + feature_values[position]
                    )
                    / 2.0
                ),
                order[:position],
                order[position:],
            )
            if best is None or candidate[:3] < best[:3]:
                best = candidate
        if best is None:
            return {"leaf": leaf}
        _loss, feature, threshold, left, right = best
        return {
            "feature": int(feature),
            "threshold": float(threshold),
            "value": leaf["value"],
            "count": leaf["count"],
            "left": build(left, depth + 1),
            "right": build(right, depth + 1),
        }

    return build(np.arange(len(x)), 0)


def _predict_tree(tree: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    result = np.empty(len(x), dtype=float)

    def assign(node: Mapping[str, Any], indices: np.ndarray) -> None:
        if "leaf" in node:
            result[indices] = float(node["leaf"]["value"])
            return
        feature = int(node["feature"])
        threshold = float(node["threshold"])
        mask = x[indices, feature] <= threshold
        assign(node["left"], indices[mask])
        assign(node["right"], indices[~mask])

    assign(tree, np.arange(len(x)))
    return result


def _fit_gbdt(
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_depth: int,
    estimators: int,
    learning_rate: float,
    min_leaf: int,
) -> dict[str, Any]:
    base = float(y.mean())
    prediction = np.full(len(y), base, dtype=float)
    trees = []
    for _index in range(int(estimators)):
        residual = y - prediction
        tree = _fit_tree(
            x,
            residual,
            max_depth=int(max_depth),
            min_leaf=int(min_leaf),
        )
        prediction += float(learning_rate) * _predict_tree(tree, x)
        trees.append(tree)
    return {
        "kind": "gbdt",
        "base": base,
        "max_depth": int(max_depth),
        "estimators": int(estimators),
        "learning_rate": float(learning_rate),
        "min_leaf": int(min_leaf),
        "trees": trees,
    }


def _predict_gbdt(model: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    result = np.full(len(x), float(model["base"]), dtype=float)
    rate = float(model["learning_rate"])
    for tree in model["trees"]:
        result += rate * _predict_tree(tree, x)
    return result


def _fit_pairwise(
    pair_differences: np.ndarray,
    *,
    l2: float,
    iterations: int = 600,
) -> dict[str, Any]:
    weights = np.zeros(pair_differences.shape[1], dtype=float)
    rate = 0.15
    for iteration in range(iterations):
        margin = np.clip(pair_differences @ weights, -40.0, 40.0)
        probability_error = 1.0 / (1.0 + np.exp(margin))
        gradient = (
            -(pair_differences.T @ probability_error)
            / len(pair_differences)
            + float(l2) * weights
        )
        weights -= rate / math.sqrt(1.0 + iteration / 50.0) * gradient
    return {
        "kind": "pairwise",
        "l2": float(l2),
        "iterations": iterations,
        "weights": weights.tolist(),
    }


def _predict_pairwise(
    model: Mapping[str, Any],
    x: np.ndarray,
) -> np.ndarray:
    return x @ np.asarray(model["weights"], dtype=float)


def _fit_mlp(
    x: np.ndarray,
    y: np.ndarray,
    *,
    hidden_width: int,
    learning_rate: float,
    epochs: int,
    l2: float,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    width = int(hidden_width)
    w1 = rng.normal(0.0, 1.0 / math.sqrt(x.shape[1]), (x.shape[1], width))
    b1 = np.zeros(width)
    w2 = rng.normal(0.0, 1.0 / math.sqrt(width), width)
    b2 = 0.0
    parameters = [w1, b1, w2]
    first = [np.zeros_like(item) for item in parameters]
    second = [np.zeros_like(item) for item in parameters]
    first_b2 = 0.0
    second_b2 = 0.0
    for epoch in range(1, int(epochs) + 1):
        hidden = np.tanh(x @ w1 + b1)
        prediction = hidden @ w2 + b2
        error = prediction - y
        grad_prediction = 2.0 * error / len(y)
        gradients = [
            x.T @ (
                (grad_prediction[:, None] * w2[None, :])
                * (1.0 - hidden * hidden)
            )
            + float(l2) * w1,
            (
                (grad_prediction[:, None] * w2[None, :])
                * (1.0 - hidden * hidden)
            ).sum(axis=0),
            hidden.T @ grad_prediction + float(l2) * w2,
        ]
        grad_b2 = float(grad_prediction.sum())
        for index, (parameter, gradient) in enumerate(
            zip(parameters, gradients)
        ):
            first[index] = 0.9 * first[index] + 0.1 * gradient
            second[index] = 0.999 * second[index] + 0.001 * gradient * gradient
            corrected_first = first[index] / (1.0 - 0.9**epoch)
            corrected_second = second[index] / (1.0 - 0.999**epoch)
            parameter -= float(learning_rate) * corrected_first / (
                np.sqrt(corrected_second) + 1e-8
            )
        first_b2 = 0.9 * first_b2 + 0.1 * grad_b2
        second_b2 = 0.999 * second_b2 + 0.001 * grad_b2 * grad_b2
        b2 -= float(learning_rate) * (
            first_b2 / (1.0 - 0.9**epoch)
        ) / (math.sqrt(second_b2 / (1.0 - 0.999**epoch)) + 1e-8)
    return {
        "kind": "mlp",
        "hidden_width": width,
        "learning_rate": float(learning_rate),
        "epochs": int(epochs),
        "l2": float(l2),
        "seed": int(seed),
        "w1": w1.tolist(),
        "b1": b1.tolist(),
        "w2": w2.tolist(),
        "b2": float(b2),
    }


def _predict_mlp(model: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    w1 = np.asarray(model["w1"], dtype=float)
    b1 = np.asarray(model["b1"], dtype=float)
    w2 = np.asarray(model["w2"], dtype=float)
    return np.tanh(x @ w1 + b1) @ w2 + float(model["b2"])


def fit_model(
    *,
    kind: str,
    x: np.ndarray,
    y: np.ndarray,
    config: Mapping[str, Any],
    pair_differences: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    if kind == "ridge":
        return _fit_ridge(x, y, alpha=float(config["alpha"]))
    if kind == "gbdt":
        return _fit_gbdt(
            x,
            y,
            max_depth=int(config["max_depth"]),
            estimators=int(config["estimators"]),
            learning_rate=float(config["learning_rate"]),
            min_leaf=int(config["min_leaf"]),
        )
    if kind == "pairwise":
        if pair_differences is None or not len(pair_differences):
            raise ValueError("pairwise model has no non-tied pairs")
        return _fit_pairwise(
            pair_differences,
            l2=float(config["l2"]),
        )
    if kind == "mlp":
        return _fit_mlp(
            x,
            y,
            hidden_width=int(config["hidden_width"]),
            learning_rate=float(config["learning_rate"]),
            epochs=int(config["epochs"]),
            l2=float(config["l2"]),
            seed=seed,
        )
    raise ValueError(f"unknown Phase 7.6B model kind: {kind}")


def predict_model(
    model: Mapping[str, Any],
    x: np.ndarray,
) -> np.ndarray:
    kind = model["kind"]
    if kind == "ridge":
        return _predict_ridge(model, x)
    if kind == "gbdt":
        return _predict_gbdt(model, x)
    if kind == "pairwise":
        return _predict_pairwise(model, x)
    if kind == "mlp":
        return _predict_mlp(model, x)
    raise ValueError(f"unknown Phase 7.6B model kind: {kind}")


def model_semantic_hash(model: Mapping[str, Any]) -> str:
    return canonical_hash(deepcopy(dict(model)))
