"""Leakage-controlled lightweight causal-effect predictability diagnostic."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class StateEffectExample:
    state_id: str
    group_id: str
    state_stratum: str
    features: Mapping[str, Any]
    target: float


@dataclass(frozen=True)
class PredictorMetrics:
    mae: float
    correlation: float
    sign_accuracy: float

    def to_dict(self) -> dict[str, float]:
        return {
            "mae": self.mae,
            "correlation": self.correlation,
            "sign_accuracy": self.sign_accuracy,
        }


@dataclass(frozen=True)
class PriorPredictabilityDiagnostic:
    group_folds: int
    example_count: int
    global_mean: PredictorMetrics
    stratum_mean: PredictorMetrics
    ridge: PredictorMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_folds": self.group_folds,
            "example_count": self.example_count,
            "global_mean": self.global_mean.to_dict(),
            "stratum_mean": self.stratum_mean.to_dict(),
            "ridge": self.ridge.to_dict(),
        }


def _flatten(
    value: Mapping[str, Any],
    *,
    prefix: str = "",
) -> dict[str, float]:
    result = {}
    for key, item in sorted(value.items()):
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            result.update(_flatten(item, prefix=name))
        elif isinstance(item, bool):
            result[name] = float(item)
        elif isinstance(item, (int, float)) and math.isfinite(float(item)):
            result[name] = float(item)
    return result


def _metrics(actual: Sequence[float], predicted: Sequence[float]):
    truth = np.asarray(actual, dtype=float)
    estimate = np.asarray(predicted, dtype=float)
    if len(truth) <= 1 or np.std(truth) <= 1e-12:
        correlation = float(np.allclose(truth, estimate))
    elif np.std(estimate) <= 1e-12:
        correlation = 0.0
    else:
        correlation = float(np.corrcoef(truth, estimate)[0, 1])
    sign_accuracy = float(
        np.mean(
            [
                _effect_sign(left) == _effect_sign(right)
                for left, right in zip(truth, estimate)
            ]
        )
    )
    return PredictorMetrics(
        mae=float(np.mean(np.abs(truth - estimate))),
        correlation=correlation,
        sign_accuracy=sign_accuracy,
    )


def _effect_sign(value: float, tolerance: float = 1e-9) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def _ridge_predict(
    training: Sequence[StateEffectExample],
    testing: Sequence[StateEffectExample],
    *,
    feature_names: Sequence[str],
    alpha: float,
) -> list[float]:
    train_features = [_flatten(example.features) for example in training]
    test_features = [_flatten(example.features) for example in testing]
    x_train = np.asarray(
        [
            [features.get(name, 0.0) for name in feature_names]
            for features in train_features
        ],
        dtype=float,
    )
    x_test = np.asarray(
        [
            [features.get(name, 0.0) for name in feature_names]
            for features in test_features
        ],
        dtype=float,
    )
    y_train = np.asarray(
        [example.target for example in training],
        dtype=float,
    )
    x_mean = x_train.mean(axis=0)
    x_std = x_train.std(axis=0)
    x_std[x_std <= 1e-12] = 1.0
    normalized_train = (x_train - x_mean) / x_std
    normalized_test = (x_test - x_mean) / x_std
    y_mean = float(y_train.mean())
    centered_y = y_train - y_mean
    gram = normalized_train.T @ normalized_train
    penalty = float(alpha) * np.eye(gram.shape[0])
    coefficients = np.linalg.pinv(gram + penalty) @ (
        normalized_train.T @ centered_y
    )
    return [
        float(value)
        for value in y_mean + normalized_test @ coefficients
    ]


def group_split_predictability(
    examples: Sequence[StateEffectExample],
    *,
    ridge_alpha: float = 1.0,
) -> PriorPredictabilityDiagnostic:
    """Run leave-one-group-out baselines and Ridge without state leakage."""

    rows = tuple(examples)
    groups = sorted({row.group_id for row in rows})
    if len(groups) < 2:
        raise ValueError("predictability diagnostic requires >=2 groups")
    feature_names = sorted(
        {
            name
            for row in rows
            for name in _flatten(row.features)
        }
    )
    actual = []
    global_predictions = []
    stratum_predictions = []
    ridge_predictions = []
    for group in groups:
        training = [row for row in rows if row.group_id != group]
        testing = [row for row in rows if row.group_id == group]
        if not training or not testing:
            continue
        global_mean = float(np.mean([row.target for row in training]))
        stratum_means = {
            stratum: float(
                np.mean(
                    [
                        row.target
                        for row in training
                        if row.state_stratum == stratum
                    ]
                )
            )
            for stratum in {
                row.state_stratum for row in training
            }
        }
        ridge_fold = _ridge_predict(
            training,
            testing,
            feature_names=feature_names,
            alpha=ridge_alpha,
        )
        for row, ridge_value in zip(testing, ridge_fold):
            actual.append(float(row.target))
            global_predictions.append(global_mean)
            stratum_predictions.append(
                stratum_means.get(row.state_stratum, global_mean)
            )
            ridge_predictions.append(ridge_value)
    return PriorPredictabilityDiagnostic(
        group_folds=len(groups),
        example_count=len(actual),
        global_mean=_metrics(actual, global_predictions),
        stratum_mean=_metrics(actual, stratum_predictions),
        ridge=_metrics(actual, ridge_predictions),
    )
