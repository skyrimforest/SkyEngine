"""Pairwise synergy and held-out-Tape interaction utility."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np

from experiment.skycausal.causal_factorial.dataset import (
    FactorialCausalRecord,
)
from experiment.skycausal.causal_factorial.factorial_contrast import (
    FactorialContrastEstimator,
)
from experiment.skycausal.causal_factorial.factorial_recipe import (
    ASSIGNER_LEVELS,
    MAPF_LEVELS,
)


def synergy_interaction(
    *,
    y00: float,
    y10: float,
    y01: float,
    y11: float,
) -> float:
    """Return positive synergy for a lower-is-better outcome."""

    return float(y10) + float(y01) - float(y00) - float(y11)


@dataclass(frozen=True)
class InteractionUtility:
    held_out_folds: int
    additive_mae: float
    interaction_mae: float
    mae_improvement: float
    additive_ranking_accuracy: float
    interaction_ranking_accuracy: float
    additive_best_recovery: float
    interaction_best_recovery: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "held_out_folds": self.held_out_folds,
            "additive_mae": self.additive_mae,
            "interaction_mae": self.interaction_mae,
            "mae_improvement": self.mae_improvement,
            "additive_ranking_accuracy": self.additive_ranking_accuracy,
            "interaction_ranking_accuracy": (
                self.interaction_ranking_accuracy
            ),
            "additive_best_recovery": self.additive_best_recovery,
            "interaction_best_recovery": self.interaction_best_recovery,
        }


def _factor_row(record: FactorialCausalRecord) -> dict[str, str]:
    return {
        "assigner": record.assigner_level,
        "mapf": record.mapf_level,
    }


def _ranking_accuracy(
    actual: dict[str, float],
    predicted: dict[str, float],
    *,
    tolerance: float = 1e-9,
) -> float:
    agreements = []
    for left, right in combinations(sorted(actual), 2):
        actual_delta = actual[left] - actual[right]
        predicted_delta = predicted[left] - predicted[right]
        actual_sign = (
            0 if abs(actual_delta) <= tolerance else np.sign(actual_delta)
        )
        predicted_sign = (
            0
            if abs(predicted_delta) <= tolerance
            else np.sign(predicted_delta)
        )
        agreements.append(float(actual_sign == predicted_sign))
    return float(np.mean(agreements)) if agreements else 1.0


def _best_recovered(
    actual: dict[str, float],
    predicted: dict[str, float],
    *,
    tolerance: float = 1e-9,
) -> float:
    actual_min = min(actual.values())
    predicted_min = min(predicted.values())
    actual_best = {
        key
        for key, value in actual.items()
        if abs(value - actual_min) <= tolerance
    }
    predicted_best = {
        key
        for key, value in predicted.items()
        if abs(value - predicted_min) <= tolerance
    }
    return float(bool(actual_best & predicted_best))


def held_out_tape_interaction_utility(
    records: tuple[FactorialCausalRecord, ...] | list[FactorialCausalRecord],
) -> InteractionUtility:
    """Compare additive and interaction models by leave-one-Tape-out."""

    valid = [record for record in records if record.valid_terminal]
    by_state: dict[str, list[FactorialCausalRecord]] = {}
    for record in valid:
        by_state.setdefault(record.state_id, []).append(record)
    estimator = FactorialContrastEstimator(
        {
            "assigner": ASSIGNER_LEVELS,
            "mapf": MAPF_LEVELS,
        }
    )
    additive_errors = []
    interaction_errors = []
    additive_rankings = []
    interaction_rankings = []
    additive_best = []
    interaction_best = []
    folds = 0
    for state_records in by_state.values():
        tape_ids = sorted({record.tape_id for record in state_records})
        if len(tape_ids) < 2:
            continue
        for held_out in tape_ids:
            training = [
                record
                for record in state_records
                if record.tape_id != held_out
            ]
            testing = [
                record
                for record in state_records
                if record.tape_id == held_out
            ]
            if len({record.recipe_id for record in testing}) != 6:
                continue
            train_rows = [_factor_row(record) for record in training]
            train_outcomes = [
                float(record.terminal_makespan)
                for record in training
                if record.terminal_makespan is not None
            ]
            additive_model = estimator.fit(
                train_rows,
                train_outcomes,
                include_interactions=False,
            )
            interaction_model = estimator.fit(
                train_rows,
                train_outcomes,
                include_interactions=True,
            )
            actual = {
                record.recipe_id: float(record.terminal_makespan)
                for record in testing
                if record.terminal_makespan is not None
            }
            additive_predictions = {
                record.recipe_id: additive_model.predict(
                    _factor_row(record)
                )
                for record in testing
            }
            interaction_predictions = {
                record.recipe_id: interaction_model.predict(
                    _factor_row(record)
                )
                for record in testing
            }
            additive_errors.extend(
                abs(actual[key] - additive_predictions[key])
                for key in actual
            )
            interaction_errors.extend(
                abs(actual[key] - interaction_predictions[key])
                for key in actual
            )
            additive_rankings.append(
                _ranking_accuracy(actual, additive_predictions)
            )
            interaction_rankings.append(
                _ranking_accuracy(actual, interaction_predictions)
            )
            additive_best.append(
                _best_recovered(actual, additive_predictions)
            )
            interaction_best.append(
                _best_recovered(actual, interaction_predictions)
            )
            folds += 1
    if folds == 0:
        raise ValueError(
            "interaction utility requires complete cells and >=2 Tapes/state"
        )
    additive_mae = float(np.mean(additive_errors))
    interaction_mae = float(np.mean(interaction_errors))
    return InteractionUtility(
        held_out_folds=folds,
        additive_mae=additive_mae,
        interaction_mae=interaction_mae,
        mae_improvement=additive_mae - interaction_mae,
        additive_ranking_accuracy=float(np.mean(additive_rankings)),
        interaction_ranking_accuracy=float(np.mean(interaction_rankings)),
        additive_best_recovery=float(np.mean(additive_best)),
        interaction_best_recovery=float(np.mean(interaction_best)),
    )
