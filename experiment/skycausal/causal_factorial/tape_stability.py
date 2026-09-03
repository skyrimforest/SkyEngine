"""Few-Tape recovery against the full-K factorial reference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from experiment.skycausal.causal_factorial.dataset import (
    FactorialCausalRecord,
)


@dataclass(frozen=True)
class TapeEffectObservation:
    state_id: str
    effect_name: str
    tape_id: str
    effect: float


@dataclass(frozen=True)
class TapeRecoveryRow:
    tape_count: int
    comparable_effects: int
    effect_correlation: float
    sign_accuracy: float
    interaction_sign_accuracy: float | None
    best_configuration_recovery: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tape_count": self.tape_count,
            "comparable_effects": self.comparable_effects,
            "effect_correlation": self.effect_correlation,
            "sign_accuracy": self.sign_accuracy,
            "interaction_sign_accuracy": self.interaction_sign_accuracy,
            "best_configuration_recovery": (
                self.best_configuration_recovery
            ),
        }


def _sign(value: float, tolerance: float = 1e-9) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def _correlation(left: list[float], right: list[float]) -> float:
    if len(left) <= 1:
        return 1.0
    left_array = np.asarray(left, dtype=float)
    right_array = np.asarray(right, dtype=float)
    if np.std(left_array) <= 1e-12 or np.std(right_array) <= 1e-12:
        return float(np.allclose(left_array, right_array))
    return float(np.corrcoef(left_array, right_array)[0, 1])


def _best_recovery(
    records: list[FactorialCausalRecord],
    tape_count: int,
) -> float | None:
    valid = [record for record in records if record.valid_terminal]
    by_state: dict[str, list[FactorialCausalRecord]] = {}
    for record in valid:
        by_state.setdefault(record.state_id, []).append(record)
    recovered = []
    for state_records in by_state.values():
        tape_ids = sorted({record.tape_id for record in state_records})
        if tape_count > len(tape_ids):
            continue
        recipes = sorted({record.recipe_id for record in state_records})
        full_means = {}
        prefix_means = {}
        prefix_ids = set(tape_ids[:tape_count])
        complete = True
        for recipe_id in recipes:
            recipe_records = [
                record
                for record in state_records
                if record.recipe_id == recipe_id
            ]
            full_values = [
                float(record.terminal_makespan)
                for record in recipe_records
                if record.terminal_makespan is not None
            ]
            prefix_values = [
                float(record.terminal_makespan)
                for record in recipe_records
                if record.tape_id in prefix_ids
                and record.terminal_makespan is not None
            ]
            if (
                len(full_values) != len(tape_ids)
                or len(prefix_values) != tape_count
            ):
                complete = False
                break
            full_means[recipe_id] = float(np.mean(full_values))
            prefix_means[recipe_id] = float(np.mean(prefix_values))
        if not complete:
            continue
        full_min = min(full_means.values())
        prefix_min = min(prefix_means.values())
        full_best = {
            recipe_id
            for recipe_id, value in full_means.items()
            if abs(value - full_min) <= 1e-9
        }
        prefix_best = {
            recipe_id
            for recipe_id, value in prefix_means.items()
            if abs(value - prefix_min) <= 1e-9
        }
        recovered.append(float(bool(full_best & prefix_best)))
    return float(np.mean(recovered)) if recovered else None


def tape_recovery_diagnostic(
    observations: tuple[TapeEffectObservation, ...]
    | list[TapeEffectObservation],
    *,
    records: tuple[FactorialCausalRecord, ...]
    | list[FactorialCausalRecord] = (),
    tape_counts: tuple[int, ...] = (2, 4, 8, 12),
) -> tuple[TapeRecoveryRow, ...]:
    grouped: dict[tuple[str, str], list[TapeEffectObservation]] = {}
    for observation in observations:
        grouped.setdefault(
            (observation.state_id, observation.effect_name),
            [],
        ).append(observation)
    result = []
    for tape_count in tape_counts:
        prefix_values = []
        reference_values = []
        signs = []
        interaction_signs = []
        for (_state_id, effect_name), effect_rows in sorted(grouped.items()):
            ordered = sorted(effect_rows, key=lambda item: item.tape_id)
            if tape_count > len(ordered):
                continue
            prefix = float(
                np.mean([item.effect for item in ordered[:tape_count]])
            )
            reference = float(
                np.mean([item.effect for item in ordered])
            )
            prefix_values.append(prefix)
            reference_values.append(reference)
            agreement = float(_sign(prefix) == _sign(reference))
            signs.append(agreement)
            if effect_name.startswith("interaction:"):
                interaction_signs.append(agreement)
        if not prefix_values:
            continue
        result.append(
            TapeRecoveryRow(
                tape_count=tape_count,
                comparable_effects=len(prefix_values),
                effect_correlation=_correlation(
                    prefix_values,
                    reference_values,
                ),
                sign_accuracy=float(np.mean(signs)),
                interaction_sign_accuracy=(
                    float(np.mean(interaction_signs))
                    if interaction_signs
                    else None
                ),
                best_configuration_recovery=_best_recovery(
                    list(records),
                    tape_count,
                ),
            )
        )
    return tuple(result)
