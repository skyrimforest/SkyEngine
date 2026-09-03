"""Balanced factorial models with orthogonal Helmert effect coding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FactorialModel:
    factors: tuple[str, ...]
    levels: Mapping[str, tuple[str, ...]]
    term_names: tuple[str, ...]
    coefficients: tuple[float, ...]
    include_interactions: bool
    include_three_way: bool

    def predict(self, row: Mapping[str, str]) -> float:
        design, names = _design_matrix(
            [row],
            factors=self.factors,
            levels=self.levels,
            include_interactions=self.include_interactions,
            include_three_way=self.include_three_way,
        )
        if names != self.term_names:
            raise RuntimeError("factorial model term identity drift")
        return float(design[0] @ np.asarray(self.coefficients))

    def to_dict(self) -> dict[str, Any]:
        return {
            "factors": list(self.factors),
            "levels": {
                factor: list(self.levels[factor])
                for factor in self.factors
            },
            "term_names": list(self.term_names),
            "coefficients": list(self.coefficients),
            "include_interactions": self.include_interactions,
            "include_three_way": self.include_three_way,
        }


def _helmert_values(
    level: str,
    levels: Sequence[str],
) -> tuple[float, ...]:
    ordered = tuple(levels)
    try:
        index = ordered.index(str(level))
    except ValueError as exc:
        raise ValueError(
            f"unknown factor level {level!r}; expected {ordered!r}"
        ) from exc
    values = []
    for column in range(len(ordered) - 1):
        if index <= column:
            values.append(1.0)
        elif index == column + 1:
            values.append(float(-(column + 1)))
        else:
            values.append(0.0)
    return tuple(values)


def _main_columns(
    row: Mapping[str, str],
    *,
    factors: Sequence[str],
    levels: Mapping[str, Sequence[str]],
) -> tuple[list[float], list[str], dict[str, tuple[float, ...]]]:
    values = [1.0]
    names = ["intercept"]
    coded = {}
    for factor in factors:
        factor_levels = tuple(levels[factor])
        if len(factor_levels) < 2:
            continue
        factor_values = _helmert_values(row[factor], factor_levels)
        coded[factor] = factor_values
        for index, value in enumerate(factor_values):
            values.append(value)
            names.append(
                f"{factor}:H{index + 1}:"
                f"{factor_levels[index + 1]}_vs_previous"
            )
    return values, names, coded


def _design_row(
    row: Mapping[str, str],
    *,
    factors: Sequence[str],
    levels: Mapping[str, Sequence[str]],
    include_interactions: bool,
    include_three_way: bool,
) -> tuple[list[float], list[str]]:
    values, names, coded = _main_columns(
        row,
        factors=factors,
        levels=levels,
    )
    if include_interactions:
        for left, right in combinations(factors, 2):
            for left_index, left_value in enumerate(coded.get(left, ())):
                for right_index, right_value in enumerate(
                    coded.get(right, ())
                ):
                    values.append(left_value * right_value)
                    names.append(
                        f"{left}:H{left_index + 1}*"
                        f"{right}:H{right_index + 1}"
                    )
    if include_three_way and len(factors) >= 3:
        for selected in combinations(factors, 3):
            first, second, third = selected
            for first_index, first_value in enumerate(coded.get(first, ())):
                for second_index, second_value in enumerate(
                    coded.get(second, ())
                ):
                    for third_index, third_value in enumerate(
                        coded.get(third, ())
                    ):
                        values.append(
                            first_value * second_value * third_value
                        )
                        names.append(
                            f"{first}:H{first_index + 1}*"
                            f"{second}:H{second_index + 1}*"
                            f"{third}:H{third_index + 1}"
                        )
    return values, names


def _design_matrix(
    rows: Sequence[Mapping[str, str]],
    *,
    factors: Sequence[str],
    levels: Mapping[str, Sequence[str]],
    include_interactions: bool,
    include_three_way: bool,
) -> tuple[np.ndarray, tuple[str, ...]]:
    matrix = []
    expected_names = None
    for row in rows:
        values, names = _design_row(
            row,
            factors=factors,
            levels=levels,
            include_interactions=include_interactions,
            include_three_way=include_three_way,
        )
        if expected_names is None:
            expected_names = tuple(names)
        elif tuple(names) != expected_names:
            raise RuntimeError("factorial design terms are not stable")
        matrix.append(values)
    if not matrix:
        raise ValueError("factorial model requires observations")
    return np.asarray(matrix, dtype=float), expected_names or ()


class FactorialContrastEstimator:
    def __init__(
        self,
        levels: Mapping[str, Sequence[str]],
    ):
        normalized = {
            str(factor): tuple(str(level) for level in factor_levels)
            for factor, factor_levels in levels.items()
        }
        if not normalized:
            raise ValueError("at least one factor is required")
        for factor, factor_levels in normalized.items():
            if len(factor_levels) < 2:
                raise ValueError(f"{factor} requires at least two levels")
            if len(set(factor_levels)) != len(factor_levels):
                raise ValueError(f"{factor} levels must be unique")
        self.factors = tuple(normalized)
        self.levels = normalized

    def fit(
        self,
        rows: Sequence[Mapping[str, str]],
        outcomes: Sequence[float],
        *,
        include_interactions: bool = True,
        include_three_way: bool = False,
    ) -> FactorialModel:
        if len(rows) != len(outcomes):
            raise ValueError("factor rows and outcomes must have equal length")
        values = np.asarray(outcomes, dtype=float)
        if np.any(~np.isfinite(values)):
            raise ValueError("factorial outcomes must be finite")
        design, names = _design_matrix(
            rows,
            factors=self.factors,
            levels=self.levels,
            include_interactions=include_interactions,
            include_three_way=include_three_way,
        )
        coefficients, _residuals, _rank, _singular = np.linalg.lstsq(
            design,
            values,
            rcond=None,
        )
        return FactorialModel(
            factors=self.factors,
            levels=self.levels,
            term_names=names,
            coefficients=tuple(float(value) for value in coefficients),
            include_interactions=include_interactions,
            include_three_way=include_three_way,
        )

    def averaged_local_effect(
        self,
        cell_costs: Mapping[tuple[str, ...], float],
        *,
        factor: str,
        control_level: str,
        treatment_level: str,
    ) -> float:
        """Return average control minus treatment over all other cells."""

        if factor not in self.factors:
            raise ValueError(f"unknown factor: {factor}")
        factor_index = self.factors.index(factor)
        if control_level not in self.levels[factor]:
            raise ValueError(f"unknown control level: {control_level}")
        if treatment_level not in self.levels[factor]:
            raise ValueError(f"unknown treatment level: {treatment_level}")
        differences = []
        for key, control_cost in cell_costs.items():
            if len(key) != len(self.factors):
                raise ValueError("cell key does not match factor count")
            if key[factor_index] != control_level:
                continue
            treatment_key = list(key)
            treatment_key[factor_index] = treatment_level
            treatment_tuple = tuple(treatment_key)
            if treatment_tuple not in cell_costs:
                raise ValueError(
                    f"missing paired factorial cell: {treatment_tuple!r}"
                )
            difference = float(control_cost) - float(
                cell_costs[treatment_tuple]
            )
            if not math.isfinite(difference):
                raise ValueError("local factorial effect is not finite")
            differences.append(difference)
        if not differences:
            raise ValueError("no local factorial contrasts were available")
        return float(np.mean(differences))
