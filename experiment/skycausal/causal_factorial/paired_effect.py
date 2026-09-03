"""Paired, same-Tape effect estimators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from statistics import mean, median
from typing import Any

import numpy as np

from experiment.skycausal.causal_factorial.dataset import (
    FactorialEffectRecord,
)


@dataclass(frozen=True)
class PairedEffectEstimate:
    """Summary where positive values mean the treatment lowers cost."""

    differences: tuple[float, ...]
    mean_effect: float
    median_effect: float
    std_effect: float
    min_effect: float
    max_effect: float
    positive_fraction: float
    negative_fraction: float
    zero_fraction: float
    bootstrap_low: float
    bootstrap_high: float

    @property
    def valid_tapes(self) -> int:
        return len(self.differences)

    def to_dict(self) -> dict[str, Any]:
        return {
            "differences": list(self.differences),
            "mean_effect": self.mean_effect,
            "median_effect": self.median_effect,
            "std_effect": self.std_effect,
            "min_effect": self.min_effect,
            "max_effect": self.max_effect,
            "positive_fraction": self.positive_fraction,
            "negative_fraction": self.negative_fraction,
            "zero_fraction": self.zero_fraction,
            "bootstrap_low": self.bootstrap_low,
            "bootstrap_high": self.bootstrap_high,
            "valid_tapes": self.valid_tapes,
        }

    def to_record(
        self,
        *,
        state_id: str,
        effect_name: str,
        effect_type: str,
    ) -> FactorialEffectRecord:
        return FactorialEffectRecord(
            state_id=state_id,
            effect_name=effect_name,
            effect_type=effect_type,
            mean_effect=self.mean_effect,
            median_effect=self.median_effect,
            std_effect=self.std_effect,
            min_effect=self.min_effect,
            max_effect=self.max_effect,
            positive_fraction=self.positive_fraction,
            negative_fraction=self.negative_fraction,
            zero_fraction=self.zero_fraction,
            bootstrap_low=self.bootstrap_low,
            bootstrap_high=self.bootstrap_high,
            valid_tapes=self.valid_tapes,
        )


def estimate_paired_effect(
    differences: Sequence[float],
    *,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 0,
    zero_tolerance: float = 1e-9,
) -> PairedEffectEstimate:
    values = tuple(float(value) for value in differences)
    if not values:
        raise ValueError("paired effect requires at least one difference")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("paired differences must be finite")
    if int(bootstrap_samples) <= 0:
        raise ValueError("bootstrap_samples must be positive")
    tolerance = float(zero_tolerance)
    if tolerance < 0:
        raise ValueError("zero_tolerance must not be negative")

    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(int(bootstrap_seed))
    indices = rng.integers(
        0,
        len(values),
        size=(int(bootstrap_samples), len(values)),
    )
    bootstrap_means = array[indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    positive = sum(value > tolerance for value in values)
    negative = sum(value < -tolerance for value in values)
    zero = len(values) - positive - negative
    return PairedEffectEstimate(
        differences=values,
        mean_effect=float(mean(values)),
        median_effect=float(median(values)),
        std_effect=(
            float(np.std(array, ddof=1))
            if len(values) > 1
            else 0.0
        ),
        min_effect=float(min(values)),
        max_effect=float(max(values)),
        positive_fraction=positive / len(values),
        negative_fraction=negative / len(values),
        zero_fraction=zero / len(values),
        bootstrap_low=float(low),
        bootstrap_high=float(high),
    )


def paired_cost_effect(
    control_costs: Mapping[str, float],
    treatment_costs: Mapping[str, float],
    **kwargs: Any,
) -> PairedEffectEstimate:
    """Estimate control minus treatment after exact Tape-ID pairing."""

    control_ids = set(control_costs)
    treatment_ids = set(treatment_costs)
    if control_ids != treatment_ids:
        missing_treatment = sorted(control_ids - treatment_ids)
        missing_control = sorted(treatment_ids - control_ids)
        raise ValueError(
            "paired Tape IDs differ; "
            f"missing treatment={missing_treatment}, "
            f"missing control={missing_control}"
        )
    differences = [
        float(control_costs[tape_id]) - float(treatment_costs[tape_id])
        for tape_id in sorted(control_ids)
    ]
    return estimate_paired_effect(differences, **kwargs)
