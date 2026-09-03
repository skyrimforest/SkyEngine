"""State heterogeneity and state-aware oracle diagnostics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from experiment.skycausal.causal_factorial.dataset import (
    FactorialCausalRecord,
    FactorialEffectRecord,
)


@dataclass(frozen=True)
class StateAwareOracleAnalysis:
    global_best_recipe: str
    state_best_recipes: dict[str, str]
    best_recipe_counts: dict[str, int]
    best_recipe_diversity: int
    state_advantages: dict[str, float]
    mean_advantage: float
    bootstrap_low: float
    bootstrap_high: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_best_recipe": self.global_best_recipe,
            "state_best_recipes": dict(sorted(self.state_best_recipes.items())),
            "best_recipe_counts": dict(sorted(self.best_recipe_counts.items())),
            "best_recipe_diversity": self.best_recipe_diversity,
            "state_advantages": dict(sorted(self.state_advantages.items())),
            "mean_advantage": self.mean_advantage,
            "bootstrap_low": self.bootstrap_low,
            "bootstrap_high": self.bootstrap_high,
        }


def state_aware_oracle_analysis(
    records: tuple[FactorialCausalRecord, ...] | list[FactorialCausalRecord],
    *,
    bootstrap_samples: int = 4000,
    bootstrap_seed: int = 0,
) -> StateAwareOracleAnalysis:
    """Compare a global fixed recipe with the per-state factorial oracle."""

    valid = [record for record in records if record.valid_terminal]
    if not valid:
        raise ValueError("state-aware oracle requires terminal records")
    costs: dict[tuple[str, str, str], float] = {}
    recipes = sorted({record.recipe_id for record in valid})
    state_ids = sorted({record.state_id for record in valid})
    tape_ids_by_state: dict[str, set[str]] = {}
    for record in valid:
        assert record.terminal_makespan is not None
        key = record.state_id, record.tape_id, record.recipe_id
        if key in costs:
            raise ValueError(f"duplicate oracle outcome: {key!r}")
        costs[key] = float(record.terminal_makespan)
        tape_ids_by_state.setdefault(record.state_id, set()).add(
            record.tape_id
        )
    for state_id in state_ids:
        for tape_id in tape_ids_by_state[state_id]:
            missing = [
                recipe_id
                for recipe_id in recipes
                if (state_id, tape_id, recipe_id) not in costs
            ]
            if missing:
                raise ValueError(
                    f"incomplete factorial cells for {state_id}/{tape_id}: "
                    f"{missing!r}"
                )

    global_means = {
        recipe_id: float(
            np.mean(
                [
                    value
                    for (state_id, _tape_id, candidate), value in costs.items()
                    if state_id in state_ids and candidate == recipe_id
                ]
            )
        )
        for recipe_id in recipes
    }
    global_best = min(recipes, key=lambda item: (global_means[item], item))
    state_best = {}
    advantages = {}
    for state_id in state_ids:
        state_means = {
            recipe_id: float(
                np.mean(
                    [
                        costs[(state_id, tape_id, recipe_id)]
                        for tape_id in sorted(tape_ids_by_state[state_id])
                    ]
                )
            )
            for recipe_id in recipes
        }
        best = min(recipes, key=lambda item: (state_means[item], item))
        state_best[state_id] = best
        differences = [
            costs[(state_id, tape_id, global_best)]
            - costs[(state_id, tape_id, best)]
            for tape_id in sorted(tape_ids_by_state[state_id])
        ]
        advantages[state_id] = float(np.mean(differences))

    values = np.asarray(
        [advantages[state_id] for state_id in state_ids],
        dtype=float,
    )
    rng = np.random.default_rng(int(bootstrap_seed))
    indices = rng.integers(
        0,
        len(values),
        size=(int(bootstrap_samples), len(values)),
    )
    bootstrap = values[indices].mean(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    counts = Counter(state_best.values())
    return StateAwareOracleAnalysis(
        global_best_recipe=global_best,
        state_best_recipes=state_best,
        best_recipe_counts=dict(counts),
        best_recipe_diversity=len(counts),
        state_advantages=advantages,
        mean_advantage=float(np.mean(values)),
        bootstrap_low=float(low),
        bootstrap_high=float(high),
    )


def effect_sign_reversals(
    records: tuple[FactorialEffectRecord, ...]
    | list[FactorialEffectRecord],
    *,
    tolerance: float = 1e-9,
) -> dict[str, dict[str, Any]]:
    by_effect: dict[str, list[FactorialEffectRecord]] = {}
    for record in records:
        by_effect.setdefault(record.effect_name, []).append(record)
    result = {}
    for effect_name, effect_records in sorted(by_effect.items()):
        positive = sorted(
            record.state_id
            for record in effect_records
            if record.mean_effect > tolerance
        )
        negative = sorted(
            record.state_id
            for record in effect_records
            if record.mean_effect < -tolerance
        )
        zero = sorted(
            record.state_id
            for record in effect_records
            if abs(record.mean_effect) <= tolerance
        )
        result[effect_name] = {
            "sign_reversal": bool(positive and negative),
            "positive_states": positive,
            "negative_states": negative,
            "zero_states": zero,
        }
    return result
