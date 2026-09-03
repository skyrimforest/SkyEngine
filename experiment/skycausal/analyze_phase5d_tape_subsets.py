"""All-subset robustness supplement for Phase 5D few-Tape recovery."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiment.skycausal.causal_factorial.analysis import _effect_values
from experiment.skycausal.solver_recipe import canonical_hash


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = (
    REPO_ROOT
    / "experiment/skycausal/results/"
    "phase5d_factorial_causal_pilot_20260814"
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sign(value: float, tolerance: float = 1e-9) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def _correlation(left: list[float], right: list[float]) -> float:
    if np.std(left) <= 1e-12 or np.std(right) <= 1e-12:
        return float(np.allclose(left, right))
    return float(np.corrcoef(left, right)[0, 1])


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "p05": float(np.quantile(array, 0.05)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def _best_set(costs: dict[str, float]) -> set[str]:
    best = min(costs.values())
    return {
        recipe_id
        for recipe_id, value in costs.items()
        if abs(value - best) <= 1e-9
    }


def run(results: Path) -> dict[str, Any]:
    dataset = _load(results / "raw_outcomes.json")
    records = dataset["records"]
    states = sorted({row["state_id"] for row in records})
    tapes = sorted({row["tape_id"] for row in records})
    recipes = sorted({row["recipe_id"] for row in records})
    by_cell = {
        (row["state_id"], row["tape_id"], row["recipe_id"]): float(
            row["terminal_makespan"]
        )
        for row in records
    }
    configuration = {
        row["recipe_id"]: (row["assigner_level"], row["mapf_level"])
        for row in records
    }

    effects_by_state_tape = {}
    for state_id in states:
        for tape_id in tapes:
            cells = {
                configuration[recipe_id]: by_cell[
                    (state_id, tape_id, recipe_id)
                ]
                for recipe_id in recipes
            }
            effects_by_state_tape[(state_id, tape_id)] = _effect_values(cells)
    effect_names = sorted(
        next(iter(effects_by_state_tape.values()))
    )
    full_effects = {
        (state_id, effect_name): float(
            np.mean(
                [
                    effects_by_state_tape[
                        (state_id, tape_id)
                    ][effect_name]
                    for tape_id in tapes
                ]
            )
        )
        for state_id in states
        for effect_name in effect_names
    }
    full_best = {
        state_id: _best_set(
            {
                recipe_id: float(
                    np.mean(
                        [
                            by_cell[(state_id, tape_id, recipe_id)]
                            for tape_id in tapes
                        ]
                    )
                )
                for recipe_id in recipes
            }
        )
        for state_id in states
    }

    rows = []
    for count in (2, 4, 8):
        if count > len(tapes):
            continue
        correlation_values = []
        sign_values = []
        interaction_sign_values = []
        best_values = []
        for subset in combinations(tapes, count):
            subset_effects = {
                (state_id, effect_name): float(
                    np.mean(
                        [
                            effects_by_state_tape[
                                (state_id, tape_id)
                            ][effect_name]
                            for tape_id in subset
                        ]
                    )
                )
                for state_id in states
                for effect_name in effect_names
            }
            keys = sorted(full_effects)
            reference = [full_effects[key] for key in keys]
            estimated = [subset_effects[key] for key in keys]
            correlation_values.append(_correlation(reference, estimated))
            sign_values.append(
                float(
                    np.mean(
                        [
                            _sign(full_effects[key])
                            == _sign(subset_effects[key])
                            for key in keys
                        ]
                    )
                )
            )
            interaction_keys = [
                key
                for key in keys
                if key[1].startswith("interaction:")
            ]
            interaction_sign_values.append(
                float(
                    np.mean(
                        [
                            _sign(full_effects[key])
                            == _sign(subset_effects[key])
                            for key in interaction_keys
                        ]
                    )
                )
            )
            recovered = []
            for state_id in states:
                subset_best = _best_set(
                    {
                        recipe_id: float(
                            np.mean(
                                [
                                    by_cell[
                                        (state_id, tape_id, recipe_id)
                                    ]
                                    for tape_id in subset
                                ]
                            )
                        )
                        for recipe_id in recipes
                    }
                )
                recovered.append(
                    float(bool(full_best[state_id] & subset_best))
                )
            best_values.append(float(np.mean(recovered)))
        rows.append(
            {
                "tape_count": count,
                "subset_count": len(correlation_values),
                "effect_correlation": _summary(correlation_values),
                "sign_accuracy": _summary(sign_values),
                "interaction_sign_accuracy": _summary(
                    interaction_sign_values
                ),
                "best_configuration_recovery": _summary(best_values),
            }
        )
    payload = {
        "schema_version": "skycausal.tape-subset-robustness.v1",
        "dataset_semantic_hash": dataset["semantic_hash"],
        "method": "all combinations of shared Tape IDs",
        "rows": rows,
    }
    payload["analysis_hash"] = canonical_hash(payload)
    _atomic_json(results / "tape_subset_robustness.json", payload)
    return payload


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    return parser.parse_args()


if __name__ == "__main__":
    print(
        json.dumps(
            run(parse_args().results.resolve()),
            indent=2,
            sort_keys=True,
        )
    )
