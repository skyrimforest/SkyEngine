"""Few-Tape and probe-cell recovery gates for Phase 5D-Formal."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import random
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from experiment.skycausal.causal_factorial.analysis import _effect_values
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
from experiment.skycausal.causal_factorial.formal_protocol import (
    PROBE_GATE_THRESHOLDS,
    PROBE_TAPE_COUNTS,
)
from experiment.skycausal.solver_recipe import canonical_hash


PROBE_SET_SCHEMA_VERSION = "skycausal.phase5d-formal-probe-gate.v1"

CELL_ORDER = (
    ("nearest", "reservation_astar"),
    ("nearest", "liveness_guard"),
    ("hungarian", "reservation_astar"),
    ("hungarian", "liveness_guard"),
    ("urgency", "reservation_astar"),
    ("urgency", "liveness_guard"),
)

PROBE_CELL_SETS = {
    "P2": (
        ("nearest", "reservation_astar"),
        ("urgency", "liveness_guard"),
    ),
    "P3": (
        ("nearest", "reservation_astar"),
        ("urgency", "reservation_astar"),
        ("nearest", "liveness_guard"),
    ),
    "P4": (
        ("nearest", "reservation_astar"),
        ("hungarian", "reservation_astar"),
        ("urgency", "reservation_astar"),
        ("nearest", "liveness_guard"),
    ),
    "P5": (
        ("nearest", "reservation_astar"),
        ("hungarian", "reservation_astar"),
        ("urgency", "reservation_astar"),
        ("nearest", "liveness_guard"),
        ("urgency", "liveness_guard"),
    ),
    "P6": CELL_ORDER,
}


def _sign(value: float, tolerance: float = 1e-9) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def _correlation(left: Sequence[float], right: Sequence[float]) -> float:
    lhs = np.asarray(left, dtype=float)
    rhs = np.asarray(right, dtype=float)
    if len(lhs) <= 1:
        return 1.0
    if np.std(lhs) <= 1e-12 or np.std(rhs) <= 1e-12:
        return float(np.allclose(lhs, rhs))
    return float(np.corrcoef(lhs, rhs)[0, 1])


def _summary(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    if len(array) == 0:
        raise ValueError("probe summary requires values")
    return {
        "mean": float(np.mean(array)),
        "p05": float(np.quantile(array, 0.05)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def _subsets(
    tape_ids: Sequence[str],
    count: int,
    *,
    seed: int,
    maximum: int,
) -> tuple[tuple[str, ...], ...]:
    ordered = tuple(sorted(tape_ids))
    total = math_comb(len(ordered), int(count))
    if total <= maximum:
        return tuple(combinations(ordered, int(count)))
    rng = random.Random(int(seed) + 7919 * int(count))
    selected = set()
    while len(selected) < int(maximum):
        selected.add(tuple(sorted(rng.sample(ordered, int(count)))))
    return tuple(sorted(selected))


def math_comb(total: int, selected: int) -> int:
    if selected < 0 or selected > total:
        return 0
    numerator = 1
    denominator = 1
    for index in range(1, selected + 1):
        numerator *= total - selected + index
        denominator *= index
    return numerator // denominator


def _group_records(
    records: Iterable[FactorialCausalRecord],
) -> tuple[
    dict[str, dict[str, dict[tuple[str, str], FactorialCausalRecord]]],
    dict[tuple[str, str], str],
]:
    grouped: dict[
        str,
        dict[str, dict[tuple[str, str], FactorialCausalRecord]],
    ] = defaultdict(lambda: defaultdict(dict))
    recipe_by_cell = {}
    for record in records:
        if not record.valid_terminal:
            raise ValueError("probe gate requires complete terminal records")
        cell = (record.assigner_level, record.mapf_level)
        grouped[record.state_id][record.tape_id][cell] = record
        current = recipe_by_cell.setdefault(cell, record.recipe_id)
        if current != record.recipe_id:
            raise ValueError("factorial cell maps to multiple recipes")
    for state_id, tapes in grouped.items():
        for tape_id, cells in tapes.items():
            if set(cells) != set(CELL_ORDER):
                raise ValueError(
                    f"incomplete factorial cells: {state_id}/{tape_id}"
                )
    return (
        {
            state_id: {
                tape_id: dict(cells)
                for tape_id, cells in sorted(tapes.items())
            }
            for state_id, tapes in sorted(grouped.items())
        },
        recipe_by_cell,
    )


def _cell_means(
    state_tapes: Mapping[
        str,
        Mapping[tuple[str, str], FactorialCausalRecord],
    ],
    tape_ids: Sequence[str],
) -> dict[tuple[str, str], float]:
    return {
        cell: float(
            np.mean(
                [
                    state_tapes[tape_id][cell].terminal_makespan
                    for tape_id in tape_ids
                ]
            )
        )
        for cell in CELL_ORDER
    }


def _best_set(
    costs: Mapping[tuple[str, str], float],
    *,
    tolerance: float = 1e-9,
) -> set[tuple[str, str]]:
    minimum = min(costs.values())
    return {
        cell
        for cell, value in costs.items()
        if abs(float(value) - minimum) <= tolerance
    }


def _top_two(
    costs: Mapping[tuple[str, str], float],
) -> set[tuple[str, str]]:
    return set(
        sorted(costs, key=lambda cell: (float(costs[cell]), cell))[:2]
    )


def _recovery_metrics(
    grouped: Mapping[
        str,
        Mapping[str, Mapping[tuple[str, str], FactorialCausalRecord]],
    ],
    *,
    selected_tapes: Sequence[str],
    full_tapes: Sequence[str],
) -> dict[str, float]:
    selected_effects = []
    full_effects = []
    signs = []
    interaction_signs = []
    best = []
    top_two = []
    for state_tapes in grouped.values():
        selected_cells = _cell_means(state_tapes, selected_tapes)
        full_cells = _cell_means(state_tapes, full_tapes)
        selected_state_effects = _effect_values(selected_cells)
        full_state_effects = _effect_values(full_cells)
        for effect_name in sorted(full_state_effects):
            estimate = selected_state_effects[effect_name]
            reference = full_state_effects[effect_name]
            selected_effects.append(estimate)
            full_effects.append(reference)
            agreement = float(_sign(estimate) == _sign(reference))
            signs.append(agreement)
            if effect_name.startswith("interaction:"):
                interaction_signs.append(agreement)
        best.append(
            float(bool(_best_set(selected_cells) & _best_set(full_cells)))
        )
        top_two.append(
            len(_top_two(selected_cells) & _top_two(full_cells)) / 2.0
        )
    return {
        "effect_correlation": _correlation(
            selected_effects,
            full_effects,
        ),
        "effect_sign_accuracy": float(np.mean(signs)),
        "interaction_sign_accuracy": float(np.mean(interaction_signs)),
        "best_configuration_recovery": float(np.mean(best)),
        "top2_configuration_recovery": float(np.mean(top_two)),
    }


def few_tape_recovery(
    records: Sequence[FactorialCausalRecord],
    *,
    seed: int,
    maximum_subsets: int = 512,
) -> dict[str, Any]:
    grouped, _recipe_by_cell = _group_records(records)
    tape_sequences = {
        tuple(sorted(tapes)) for tapes in grouped.values()
    }
    if len(tape_sequences) != 1:
        raise ValueError("formal states do not share Tape IDs")
    full_tapes = next(iter(tape_sequences))
    rows = []
    for count in PROBE_TAPE_COUNTS:
        subsets = _subsets(
            full_tapes,
            count,
            seed=seed,
            maximum=maximum_subsets,
        )
        metrics = [
            _recovery_metrics(
                grouped,
                selected_tapes=subset,
                full_tapes=full_tapes,
            )
            for subset in subsets
        ]
        rows.append(
            {
                "tape_count": count,
                "subset_count": len(subsets),
                **{
                    name: _summary([row[name] for row in metrics])
                    for name in metrics[0]
                },
            }
        )
    payload = {
        "schema_version": "skycausal.phase5d-formal-few-tape.v1",
        "reference_tape_count": len(full_tapes),
        "subset_policy": {
            "k1_k2": "exhaustive",
            "k4_k8_k12": (
                f"deterministic_random_max_{maximum_subsets}"
            ),
            "seed": int(seed),
            "prefix_only": False,
        },
        "rows": rows,
    }
    payload["analysis_hash"] = canonical_hash(payload)
    return payload


def _factor_row(cell: tuple[str, str]) -> dict[str, str]:
    return {"assigner": cell[0], "mapf": cell[1]}


def _predicted_cells(
    observed: Mapping[tuple[str, str], float],
) -> dict[tuple[str, str], float]:
    estimator = FactorialContrastEstimator(
        {
            "assigner": ASSIGNER_LEVELS,
            "mapf": MAPF_LEVELS,
        }
    )
    include_interactions = len(observed) >= 5
    model = estimator.fit(
        [_factor_row(cell) for cell in observed],
        [observed[cell] for cell in observed],
        include_interactions=include_interactions,
    )
    return {
        cell: model.predict(_factor_row(cell)) for cell in CELL_ORDER
    }


def _cell_ablation_metrics(
    grouped: Mapping[
        str,
        Mapping[str, Mapping[tuple[str, str], FactorialCausalRecord]],
    ],
    *,
    selected_tapes: Sequence[str],
    full_tapes: Sequence[str],
    selected_cells: Sequence[tuple[str, str]],
) -> dict[str, float]:
    signs = []
    interaction_signs = []
    best = []
    top_two = []
    simulated_steps = []
    for state_tapes in grouped.values():
        selected_means = _cell_means(state_tapes, selected_tapes)
        observed = {
            cell: selected_means[cell] for cell in selected_cells
        }
        predicted = _predicted_cells(observed)
        reference = _cell_means(state_tapes, full_tapes)
        predicted_effects = _effect_values(predicted)
        reference_effects = _effect_values(reference)
        for effect_name in sorted(reference_effects):
            agreement = float(
                _sign(predicted_effects[effect_name])
                == _sign(reference_effects[effect_name])
            )
            signs.append(agreement)
            if effect_name.startswith("interaction:"):
                interaction_signs.append(agreement)
        best.append(float(bool(_best_set(predicted) & _best_set(reference))))
        top_two.append(
            len(_top_two(predicted) & _top_two(reference)) / 2.0
        )
        simulated_steps.append(
            float(
                sum(
                    state_tapes[tape_id][cell].simulated_steps
                    for tape_id in selected_tapes
                    for cell in selected_cells
                )
            )
        )
    return {
        "effect_sign_accuracy": float(np.mean(signs)),
        "interaction_sign_accuracy": float(np.mean(interaction_signs)),
        "best_configuration_recovery": float(np.mean(best)),
        "top2_configuration_recovery": float(np.mean(top_two)),
        "mean_simulated_steps": float(np.mean(simulated_steps)),
    }


def probe_cell_ablation(
    records: Sequence[FactorialCausalRecord],
    *,
    seed: int,
    maximum_subsets: int = 128,
) -> dict[str, Any]:
    grouped, recipe_by_cell = _group_records(records)
    tape_sequences = {
        tuple(sorted(tapes)) for tapes in grouped.values()
    }
    if len(tape_sequences) != 1:
        raise ValueError("formal states do not share Tape IDs")
    full_tapes = next(iter(tape_sequences))
    rows = []
    for probe_name, selected_cells in sorted(
        PROBE_CELL_SETS.items(),
        key=lambda item: len(item[1]),
    ):
        for tape_count in (1, 2, 4):
            subsets = _subsets(
                full_tapes,
                tape_count,
                seed=seed + len(selected_cells),
                maximum=maximum_subsets,
            )
            metrics = [
                _cell_ablation_metrics(
                    grouped,
                    selected_tapes=subset,
                    full_tapes=full_tapes,
                    selected_cells=selected_cells,
                )
                for subset in subsets
            ]
            rows.append(
                {
                    "probe_set": probe_name,
                    "cell_count": len(selected_cells),
                    "tape_count": tape_count,
                    "branch_count": len(selected_cells) * tape_count,
                    "subset_count": len(subsets),
                    "cells": [
                        {
                            "assigner": cell[0],
                            "mapf": cell[1],
                            "recipe_id": recipe_by_cell[cell],
                        }
                        for cell in selected_cells
                    ],
                    **{
                        name: _summary([row[name] for row in metrics])
                        for name in metrics[0]
                    },
                }
            )
    passing = [
        row
        for row in rows
        if (
            row["best_configuration_recovery"]["p05"]
            >= PROBE_GATE_THRESHOLDS[
                "best_configuration_recovery"
            ]
            and row["effect_sign_accuracy"]["p05"]
            >= PROBE_GATE_THRESHOLDS["effect_sign_accuracy"]
            and row["interaction_sign_accuracy"]["p05"]
            >= PROBE_GATE_THRESHOLDS[
                "interaction_sign_accuracy"
            ]
        )
    ]
    minimum = (
        min(
            passing,
            key=lambda row: (
                row["branch_count"],
                row["mean_simulated_steps"]["mean"],
                row["cell_count"],
                row["tape_count"],
            ),
        )
        if passing
        else None
    )
    payload = {
        "schema_version": "skycausal.phase5d-formal-probe-cell.v1",
        "threshold_basis": "fifth_percentile_across_tape_subsets",
        "thresholds": dict(sorted(PROBE_GATE_THRESHOLDS.items())),
        "rows": rows,
        "minimum_usable_probe": minimum,
    }
    payload["analysis_hash"] = canonical_hash(payload)
    return payload


def probe_gate_verdict(
    few_tape: Mapping[str, Any],
    cell_ablation: Mapping[str, Any],
) -> dict[str, Any]:
    rows = {
        int(row["tape_count"]): row for row in few_tape["rows"]
    }

    def passes(count: int) -> bool:
        row = rows[count]
        return (
            row["best_configuration_recovery"]["p05"]
            >= PROBE_GATE_THRESHOLDS[
                "best_configuration_recovery"
            ]
            and row["effect_sign_accuracy"]["p05"]
            >= PROBE_GATE_THRESHOLDS["effect_sign_accuracy"]
            and row["interaction_sign_accuracy"]["p05"]
            >= PROBE_GATE_THRESHOLDS[
                "interaction_sign_accuracy"
            ]
        )

    if passes(2):
        status = "2_PROBE_CANDIDATE"
        tape_count = 2
    elif passes(4):
        status = "4_PROBE_CANDIDATE"
        tape_count = 4
    elif not passes(8):
        status = "ONLINE_PROBE_PRIOR_NO_GO"
        tape_count = None
    else:
        status = "PROBE_COST_TOO_HIGH"
        tape_count = None
    payload = {
        "status": status,
        "selected_tape_count": tape_count,
        "threshold_basis": "fifth_percentile_across_tape_subsets",
        "thresholds": dict(sorted(PROBE_GATE_THRESHOLDS.items())),
        "minimum_usable_probe": cell_ablation.get(
            "minimum_usable_probe"
        ),
    }
    payload["verdict_hash"] = canonical_hash(payload)
    return payload

