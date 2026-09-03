"""Tie-aware Phase 5C recovery, regret and statistical summaries."""

from __future__ import annotations

import math
import random
from statistics import mean, median, pstdev
from typing import Any


def evaluate_result(result, backend) -> dict[str, Any]:
    regret = float(result.selected_terminal_cost) - float(
        backend.optimal_cost
    )
    if regret < -1e-9:
        raise ValueError(
            "negative regret indicates oracle mismatch or score bug"
        )
    regret = max(0.0, regret)
    return {
        "regret": regret,
        "first_action_recovery": (
            result.selected_action.action_id
            in set(backend.optimal_first_action_ids)
        ),
        "path_recovery": (
            result.selected_path_id in set(backend.optimal_path_ids)
        ),
        "oracle_cost": backend.optimal_cost,
        "optimal_first_action_ids": list(
            backend.optimal_first_action_ids
        ),
        "optimal_path_ids": list(backend.optimal_path_ids),
    }


def bootstrap_mean_ci(
    values,
    *,
    seed: int = 42,
    samples: int = 2000,
) -> list[float] | None:
    values = tuple(float(item) for item in values)
    if not values:
        return None
    if len(values) == 1:
        return [values[0], values[0]]
    rng = random.Random(int(seed))
    estimates = sorted(
        mean(rng.choice(values) for _ in values)
        for _ in range(int(samples))
    )
    return [
        float(estimates[int(0.025 * (len(estimates) - 1))]),
        float(estimates[int(0.975 * (len(estimates) - 1))]),
    ]


def _percentile(values, probability: float) -> float | None:
    ordered = sorted(float(item) for item in values)
    if not ordered:
        return None
    index = int(math.ceil(probability * len(ordered))) - 1
    return ordered[max(0, min(index, len(ordered) - 1))]


def summarize_records(records) -> dict[str, Any]:
    records = tuple(records)
    regrets = [float(item["regret"]) for item in records]
    return {
        "sample_count": len(records),
        "mean_regret": mean(regrets) if regrets else None,
        "median_regret": median(regrets) if regrets else None,
        "standard_deviation_regret": (
            pstdev(regrets) if len(regrets) > 1 else 0.0
        ),
        "bootstrap_95_ci_mean_regret": bootstrap_mean_ci(regrets),
        "p90_regret": _percentile(regrets, 0.90),
        "max_regret": max(regrets) if regrets else None,
        "failure_count": sum(bool(item.get("failure")) for item in records),
        "first_action_recovery_rate": (
            mean(
                float(bool(item["first_action_recovery"]))
                for item in records
            )
            if records
            else None
        ),
        "path_recovery_rate": (
            mean(float(bool(item["path_recovery"])) for item in records)
            if records
            else None
        ),
        "mean_rollouts": (
            mean(float(item["rollout_count"]) for item in records)
            if records
            else None
        ),
        "mean_transition_calls": (
            mean(float(item["transition_count"]) for item in records)
            if records
            else None
        ),
        "mean_simulated_steps": (
            mean(float(item["simulated_steps"]) for item in records)
            if records
            else None
        ),
        "mean_solver_calls": (
            mean(float(item["solver_calls"]) for item in records)
            if records
            else None
        ),
        "mean_runtime_ms": (
            mean(float(item["runtime_ms"]) for item in records)
            if records
            else None
        ),
    }
