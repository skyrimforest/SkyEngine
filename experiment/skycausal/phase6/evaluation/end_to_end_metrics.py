"""Paired Phase 6 summaries and compute-makespan Pareto analysis."""

from __future__ import annotations

from collections import defaultdict
import math
import random
from statistics import mean, median, pstdev
from typing import Any


def bootstrap_mean_ci(
    values,
    *,
    seed: int = 42,
    samples: int = 2000,
):
    values = [float(item) for item in values]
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
        estimates[int(0.025 * (len(estimates) - 1))],
        estimates[int(0.975 * (len(estimates) - 1))],
    ]


def _percentile(values, probability):
    ordered = sorted(float(item) for item in values)
    if not ordered:
        return None
    index = int(math.ceil(probability * len(ordered))) - 1
    return ordered[max(0, min(index, len(ordered) - 1))]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    terminal = [
        row for row in rows if row["terminal_makespan"] is not None
    ]
    makespans = [float(row["terminal_makespan"]) for row in terminal]
    evaluation_makespans = [
        float(row["evaluation_makespan"]) for row in rows
    ]
    output = {
        "episode_count": len(rows),
        "terminal_count": len(terminal),
        "failure_count": len(rows) - len(terminal),
        "mean_terminal_makespan": mean(makespans) if makespans else None,
        "median_terminal_makespan": (
            median(makespans) if makespans else None
        ),
        "std_terminal_makespan": (
            pstdev(makespans) if len(makespans) > 1 else 0.0
        ),
        "mean_evaluation_makespan": mean(evaluation_makespans),
        "median_evaluation_makespan": median(evaluation_makespans),
        "std_evaluation_makespan": (
            pstdev(evaluation_makespans)
            if len(evaluation_makespans) > 1
            else 0.0
        ),
        "bootstrap_95_ci_mean_evaluation_makespan": bootstrap_mean_ci(
            evaluation_makespans
        ),
        "mean_search_calls": mean(
            float(row["optimization_search_count"]) for row in rows
        ),
        "mean_safety_interventions": mean(
            float(row["safety_intervention_count"]) for row in rows
        ),
        "mean_rollouts": mean(float(row["rollout_count"]) for row in rows),
        "mean_transition_calls": mean(
            float(row["transition_count"]) for row in rows
        ),
        "mean_simulated_steps": mean(
            float(row["simulated_steps"]) for row in rows
        ),
        "mean_solver_calls": mean(
            float(row["solver_calls"]) for row in rows
        ),
        "mean_switches": mean(float(row["switch_count"]) for row in rows),
        "p50_decision_latency_ms": _percentile(
            [
                latency
                for row in rows
                for latency in row["decision_latencies_ms"]
            ],
            0.50,
        ),
        "p95_decision_latency_ms": _percentile(
            [
                latency
                for row in rows
                for latency in row["decision_latencies_ms"]
            ],
            0.95,
        ),
        "max_decision_latency_ms": max(
            (
                latency
                for row in rows
                for latency in row["decision_latencies_ms"]
            ),
            default=None,
        ),
    }
    return output


def aggregate(
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    output = {}
    for policy_id in sorted({row["policy"]["policy_id"] for row in rows}):
        policy_rows = [
            row
            for row in rows
            if row["policy"]["policy_id"] == policy_id
        ]
        output[policy_id] = {
            "all": summarize(policy_rows),
            "no_failure": summarize(
                [
                    row
                    for row in policy_rows
                    if row["failure_class"] == "no_failure"
                ]
            ),
            "failure_recovery": summarize(
                [
                    row
                    for row in policy_rows
                    if row["failure_class"] == "failure_recovery"
                ]
            ),
        }
    return output


def paired_difference(
    rows: list[dict[str, Any]],
    left_policy: str,
    right_policy: str,
) -> dict[str, Any]:
    by_policy = defaultdict(dict)
    for row in rows:
        by_policy[row["policy"]["policy_id"]][row["episode_id"]] = row
    left = by_policy[left_policy]
    right = by_policy[right_policy]
    if set(left) != set(right):
        raise ValueError("paired policies do not cover identical episodes")
    differences = []
    better = tie = worse = 0
    for episode_id in sorted(left):
        left_value = left[episode_id]["evaluation_makespan"]
        right_value = right[episode_id]["evaluation_makespan"]
        difference = float(left_value) - float(right_value)
        differences.append(difference)
        better += difference < 0
        tie += difference == 0
        worse += difference > 0
    return {
        "left_policy": left_policy,
        "right_policy": right_policy,
        "sample_count": len(differences),
        "mean_makespan_difference": mean(differences),
        "median_makespan_difference": median(differences),
        "std_makespan_difference": (
            pstdev(differences) if len(differences) > 1 else 0.0
        ),
        "bootstrap_95_ci_mean_difference": bootstrap_mean_ci(
            differences,
            seed=42 + len(left_policy) + len(right_policy),
        ),
        "left_better_count": better,
        "tie_count": tie,
        "left_worse_count": worse,
        "differences": differences,
    }


def pareto_frontier(
    aggregate_rows: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    points = {
        policy_id: (
            float(groups["all"]["mean_evaluation_makespan"]),
            float(groups["all"]["mean_simulated_steps"]),
        )
        for policy_id, groups in aggregate_rows.items()
    }
    efficient = []
    dominated = {}
    for policy, (makespan, compute) in points.items():
        dominators = [
            other
            for other, (other_makespan, other_compute) in points.items()
            if other != policy
            and other_makespan <= makespan
            and other_compute <= compute
            and (
                other_makespan < makespan
                or other_compute < compute
            )
        ]
        if dominators:
            dominated[policy] = sorted(dominators)
        else:
            efficient.append(policy)
    return {
        "points": {
            policy: {
                "mean_evaluation_makespan": values[0],
                "mean_simulated_steps": values[1],
            }
            for policy, values in sorted(points.items())
        },
        "pareto_efficient": sorted(efficient),
        "pareto_dominated": dominated,
    }
