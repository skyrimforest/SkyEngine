#!/usr/bin/env python3
"""Aggregate R1 paired cascade experiments and evaluate preregistered gates."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


REQUIRED_COMPARISONS = {
    "temporary_obstacle": ("U0", "U1"),
    "agv_breakdown": ("U1", "U2"),
    "machine_breakdown": ("U2", "U3"),
}


def _bootstrap_ci(
    values: list[float],
    iterations: int = 20000,
    seed: int = 20260802,
) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    size = len(values)
    means = sorted(
        sum(values[rng.randrange(size)] for _ in range(size)) / size
        for _ in range(iterations)
    )
    return (
        means[int(0.025 * (iterations - 1))],
        means[int(0.975 * (iterations - 1))],
    )


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def load_results(paths: list[Path]) -> list[dict]:
    cases = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for error in payload.get("errors", []):
            cases.append({"_source": str(path), "_error": error})
        for case in payload.get("cases", []):
            row = dict(case)
            row["_source"] = str(path)
            cases.append(row)
    return cases


def analyze(cases: list[dict]) -> dict:
    errors = [case["_error"] for case in cases if "_error" in case]
    valid_cases = [case for case in cases if "_error" not in case]
    episodes = [
        {
            "family": case["family"],
            "topology": case["topology"],
            "seed": case["seed"],
            "route_solver": case["route_solver"],
            **experiment,
        }
        for case in valid_cases
        for experiment in case.get("experiments", [])
    ]
    complete_count = sum(row["outcome"]["done"] for row in episodes)
    completion_rate = complete_count / max(len(episodes), 1)

    cascade_by_type = {
        event_type: sum(
            row["cascade"]["auditable_cascade"]
            for row in episodes
            if row["event_type"] == event_type
        )
        for event_type in REQUIRED_COMPARISONS
    }

    disturbed_cells = defaultdict(list)
    for row in episodes:
        if row["strategy"] != "U0":
            continue
        disturbed_cells[
            row["event_type"],
            row["family"],
            row["topology"],
        ].append(float(row["cascade"]["makespan_loss_vs_twin"]))
    positive_cells = [
        {
            "event_type": event_type,
            "family": family,
            "topology": topology,
            "mean_makespan_loss": _mean(values),
        }
        for (event_type, family, topology), values in sorted(
            disturbed_cells.items()
        )
        if _mean(values) > 0
    ]
    positive_families = {row["family"] for row in positive_cells}
    positive_topologies = {row["topology"] for row in positive_cells}

    indexed = defaultdict(dict)
    for row in episodes:
        key = (
            row["family"],
            row["topology"],
            row["seed"],
            row["event_type"],
            row["severity"],
            row["route_solver"],
        )
        indexed[key][row["strategy"]] = row

    comparisons = {}
    for event_type, (lower_action, higher_action) in (
        REQUIRED_COMPARISONS.items()
    ):
        values = []
        for key, strategies in indexed.items():
            if key[3] != event_type:
                continue
            if lower_action not in strategies or higher_action not in strategies:
                continue
            lower = strategies[lower_action]["outcome"]
            higher = strategies[higher_action]["outcome"]
            values.append(
                float(lower["makespan"]) - float(higher["makespan"])
            )
        ci_low, ci_high = _bootstrap_ci(values)
        comparisons[event_type] = {
            "lower_action": lower_action,
            "higher_action": higher_action,
            "paired_count": len(values),
            "mean_makespan_improvement": _mean(values),
            "win_count": sum(value > 0 for value in values),
            "tie_count": sum(value == 0 for value in values),
            "loss_count": sum(value < 0 for value in values),
            "bootstrap_95_ci": [ci_low, ci_high],
            "ci_lower_positive": ci_low > 0,
        }

    main_episodes = [
        row for row in episodes if row["route_solver"] == "reservation_astar"
    ]
    rolling_episodes = [
        row for row in episodes if row["route_solver"] == "rolling_mapf_http"
    ]
    rolling_direction = {}
    for event_type, (lower_action, higher_action) in (
        REQUIRED_COMPARISONS.items()
    ):
        values = []
        rolling_index = defaultdict(dict)
        for row in rolling_episodes:
            key = (
                row["family"],
                row["topology"],
                row["seed"],
                row["event_type"],
                row["severity"],
            )
            rolling_index[key][row["strategy"]] = row
        for key, strategies in rolling_index.items():
            if (
                key[3] == event_type
                and lower_action in strategies
                and higher_action in strategies
            ):
                values.append(
                    strategies[lower_action]["outcome"]["makespan"]
                    - strategies[higher_action]["outcome"]["makespan"]
                )
        rolling_direction[event_type] = {
            "paired_count": len(values),
            "mean_makespan_improvement": _mean(values),
            "direction_positive": bool(values) and _mean(values) > 0,
        }

    target_missing = [
        {
            "family": case["family"],
            "topology": case["topology"],
            "seed": case["seed"],
            "missing": case["target_discovery"]["missing_event_types"],
        }
        for case in valid_cases
        if case["target_discovery"]["missing_event_types"]
    ]
    gate_checks = {
        "episode_completion_at_least_95pct": completion_rate >= 0.95,
        "all_disruption_types_have_auditable_cascade": all(
            cascade_by_type.values()
        ),
        "positive_loss_across_two_families_and_topologies": (
            len(positive_families) >= 2 and len(positive_topologies) >= 2
        ),
        "all_hierarchical_comparison_ci_lower_bounds_positive": all(
            row["ci_lower_positive"] for row in comparisons.values()
        ),
        "rolling_lg_lacam_direction_consistent": (
            bool(rolling_episodes)
            and all(
                row["direction_positive"]
                for row in rolling_direction.values()
            )
        ),
        "no_execution_errors": not errors,
        "all_targets_found": not target_missing,
    }
    return {
        "schema_version": "skycausal.r1-analysis.v1",
        "case_count": len(valid_cases),
        "error_count": len(errors),
        "episode_count": len(episodes),
        "main_episode_count": len(main_episodes),
        "rolling_episode_count": len(rolling_episodes),
        "episode_completion_rate": completion_rate,
        "cascade_count_by_type": cascade_by_type,
        "positive_disturbance_cells": positive_cells,
        "hierarchical_comparisons": comparisons,
        "rolling_direction_check": rolling_direction,
        "target_discovery_failures": target_missing,
        "errors": errors,
        "gate_checks": gate_checks,
        "r1_status": (
            "PASSED_FOR_R2"
            if all(gate_checks.values())
            else "NOT_PASSED"
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(load_results(args.inputs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, sort_keys=True))
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
