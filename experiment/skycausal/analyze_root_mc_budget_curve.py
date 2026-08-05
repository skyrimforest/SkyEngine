#!/usr/bin/env python3
"""Build a conservative Root MC wall-budget admission curve."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

from experiment.skycausal.analyze_portfolio_headroom import (
    _bootstrap_mean_ci,
    _sha256_file,
)


SCHEMA_VERSION = "skycausal.root-mc-budget-curve.v1"
INPUT_SCHEMA_VERSION = "skycausal.root-mc-generalization.v1"


def analyze_budget_curve(
    analysis: dict,
    *,
    budgets_seconds: Sequence[float],
    fallback_profile: str,
    planning_strata: int = 1,
    commit_reserve_ms: int = 100,
    cancellation_grace_ms: int = 100,
    admission_margin_ms: int = 100,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 20260805,
) -> dict:
    if analysis.get("schema_version") != INPUT_SCHEMA_VERSION:
        raise ValueError("unsupported Root MC generalization schema")
    budgets = tuple(float(value) for value in budgets_seconds)
    if not budgets or any(value <= 0 for value in budgets):
        raise ValueError("budgets must be positive")
    if list(budgets) != sorted(set(budgets)):
        raise ValueError("budgets must be unique and increasing")
    if planning_strata <= 0:
        raise ValueError("planning_strata must be positive")
    for name, value in (
        ("commit_reserve_ms", commit_reserve_ms),
        ("cancellation_grace_ms", cancellation_grace_ms),
        ("admission_margin_ms", admission_margin_ms),
    ):
        if value < 0:
            raise ValueError(f"{name} must not be negative")
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")

    profiles = list(analysis["profiles"])
    if fallback_profile not in profiles:
        raise ValueError("fallback profile is not in the action set")
    prefix_key = str(planning_strata)
    clusters = analysis["clusters"]
    if not clusters:
        raise ValueError("budget curve requires clusters")
    best_fixed = analysis["best_fixed_profile"]
    rows = []
    for budget_index, budget_seconds in enumerate(budgets):
        available_ms = (
            budget_seconds * 1000.0
            - commit_reserve_ms
            - cancellation_grace_ms
            - admission_margin_ms
        )
        if available_ms <= 0:
            raise ValueError(
                "budget does not leave positive simulation time"
            )
        selected_costs = []
        fixed_costs = []
        static_costs = []
        oracle_costs = []
        selected_profiles = []
        cluster_records = []
        for cluster in clusters:
            prefix = cluster["prefixes"][prefix_key]
            observed_wall_ms = (
                float(prefix["planning_wall_time_seconds"]) * 1000.0
            )
            root_admitted = observed_wall_ms <= available_ms
            selected_profile = (
                prefix["selected_profile"]
                if root_admitted
                else fallback_profile
            )
            selected_cost = float(
                cluster["heldout_costs"][selected_profile]
            )
            fixed_cost = float(
                cluster["heldout_costs"][best_fixed]
            )
            static_cost = float(
                cluster["static_selector"]["heldout_selected_cost"]
            )
            oracle_cost = float(cluster["heldout_oracle_cost"])
            selected_costs.append(selected_cost)
            fixed_costs.append(fixed_cost)
            static_costs.append(static_cost)
            oracle_costs.append(oracle_cost)
            selected_profiles.append(selected_profile)
            cluster_records.append(
                {
                    "cluster": cluster["cluster"],
                    "observed_planning_wall_time_seconds": (
                        prefix["planning_wall_time_seconds"]
                    ),
                    "root_admitted": root_admitted,
                    "selected_profile": selected_profile,
                    "heldout_selected_cost": selected_cost,
                }
            )
        improvements_fixed = [
            fixed - selected
            for fixed, selected in zip(fixed_costs, selected_costs)
        ]
        improvements_static = [
            static - selected
            for static, selected in zip(static_costs, selected_costs)
        ]
        fixed_ci = _bootstrap_mean_ci(
            improvements_fixed,
            samples=bootstrap_samples,
            seed=bootstrap_seed + budget_index,
        )
        static_ci = _bootstrap_mean_ci(
            improvements_static,
            samples=bootstrap_samples,
            seed=bootstrap_seed + 1000 + budget_index,
        )
        fixed_oracle_gap = float(
            np.mean(fixed_costs) - np.mean(oracle_costs)
        )
        mean_improvement = float(np.mean(improvements_fixed))
        rows.append(
            {
                "budget_seconds": budget_seconds,
                "available_simulation_ms": available_ms,
                "root_coverage_count": sum(
                    record["root_admitted"]
                    for record in cluster_records
                ),
                "root_coverage_rate": float(
                    np.mean(
                        [
                            record["root_admitted"]
                            for record in cluster_records
                        ]
                    )
                ),
                "fallback_count": sum(
                    not record["root_admitted"]
                    for record in cluster_records
                ),
                "mean_heldout_cost": float(np.mean(selected_costs)),
                "mean_improvement_vs_best_fixed": mean_improvement,
                "best_fixed_improvement_ci_95": {
                    "low": fixed_ci[0],
                    "high": fixed_ci[1],
                },
                "mean_improvement_vs_static_selector": float(
                    np.mean(improvements_static)
                ),
                "static_selector_improvement_ci_95": {
                    "low": static_ci[0],
                    "high": static_ci[1],
                },
                "oracle_regret_closed": (
                    mean_improvement / fixed_oracle_gap
                    if fixed_oracle_gap > 0
                    else 0.0
                ),
                "selection_counts": dict(Counter(selected_profiles)),
                "clusters": cluster_records,
            }
        )

    highest = rows[-1]
    mean_costs = [row["mean_heldout_cost"] for row in rows]
    checks = {
        "source_search_value_gate_passed": (
            analysis.get("gate_passed") is True
        ),
        "highest_budget_full_root_coverage": (
            highest["root_coverage_count"] == len(clusters)
        ),
        "highest_budget_beats_best_fixed": (
            highest["best_fixed_improvement_ci_95"]["low"] > 0
        ),
        "highest_budget_beats_static_selector": (
            highest["static_selector_improvement_ci_95"]["low"] > 0
        ),
        "mean_cost_nonincreasing_with_budget": all(
            current <= previous + 1e-12
            for previous, current in zip(mean_costs, mean_costs[1:])
        ),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "source_schema_version": analysis["schema_version"],
        "cluster_count": len(clusters),
        "planning_strata": planning_strata,
        "fallback_profile": fallback_profile,
        "best_fixed_profile": best_fixed,
        "budget_reserves": {
            "commit_reserve_ms": commit_reserve_ms,
            "cancellation_grace_ms": cancellation_grace_ms,
            "admission_margin_ms": admission_margin_ms,
        },
        "method": (
            "conservative replay: admit a complete observed paired "
            "stratum only when its measured wall time fits; otherwise "
            "use the declared fixed fallback"
        ),
        "rows": rows,
        "gate_checks": checks,
        "gate_passed": all(checks.values()),
    }


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--budgets-seconds", default="2,5,10,20")
    parser.add_argument("--fallback-profile", required=True)
    parser.add_argument("--planning-strata", type=int, default=1)
    parser.add_argument("--commit-reserve-ms", type=int, default=100)
    parser.add_argument(
        "--cancellation-grace-ms",
        type=int,
        default=100,
    )
    parser.add_argument("--admission-margin-ms", type=int, default=100)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260805)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    analysis = json.loads(args.input.read_text(encoding="utf-8"))
    result = analyze_budget_curve(
        analysis,
        budgets_seconds=[
            float(value)
            for value in args.budgets_seconds.split(",")
            if value.strip()
        ],
        fallback_profile=args.fallback_profile,
        planning_strata=args.planning_strata,
        commit_reserve_ms=args.commit_reserve_ms,
        cancellation_grace_ms=args.cancellation_grace_ms,
        admission_margin_ms=args.admission_margin_ms,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    result["input"] = {
        "path": str(args.input.resolve()),
        "sha256": _sha256_file(args.input),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "gate_passed": result["gate_passed"],
                "rows": [
                    {
                        "budget_seconds": row["budget_seconds"],
                        "coverage_rate": row["root_coverage_rate"],
                        "mean_heldout_cost": row[
                            "mean_heldout_cost"
                        ],
                        "improvement": row[
                            "mean_improvement_vs_best_fixed"
                        ],
                    }
                    for row in result["rows"]
                ],
            },
            sort_keys=True,
        )
    )
    print(f"WROTE {args.output}")
    if not result["gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
