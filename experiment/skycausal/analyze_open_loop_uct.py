#!/usr/bin/env python3
"""Analyze held-out open-loop UCT value against flat Root MC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from experiment.skycausal.analyze_portfolio_headroom import (
    _bootstrap_mean_ci,
    _sha256_file,
)


SCHEMA_VERSION = "skycausal.open-loop-uct-analysis.v1"
PLANNING_SCHEMA_VERSION = "skycausal.open-loop-uct-run.v1"
HELDOUT_SCHEMA_VERSION = "skycausal.open-loop-heldout.v1"


def _cluster_key(planning: dict) -> tuple[str, int]:
    return str(planning["topology"]), int(planning["seed"])


def analyze_uct_runs(
    planning_runs: Sequence[dict],
    heldout_runs: Sequence[dict],
    *,
    minimum_clusters: int = 5,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 20260805,
) -> dict:
    if minimum_clusters <= 0:
        raise ValueError("minimum_clusters must be positive")
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    planning_by_key = {}
    excluded = []
    for planning in planning_runs:
        if planning.get("schema_version") != PLANNING_SCHEMA_VERSION:
            raise ValueError("unsupported UCT planning schema")
        key = _cluster_key(planning)
        if key in planning_by_key:
            raise ValueError(f"duplicate planning cluster: {key}")
        planning_by_key[key] = planning
        if planning.get("gate_passed") is not True:
            excluded.append(
                {
                    "topology": key[0],
                    "seed": key[1],
                    "reason": "planning_gate_failed",
                    "failed_checks": sorted(
                        check
                        for check, passed in planning[
                            "gate_checks"
                        ].items()
                        if passed is not True
                    ),
                }
            )

    heldout_by_key = {}
    for heldout in heldout_runs:
        if heldout.get("schema_version") != HELDOUT_SCHEMA_VERSION:
            raise ValueError("unsupported UCT held-out schema")
        planning_path = Path(
            heldout["planning_result"]["path"]
        )
        planning_name = planning_path.name
        matches = [
            key
            for key, planning in planning_by_key.items()
            if (
                f"{key[0]}_seed{key[1]}_planning.json"
                == planning_name
            )
        ]
        if len(matches) != 1:
            raise ValueError(
                f"cannot match held-out run to planning: "
                f"{planning_name}"
            )
        key = matches[0]
        if key in heldout_by_key:
            raise ValueError(f"duplicate held-out cluster: {key}")
        heldout_by_key[key] = heldout

    rows = []
    for key, planning in sorted(planning_by_key.items()):
        if planning.get("gate_passed") is not True:
            if key in heldout_by_key:
                raise ValueError(
                    "ineligible planning cluster has held-out result"
                )
            continue
        if key not in heldout_by_key:
            raise ValueError(
                f"eligible planning cluster lacks held-out run: {key}"
            )
        heldout = heldout_by_key[key]
        if heldout.get("gate_passed") is not True:
            raise ValueError(f"held-out Gate failed for cluster: {key}")
        uct = heldout["results"]["uct"]
        flat = heldout["results"]["flat_root_monte_carlo"]
        improvement = float(
            heldout["uct_improvement_vs_flat_root"]
        )
        rows.append(
            {
                "topology": key[0],
                "seed": key[1],
                "execution_seed": int(
                    heldout["execution_seed"]
                ),
                "uct_profile_sequence": uct["profile_sequence"],
                "flat_profile_sequence": flat[
                    "profile_sequence"
                ],
                "sequence_changed": (
                    uct["profile_sequence"]
                    != flat["profile_sequence"]
                ),
                "uct_heldout_cost": float(uct["heldout_cost"]),
                "flat_heldout_cost": float(
                    flat["heldout_cost"]
                ),
                "uct_improvement_vs_flat": improvement,
                "same_physical_outcome": (
                    uct["simulation"]["metadata"][
                        "physical_outcome_hash"
                    ]
                    == flat["simulation"]["metadata"][
                        "physical_outcome_hash"
                    ]
                ),
                "planning_wall_time_seconds": float(
                    planning["search_wall_time_seconds"]
                ),
                "planning_simulation_count": sum(
                    len(evaluation["simulation_attempts"])
                    for evaluation in planning["decision"][
                        "evaluations"
                    ]
                ),
            }
        )
    improvements = [
        row["uct_improvement_vs_flat"] for row in rows
    ]
    if improvements:
        ci_low, ci_high = _bootstrap_mean_ci(
            improvements,
            samples=bootstrap_samples,
            seed=bootstrap_seed,
        )
        mean_improvement = float(np.mean(improvements))
        median_improvement = float(np.median(improvements))
    else:
        ci_low = ci_high = mean_improvement = median_improvement = 0.0
    checks = {
        "minimum_cluster_count": len(rows) >= minimum_clusters,
        "mean_improvement_positive": mean_improvement > 0,
        "cluster_bootstrap_ci_lower_positive": ci_low > 0,
        "all_planning_and_heldout_gates_passed": all(
            planning_by_key[
                (row["topology"], row["seed"])
            ]["gate_passed"]
            and heldout_by_key[
                (row["topology"], row["seed"])
            ]["gate_passed"]
            for row in rows
        ),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "eligible_cluster_count": len(rows),
        "excluded_cluster_count": len(excluded),
        "excluded_clusters": excluded,
        "mean_uct_improvement_vs_flat": mean_improvement,
        "median_uct_improvement_vs_flat": median_improvement,
        "cluster_bootstrap_ci_95": {
            "low": ci_low,
            "high": ci_high,
        },
        "uct_win_count": sum(value > 0 for value in improvements),
        "tie_count": sum(value == 0 for value in improvements),
        "uct_loss_count": sum(value < 0 for value in improvements),
        "sequence_change_rate": (
            float(np.mean([row["sequence_changed"] for row in rows]))
            if rows
            else 0.0
        ),
        "same_physical_outcome_rate": (
            float(
                np.mean(
                    [
                        row["same_physical_outcome"]
                        for row in rows
                    ]
                )
            )
            if rows
            else 0.0
        ),
        "mean_planning_wall_time_seconds": (
            float(
                np.mean(
                    [
                        row["planning_wall_time_seconds"]
                        for row in rows
                    ]
                )
            )
            if rows
            else 0.0
        ),
        "rows": rows,
        "gate_checks": checks,
        "gate_passed": all(checks.values()),
    }


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--planning-inputs",
        nargs="+",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--heldout-inputs",
        nargs="+",
        type=Path,
        required=True,
    )
    parser.add_argument("--minimum-clusters", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260805)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    planning = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in args.planning_inputs
    ]
    heldout = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in args.heldout_inputs
    ]
    result = analyze_uct_runs(
        planning,
        heldout,
        minimum_clusters=args.minimum_clusters,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    result["inputs"] = {
        "planning": [
            {
                "path": str(path.resolve()),
                "sha256": _sha256_file(path),
            }
            for path in args.planning_inputs
        ],
        "heldout": [
            {
                "path": str(path.resolve()),
                "sha256": _sha256_file(path),
            }
            for path in args.heldout_inputs
        ],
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
                "eligible_clusters": result[
                    "eligible_cluster_count"
                ],
                "excluded_clusters": result[
                    "excluded_cluster_count"
                ],
                "mean_improvement": result[
                    "mean_uct_improvement_vs_flat"
                ],
                "ci_95": result["cluster_bootstrap_ci_95"],
                "wins_ties_losses": [
                    result["uct_win_count"],
                    result["tie_count"],
                    result["uct_loss_count"],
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
