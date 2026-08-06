#!/usr/bin/env python3
"""Apply joint FJSP-MAPF admission checks to portfolio headroom rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from experiment.skycausal.analyze_portfolio_headroom import (
    _sha256_file,
    analyze_rows,
    load_rows,
)


JOINT_HEADROOM_SCHEMA_VERSION = (
    "skycausal.joint-portfolio-headroom.v2"
)


def _fjsp_deadline_accounted(row: dict) -> bool:
    control = row.get("fjsp_request_audit") or {}
    audit = control.get("deadline_audit") or {}
    if row.get("fjsp_fallback_used") is True:
        cancel = control.get("cancel") or {}
        audited_worker_error = (
            row.get("fjsp_fallback_reason") == "worker_error"
            and audit.get("status") == "completed"
            and isinstance(audit.get("returncode"), int)
            and audit.get("returncode") != 0
            and bool(control.get("request_id"))
        )
        return (
            audit.get("status")
            in {"hard_deadline_exceeded", "cancelled"}
            or cancel.get("status") in {"cancelled", "not_active"}
            or audited_worker_error
        )
    return audit.get("status") == "completed"


def _mapf_deadline_accounted(row: dict) -> bool:
    events = row.get("mapf_query_events") or []
    if not events:
        return False
    for event in events:
        if event.get("query_succeeded") is True:
            if (
                (event.get("deadline_audit") or {}).get("status")
                != "completed"
            ):
                return False
            if event.get("refinement_failure") is not None:
                refinement_audit = (
                    event.get("refinement_deadline_audit") or {}
                )
                refinement_cancel = (
                    (
                        event.get("refinement_request_control")
                        or {}
                    ).get("cancel")
                    or {}
                )
                if (
                    refinement_audit.get("status")
                    not in {
                        "hard_deadline_exceeded",
                        "cancelled",
                    }
                    and refinement_cancel.get("status")
                    not in {"cancelled", "not_active"}
                ):
                    return False
            continue
        if event.get("fallback_used") is not True:
            return False
        attempts = event.get("failure_attempts") or []
        if not attempts:
            return False
        for attempt in attempts:
            audit = attempt.get("deadline_audit") or {}
            cancel = (
                (attempt.get("request_control") or {}).get("cancel")
                or {}
            )
            if audit.get("status") in {
                "hard_deadline_exceeded",
                "cancelled",
            }:
                continue
            if cancel.get("status") in {"cancelled", "not_active"}:
                continue
            not_admitted = (
                cancel.get("status") == "not_started"
                and attempt.get("failure_type") == "transport_timeout"
                and attempt.get("http_status") is None
                and "has no remaining budget"
                in str(attempt.get("exception") or "")
            )
            if not not_admitted:
                return False
    return True


def analyze_joint_rows(
    rows: Sequence[dict],
    *,
    profiles: Sequence[str] | None = None,
    cluster_fields: Sequence[str] = (
        "fjsp_instance",
        "map",
        "seed",
        "severity",
        "response_action",
    ),
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 20260805,
    minimum_non_fixed_winner_rate: float = 0.20,
    minimum_winner_profiles: int = 2,
    minimum_fjsp_winner_algorithms: int = 2,
    minimum_mapf_winner_algorithms: int = 2,
) -> dict:
    analysis = analyze_rows(
        rows,
        profiles=profiles,
        cluster_fields=cluster_fields,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        minimum_non_fixed_winner_rate=(
            minimum_non_fixed_winner_rate
        ),
        minimum_winner_profiles=minimum_winner_profiles,
    )
    selected_profiles = set(analysis["profiles"])
    components = {}
    for profile in selected_profiles:
        profile_rows = [
            row for row in rows if str(row.get("solver")) == profile
        ]
        fjsp_algorithms = {
            str(row.get("fjsp_algorithm")) for row in profile_rows
        }
        mapf_algorithms = {
            str(row.get("mapf_algorithm")) for row in profile_rows
        }
        if (
            len(fjsp_algorithms) != 1
            or "None" in fjsp_algorithms
            or len(mapf_algorithms) != 1
            or "None" in mapf_algorithms
        ):
            raise ValueError(
                f"profile {profile!r} has inconsistent component labels"
            )
        components[profile] = {
            "fjsp_algorithm": next(iter(fjsp_algorithms)),
            "mapf_algorithm": next(iter(mapf_algorithms)),
        }

    strict_profiles = analysis["strict_winner_profiles"]
    winner_fjsp = sorted(
        {
            components[profile]["fjsp_algorithm"]
            for profile in strict_profiles
        }
    )
    winner_mapf = sorted(
        {
            components[profile]["mapf_algorithm"]
            for profile in strict_profiles
        }
    )
    selected_rows = [
        row
        for row in rows
        if str(row.get("solver")) in selected_profiles
    ]
    branch_error_free = all(
        not row.get("error") for row in selected_rows
    )
    physical_invariants_passed = all(
        not row.get("failed_immediate_invariants")
        for row in selected_rows
    )
    fjsp_budget_compliant = all(
        float(row.get("fjsp_compute_time_seconds", 0.0)) * 1000
        <= int(row["fjsp_budget_ms"])
        for row in selected_rows
    )
    mapf_budget_compliant = all(
        float(row.get("mapf_max_solver_runtime_ms", 0.0))
        <= int(row["mapf_budget_ms"])
        for row in selected_rows
    )
    fjsp_deadline_accounted = all(
        _fjsp_deadline_accounted(row) for row in selected_rows
    )
    mapf_deadline_accounted = all(
        _mapf_deadline_accounted(row) for row in selected_rows
    )
    joint_checks = {
        "minimum_fjsp_winner_algorithm_diversity": (
            len(winner_fjsp) >= minimum_fjsp_winner_algorithms
        ),
        "minimum_mapf_winner_algorithm_diversity": (
            len(winner_mapf) >= minimum_mapf_winner_algorithms
        ),
        "branch_error_free": branch_error_free,
        "physical_invariants_passed": physical_invariants_passed,
        "fjsp_budget_compliant": fjsp_budget_compliant,
        "mapf_budget_compliant": mapf_budget_compliant,
        "fjsp_deadline_accounted": fjsp_deadline_accounted,
        "mapf_deadline_accounted": mapf_deadline_accounted,
        "oracle_completion_rate_one": (
            analysis["oracle_completion_rate"] == 1.0
        ),
    }
    base_passed = bool(analysis["gate_passed"])
    analysis["schema_version"] = JOINT_HEADROOM_SCHEMA_VERSION
    analysis["base_headroom_gate_passed"] = base_passed
    analysis["profile_components"] = components
    analysis["strict_winner_fjsp_algorithms"] = winner_fjsp
    analysis["strict_winner_mapf_algorithms"] = winner_mapf
    analysis["joint_thresholds"] = {
        "minimum_fjsp_winner_algorithms": (
            minimum_fjsp_winner_algorithms
        ),
        "minimum_mapf_winner_algorithms": (
            minimum_mapf_winner_algorithms
        ),
    }
    analysis["joint_gate_checks"] = joint_checks
    analysis["gate_passed"] = (
        base_passed and all(joint_checks.values())
    )
    return analysis


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--profiles")
    parser.add_argument(
        "--cluster-fields",
        default=(
            "fjsp_instance,map,seed,severity,response_action"
        ),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260805)
    parser.add_argument(
        "--minimum-non-fixed-winner-rate",
        type=float,
        default=0.20,
    )
    parser.add_argument("--minimum-winner-profiles", type=int, default=2)
    parser.add_argument(
        "--minimum-fjsp-winner-algorithms",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--minimum-mapf-winner-algorithms",
        type=int,
        default=2,
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    profiles = (
        tuple(
            value.strip()
            for value in args.profiles.split(",")
            if value.strip()
        )
        if args.profiles
        else None
    )
    cluster_fields = tuple(
        value.strip()
        for value in args.cluster_fields.split(",")
        if value.strip()
    )
    rows = load_rows(args.inputs)
    analysis = analyze_joint_rows(
        rows,
        profiles=profiles,
        cluster_fields=cluster_fields,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        minimum_non_fixed_winner_rate=(
            args.minimum_non_fixed_winner_rate
        ),
        minimum_winner_profiles=args.minimum_winner_profiles,
        minimum_fjsp_winner_algorithms=(
            args.minimum_fjsp_winner_algorithms
        ),
        minimum_mapf_winner_algorithms=(
            args.minimum_mapf_winner_algorithms
        ),
    )
    analysis["inputs"] = [
        {
            "path": str(path.resolve()),
            "sha256": _sha256_file(path),
        }
        for path in args.inputs
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "best_fixed_profile": analysis["best_fixed_profile"],
                "cluster_count": analysis["cluster_count"],
                "gate_passed": analysis["gate_passed"],
                "oracle_improvement": analysis[
                    "oracle_mean_improvement"
                ],
                "oracle_improvement_ci_95": analysis[
                    "oracle_improvement_ci_95"
                ],
                "non_fixed_winner_rate": analysis[
                    "non_fixed_winner_rate"
                ],
                "strict_winner_fjsp_algorithms": analysis[
                    "strict_winner_fjsp_algorithms"
                ],
                "strict_winner_mapf_algorithms": analysis[
                    "strict_winner_mapf_algorithms"
                ],
            },
            sort_keys=True,
        )
    )
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
