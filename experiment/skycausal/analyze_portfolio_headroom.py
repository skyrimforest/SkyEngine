#!/usr/bin/env python3
"""Analyze paired oracle headroom over a fixed solver profile portfolio."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np


HEADROOM_SCHEMA_VERSION = "skycausal.portfolio-headroom.v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cluster_key(row: dict, fields: Sequence[str]) -> tuple:
    missing = [field for field in fields if field not in row]
    if missing:
        raise ValueError(
            "row is missing cluster fields: " + ", ".join(missing)
        )
    return tuple(row[field] for field in fields)


def _finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def _profile_compute_time(row: dict) -> float:
    return float(
        row.get(
            "profile_compute_time_seconds",
            row.get("mapf_query_time_seconds", 0.0),
        )
    )


def load_rows(paths: Sequence[Path]) -> list[dict]:
    rows = []
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read result file: {path}") from exc
        if isinstance(payload, dict) and isinstance(
            payload.get("rows"),
            list,
        ):
            payload = payload["rows"]
        if not isinstance(payload, list):
            raise ValueError(f"result file must contain a list: {path}")
        for index, row in enumerate(payload):
            if not isinstance(row, dict):
                raise ValueError(
                    f"{path} row {index} must be an object"
                )
            rows.append({**row, "_source_file": str(path)})
    if not rows:
        raise ValueError("no portfolio result rows found")
    return rows


def _bootstrap_mean_ci(
    values: Sequence[float],
    *,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    if not len(array):
        raise ValueError("cannot bootstrap an empty cohort")
    if len(array) == 1:
        return float(array[0]), float(array[0])
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        len(array),
        size=(samples, len(array)),
    )
    means = array[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def analyze_rows(
    rows: Sequence[dict],
    *,
    profiles: Sequence[str] | None = None,
    cluster_fields: Sequence[str] = (
        "fjsp_instance",
        "map",
        "seed",
    ),
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 20260805,
    minimum_non_fixed_winner_rate: float = 0.20,
    minimum_winner_profiles: int = 2,
) -> dict:
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    if not 0 <= minimum_non_fixed_winner_rate <= 1:
        raise ValueError(
            "minimum_non_fixed_winner_rate must be in [0, 1]"
        )
    selected_profiles = (
        tuple(str(profile) for profile in profiles)
        if profiles is not None
        else tuple(sorted({str(row.get("solver")) for row in rows}))
    )
    if len(selected_profiles) < 2:
        raise ValueError("headroom requires at least two profiles")
    if len(set(selected_profiles)) != len(selected_profiles):
        raise ValueError("profiles must not contain duplicates")

    selected = [
        row
        for row in rows
        if str(row.get("solver")) in selected_profiles
    ]
    observed_profiles = {str(row.get("solver")) for row in selected}
    missing_profiles = sorted(set(selected_profiles) - observed_profiles)
    if missing_profiles:
        raise ValueError(
            "requested profiles have no rows: "
            + ", ".join(missing_profiles)
        )

    by_profile = defaultdict(dict)
    episode_caps = set()
    for row in selected:
        profile = str(row.get("solver"))
        cluster = _cluster_key(row, cluster_fields)
        if cluster in by_profile[profile]:
            raise ValueError(
                f"duplicate row for profile {profile!r}, "
                f"cluster {cluster!r}"
            )
        _finite_number(row.get("capped_makespan"), "capped_makespan")
        _finite_number(
            _profile_compute_time(row),
            "profile_compute_time_seconds",
        )
        by_profile[profile][cluster] = row
        if row.get("episode_cap") is not None:
            episode_caps.add(int(row["episode_cap"]))
    if len(episode_caps) > 1:
        raise ValueError("all rows must use the same episode cap")

    reference_clusters = set(by_profile[selected_profiles[0]])
    if not reference_clusters:
        raise ValueError("profile cohort must not be empty")
    for profile in selected_profiles[1:]:
        clusters = set(by_profile[profile])
        if clusters != reference_clusters:
            missing = len(reference_clusters - clusters)
            extra = len(clusters - reference_clusters)
            raise ValueError(
                f"profile {profile!r} has mismatched cluster coverage: "
                f"missing={missing}, extra={extra}"
            )

    profile_summaries = []
    for profile in selected_profiles:
        profile_rows = [
            by_profile[profile][cluster]
            for cluster in sorted(reference_clusters, key=repr)
        ]
        costs = [
            float(row["capped_makespan"]) for row in profile_rows
        ]
        completion = [
            float(bool(row.get("done"))) for row in profile_rows
        ]
        query_times = [
            _profile_compute_time(row)
            for row in profile_rows
        ]
        profile_summaries.append(
            {
                "profile": profile,
                "mean_capped_makespan": float(np.mean(costs)),
                "completion_rate": float(np.mean(completion)),
                "mean_query_time_seconds": float(
                    np.mean(query_times)
                ),
                "episode_error_count": sum(
                    bool(row.get("error")) for row in profile_rows
                ),
            }
        )
    profile_summaries.sort(
        key=lambda item: (
            item["mean_capped_makespan"],
            -item["completion_rate"],
            item["mean_query_time_seconds"],
            item["profile"],
        )
    )
    best_fixed = profile_summaries[0]["profile"]

    cluster_rows = []
    improvements = []
    strict_winner_counts = Counter()
    tied_winner_counts = Counter()
    oracle_completion = []
    oracle_query_times = []
    for cluster in sorted(reference_clusters, key=repr):
        candidates = {
            profile: by_profile[profile][cluster]
            for profile in selected_profiles
        }
        costs = {
            profile: float(row["capped_makespan"])
            for profile, row in candidates.items()
        }
        oracle_cost = min(costs.values())
        winner_profiles = tuple(
            sorted(
                profile
                for profile, cost in costs.items()
                if cost == oracle_cost
            )
        )
        for profile in winner_profiles:
            tied_winner_counts[profile] += 1
        if len(winner_profiles) == 1:
            strict_winner_counts[winner_profiles[0]] += 1

        selected_oracle_profile = min(
            winner_profiles,
            key=lambda profile: (
                float(
                    _profile_compute_time(candidates[profile])
                ),
                profile,
            ),
        )
        fixed_cost = costs[best_fixed]
        improvement = fixed_cost - oracle_cost
        improvements.append(improvement)
        oracle_row = candidates[selected_oracle_profile]
        oracle_completion.append(float(bool(oracle_row.get("done"))))
        oracle_query_times.append(
            _profile_compute_time(oracle_row)
        )
        cluster_rows.append(
            {
                "cluster": {
                    field: value
                    for field, value in zip(cluster_fields, cluster)
                },
                "profile_costs": costs,
                "best_fixed_cost": fixed_cost,
                "oracle_cost": oracle_cost,
                "oracle_improvement": improvement,
                "winner_profiles": list(winner_profiles),
                "selected_oracle_profile": selected_oracle_profile,
            }
        )

    ci_low, ci_high = _bootstrap_mean_ci(
        improvements,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    positive_clusters = sum(value > 0 for value in improvements)
    non_fixed_winner_rate = positive_clusters / len(improvements)
    strict_winner_profiles = sorted(
        profile
        for profile, count in strict_winner_counts.items()
        if count > 0
    )
    checks = {
        "mean_improvement_positive": float(np.mean(improvements)) > 0,
        "cluster_bootstrap_ci_lower_positive": ci_low > 0,
        "non_fixed_winner_rate": (
            non_fixed_winner_rate
            >= minimum_non_fixed_winner_rate
        ),
        "winner_profile_diversity": (
            len(strict_winner_profiles) >= minimum_winner_profiles
        ),
    }

    return {
        "schema_version": HEADROOM_SCHEMA_VERSION,
        "cluster_fields": list(cluster_fields),
        "cluster_count": len(reference_clusters),
        "profile_count": len(selected_profiles),
        "profiles": list(selected_profiles),
        "episode_cap": (
            next(iter(episode_caps)) if episode_caps else None
        ),
        "profile_summaries": profile_summaries,
        "best_fixed_profile": best_fixed,
        "best_fixed_mean_capped_makespan": profile_summaries[0][
            "mean_capped_makespan"
        ],
        "oracle_mean_capped_makespan": float(
            profile_summaries[0]["mean_capped_makespan"]
            - np.mean(improvements)
        ),
        "oracle_mean_improvement": float(np.mean(improvements)),
        "oracle_improvement_ci_95": {
            "low": ci_low,
            "high": ci_high,
        },
        "positive_improvement_cluster_count": positive_clusters,
        "non_fixed_winner_rate": non_fixed_winner_rate,
        "strict_winner_counts": dict(strict_winner_counts),
        "tie_inclusive_winner_counts": dict(tied_winner_counts),
        "strict_winner_profiles": strict_winner_profiles,
        "oracle_completion_rate": float(np.mean(oracle_completion)),
        "oracle_mean_query_time_seconds": float(
            np.mean(oracle_query_times)
        ),
        "thresholds": {
            "minimum_non_fixed_winner_rate": (
                minimum_non_fixed_winner_rate
            ),
            "minimum_winner_profiles": minimum_winner_profiles,
        },
        "gate_checks": checks,
        "gate_passed": all(checks.values()),
        "clusters": cluster_rows,
    }


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--profiles",
        help="comma-separated solver labels; defaults to all input profiles",
    )
    parser.add_argument(
        "--cluster-fields",
        default="fjsp_instance,map,seed",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260805)
    parser.add_argument(
        "--minimum-non-fixed-winner-rate",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--minimum-winner-profiles",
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
    analysis = analyze_rows(
        rows,
        profiles=profiles,
        cluster_fields=cluster_fields,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        minimum_non_fixed_winner_rate=(
            args.minimum_non_fixed_winner_rate
        ),
        minimum_winner_profiles=args.minimum_winner_profiles,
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
                "strict_winner_profiles": analysis[
                    "strict_winner_profiles"
                ],
            },
            sort_keys=True,
        )
    )
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
