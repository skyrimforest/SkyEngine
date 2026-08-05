#!/usr/bin/env python3
"""Analyze held-out value of paired Root Monte Carlo strata."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

from experiment.skycausal.analyze_portfolio_headroom import (
    _bootstrap_mean_ci,
    _sha256_file,
)


SCHEMA_VERSION = "skycausal.root-mc-generalization.v1"
ROOT_RUN_SCHEMA_VERSION = "skycausal.root-monte-carlo-run.v1"
STATIC_FEATURE_NAMES = (
    "branch_step",
    "decision_wait_steps",
    "machine_id",
    "current_job_id",
    "current_operation_id",
    "affected_operation_count",
    "alternative_operation_count",
    "planned_failed_machine_count",
    "repair_scope_count",
    "frozen_operation_count",
    "current_operation_on_critical_path",
)


def _load_results(paths: Sequence[Path]) -> list[dict]:
    results = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != ROOT_RUN_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported root run schema in {path}"
            )
        if payload.get("gate_passed") is not True:
            raise ValueError(f"root run did not pass its gate: {path}")
        results.append(
            {
                **payload,
                "_source_file": str(path.resolve()),
                "_source_sha256": _sha256_file(path),
            }
        )
    if not results:
        raise ValueError("at least one root run is required")
    return results


def _profiles_and_costs(result: dict) -> tuple[list[str], dict]:
    evaluations = result["decision"]["evaluations"]
    profiles = [str(item["action_id"]) for item in evaluations]
    if len(profiles) != len(set(profiles)):
        raise ValueError("root run contains duplicate action ids")
    costs = {}
    planning_seeds = None
    for item in evaluations:
        profile = str(item["action_id"])
        profile_costs = [float(value) for value in item["costs"]]
        seeds = [int(value) for value in item["planning_seeds"]]
        if len(profile_costs) != len(seeds):
            raise ValueError(
                f"profile {profile!r} has mismatched costs and seeds"
            )
        if planning_seeds is None:
            planning_seeds = seeds
        elif planning_seeds != seeds:
            raise ValueError(
                "all root actions must share paired planning seeds"
            )
        costs[profile] = profile_costs
    return profiles, {
        "planning_seeds": planning_seeds or [],
        "costs": costs,
    }


def _cluster_key(result: dict) -> tuple[str, str, int, str]:
    config = result["config"]
    return (
        str(config["family"]),
        str(config["topology"]),
        int(config["seed"]),
        str(result["state_build"]["snapshot_artifact"]["sha256"]),
    )


def _operation_key_parts(value: str) -> tuple[int, int]:
    fields = str(value).split(":")
    if len(fields) != 2:
        raise ValueError(f"invalid operation key: {value!r}")
    return int(fields[0]), int(fields[1])


def _online_features(result: dict) -> dict:
    state = result.get("decision_state") or {}
    features = state.get("features") or {}
    current_job_id, current_operation_id = _operation_key_parts(
        features["current_operation"]
    )
    branch_step = int(features["branch_step"])
    earliest = int(features["earliest_allowed_step"])
    return {
        "topology": str(result["config"]["topology"]),
        "branch_step": float(branch_step),
        "decision_wait_steps": float(branch_step - earliest),
        "machine_id": float(features["machine_id"]),
        "current_job_id": float(current_job_id),
        "current_operation_id": float(current_operation_id),
        "affected_operation_count": float(
            len(features["affected_operations"])
        ),
        "alternative_operation_count": float(
            len(features["alternative_operations"])
        ),
        "planned_failed_machine_count": float(
            len(features["planned_on_failed_machine"])
        ),
        "repair_scope_count": float(
            len(features["repair_scope"])
        ),
        "frozen_operation_count": float(
            len(features["frozen_operations"])
        ),
        "current_operation_on_critical_path": float(
            bool(features["current_operation_on_critical_path"])
        ),
    }


def _static_feature_matrix(
    cluster_rows: Sequence[dict],
) -> tuple[np.ndarray, list[str]]:
    topologies = sorted(
        {
            row["online_features"]["topology"]
            for row in cluster_rows
        }
    )
    names = [
        *STATIC_FEATURE_NAMES,
        *(f"topology={value}" for value in topologies),
    ]
    values = []
    for row in cluster_rows:
        features = row["online_features"]
        values.append(
            [
                *(float(features[name]) for name in STATIC_FEATURE_NAMES),
                *(
                    float(features["topology"] == topology)
                    for topology in topologies
                ),
            ]
        )
    return np.asarray(values, dtype=float), names


def _ridge_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    *,
    alpha: float,
) -> float:
    mean = np.mean(train_x, axis=0)
    scale = np.std(train_x, axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    standardized_train = (train_x - mean) / scale
    standardized_test = (test_x - mean) / scale
    design = np.column_stack(
        [np.ones(len(standardized_train)), standardized_train]
    )
    test_design = np.concatenate(
        [[1.0], standardized_test.reshape(-1)]
    )
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    coefficients = np.linalg.pinv(
        design.T @ design + float(alpha) * penalty
    ) @ design.T @ train_y
    return float(test_design @ coefficients)


def _leave_one_cluster_out_static_selector(
    cluster_rows: Sequence[dict],
    profiles: Sequence[str],
    *,
    alpha: float,
) -> tuple[list[float], list[dict], list[str]]:
    if alpha < 0:
        raise ValueError("static ridge alpha must not be negative")
    if len(cluster_rows) < 3:
        raise ValueError(
            "static selector requires at least three clusters"
        )
    matrix, feature_names = _static_feature_matrix(cluster_rows)
    selected_costs = []
    records = []
    for test_index, row in enumerate(cluster_rows):
        train_indices = [
            index
            for index in range(len(cluster_rows))
            if index != test_index
        ]
        predictions = {}
        for profile in profiles:
            train_y = np.asarray(
                [
                    cluster_rows[index]["heldout_costs"][profile]
                    for index in train_indices
                ],
                dtype=float,
            )
            predictions[profile] = _ridge_predict(
                matrix[train_indices],
                train_y,
                matrix[test_index],
                alpha=alpha,
            )
        selected = min(
            profiles,
            key=lambda profile: (
                round(predictions[profile], 12),
                profiles.index(profile),
            ),
        )
        selected_cost = float(row["heldout_costs"][selected])
        selected_costs.append(selected_cost)
        record = {
            "fold": "leave_one_cluster_out",
            "train_cluster_count": len(train_indices),
            "selected_profile": selected,
            "predicted_costs": predictions,
            "heldout_selected_cost": selected_cost,
            "heldout_oracle_cost": row["heldout_oracle_cost"],
            "heldout_oracle_regret": (
                selected_cost - row["heldout_oracle_cost"]
            ),
        }
        row["static_selector"] = record
        records.append(record)
    return selected_costs, records, feature_names


def _leave_one_cluster_out_topology_selector(
    cluster_rows: Sequence[dict],
    profiles: Sequence[str],
    *,
    minimum_group_size: int,
    prior_strength: float,
) -> tuple[list[float], list[dict], list[str]]:
    if minimum_group_size <= 0:
        raise ValueError(
            "static minimum group size must be positive"
        )
    if len(cluster_rows) < 3:
        raise ValueError(
            "static selector requires at least three clusters"
        )
    if prior_strength < 0:
        raise ValueError(
            "static topology prior strength must not be negative"
        )
    selected_costs = []
    records = []
    for test_index, row in enumerate(cluster_rows):
        train_indices = [
            index
            for index in range(len(cluster_rows))
            if index != test_index
        ]
        topology_indices = [
            index
            for index in train_indices
            if cluster_rows[index]["online_features"]["topology"]
            == row["online_features"]["topology"]
        ]
        if len(topology_indices) >= minimum_group_size:
            selected_indices = topology_indices
            backoff_level = "topology"
        else:
            selected_indices = train_indices
            backoff_level = "global"
        predictions = {}
        for profile in profiles:
            global_mean = float(
                np.mean(
                    [
                        cluster_rows[index]["heldout_costs"][
                            profile
                        ]
                        for index in train_indices
                    ]
                )
            )
            group_mean = float(
                np.mean(
                    [
                        cluster_rows[index]["heldout_costs"][
                            profile
                        ]
                        for index in selected_indices
                    ]
                )
            )
            group_weight = len(selected_indices)
            predictions[profile] = (
                group_weight * group_mean
                + prior_strength * global_mean
            ) / (group_weight + prior_strength)
        selected = min(
            profiles,
            key=lambda profile: (
                round(predictions[profile], 12),
                profiles.index(profile),
            ),
        )
        selected_cost = float(row["heldout_costs"][selected])
        selected_costs.append(selected_cost)
        record = {
            "fold": "leave_one_cluster_out",
            "train_cluster_count": len(train_indices),
            "selected_group_count": len(selected_indices),
            "backoff_level": backoff_level,
            "prior_strength": float(prior_strength),
            "selected_profile": selected,
            "predicted_costs": predictions,
            "heldout_selected_cost": selected_cost,
            "heldout_oracle_cost": row["heldout_oracle_cost"],
            "heldout_oracle_regret": (
                selected_cost - row["heldout_oracle_cost"]
            ),
        }
        row["static_selector"] = record
        records.append(record)
    return selected_costs, records, ["topology"]


def combine_planning_and_heldout_runs(
    planning_results: Sequence[dict],
    heldout_results: Sequence[dict],
    *,
    heldout_stratum: int,
) -> list[dict]:
    if heldout_stratum <= 0:
        raise ValueError("heldout_stratum must be positive")
    heldout_by_cluster = {
        _cluster_key(result): result for result in heldout_results
    }
    if len(heldout_by_cluster) != len(heldout_results):
        raise ValueError("held-out inputs contain duplicate clusters")
    combined = []
    for planning in planning_results:
        cluster = _cluster_key(planning)
        try:
            heldout = heldout_by_cluster.pop(cluster)
        except KeyError as exc:
            raise ValueError(
                f"no held-out run matches planning cluster {cluster!r}"
            ) from exc
        planning_profiles, planning_paired = _profiles_and_costs(
            planning
        )
        heldout_profiles, heldout_paired = _profiles_and_costs(
            heldout
        )
        if planning_profiles != heldout_profiles:
            raise ValueError(
                "planning and held-out action sets do not match"
            )
        if len(heldout_paired["planning_seeds"]) < heldout_stratum:
            raise ValueError(
                "held-out run does not contain requested stratum"
            )
        heldout_index = heldout_stratum - 1
        evaluations = []
        for profile in planning_profiles:
            evaluations.append(
                {
                    "action_id": profile,
                    "planning_seeds": [
                        *planning_paired["planning_seeds"],
                        heldout_paired["planning_seeds"][
                            heldout_index
                        ],
                    ],
                    "costs": [
                        *planning_paired["costs"][profile],
                        heldout_paired["costs"][profile][heldout_index],
                    ],
                }
            )
        combined.append(
            {
                **planning,
                "decision": {
                    **planning["decision"],
                    "evaluations": evaluations,
                },
                "_source_file": planning["_source_file"],
                "_source_sha256": planning["_source_sha256"],
                "_heldout_source_file": heldout["_source_file"],
                "_heldout_source_sha256": heldout[
                    "_source_sha256"
                ],
            }
        )
    if heldout_by_cluster:
        raise ValueError(
            "held-out inputs contain unmatched clusters: "
            f"{sorted(heldout_by_cluster)!r}"
        )
    return combined


def _selected_profile(
    profiles: Sequence[str],
    costs: dict[str, list[float]],
    prefix: int,
) -> str:
    return min(
        profiles,
        key=lambda profile: (
            float(np.mean(costs[profile][:prefix])),
            profiles.index(profile),
        ),
    )


def analyze_root_runs(
    results: Sequence[dict],
    *,
    planning_prefixes: Sequence[int] = (1, 2),
    heldout_stratum: int = 3,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 20260805,
    minimum_clusters: int = 20,
    static_ridge_alpha: float = 10.0,
    static_selector_type: str = "topology_backoff",
    static_minimum_group_size: int = 5,
    static_topology_prior_strength: float = 10.0,
) -> dict:
    if heldout_stratum <= 0:
        raise ValueError("heldout_stratum must be positive")
    prefixes = tuple(int(value) for value in planning_prefixes)
    if not prefixes or any(value <= 0 for value in prefixes):
        raise ValueError("planning prefixes must be positive")
    if len(prefixes) != len(set(prefixes)):
        raise ValueError("planning prefixes must be unique")
    if any(value >= heldout_stratum for value in prefixes):
        raise ValueError(
            "planning prefixes must end before held-out stratum"
        )
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    if minimum_clusters <= 0:
        raise ValueError("minimum_clusters must be positive")

    expected_profiles = None
    cluster_rows = []
    heldout_by_profile: dict[str, list[float]] = {}
    seen_clusters = set()
    for result in results:
        horizon_type = (
            result["config"].get("rollout_horizon") or {}
        ).get("type", "terminal")
        if horizon_type != "terminal":
            raise ValueError(
                "held-out terminal analysis requires terminal root runs"
            )
        profiles, paired = _profiles_and_costs(result)
        if expected_profiles is None:
            expected_profiles = profiles
            heldout_by_profile = {
                profile: [] for profile in expected_profiles
            }
        elif profiles != expected_profiles:
            raise ValueError(
                "root runs must use the same ordered action set"
            )
        seeds = paired["planning_seeds"]
        costs = paired["costs"]
        if len(seeds) < heldout_stratum:
            raise ValueError(
                "root run does not contain the held-out stratum"
            )
        config = result["config"]
        cluster = _cluster_key(result)
        if cluster in seen_clusters:
            raise ValueError(f"duplicate root cluster: {cluster!r}")
        seen_clusters.add(cluster)
        heldout_index = heldout_stratum - 1
        heldout_costs = {
            profile: costs[profile][heldout_index]
            for profile in profiles
        }
        for profile, cost in heldout_costs.items():
            heldout_by_profile[profile].append(cost)
        heldout_oracle_cost = min(heldout_costs.values())
        process_ms_by_seed = defaultdict(list)
        for audit in result.get("process_audits", []):
            process_ms_by_seed[int(audit["planning_seed"])].append(
                float(audit["elapsed_ms"])
            )
        parallel_strata = (
            result["decision"].get("backend_config", {}).get(
                "stratum_evaluation_mode"
            )
            == "parallel"
        )
        prefix_rows = {}
        for prefix in prefixes:
            selected = _selected_profile(
                profiles,
                costs,
                prefix,
            )
            prefix_rows[str(prefix)] = {
                "selected_profile": selected,
                "planning_mean_costs": {
                    profile: float(
                        np.mean(costs[profile][:prefix])
                    )
                    for profile in profiles
                },
                "heldout_selected_cost": heldout_costs[selected],
                "heldout_oracle_cost": heldout_oracle_cost,
                "heldout_oracle_regret": (
                    heldout_costs[selected] - heldout_oracle_cost
                ),
                "planning_aggregate_compute_seconds": sum(
                    sum(process_ms_by_seed[seed])
                    for seed in seeds[:prefix]
                )
                / 1000.0,
                "planning_wall_time_seconds": sum(
                    (
                        max(process_ms_by_seed[seed], default=0.0)
                        if parallel_strata
                        else sum(process_ms_by_seed[seed])
                    )
                    for seed in seeds[:prefix]
                )
                / 1000.0,
            }
        cluster_rows.append(
            {
                "cluster": {
                    "family": cluster[0],
                    "topology": cluster[1],
                    "seed": cluster[2],
                    "snapshot_artifact_sha256": cluster[3],
                },
                "source_file": result["_source_file"],
                "source_sha256": result["_source_sha256"],
                "heldout_source_file": result.get(
                    "_heldout_source_file",
                    result["_source_file"],
                ),
                "heldout_source_sha256": result.get(
                    "_heldout_source_sha256",
                    result["_source_sha256"],
                ),
                "processing_time_preset": config[
                    "processing_time_preset"
                ],
                "online_features": _online_features(result),
                "planning_seeds": seeds,
                "heldout_seed": seeds[heldout_index],
                "heldout_costs": heldout_costs,
                "heldout_oracle_cost": heldout_oracle_cost,
                "prefixes": prefix_rows,
            }
        )

    profiles = expected_profiles or []
    profile_means = {
        profile: float(np.mean(values))
        for profile, values in heldout_by_profile.items()
    }
    best_fixed = min(
        profiles,
        key=lambda profile: (
            profile_means[profile],
            profiles.index(profile),
        ),
    )
    best_fixed_costs = heldout_by_profile[best_fixed]
    oracle_costs = [
        row["heldout_oracle_cost"] for row in cluster_rows
    ]
    fixed_oracle_gap = float(
        np.mean(best_fixed_costs) - np.mean(oracle_costs)
    )
    if static_selector_type == "topology_backoff":
        static_costs, static_records, static_feature_names = (
            _leave_one_cluster_out_topology_selector(
                cluster_rows,
                profiles,
                minimum_group_size=static_minimum_group_size,
                prior_strength=static_topology_prior_strength,
            )
        )
    elif static_selector_type == "ridge":
        static_costs, static_records, static_feature_names = (
            _leave_one_cluster_out_static_selector(
                cluster_rows,
                profiles,
                alpha=static_ridge_alpha,
            )
        )
    else:
        raise ValueError(
            f"unsupported static selector: {static_selector_type!r}"
        )
    static_improvements = [
        fixed - selected
        for fixed, selected in zip(best_fixed_costs, static_costs)
    ]
    static_ci_low, static_ci_high = _bootstrap_mean_ci(
        static_improvements,
        samples=bootstrap_samples,
        seed=bootstrap_seed + 100000,
    )
    static_oracle_regrets = [
        selected - oracle
        for selected, oracle in zip(static_costs, oracle_costs)
    ]
    static_mean_improvement = float(np.mean(static_improvements))
    static_mean_oracle_regret = float(
        np.mean(static_oracle_regrets)
    )
    static_summary = {
        "type": (
            "leave_one_cluster_out_"
            f"{static_selector_type}"
        ),
        "ridge_alpha": (
            float(static_ridge_alpha)
            if static_selector_type == "ridge"
            else None
        ),
        "minimum_group_size": (
            static_minimum_group_size
            if static_selector_type == "topology_backoff"
            else None
        ),
        "topology_prior_strength": (
            float(static_topology_prior_strength)
            if static_selector_type == "topology_backoff"
            else None
        ),
        "feature_names": static_feature_names,
        "forbidden_features": [
            "environment_seed",
            "planning_seed",
            "snapshot_hash",
            "profile_cost",
            "terminal_outcome",
        ],
        "mean_heldout_cost": float(np.mean(static_costs)),
        "mean_improvement_vs_best_fixed": static_mean_improvement,
        "improvement_ci_95": {
            "low": static_ci_low,
            "high": static_ci_high,
        },
        "mean_heldout_oracle_regret": static_mean_oracle_regret,
        "oracle_regret_closed": (
            static_mean_improvement / fixed_oracle_gap
            if fixed_oracle_gap > 0
            else 0.0
        ),
        "heldout_oracle_hit_rate": float(
            np.mean(
                [
                    selected == oracle
                    for selected, oracle in zip(
                        static_costs,
                        oracle_costs,
                    )
                ]
            )
        ),
        "selection_counts": dict(
            Counter(
                record["selected_profile"]
                for record in static_records
            )
        ),
    }
    prefix_summaries = []
    for prefix in prefixes:
        key = str(prefix)
        selected_costs = [
            row["prefixes"][key]["heldout_selected_cost"]
            for row in cluster_rows
        ]
        improvements = [
            fixed - selected
            for fixed, selected in zip(
                best_fixed_costs,
                selected_costs,
            )
        ]
        oracle_regrets = [
            selected - oracle
            for selected, oracle in zip(
                selected_costs,
                oracle_costs,
            )
        ]
        improvements_vs_static = [
            static - selected
            for static, selected in zip(
                static_costs,
                selected_costs,
            )
        ]
        static_root_ci_low, static_root_ci_high = (
            _bootstrap_mean_ci(
                improvements_vs_static,
                samples=bootstrap_samples,
                seed=bootstrap_seed + 200000 + prefix,
            )
        )
        mean_improvement_vs_static = float(
            np.mean(improvements_vs_static)
        )
        ci_low, ci_high = _bootstrap_mean_ci(
            improvements,
            samples=bootstrap_samples,
            seed=bootstrap_seed + prefix,
        )
        mean_improvement = float(np.mean(improvements))
        mean_oracle_regret = float(np.mean(oracle_regrets))
        regret_closed = (
            mean_improvement / fixed_oracle_gap
            if fixed_oracle_gap > 0
            else 0.0
        )
        selection_counts = Counter(
            row["prefixes"][key]["selected_profile"]
            for row in cluster_rows
        )
        checks = {
            "minimum_cluster_count": (
                len(cluster_rows) >= minimum_clusters
            ),
            "mean_improvement_positive": mean_improvement > 0,
            "cluster_bootstrap_ci_lower_positive": ci_low > 0,
            "oracle_regret_reduced": (
                mean_oracle_regret < fixed_oracle_gap
            ),
            "mean_improvement_vs_static_selector_positive": (
                mean_improvement_vs_static > 0
            ),
            "static_selector_ci_lower_positive": (
                static_root_ci_low > 0
            ),
        }
        prefix_summaries.append(
            {
                "planning_strata": prefix,
                "mean_heldout_cost": float(
                    np.mean(selected_costs)
                ),
                "mean_improvement_vs_best_fixed": mean_improvement,
                "improvement_ci_95": {
                    "low": ci_low,
                    "high": ci_high,
                },
                "mean_heldout_oracle_regret": mean_oracle_regret,
                "mean_improvement_vs_static_selector": (
                    mean_improvement_vs_static
                ),
                "static_selector_improvement_ci_95": {
                    "low": static_root_ci_low,
                    "high": static_root_ci_high,
                },
                "oracle_regret_closed": regret_closed,
                "heldout_oracle_hit_rate": float(
                    np.mean(
                        [
                            selected == oracle
                            for selected, oracle in zip(
                                selected_costs,
                                oracle_costs,
                            )
                        ]
                    )
                ),
                "mean_planning_compute_seconds": float(
                    np.mean(
                        [
                            row["prefixes"][key][
                                "planning_wall_time_seconds"
                            ]
                            for row in cluster_rows
                        ]
                    )
                ),
                "mean_planning_aggregate_compute_seconds": float(
                    np.mean(
                        [
                            row["prefixes"][key][
                                "planning_aggregate_compute_seconds"
                            ]
                            for row in cluster_rows
                        ]
                    )
                ),
                "selection_counts": dict(selection_counts),
                "gate_checks": checks,
                "gate_passed": all(checks.values()),
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "cluster_count": len(cluster_rows),
        "profiles": profiles,
        "planning_prefixes": list(prefixes),
        "heldout_stratum": heldout_stratum,
        "best_fixed_profile": best_fixed,
        "best_fixed_mean_heldout_cost": float(
            np.mean(best_fixed_costs)
        ),
        "profile_mean_heldout_costs": profile_means,
        "heldout_oracle_mean_cost": float(np.mean(oracle_costs)),
        "best_fixed_oracle_gap": fixed_oracle_gap,
        "static_selector_summary": static_summary,
        "minimum_clusters": minimum_clusters,
        "prefix_summaries": prefix_summaries,
        "gate_passed": any(
            item["gate_passed"] for item in prefix_summaries
        ),
        "clusters": cluster_rows,
    }


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--heldout-inputs", nargs="+", type=Path)
    parser.add_argument("--planning-prefixes", default="1,2")
    parser.add_argument("--heldout-stratum", type=int, default=3)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260805)
    parser.add_argument("--minimum-clusters", type=int, default=20)
    parser.add_argument("--static-ridge-alpha", type=float, default=10.0)
    parser.add_argument(
        "--static-selector",
        choices=("topology_backoff", "ridge"),
        default="topology_backoff",
    )
    parser.add_argument(
        "--static-minimum-group-size",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--static-topology-prior-strength",
        type=float,
        default=10.0,
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    prefixes = tuple(
        int(value)
        for value in args.planning_prefixes.split(",")
        if value.strip()
    )
    results = _load_results(args.inputs)
    analysis_heldout_stratum = args.heldout_stratum
    if args.heldout_inputs:
        heldout_results = _load_results(args.heldout_inputs)
        results = combine_planning_and_heldout_runs(
            results,
            heldout_results,
            heldout_stratum=args.heldout_stratum,
        )
        planning_strata = len(
            _profiles_and_costs(results[0])[1]["planning_seeds"]
        ) - 1
        analysis_heldout_stratum = planning_strata + 1
    analysis = analyze_root_runs(
        results,
        planning_prefixes=prefixes,
        heldout_stratum=analysis_heldout_stratum,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        minimum_clusters=args.minimum_clusters,
        static_ridge_alpha=args.static_ridge_alpha,
        static_selector_type=args.static_selector,
        static_minimum_group_size=(
            args.static_minimum_group_size
        ),
        static_topology_prior_strength=(
            args.static_topology_prior_strength
        ),
    )
    analysis["inputs"] = [
        {
            "path": str(path.resolve()),
            "sha256": _sha256_file(path),
        }
        for path in args.inputs
    ]
    analysis["heldout_inputs"] = [
        {
            "path": str(path.resolve()),
            "sha256": _sha256_file(path),
        }
        for path in (args.heldout_inputs or [])
    ]
    analysis["source_heldout_stratum"] = args.heldout_stratum
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "best_fixed_profile": analysis[
                    "best_fixed_profile"
                ],
                "cluster_count": analysis["cluster_count"],
                "gate_passed": analysis["gate_passed"],
                "prefixes": [
                    {
                        "planning_strata": item["planning_strata"],
                        "improvement": item[
                            "mean_improvement_vs_best_fixed"
                        ],
                        "ci_95": item["improvement_ci_95"],
                        "oracle_regret_closed": item[
                            "oracle_regret_closed"
                        ],
                        "improvement_vs_static": item[
                            "mean_improvement_vs_static_selector"
                        ],
                        "static_ci_95": item[
                            "static_selector_improvement_ci_95"
                        ],
                    }
                    for item in analysis["prefix_summaries"]
                ],
            },
            sort_keys=True,
        )
    )
    print(f"WROTE {args.output}")
    if not analysis["gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
