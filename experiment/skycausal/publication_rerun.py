#!/usr/bin/env python3
"""Validate and analyze the clean SkyCausal publication rerun."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


CONFIG_SCHEMA_VERSION = "skycausal.publication-rerun-config.v1"
CONFIRMATION_CONFIG_SCHEMA_VERSION = (
    "skycausal.publication-confirmation-config.v2"
)
CONFIRMATION_REVISION_CONFIG_SCHEMA_VERSION = (
    "skycausal.publication-confirmation-config.v2.1"
)
CONFIRMATION_CONFIG_SCHEMA_VERSIONS = {
    CONFIRMATION_CONFIG_SCHEMA_VERSION,
    CONFIRMATION_REVISION_CONFIG_SCHEMA_VERSION,
}
PAIR_MANIFEST_SCHEMA_VERSION = (
    "skycausal.publication-pair-manifest.v1"
)
ANALYSIS_SCHEMA_VERSION = "skycausal.publication-analysis.v1"
ROOT_RUN_SCHEMA_VERSION = "skycausal.root-monte-carlo-run.v1"

ACTION_ORDER = (
    "CP-SAT+EECBS",
    "CP-SAT+LG-LaCAM",
    "DE+EECBS",
    "DE+LG-LaCAM",
    "PSO+LG-LaCAM",
    "PSO+MAPF-LNS2",
)
ACTION_COMPONENTS = {
    "CP-SAT+EECBS": ("cp_sat", "eecbs"),
    "CP-SAT+LG-LaCAM": ("cp_sat", "lg_lacam"),
    "DE+EECBS": ("de", "eecbs"),
    "DE+LG-LaCAM": ("de", "lg_lacam"),
    "PSO+LG-LaCAM": ("pso", "lg_lacam"),
    "PSO+MAPF-LNS2": ("pso", "mapf_lns2"),
}
RUNTIME_FALLBACK = "CP-SAT+LG-LaCAM"
SHA256_LENGTH = 64


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: object, field: str) -> str:
    text = str(value)
    if len(text) != SHA256_LENGTH:
        raise ValueError(f"{field} must be a SHA256 digest")
    try:
        int(text, 16)
    except ValueError as exc:
        raise ValueError(
            f"{field} must be a SHA256 digest"
        ) from exc
    return text


def _require_mapping(
    value: object,
    field: str,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _validated_file_record(
    record: object,
    root: Path,
    field: str,
) -> Path:
    mapping = _require_mapping(record, field)
    source = (root / str(mapping.get("path"))).resolve()
    try:
        source.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            f"{field} escapes artifact directory"
        ) from exc
    expected_sha256 = _require_sha256(
        mapping.get("sha256"),
        f"{field}.sha256",
    )
    if (
        not source.is_file()
        or _sha256_file(source) != expected_sha256
    ):
        raise ValueError(f"{field} SHA256 mismatch")
    return source


def _require_exact(
    actual: object,
    expected: object,
    field: str,
) -> None:
    if actual != expected:
        raise ValueError(
            f"{field} must be {expected!r}, got {actual!r}"
        )


def validate_publication_config(
    payload: Mapping[str, object],
    *,
    require_frozen: bool = False,
) -> dict:
    schema_version = str(payload.get("schema_version"))
    if schema_version not in {
        CONFIG_SCHEMA_VERSION,
        *CONFIRMATION_CONFIG_SCHEMA_VERSIONS,
    }:
        raise ValueError(
            f"unsupported publication config schema: "
            f"{schema_version!r}"
        )
    confirmation = schema_version in CONFIRMATION_CONFIG_SCHEMA_VERSIONS
    allowed_statuses = {"implementation_gate", "frozen_for_execution"}
    status = str(payload.get("status"))
    if status not in allowed_statuses:
        raise ValueError(
            f"unsupported publication config status: {status!r}"
        )
    if require_frozen and status != "frozen_for_execution":
        raise ValueError(
            "publication config is not frozen for execution"
        )

    profile_config = _require_mapping(
        payload.get("profile_config"),
        "profile_config",
    )
    _require_exact(
        profile_config.get("path"),
        "experiment/skycausal/protocols/"
        "joint_profiles_publication_v1.json",
        "profile_config.path",
    )
    _require_sha256(
        profile_config.get("sha256"),
        "profile_config.sha256",
    )

    cohort = _require_mapping(payload.get("cohort"), "cohort")
    locked_cohort = {
        "candidate_seed_start": 300 if confirmation else 200,
        "candidate_seed_stop": 349 if confirmation else 239,
        "family": "j10",
        "target_eligible_per_topology": 20,
        "event_type": "machine_breakdown",
        "severity": "high",
        "response_action": "affected_job_partial_rescheduling",
        "num_agv": 4,
        "processing_time_preset": "moderate_variance",
        "due_factor": 1.1,
        "episode_cap": 1000,
        "max_steps": 1000,
    }
    for field, expected in locked_cohort.items():
        _require_exact(
            cohort.get(field),
            expected,
            f"cohort.{field}",
        )
    fjsp_input = _require_mapping(
        cohort.get("fjsp_input"),
        "cohort.fjsp_input",
    )
    _require_exact(
        fjsp_input.get("path"),
        "/dataset/fjsp/J10P5M6.json",
        "cohort.fjsp_input.path",
    )
    _require_sha256(
        fjsp_input.get("sha256"),
        "cohort.fjsp_input.sha256",
    )
    _require_sha256(
        cohort.get("map_input_sha256"),
        "cohort.map_input_sha256",
    )

    expected_topologies = [
        {
            "code": 1,
            "map_spec": (
                "medium-mazes-seed-0000@"
                "/dataset/mapf/medium_maps.yaml"
            ),
            "name": "maze",
        },
        {
            "code": 2,
            "map_spec": (
                "medium-mazes-seed-0001@"
                "/dataset/mapf/medium_maps.yaml"
            ),
            "name": "maze-b",
        },
    ]
    _require_exact(
        cohort.get("topologies"),
        expected_topologies,
        "cohort.topologies",
    )

    actions = payload.get("actions")
    if not isinstance(actions, list):
        raise ValueError("actions must be a list")
    profiles = tuple(str(item.get("profile")) for item in actions)
    _require_exact(profiles, ACTION_ORDER, "action order")
    for item in actions:
        profile = str(item["profile"])
        expected_fjsp, expected_mapf = ACTION_COMPONENTS[profile]
        _require_exact(
            item.get("fjsp_algorithm"),
            expected_fjsp,
            f"actions[{profile}].fjsp_algorithm",
        )
        _require_exact(
            item.get("mapf_algorithm"),
            expected_mapf,
            f"actions[{profile}].mapf_algorithm",
        )
    _require_exact(
        payload.get("runtime_fallback"),
        RUNTIME_FALLBACK,
        "runtime_fallback",
    )
    snapshot_capture = _require_mapping(
        payload.get("snapshot_capture"),
        "snapshot_capture",
    )
    expected_snapshot_capture = {
        "repetitions": 2,
        "eligibility_rule": (
            "all_repetitions_eligible_and_semantic_signature_equal"
        ),
        "fjsp_time_limit_seconds": 5.0,
        "fjsp_max_deterministic_time": 0.1,
        "fjsp_num_workers": 1,
    }
    for field, expected in expected_snapshot_capture.items():
        _require_exact(
            snapshot_capture.get(field),
            expected,
            f"snapshot_capture.{field}",
        )

    seeds = _require_mapping(payload.get("seeds"), "seeds")
    expected_seeds = {
        "planning_base": 6000000 if confirmation else 4000000,
        "heldout_base": 7000000 if confirmation else 5000000,
        "topology_stride": 10000,
        "bootstrap": 20260807 if confirmation else 20260806,
    }
    for field, expected in expected_seeds.items():
        _require_exact(
            seeds.get(field),
            expected,
            f"seeds.{field}",
        )

    root_budget = _require_mapping(
        payload.get("root_budget"),
        "root_budget",
    )
    expected_budget = {
        "wall_time_ms": 12000,
        "per_simulation_cap_ms": 10000,
        "commit_reserve_ms": 100,
        "cancellation_grace_ms": 100,
        "termination_grace_ms": 50,
        "simulation_limit": 6,
        "execution_mode": "warm_profile_pool",
        "rollout_horizon": "terminal",
        "planning_strata": 1,
    }
    for field, expected in expected_budget.items():
        _require_exact(
            root_budget.get(field),
            expected,
            f"root_budget.{field}",
        )

    statistics = _require_mapping(
        payload.get("statistics"),
        "statistics",
    )
    expected_statistics = {
        "bootstrap_samples": 10000,
        "bootstrap_method": (
            "topology_stratified_cluster_percentile"
        ),
        "confidence_level": 0.95,
        "primary_endpoint": (
            "heldout_capped_makespan_improvement_vs_"
            "global_best_fixed"
        ),
        "minimum_cluster_count": 40,
    }
    for field, expected in expected_statistics.items():
        _require_exact(
            statistics.get(field),
            expected,
            f"statistics.{field}",
        )

    _require_exact(
        payload.get("budget_curve_seconds"),
        [2, 5, 10, 12],
        "budget_curve_seconds",
    )
    _require_exact(
        payload.get("budget_curve_admission_margin_ms"),
        100,
        "budget_curve_admission_margin_ms",
    )
    stress = _require_mapping(
        payload.get("deadline_stress"),
        "deadline_stress",
    )
    _require_exact(
        stress.get("solver_count"),
        6,
        "deadline_stress.solver_count",
    )
    _require_exact(
        stress.get("total_request_count"),
        600,
        "deadline_stress.total_request_count",
    )
    _require_exact(
        stress.get("per_solver"),
        {
            "normal_completion": 50,
            "hard_deadline": 25,
            "explicit_cancel": 25,
        },
        "deadline_stress.per_solver",
    )
    expected_stress_runtime = {
        "hard_deadline_ms": 20,
        "cancel_budget_ms": 5000,
        "active_wait_ms": 1000,
        "settle_timeout_ms": 500,
        "normal_grace_ms": 350,
        "hard_grace_ms": 150,
        "cancel_ack_limit_ms": 250,
    }
    for field, expected in expected_stress_runtime.items():
        _require_exact(
            stress.get(field),
            expected,
            f"deadline_stress.{field}",
        )
    if confirmation:
        root_stress = _require_mapping(
            payload.get("root_infrastructure_stress"),
            "root_infrastructure_stress",
        )
        expected_root_stress = {
            "snapshot_path": (
                "/infrastructure/"
                "dev_seed140_publication_profile.pkl"
            ),
            "snapshot_sha256": (
                "92539be29998bbe3ae96de8295e9081ef"
                "26df239fabda50ae641f79004363226"
            ),
            "topology": "maze",
            "topology_code": 1,
            "map_spec": (
                "medium-mazes-seed-0000@"
                "/dataset/mapf/medium_maps.yaml"
            ),
            "state_seed": 140,
            "normal_repetitions": 25,
            "forced_deadline_repetitions": 25,
            "planning_seed": 9960140,
            "normal_per_simulation_cap_ms": 10000,
            "forced_deadline_per_simulation_cap_ms": 200,
        }
        for field, expected in expected_root_stress.items():
            _require_exact(
                root_stress.get(field),
                expected,
                f"root_infrastructure_stress.{field}",
            )
    return dict(payload)


def load_publication_config(
    path: Path,
    *,
    require_frozen: bool = False,
) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return validate_publication_config(
        payload,
        require_frozen=require_frozen,
    )


def publication_seed(
    config: Mapping[str, object],
    *,
    role: str,
    topology_code: int,
    state_seed: int,
) -> int:
    seeds = _require_mapping(config["seeds"], "seeds")
    if role == "planning":
        base = int(seeds["planning_base"])
    elif role == "heldout":
        base = int(seeds["heldout_base"])
    else:
        raise ValueError(f"unsupported seed role: {role!r}")
    return (
        base
        + int(topology_code) * int(seeds["topology_stride"])
        + int(state_seed)
    )


def publication_candidates(
    config: Mapping[str, object],
) -> list[dict]:
    cohort = _require_mapping(config["cohort"], "cohort")
    candidates = []
    for topology in cohort["topologies"]:
        code = int(topology["code"])
        name = str(topology["name"])
        for state_seed in range(
            int(cohort["candidate_seed_start"]),
            int(cohort["candidate_seed_stop"]) + 1,
        ):
            candidates.append(
                {
                    "family": str(cohort["family"]),
                    "topology": name,
                    "topology_code": code,
                    "map_spec": str(topology["map_spec"]),
                    "state_seed": state_seed,
                    "planning_seed": publication_seed(
                        config,
                        role="planning",
                        topology_code=code,
                        state_seed=state_seed,
                    ),
                    "heldout_seed": publication_seed(
                        config,
                        role="heldout",
                        topology_code=code,
                        state_seed=state_seed,
                    ),
                }
            )
    return candidates


def snapshot_eligibility(
    run: Mapping[str, object],
    *,
    expected_topology: str,
    expected_state_seed: int,
) -> dict:
    reasons = []
    state_build = run.get("state_build")
    if not isinstance(state_build, Mapping):
        reasons.append("missing_state_build")
        return {"eligible": False, "reasons": reasons}
    snapshot = state_build.get("snapshot_artifact")
    if not isinstance(snapshot, Mapping):
        reasons.append("missing_snapshot_artifact")
        return {"eligible": False, "reasons": reasons}
    state_key = snapshot.get("state_key")
    if not isinstance(state_key, Mapping):
        reasons.append("missing_snapshot_state_key")
        return {"eligible": False, "reasons": reasons}
    if state_key.get("topology") != expected_topology:
        reasons.append("topology_mismatch")
    if state_key.get("seed") != expected_state_seed:
        reasons.append("state_seed_mismatch")
    if state_key.get("family") != "j10":
        reasons.append("family_mismatch")
    if state_key.get("capture_policy") != {
        "fjsp_time_limit_seconds": 5.0,
        "fjsp_max_deterministic_time": 0.1,
        "fjsp_num_workers": 1,
    }:
        reasons.append("capture_policy_mismatch")
    snapshot_sha256 = snapshot.get("sha256")
    try:
        _require_sha256(snapshot_sha256, "snapshot.sha256")
    except ValueError:
        reasons.append("invalid_snapshot_sha256")
    semantic_signature = state_build.get("semantic_signature")
    try:
        _require_sha256(
            semantic_signature,
            "state_build.semantic_signature",
        )
    except ValueError:
        reasons.append("invalid_semantic_signature")

    decision_state = run.get("decision_state")
    if not isinstance(decision_state, Mapping):
        reasons.append("missing_decision_state")
        return {
            "eligible": False,
            "reasons": reasons,
            "snapshot_sha256": snapshot_sha256,
            "semantic_signature": semantic_signature,
        }
    if decision_state.get("event_type") != "machine_breakdown":
        reasons.append("event_type_mismatch")
    context = decision_state.get("context")
    features = decision_state.get("features")
    if not isinstance(context, Mapping):
        reasons.append("missing_decision_context")
    else:
        if context.get("topology") != expected_topology:
            reasons.append("context_topology_mismatch")
        if context.get("seed") != expected_state_seed:
            reasons.append("context_state_seed_mismatch")
        if context.get("snapshot_artifact_sha256") != snapshot_sha256:
            reasons.append("context_snapshot_mismatch")
    if not isinstance(features, Mapping):
        reasons.append("missing_decision_features")
    else:
        if features.get("type") != "machine_breakdown":
            reasons.append("feature_event_type_mismatch")
        if features.get("safe_switch_loaded_transport_count") != 0:
            reasons.append("loaded_transport_at_switch")
        for field in (
            "machine_id",
            "current_operation",
            "repair_scope",
            "branch_step",
        ):
            if field not in features:
                reasons.append(f"missing_feature_{field}")
    return {
        "eligible": not reasons,
        "reasons": reasons,
        "snapshot_sha256": snapshot_sha256,
        "semantic_signature": semantic_signature,
    }


def _evaluations(
    run: Mapping[str, object],
) -> list[Mapping[str, object]]:
    if run.get("schema_version") != ROOT_RUN_SCHEMA_VERSION:
        raise ValueError("unsupported root run schema")
    decision = _require_mapping(run.get("decision"), "decision")
    evaluations = decision.get("evaluations")
    if not isinstance(evaluations, list):
        raise ValueError("decision.evaluations must be a list")
    observed = tuple(str(item.get("action_id")) for item in evaluations)
    if observed != ACTION_ORDER:
        raise ValueError(
            f"root action order mismatch: {observed!r}"
        )
    return evaluations


def _rows_by_profile(
    run: Mapping[str, object],
) -> dict[str, Mapping[str, object]]:
    rows = run.get("simulation_rows") or []
    if not isinstance(rows, list):
        raise ValueError("simulation_rows must be a list")
    result = {}
    for row in rows:
        profile = str(row.get("solver"))
        if profile in result:
            raise ValueError(
                f"duplicate simulation row for {profile!r}"
            )
        result[profile] = row
    unknown = set(result) - set(ACTION_ORDER)
    if unknown:
        raise ValueError(
            f"unknown simulation row profiles: {sorted(unknown)!r}"
        )
    return result


def _branch_costs(
    run: Mapping[str, object],
    *,
    episode_cap: float,
) -> tuple[dict[str, float], dict[str, dict]]:
    costs = {}
    classifications = {}
    rows = _rows_by_profile(run)
    for evaluation in _evaluations(run):
        profile = str(evaluation["action_id"])
        attempts = evaluation.get("simulation_attempts")
        if not isinstance(attempts, list) or len(attempts) != 1:
            raise ValueError(
                f"{profile!r} must have exactly one simulation attempt"
            )
        attempt = attempts[0]
        process_audit = (
            attempt.get("metadata", {}).get("process_audit", {})
            if isinstance(attempt.get("metadata"), Mapping)
            else {}
        )
        row = rows.get(profile)
        completed = (
            attempt.get("status") == "completed"
            and attempt.get("horizon_completed") is True
            and attempt.get("evaluator_error") is None
            and process_audit.get("status") == "completed"
            and row is not None
            and row.get("done") is True
            and row.get("error") is None
            and not row.get("failed_immediate_invariants")
            and not row.get("failed_physical_invariants")
        )
        if completed:
            attempt_cost = attempt.get("cumulative_cost")
            row_cost = row.get("capped_makespan")
            if not isinstance(attempt_cost, (int, float)):
                completed = False
            elif not isinstance(row_cost, (int, float)):
                completed = False
            elif abs(float(attempt_cost) - float(row_cost)) > 1e-9:
                raise ValueError(
                    f"{profile!r} attempt and row costs differ"
                )
        if completed:
            cost = min(float(row["capped_makespan"]), episode_cap)
            classification = "completed"
        else:
            cost = episode_cap
            classification = str(
                attempt.get("status") or "invalid_branch"
            )
        costs[profile] = cost
        classifications[profile] = {
            "classification": classification,
            "completed": completed,
            "cost": cost,
            "accepted_for_backup": (
                attempt.get("accepted_for_backup") is True
            ),
            "process_status": process_audit.get("status"),
        }
    return costs, classifications


def planning_selection(
    run: Mapping[str, object],
    *,
    episode_cap: float,
) -> dict:
    costs, branches = _branch_costs(
        run,
        episode_cap=episode_cap,
    )
    checks = _require_mapping(
        run.get("gate_checks"),
        "gate_checks",
    )
    all_completed = all(
        branch["completed"] for branch in branches.values()
    )
    all_accepted = all(
        branch["accepted_for_backup"]
        for branch in branches.values()
    )
    any_accepted = any(
        branch["accepted_for_backup"]
        for branch in branches.values()
    )
    root_complete = (
        all_completed
        and all_accepted
        and checks.get("root_coverage_complete") is True
        and checks.get("partial_backup_count_zero") is True
        and checks.get("all_physical_invariants_passed") is True
        and checks.get("all_process_deadlines_accounted") is True
        and checks.get("all_fjsp_deadlines_accounted") is True
        and checks.get("all_mapf_deadlines_accounted") is True
        and checks.get("all_rollout_horizons_completed") is True
    )
    if any_accepted and not all_accepted:
        raise ValueError(
            "incomplete Root run contains a partial accepted backup"
        )

    reported = str(
        _require_mapping(
            _require_mapping(run["decision"], "decision").get(
                "selected_action"
            ),
            "decision.selected_action",
        ).get("action_id")
    )
    if root_complete:
        selected = min(
            ACTION_ORDER,
            key=lambda profile: (
                costs[profile],
                ACTION_ORDER.index(profile),
            ),
        )
        if reported != selected:
            raise ValueError(
                "complete Root run did not select minimum cost action"
            )
        used_fallback = False
    else:
        selected = RUNTIME_FALLBACK
        used_fallback = True
    return {
        "selected_profile": selected,
        "reported_profile": reported,
        "reported_selection_matches": (
            not root_complete or reported == selected
        ),
        "used_fallback": used_fallback,
        "root_complete": root_complete,
        "planning_costs": costs,
        "branch_classifications": branches,
    }


def heldout_profile_costs(
    run: Mapping[str, object],
    *,
    episode_cap: float,
) -> dict:
    costs, branches = _branch_costs(
        run,
        episode_cap=episode_cap,
    )
    return {
        "costs": costs,
        "branch_classifications": branches,
        "failure_count": sum(
            not branch["completed"]
            for branch in branches.values()
        ),
    }


def _stratified_bootstrap_mean_ci(
    values: Sequence[float],
    topologies: Sequence[str],
    *,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    if len(values) != len(topologies) or not values:
        raise ValueError(
            "bootstrap values and topologies must be non-empty "
            "and aligned"
        )
    if samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    grouped = defaultdict(list)
    for value, topology in zip(values, topologies):
        grouped[str(topology)].append(float(value))
    arrays = {
        topology: np.asarray(group, dtype=float)
        for topology, group in grouped.items()
    }
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=float)
    for index in range(samples):
        sampled = []
        for topology in sorted(arrays):
            group = arrays[topology]
            sampled.extend(
                rng.choice(group, size=len(group), replace=True)
            )
        means[index] = float(np.mean(sampled))
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _static_selector(
    rows: Sequence[dict],
    *,
    minimum_group_size: int,
    prior_strength: float,
) -> tuple[list[float], list[dict]]:
    if len(rows) < 3:
        raise ValueError(
            "static selector requires at least three clusters"
        )
    selected_costs = []
    records = []
    for test_index, row in enumerate(rows):
        train_indices = [
            index
            for index in range(len(rows))
            if index != test_index
        ]
        topology_indices = [
            index
            for index in train_indices
            if rows[index]["topology"] == row["topology"]
        ]
        if len(topology_indices) >= minimum_group_size:
            group_indices = topology_indices
            backoff_level = "topology"
        else:
            group_indices = train_indices
            backoff_level = "global"
        predictions = {}
        for profile in ACTION_ORDER:
            global_mean = float(
                np.mean(
                    [
                        rows[index]["planning_costs"][profile]
                        for index in train_indices
                    ]
                )
            )
            group_mean = float(
                np.mean(
                    [
                        rows[index]["planning_costs"][profile]
                        for index in group_indices
                    ]
                )
            )
            predictions[profile] = (
                len(group_indices) * group_mean
                + prior_strength * global_mean
            ) / (len(group_indices) + prior_strength)
        selected = min(
            ACTION_ORDER,
            key=lambda profile: (
                round(predictions[profile], 12),
                ACTION_ORDER.index(profile),
            ),
        )
        selected_cost = float(row["heldout_costs"][selected])
        selected_costs.append(selected_cost)
        records.append(
            {
                "selected_profile": selected,
                "selected_cost": selected_cost,
                "predicted_costs": predictions,
                "backoff_level": backoff_level,
                "training_cluster_count": len(train_indices),
                "selected_group_count": len(group_indices),
            }
        )
    return selected_costs, records


def _run_infrastructure_valid(
    run: Mapping[str, object],
) -> bool:
    checks = run.get("gate_checks")
    if not isinstance(checks, Mapping):
        return False
    required_true = (
        "all_fjsp_deadlines_accounted",
        "all_mapf_deadlines_accounted",
        "all_physical_invariants_passed",
        "all_process_deadlines_accounted",
        "partial_backup_count_zero",
        "search_within_wall_budget",
        "worker_pool_warmup_complete",
    )
    if not all(checks.get(field) is True for field in required_true):
        return False
    optional_required = (
        "all_mapf_sessions_released",
        "all_services_quiescent",
        "worker_remote_request_cleanup_complete",
        "worker_session_cleanup_complete",
    )
    return all(
        field not in checks or checks.get(field) is True
        for field in optional_required
    )


def _validate_pair_identity(
    pair: Mapping[str, object],
    config: Mapping[str, object],
) -> tuple[str, int, str]:
    topology = str(pair.get("topology"))
    state_seed = int(pair.get("state_seed"))
    topology_records = {
        str(item["name"]): item
        for item in config["cohort"]["topologies"]
    }
    if topology not in topology_records:
        raise ValueError(f"unknown topology: {topology!r}")
    if not (
        int(config["cohort"]["candidate_seed_start"])
        <= state_seed
        <= int(config["cohort"]["candidate_seed_stop"])
    ):
        raise ValueError(
            f"state seed outside candidate range: {state_seed}"
        )
    planning = _require_mapping(pair.get("planning"), "planning")
    heldout = _require_mapping(pair.get("heldout"), "heldout")
    planning_eligibility = snapshot_eligibility(
        planning,
        expected_topology=topology,
        expected_state_seed=state_seed,
    )
    heldout_eligibility = snapshot_eligibility(
        heldout,
        expected_topology=topology,
        expected_state_seed=state_seed,
    )
    if planning_eligibility["eligible"] is not True:
        raise ValueError(
            "planning snapshot is ineligible: "
            f"{planning_eligibility['reasons']!r}"
        )
    if heldout_eligibility["eligible"] is not True:
        raise ValueError(
            "heldout snapshot is ineligible: "
            f"{heldout_eligibility['reasons']!r}"
        )
    snapshot_sha256 = str(
        planning_eligibility["snapshot_sha256"]
    )
    if heldout_eligibility["snapshot_sha256"] != snapshot_sha256:
        raise ValueError(
            "planning and heldout snapshot hashes differ"
        )
    if (
        heldout_eligibility["semantic_signature"]
        != planning_eligibility["semantic_signature"]
    ):
        raise ValueError(
            "planning and heldout semantic signatures differ"
        )
    topology_code = int(topology_records[topology]["code"])
    expected_planning_seed = publication_seed(
        config,
        role="planning",
        topology_code=topology_code,
        state_seed=state_seed,
    )
    expected_heldout_seed = publication_seed(
        config,
        role="heldout",
        topology_code=topology_code,
        state_seed=state_seed,
    )
    if (
        planning.get("config", {}).get("planning_seed_base")
        != expected_planning_seed
    ):
        raise ValueError("planning seed role mismatch")
    if (
        heldout.get("config", {}).get("planning_seed_base")
        != expected_heldout_seed
    ):
        raise ValueError("heldout seed role mismatch")
    return topology, state_seed, snapshot_sha256


def analyze_publication_budget_curve(
    analysis: Mapping[str, object],
    config: Mapping[str, object],
    *,
    bootstrap_samples: int | None = None,
    bootstrap_seed: int | None = None,
) -> dict:
    validated_config = validate_publication_config(config)
    if analysis.get("schema_version") != ANALYSIS_SCHEMA_VERSION:
        raise ValueError(
            "unsupported publication analysis schema for budget curve"
        )
    clusters = analysis.get("clusters")
    if not isinstance(clusters, list) or not clusters:
        raise ValueError("budget curve requires publication clusters")
    fallback = str(validated_config["runtime_fallback"])
    best_fixed = str(
        analysis["global_best_fixed"]["profile"]
    )
    root_budget = validated_config["root_budget"]
    reserves = {
        "commit_reserve_ms": int(
            root_budget["commit_reserve_ms"]
        ),
        "cancellation_grace_ms": int(
            root_budget["cancellation_grace_ms"]
        ),
        "admission_margin_ms": int(
            validated_config[
                "budget_curve_admission_margin_ms"
            ]
        ),
    }
    topologies = [str(row["topology"]) for row in clusters]
    samples = (
        int(validated_config["statistics"]["bootstrap_samples"])
        if bootstrap_samples is None
        else int(bootstrap_samples)
    )
    seed = (
        int(validated_config["seeds"]["bootstrap"])
        if bootstrap_seed is None
        else int(bootstrap_seed)
    )
    rows = []
    for budget_seconds in validated_config["budget_curve_seconds"]:
        available_ms = float(budget_seconds) * 1000.0 - sum(
            reserves.values()
        )
        admitted_costs = []
        best_fixed_costs = []
        oracle_costs = []
        selected_profiles = []
        cluster_records = []
        for cluster in clusters:
            admitted = (
                cluster["root_complete"] is True
                and float(
                    cluster["planning_wall_time_seconds"]
                )
                * 1000.0
                <= available_ms
            )
            selected_profile = (
                str(cluster["selected_profile"])
                if admitted
                else fallback
            )
            heldout_costs = cluster["heldout_costs"]
            selected_cost = float(
                heldout_costs[selected_profile]
            )
            fixed_cost = float(heldout_costs[best_fixed])
            oracle_cost = float(min(heldout_costs.values()))
            admitted_costs.append(selected_cost)
            best_fixed_costs.append(fixed_cost)
            oracle_costs.append(oracle_cost)
            selected_profiles.append(selected_profile)
            cluster_records.append(
                {
                    "topology": cluster["topology"],
                    "state_seed": cluster["state_seed"],
                    "planning_wall_time_seconds": cluster[
                        "planning_wall_time_seconds"
                    ],
                    "root_admitted": admitted,
                    "selected_profile": selected_profile,
                    "heldout_selected_cost": selected_cost,
                }
            )
        improvements = [
            fixed - selected
            for fixed, selected in zip(
                best_fixed_costs,
                admitted_costs,
            )
        ]
        ci = _stratified_bootstrap_mean_ci(
            improvements,
            topologies,
            samples=samples,
            seed=seed,
        )
        fixed_oracle_gap = float(
            np.mean(best_fixed_costs) - np.mean(oracle_costs)
        )
        mean_improvement = float(np.mean(improvements))
        rows.append(
            {
                "budget_seconds": float(budget_seconds),
                "available_simulation_ms": available_ms,
                "root_coverage_count": sum(
                    row["root_admitted"]
                    for row in cluster_records
                ),
                "root_coverage_rate": float(
                    np.mean(
                        [
                            row["root_admitted"]
                            for row in cluster_records
                        ]
                    )
                ),
                "fallback_count": sum(
                    not row["root_admitted"]
                    for row in cluster_records
                ),
                "mean_heldout_cost": float(
                    np.mean(admitted_costs)
                ),
                "mean_improvement_vs_best_fixed": (
                    mean_improvement
                ),
                "improvement_ci_95": {
                    "low": ci[0],
                    "high": ci[1],
                },
                "oracle_regret_closed": (
                    mean_improvement / fixed_oracle_gap
                    if fixed_oracle_gap > 0
                    else None
                ),
                "selection_counts": dict(
                    Counter(selected_profiles)
                ),
                "clusters": cluster_records,
            }
        )
    highest = rows[-1]
    main_workpoints = [
        row for row in rows if row["budget_seconds"] in (10.0, 12.0)
    ]
    checks = {
        "all_budgets_reported": len(rows) == 4,
        "all_budgets_include_every_cluster": all(
            len(row["clusters"]) == len(clusters) for row in rows
        ),
        "highest_budget_matches_primary_search": (
            highest["mean_improvement_vs_best_fixed"]
            == analysis["root"][
                "mean_improvement_vs_best_fixed"
            ]
        ),
        "main_workpoint_mean_improvement_positive": all(
            row["mean_improvement_vs_best_fixed"] > 0
            for row in main_workpoints
        )
        and len(main_workpoints) == 2,
        "main_workpoint_ci_lower_positive": all(
            row["improvement_ci_95"]["low"] > 0
            for row in main_workpoints
        )
        and len(main_workpoints) == 2,
    }
    return {
        "schema_version": "skycausal.publication-budget-curve.v1",
        "cluster_count": len(clusters),
        "runtime_fallback": fallback,
        "best_fixed_profile": best_fixed,
        "budget_reserves": reserves,
        "bootstrap": {
            "method": "topology-stratified cluster bootstrap",
            "samples": samples,
            "seed": seed,
        },
        "method": (
            "conservative admission replay from formal planning wall "
            "time; incomplete admission uses runtime fallback"
        ),
        "rows": rows,
        "gate_checks": checks,
        "gate_passed": all(checks.values()),
    }


def analyze_publication_pairs(
    pairs: Sequence[Mapping[str, object]],
    config: Mapping[str, object],
    *,
    minimum_cluster_count: int | None = None,
    bootstrap_samples: int | None = None,
    require_provenance: bool = True,
) -> dict:
    validated_config = validate_publication_config(config)
    cohort = validated_config["cohort"]
    episode_cap = float(cohort["episode_cap"])
    minimum_clusters = (
        int(validated_config["statistics"]["minimum_cluster_count"])
        if minimum_cluster_count is None
        else int(minimum_cluster_count)
    )
    samples = (
        int(validated_config["statistics"]["bootstrap_samples"])
        if bootstrap_samples is None
        else int(bootstrap_samples)
    )
    bootstrap_seed = int(validated_config["seeds"]["bootstrap"])
    if minimum_clusters <= 0:
        raise ValueError("minimum cluster count must be positive")

    seen = set()
    rows = []
    provenance_valid = True
    for pair in pairs:
        topology, state_seed, snapshot_sha256 = (
            _validate_pair_identity(pair, validated_config)
        )
        cluster_key = (topology, state_seed)
        if cluster_key in seen:
            raise ValueError(
                f"duplicate publication cluster: {cluster_key!r}"
            )
        seen.add(cluster_key)
        planning = pair["planning"]
        heldout = pair["heldout"]
        selection = planning_selection(
            planning,
            episode_cap=episode_cap,
        )
        heldout_result = heldout_profile_costs(
            heldout,
            episode_cap=episode_cap,
        )
        pair_provenance = pair.get("provenance_valid") is True
        provenance_valid = provenance_valid and pair_provenance
        rows.append(
            {
                "topology": topology,
                "state_seed": state_seed,
                "snapshot_sha256": snapshot_sha256,
                "selected_profile": selection["selected_profile"],
                "reported_profile": selection["reported_profile"],
                "reported_selection_matches": selection[
                    "reported_selection_matches"
                ],
                "root_complete": selection["root_complete"],
                "used_fallback": selection["used_fallback"],
                "planning_costs": selection["planning_costs"],
                "planning_branch_classifications": selection[
                    "branch_classifications"
                ],
                "heldout_costs": heldout_result["costs"],
                "heldout_branch_classifications": heldout_result[
                    "branch_classifications"
                ],
                "heldout_failure_count": heldout_result[
                    "failure_count"
                ],
                "planning_wall_time_seconds": float(
                    planning.get("search_wall_time_seconds") or 0.0
                ),
                "planning_infrastructure_valid": (
                    _run_infrastructure_valid(planning)
                ),
                "heldout_infrastructure_valid": (
                    _run_infrastructure_valid(heldout)
                ),
                "provenance_valid": pair_provenance,
            }
        )

    profile_means = {
        profile: float(
            np.mean(
                [row["heldout_costs"][profile] for row in rows]
            )
        )
        for profile in ACTION_ORDER
    }
    best_fixed = min(
        ACTION_ORDER,
        key=lambda profile: (
            profile_means[profile],
            ACTION_ORDER.index(profile),
        ),
    )
    per_topology_best_fixed = {}
    for topology in sorted({row["topology"] for row in rows}):
        topology_rows = [
            row for row in rows if row["topology"] == topology
        ]
        means = {
            profile: float(
                np.mean(
                    [
                        row["heldout_costs"][profile]
                        for row in topology_rows
                    ]
                )
            )
            for profile in ACTION_ORDER
        }
        selected = min(
            ACTION_ORDER,
            key=lambda profile: (
                means[profile],
                ACTION_ORDER.index(profile),
            ),
        )
        per_topology_best_fixed[topology] = {
            "profile": selected,
            "mean_cost": means[selected],
            "profile_mean_costs": means,
        }

    static_config = validated_config["static_selector"]
    static_costs, static_records = _static_selector(
        rows,
        minimum_group_size=int(
            static_config["minimum_group_size"]
        ),
        prior_strength=float(
            static_config["topology_prior_strength"]
        ),
    )
    best_fixed_costs = [
        row["heldout_costs"][best_fixed] for row in rows
    ]
    root_costs = [
        row["heldout_costs"][row["selected_profile"]]
        for row in rows
    ]
    fallback_costs = [
        row["heldout_costs"][RUNTIME_FALLBACK]
        for row in rows
    ]
    oracle_costs = [
        min(row["heldout_costs"].values()) for row in rows
    ]
    improvements = [
        fixed - selected
        for fixed, selected in zip(best_fixed_costs, root_costs)
    ]
    headroom = [
        fixed - oracle
        for fixed, oracle in zip(best_fixed_costs, oracle_costs)
    ]
    topologies = [row["topology"] for row in rows]
    improvement_ci = _stratified_bootstrap_mean_ci(
        improvements,
        topologies,
        samples=samples,
        seed=bootstrap_seed,
    )
    headroom_ci = _stratified_bootstrap_mean_ci(
        headroom,
        topologies,
        samples=samples,
        seed=bootstrap_seed + 1,
    )

    strict_winner_profiles = set()
    non_fixed_winner_count = 0
    for row in rows:
        costs = row["heldout_costs"]
        minimum = min(costs.values())
        winners = [
            profile
            for profile in ACTION_ORDER
            if costs[profile] == minimum
        ]
        if best_fixed not in winners:
            non_fixed_winner_count += 1
        if len(winners) == 1:
            strict_winner_profiles.add(winners[0])
    strict_fjsp = {
        ACTION_COMPONENTS[profile][0]
        for profile in strict_winner_profiles
    }
    strict_mapf = {
        ACTION_COMPONENTS[profile][1]
        for profile in strict_winner_profiles
    }

    infrastructure_checks = {
        "all_planning_infrastructure_valid": all(
            row["planning_infrastructure_valid"] for row in rows
        ),
        "all_heldout_infrastructure_valid": all(
            row["heldout_infrastructure_valid"] for row in rows
        ),
        "all_reported_selections_match": all(
            row["reported_selection_matches"] for row in rows
        ),
        "all_provenance_valid": (
            provenance_valid if require_provenance else True
        ),
    }
    cohort_checks = {
        "minimum_cluster_count": len(rows) >= minimum_clusters,
        "topology_target_counts": all(
            sum(row["topology"] == topology for row in rows)
            == int(cohort["target_eligible_per_topology"])
            for topology in ("maze", "maze-b")
        )
        if minimum_cluster_count is None
        else True,
    }
    search_checks = {
        "mean_improvement_positive": (
            float(np.mean(improvements)) > 0
        ),
        "stratified_ci_lower_positive": improvement_ci[0] > 0,
        "infrastructure_gate_passed": all(
            infrastructure_checks.values()
        ),
        "cohort_gate_passed": all(cohort_checks.values()),
    }
    headroom_checks = {
        "mean_oracle_improvement_positive": (
            float(np.mean(headroom)) > 0
        ),
        "stratified_ci_lower_positive": headroom_ci[0] > 0,
        "non_best_fixed_winner_rate": (
            non_fixed_winner_count / len(rows) >= 0.20
        ),
        "fjsp_winner_diversity": len(strict_fjsp) >= 2,
        "mapf_winner_diversity": len(strict_mapf) >= 2,
    }

    for row, static_record in zip(rows, static_records):
        row["root_heldout_cost"] = row["heldout_costs"][
            row["selected_profile"]
        ]
        row["best_fixed_heldout_cost"] = row["heldout_costs"][
            best_fixed
        ]
        row["heldout_oracle_cost"] = min(
            row["heldout_costs"].values()
        )
        row["improvement_vs_best_fixed"] = (
            row["best_fixed_heldout_cost"]
            - row["root_heldout_cost"]
        )
        row["static_selector"] = static_record

    fixed_oracle_gap = float(
        np.mean(best_fixed_costs) - np.mean(oracle_costs)
    )
    mean_improvement = float(np.mean(improvements))
    analysis = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "cluster_count": len(rows),
        "profiles": list(ACTION_ORDER),
        "runtime_fallback": RUNTIME_FALLBACK,
        "profile_mean_heldout_costs": profile_means,
        "global_best_fixed": {
            "profile": best_fixed,
            "mean_cost": float(np.mean(best_fixed_costs)),
        },
        "per_topology_best_fixed": per_topology_best_fixed,
        "root": {
            "mean_heldout_cost": float(np.mean(root_costs)),
            "mean_improvement_vs_best_fixed": mean_improvement,
            "improvement_ci_95": {
                "low": improvement_ci[0],
                "high": improvement_ci[1],
            },
            "root_complete_count": sum(
                row["root_complete"] for row in rows
            ),
            "fallback_count": sum(
                row["used_fallback"] for row in rows
            ),
            "selection_counts": dict(
                Counter(row["selected_profile"] for row in rows)
            ),
            "mean_oracle_regret": float(
                np.mean(
                    [
                        selected - oracle
                        for selected, oracle in zip(
                            root_costs,
                            oracle_costs,
                        )
                    ]
                )
            ),
            "oracle_regret_closed": (
                mean_improvement / fixed_oracle_gap
                if fixed_oracle_gap > 0
                else None
            ),
        },
        "runtime_fallback_mean_heldout_cost": float(
            np.mean(fallback_costs)
        ),
        "static_selector": {
            "mean_heldout_cost": float(np.mean(static_costs)),
            "selection_counts": dict(
                Counter(
                    record["selected_profile"]
                    for record in static_records
                )
            ),
        },
        "heldout_oracle": {
            "mean_cost": float(np.mean(oracle_costs)),
            "best_fixed_oracle_gap": fixed_oracle_gap,
        },
        "headroom": {
            "mean_oracle_improvement": float(np.mean(headroom)),
            "improvement_ci_95": {
                "low": headroom_ci[0],
                "high": headroom_ci[1],
            },
            "non_best_fixed_winner_rate": (
                non_fixed_winner_count / len(rows)
            ),
            "strict_winner_profiles": sorted(
                strict_winner_profiles,
                key=ACTION_ORDER.index,
            ),
            "strict_fjsp_winner_algorithms": sorted(strict_fjsp),
            "strict_mapf_winner_algorithms": sorted(strict_mapf),
            "gate_checks": headroom_checks,
            "gate_passed": all(headroom_checks.values()),
        },
        "infrastructure_gate_checks": infrastructure_checks,
        "cohort_gate_checks": cohort_checks,
        "search_value_gate_checks": search_checks,
        "search_value_gate_passed": all(search_checks.values()),
        "overall_gate_passed": (
            all(search_checks.values())
            and all(headroom_checks.values())
        ),
        "clusters": rows,
    }
    budget_curve = analyze_publication_budget_curve(
        analysis,
        validated_config,
        bootstrap_samples=samples,
        bootstrap_seed=bootstrap_seed,
    )
    analysis["budget_curve"] = budget_curve
    analysis["overall_gate_passed"] = bool(
        analysis["overall_gate_passed"]
        and budget_curve["gate_passed"]
    )
    return analysis


def _load_pair_manifest(
    path: Path,
    *,
    expected_protocol_sha256: str,
) -> tuple[dict, list[dict]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    stored_manifest_hash = manifest.pop("manifest_hash", None)
    observed_manifest_hash = hashlib.sha256(
        _canonical_json(manifest).encode("utf-8")
    ).hexdigest()
    _require_exact(
        stored_manifest_hash,
        observed_manifest_hash,
        "pair manifest hash",
    )
    manifest["manifest_hash"] = stored_manifest_hash
    _require_exact(
        manifest.get("schema_version"),
        PAIR_MANIFEST_SCHEMA_VERSION,
        "pair manifest schema",
    )
    _require_exact(
        manifest.get("protocol_sha256"),
        expected_protocol_sha256,
        "pair manifest protocol SHA256",
    )
    stress_path = _validated_file_record(
        manifest.get("deadline_stress_manifest"),
        path.parent,
        "deadline_stress_manifest",
    )
    stress = json.loads(stress_path.read_text(encoding="utf-8"))
    stored_stress_hash = stress.pop("manifest_hash", None)
    observed_stress_hash = hashlib.sha256(
        _canonical_json(stress).encode("utf-8")
    ).hexdigest()
    _require_exact(
        stored_stress_hash,
        observed_stress_hash,
        "deadline-stress manifest hash",
    )
    _require_exact(
        stress.get("schema_version"),
        "skycausal.publication-stress-manifest.v1",
        "deadline-stress manifest schema",
    )
    _require_exact(
        stress.get("protocol_sha256"),
        expected_protocol_sha256,
        "deadline-stress protocol SHA256",
    )
    _require_exact(
        stress.get("config_sha256"),
        manifest.get("config", {}).get("sha256"),
        "deadline-stress config SHA256",
    )
    _require_exact(
        stress.get("runtime_provenance_lock"),
        manifest.get("runtime_provenance_lock"),
        "deadline-stress runtime provenance lock",
    )
    _require_exact(
        stress.get("runtime_provenance_lock", {}).get(
            "profile_images_locked"
        ),
        True,
        "deadline-stress profile image lock",
    )
    _require_exact(
        stress.get("request_count"),
        600,
        "deadline-stress request count",
    )
    _require_exact(
        stress.get("gate_passed"),
        True,
        "deadline-stress gate",
    )
    _require_exact(
        stress.get("provenance", {}).get("valid"),
        True,
        "deadline-stress provenance gate",
    )
    for field in ("stress_output", "run_manifest", "log"):
        _validated_file_record(
            stress.get(field),
            path.parent,
            f"deadline_stress.{field}",
        )
    root_stress_record = manifest.get("root_stress_manifest")
    if root_stress_record is not None:
        root_stress_path = _validated_file_record(
            root_stress_record,
            path.parent,
            "root_stress_manifest",
        )
        root_stress = json.loads(
            root_stress_path.read_text(encoding="utf-8")
        )
        stored_root_stress_hash = root_stress.pop(
            "manifest_hash",
            None,
        )
        observed_root_stress_hash = hashlib.sha256(
            _canonical_json(root_stress).encode("utf-8")
        ).hexdigest()
        _require_exact(
            stored_root_stress_hash,
            observed_root_stress_hash,
            "root-infrastructure-stress manifest hash",
        )
        _require_exact(
            root_stress.get("schema_version"),
            "skycausal.publication-root-stress-manifest.v1",
            "root-infrastructure-stress manifest schema",
        )
        _require_exact(
            root_stress.get("protocol_sha256"),
            expected_protocol_sha256,
            "root-infrastructure-stress protocol SHA256",
        )
        _require_exact(
            root_stress.get("config_sha256"),
            manifest.get("config", {}).get("sha256"),
            "root-infrastructure-stress config SHA256",
        )
        _require_exact(
            root_stress.get("runtime_provenance_lock"),
            manifest.get("runtime_provenance_lock"),
            "root-infrastructure-stress runtime provenance lock",
        )
        _require_exact(
            root_stress.get("expected_mode_counts"),
            {"normal": 25, "forced_deadline": 25},
            "root-infrastructure-stress expected mode counts",
        )
        _require_exact(
            root_stress.get("observed_mode_counts"),
            root_stress.get("expected_mode_counts"),
            "root-infrastructure-stress observed mode counts",
        )
        _require_exact(
            root_stress.get("record_count"),
            50,
            "root-infrastructure-stress record count",
        )
        _require_exact(
            root_stress.get("gate_passed"),
            True,
            "root-infrastructure-stress gate",
        )
        _validated_file_record(
            root_stress.get("input_snapshot"),
            path.parent,
            "root_infrastructure_stress.input_snapshot",
        )
        for index, record in enumerate(
            root_stress.get("records") or []
        ):
            _require_exact(
                record.get("gate_passed"),
                True,
                f"root-infrastructure-stress record {index} gate",
            )
            _require_exact(
                record.get("provenance", {}).get("valid"),
                True,
                f"root-infrastructure-stress record {index} provenance",
            )
            for field in ("run", "run_manifest", "log"):
                _validated_file_record(
                    record.get(field),
                    path.parent,
                    "root_infrastructure_stress."
                    f"records[{index}].{field}",
                )
    pairs = []
    for item in manifest.get("pairs") or []:
        pair = {
            "topology": item["topology"],
            "state_seed": item["state_seed"],
            "provenance_valid": item.get("provenance_valid") is True,
        }
        for role in ("planning", "heldout"):
            source = _validated_file_record(
                item.get(role),
                path.parent,
                role,
            )
            pair[role] = json.loads(
                source.read_text(encoding="utf-8")
            )
        pairs.append(pair)
    return manifest, pairs


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-implementation-gate",
        action="store_true",
        help="Only for unit/preflight validation, never formal data.",
    )
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    protocol_sha256 = _require_sha256(
        args.protocol_sha256,
        "protocol_sha256",
    )
    config = load_publication_config(
        args.config,
        require_frozen=not args.allow_implementation_gate,
    )
    manifest, pairs = _load_pair_manifest(
        args.pair_manifest,
        expected_protocol_sha256=protocol_sha256,
    )
    config_sha256 = _sha256_file(args.config)
    _require_exact(
        manifest.get("config", {}).get("sha256"),
        config_sha256,
        "pair manifest config SHA256",
    )
    if (
        config.get("schema_version")
        in CONFIRMATION_CONFIG_SCHEMA_VERSIONS
        and "root_stress_manifest" not in manifest
    ):
        raise ValueError(
            "confirmation pair manifest lacks root stress evidence"
        )
    analysis = analyze_publication_pairs(pairs, config)
    analysis["protocol_sha256"] = protocol_sha256
    analysis["config"] = {
        "path": str(args.config.resolve()),
        "sha256": config_sha256,
    }
    analysis["deadline_stress"] = {
        "gate_passed": True,
        "request_count": 600,
        "manifest": manifest["deadline_stress_manifest"],
    }
    if "root_stress_manifest" in manifest:
        analysis["root_infrastructure_stress"] = {
            "gate_passed": True,
            "record_count": 50,
            "manifest": manifest["root_stress_manifest"],
        }
    analysis["pair_manifest"] = {
        "path": str(args.pair_manifest.resolve()),
        "sha256": _sha256_file(args.pair_manifest),
        "pair_count": len(manifest.get("pairs") or []),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "cluster_count": analysis["cluster_count"],
                "search_value_gate_passed": analysis[
                    "search_value_gate_passed"
                ],
                "headroom_gate_passed": analysis["headroom"][
                    "gate_passed"
                ],
                "overall_gate_passed": analysis[
                    "overall_gate_passed"
                ],
            },
            sort_keys=True,
        )
    )
    if analysis["overall_gate_passed"] is not True:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
