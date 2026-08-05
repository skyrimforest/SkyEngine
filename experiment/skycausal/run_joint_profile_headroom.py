#!/usr/bin/env python3
"""Run same-snapshot joint FJSP-MAPF profile branches."""

from __future__ import annotations

import argparse
import json
import random
import re
import traceback
from copy import deepcopy
from pathlib import Path

import numpy as np
import requests

from experiment.skycausal.decision_backend import (
    DecisionBudget,
    FixedDecisionBackend,
    PortfolioDecisionBackend,
    SolverPortfolio,
    SolverProfile,
)
from experiment.skycausal.machine_decision_policies import (
    machine_decision_state,
)
from experiment.skycausal.machine_response import (
    AFFECTED_JOB_PARTIAL_RESCHEDULING,
    MACHINE_BREAKDOWN,
    machine_decision_controller,
)
from experiment.skycausal.r1_recovery import reference_due_dates
from experiment.skycausal.reproducibility import (
    build_run_manifest,
    write_run_manifest,
)
from experiment.skycausal.rollout_horizon import (
    capture_repair_operation_milestone,
    remaining_job_chain_lower_bound,
    repair_operation_milestone_reached,
    repair_operation_milestone_status,
)
from experiment.skycausal.run_fjsp_profile_headroom import (
    _dynamic_solver_wall_time,
    _initial_revision_hash,
    _normalize_profile_spec,
    _parse_named,
    _snapshot_hash,
    _write_output,
)
from experiment.skycausal.run_machine_response_value import _event
from experiment.skycausal.run_partial_repair_value import (
    _capture_target_snapshot,
    _commitment_snapshot,
    _immediate_invariants,
    _make_env,
    _rollout,
    _run_clean_reference,
)
from experiment.skycausal.solver_profile_activation import (
    FJSPRuntimeProfile,
    MAPFRuntimeProfile,
    SolverProfileActivator,
    _loaded_transports,
)
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULT_SCHEMA_VERSION = "skycausal.joint-profile-headroom.v1"
PROFILE_CONFIG_SCHEMA_VERSION = "skycausal.joint-profile-config.v1"


def _normalize_mapf_spec(name: str, raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"profile {name!r} MAPF spec must be an object")
    allowed = {
        "service_url",
        "algorithm",
        "config",
        "budget_ms",
        "timeout_seconds",
        "image_digest",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(
            f"profile {name!r} MAPF spec has unknown fields: {unknown}"
        )
    required = {
        "service_url",
        "algorithm",
        "config",
        "budget_ms",
    }
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(
            f"profile {name!r} MAPF spec is missing fields: {missing}"
        )
    budget_ms = int(raw["budget_ms"])
    timeout_seconds = float(raw.get("timeout_seconds", 6.0))
    algorithm = str(raw["algorithm"]).strip()
    if budget_ms <= 0 or timeout_seconds <= 0 or not algorithm:
        raise ValueError(
            f"profile {name!r} MAPF budget/timeout/algorithm is invalid"
        )
    runtime = MAPFRuntimeProfile(
        service_url=str(raw["service_url"]),
        config=raw["config"],
        timeout_seconds=timeout_seconds,
    )
    return {
        **runtime.to_dict(),
        "algorithm": algorithm,
        "budget_ms": budget_ms,
        "image_digest": (
            str(raw["image_digest"])
            if raw.get("image_digest") is not None
            else None
        ),
    }


def _normalize_joint_profile(name: str, raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"joint profile {name!r} must be an object")
    unknown = sorted(
        set(raw) - {"fjsp", "mapf", "decision_budget_ms"}
    )
    if unknown:
        raise ValueError(
            f"joint profile {name!r} has unknown fields: {unknown}"
        )
    missing = sorted({"fjsp", "mapf"} - set(raw))
    if missing:
        raise ValueError(
            f"joint profile {name!r} is missing fields: {missing}"
        )
    fjsp = _normalize_profile_spec(f"{name}:fjsp", raw["fjsp"])
    FJSPRuntimeProfile(
        service_url=fjsp["service_url"],
        algorithm=fjsp["algorithm"],
        config=fjsp["config"],
        timeout_seconds=fjsp["timeout_seconds"],
    )
    mapf = _normalize_mapf_spec(name, raw["mapf"])
    minimum_budget = fjsp["budget_ms"] + mapf["budget_ms"]
    decision_budget_ms = int(
        raw.get("decision_budget_ms", minimum_budget)
    )
    if decision_budget_ms < minimum_budget:
        raise ValueError(
            f"joint profile {name!r} decision budget must be at least "
            f"{minimum_budget}ms"
        )
    return {
        "fjsp": fjsp,
        "mapf": mapf,
        "decision_budget_ms": decision_budget_ms,
    }


def _load_profile_config(path: Path) -> tuple[str, dict[str, dict]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load joint profile config: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("joint profile config must be an object")
    if payload.get("schema_version") != PROFILE_CONFIG_SCHEMA_VERSION:
        raise ValueError(
            "unsupported joint profile config schema: "
            f"{payload.get('schema_version')!r}"
        )
    unknown = sorted(
        set(payload) - {"schema_version", "baseline_profile", "profiles"}
    )
    if unknown:
        raise ValueError(
            f"joint profile config has unknown fields: {unknown}"
        )
    profiles = payload.get("profiles")
    if not isinstance(profiles, dict) or len(profiles) < 2:
        raise ValueError(
            "joint profile config must declare at least two profiles"
        )
    normalized = {
        str(name): _normalize_joint_profile(str(name), raw)
        for name, raw in profiles.items()
    }
    baseline = str(payload.get("baseline_profile", ""))
    if baseline not in normalized:
        raise ValueError(
            "baseline_profile must name one declared joint profile"
        )
    return baseline, normalized


def _apply_mapf_budget_override(
    profiles: dict[str, dict],
    *,
    budget_ms: int | None,
    time_limit_ms: int | None,
) -> None:
    if budget_ms is not None and budget_ms <= 0:
        raise ValueError("MAPF budget override must be positive")
    if time_limit_ms is not None and time_limit_ms <= 0:
        raise ValueError("MAPF time limit override must be positive")
    for profile in profiles.values():
        if budget_ms is not None:
            profile["mapf"]["budget_ms"] = int(budget_ms)
        if time_limit_ms is not None:
            profile["mapf"]["config"]["time_limit_ms"] = int(
                time_limit_ms
            )
        profile["decision_budget_ms"] = (
            profile["fjsp"]["budget_ms"]
            + profile["mapf"]["budget_ms"]
        )


def _seeded_config(config: dict, seed: int) -> dict:
    return {**deepcopy(config), "seed": int(seed)}


def _make_coordinator(profile: dict, seed: int) -> Coordinator:
    fjsp = profile["fjsp"]
    mapf = profile["mapf"]
    return Coordinator(
        job_solver="online_fjsp",
        route_solver="rolling_mapf_http",
        assigner="nearest",
        job_solver_kwargs={
            "service_url": fjsp["service_url"],
            "algorithm": fjsp["algorithm"],
            "config": _seeded_config(fjsp["config"], seed),
            "timeout": fjsp["timeout_seconds"],
        },
        route_solver_kwargs={
            "service_url": mapf["service_url"],
            "timeout": mapf["timeout_seconds"],
            **_seeded_config(mapf["config"], seed),
        },
    )


def _safe_switch_snapshot(env, _coordinator) -> bool:
    return not _loaded_transports(env)


def _controller(
    profile_name: str,
    profile_spec: dict,
    solver_seed: int,
):
    fjsp_name = f"{profile_name}:fjsp"
    mapf_name = f"{profile_name}:mapf"
    fjsp_spec = profile_spec["fjsp"]
    mapf_spec = profile_spec["mapf"]
    fjsp_runtime = FJSPRuntimeProfile(
        service_url=fjsp_spec["service_url"],
        algorithm=fjsp_spec["algorithm"],
        config=_seeded_config(fjsp_spec["config"], solver_seed),
        timeout_seconds=fjsp_spec["timeout_seconds"],
        budget_ms=fjsp_spec["budget_ms"],
    )
    mapf_runtime = MAPFRuntimeProfile(
        service_url=mapf_spec["service_url"],
        config=_seeded_config(mapf_spec["config"], solver_seed),
        timeout_seconds=mapf_spec["timeout_seconds"],
    )
    profile = SolverProfile(
        name=profile_name,
        fjsp_profile=fjsp_name,
        mapf_profile=mapf_name,
        minimum_budget_ms=profile_spec["decision_budget_ms"],
        supported_event_types=(MACHINE_BREAKDOWN,),
        metadata={
            "fjsp_algorithm": fjsp_spec["algorithm"],
            "mapf_algorithm": mapf_spec["algorithm"],
            "fjsp_budget_ms": fjsp_spec["budget_ms"],
            "mapf_budget_ms": mapf_spec["budget_ms"],
            "solver_seed": solver_seed,
        },
    )
    backend = PortfolioDecisionBackend(
        operator_backend=FixedDecisionBackend(
            preferred_action_id=AFFECTED_JOB_PARTIAL_RESCHEDULING,
        ),
        profile_priority=(profile_name,),
    )
    activator = SolverProfileActivator(
        fjsp_profiles={fjsp_name: fjsp_runtime},
        mapf_profiles={mapf_name: mapf_runtime},
    )
    return machine_decision_controller(
        backend=backend,
        budget=DecisionBudget(
            wall_time_ms=profile_spec["decision_budget_ms"],
        ),
        solver_portfolio=SolverPortfolio((profile,)),
        state_builder=machine_decision_state,
        profile_activator=activator,
    )


def _compact_mapf_events(events: list[dict]) -> list[dict]:
    fields = (
        "query_succeeded",
        "fallback_used",
        "fallback_policy",
        "initial_plan_length",
        "selected_plan_length",
        "base_query_seconds",
        "base_failure_count",
        "solver",
        "native_objective",
        "solver_runtime_ms",
        "request_control",
        "deadline_audit",
        "path_makespan",
        "sum_of_costs",
        "suboptimality_bound",
        "planning_horizon",
        "refinement_invoked",
        "probe_invoked",
        "refinement_succeeded",
        "refined_plan_length",
        "refinement_benefit_steps",
        "refinement_query_seconds",
        "refinement_request_control",
        "refinement_deadline_audit",
        "refinement_failure",
        "failure_attempts",
    )
    return [
        {
            field: deepcopy(event[field])
            for field in fields
            if field in event
        }
        for event in events
    ]


def _terminal_physical_invariants(outcome: dict) -> dict[str, bool]:
    immediate = dict(outcome["immediate_invariants"])
    if not all(isinstance(value, bool) for value in immediate.values()):
        raise ValueError("immediate invariants must be bool values")
    transport = outcome["transport_audit"]
    return {
        **immediate,
        "transport_semantics_valid": bool(
            transport["transport_semantics_valid"]
        ),
        "terminal_transport_count_valid": bool(
            transport["terminal_transport_count_valid"]
        ),
        "no_duplicate_operation_delivery": not bool(
            transport["duplicate_operation_delivery"]
        ),
        "no_duplicate_finished_task_id": not bool(
            transport["duplicate_finished_task_id"]
        ),
        "no_cancelled_task_executed": not bool(
            transport["cancelled_task_executed"]
        ),
    }


def _run_profile_branch(
    env,
    coordinator,
    snapshot: dict,
    target: dict,
    *,
    severity: str,
    profile_name: str,
    profile_spec: dict,
    solver_seed: int,
    exogenous_seed: int,
    max_steps: int,
    rollout_horizon: dict | None = None,
) -> dict:
    controller = _controller(
        profile_name,
        profile_spec,
        solver_seed,
    )
    event = _event(target, severity)

    def intervention(branch_env, branch_coordinator):
        before = _commitment_snapshot(branch_env.pogema_env)
        injection = branch_env.exception_injector.inject_manual(
            branch_env.pogema_env,
            branch_env.env_timeline,
            event,
        )
        response = controller.apply(
            branch_env,
            branch_coordinator,
            event,
        )
        request_audits = getattr(
            branch_coordinator.job_solver.gateway,
            "request_audits",
            [],
        )
        after = _commitment_snapshot(branch_env.pogema_env)
        return {
            "injection": injection,
            "response": response,
            "immediate_invariants": _immediate_invariants(before, after),
            "mapf_query_start_index": len(
                branch_coordinator.route_solver.get_query_events()
            ),
            "fjsp_request_audit": (
                deepcopy(request_audits[-1])
                if request_audits
                else None
            ),
        }

    obs, fork_info = env.fork(
        snapshot,
        intervention=intervention,
        exogenous_seed=exogenous_seed,
        coordinator=coordinator,
    )
    intervention_result = fork_info["intervention_result"]
    response = intervention_result["response"]
    if response.get("status") not in {"applied", "fallback_used"}:
        raise RuntimeError(
            f"joint profile branch was not applied: {response}"
        )
    fjsp_request_audit = intervention_result["fjsp_request_audit"]
    if (
        response.get("status") == "applied"
        and (
            fjsp_request_audit is None
            or (fjsp_request_audit.get("deadline_audit") or {}).get(
                "status"
            )
            != "completed"
        )
    ):
        raise RuntimeError(
            f"profile {profile_name!r} has no completed FJSP "
            "deadline audit"
        )
    active_revision = (
        coordinator.job_solver.plan_revision_ledger.latest_activated()
    )
    fjsp_wall_time = 0.0
    if active_revision is not None:
        fjsp_wall_time = float(
            active_revision.output_artifact.get(
                "stats",
                {},
            ).get("wall_time", 0.0)
        )
    fjsp_budget_ms = profile_spec["fjsp"]["budget_ms"]
    if fjsp_wall_time * 1000 > fjsp_budget_ms:
        raise RuntimeError(
            f"profile {profile_name!r} exceeded FJSP budget: "
            f"{fjsp_wall_time * 1000:.3f}ms > {fjsp_budget_ms}ms"
        )

    milestone = None
    stop_condition = None
    stop_label = "terminal"
    if rollout_horizon is not None:
        if rollout_horizon.get("type") != (
            "repair_plus_completed_operations"
        ):
            raise ValueError(
                "unsupported joint profile rollout horizon"
            )
        milestone = capture_repair_operation_milestone(
            env,
            target_machine_id=int(target["machine_id"]),
            required_new_finished_operations=int(
                rollout_horizon["completed_operations"]
            ),
        )
        stop_condition = lambda current_env: (
            repair_operation_milestone_reached(
                current_env,
                milestone,
            )
        )
        stop_label = "repair_plus_completed_operations"

    outcome = _rollout(
        env,
        coordinator,
        obs,
        max_steps,
        response,
        intervention_result["immediate_invariants"],
        stop_condition=stop_condition,
        stop_label=stop_label,
    )
    if milestone is None:
        horizon_audit = {
            "type": "terminal",
            "completed": True,
            "stop_reason": outcome["rollout_stop_reason"],
        }
        rollout_value = float(outcome["capped_makespan"])
        leaf_bound = None
    else:
        milestone_status = repair_operation_milestone_status(
            env,
            milestone,
        )
        capped_terminal = (
            bool(outcome["done"])
            or outcome["rollout_stop_reason"] == "episode_cap"
        )
        horizon_completed = (
            milestone_status["reached"] or capped_terminal
        )
        leaf_bound = remaining_job_chain_lower_bound(env)
        rollout_value = (
            float(outcome["capped_makespan"])
            if capped_terminal
            else float(leaf_bound["lower_bound_makespan"])
        )
        horizon_audit = {
            **milestone_status,
            "completed": horizon_completed,
            "stop_reason": outcome["rollout_stop_reason"],
            "capped_terminal": capped_terminal,
        }
    event_start = intervention_result["mapf_query_start_index"]
    mapf_events = coordinator.route_solver.get_query_events()[event_start:]
    compact_events = _compact_mapf_events(mapf_events)
    successful_events = [
        item
        for item in compact_events
        if item.get("query_succeeded") is True
    ]
    fallback_events = [
        item
        for item in compact_events
        if item.get("fallback_used") is True
    ]
    if not successful_events and not fallback_events:
        raise RuntimeError(
            f"profile {profile_name!r} made no completed or fallback "
            "MAPF query"
        )
    observed_solvers = {
        str(item.get("solver"))
        for item in successful_events
        if item.get("solver") is not None
    }
    expected_solver = profile_spec["mapf"]["algorithm"]
    if observed_solvers != {expected_solver}:
        raise RuntimeError(
            f"profile {profile_name!r} used MAPF solvers "
            f"{sorted(observed_solvers)}, expected {expected_solver!r}"
        )
    solver_runtimes = [
        float(item["solver_runtime_ms"])
        for item in successful_events
        if item.get("solver_runtime_ms") is not None
    ]
    mapf_budget_ms = profile_spec["mapf"]["budget_ms"]
    if solver_runtimes and max(solver_runtimes) > mapf_budget_ms:
        raise RuntimeError(
            f"profile {profile_name!r} exceeded MAPF budget: "
            f"{max(solver_runtimes):.3f}ms > {mapf_budget_ms}ms"
        )
    mapf_query_time = sum(
        float(item.get("base_query_seconds") or 0.0)
        + float(item.get("refinement_query_seconds") or 0.0)
        for item in compact_events
    )
    failed_invariants = sorted(
        name
        for name, passed in outcome["immediate_invariants"].items()
        if passed is not True
    )
    physical_invariants = _terminal_physical_invariants(outcome)
    failed_physical_invariants = sorted(
        name
        for name, passed in physical_invariants.items()
        if passed is not True
    )
    revisions = outcome["plan_revisions"]
    return {
        "solver": profile_name,
        "fjsp_instance": None,
        "map": None,
        "seed": solver_seed,
        "severity": severity,
        "response_action": AFFECTED_JOB_PARTIAL_RESCHEDULING,
        "done": bool(outcome["done"]),
        "terminal_raw_makespan": (
            float(outcome["makespan"])
            if outcome["done"]
            else None
        ),
        "capped_makespan": float(outcome["capped_makespan"]),
        "rollout_value": rollout_value,
        "rollout_horizon": horizon_audit,
        "rollout_step_count": int(outcome["rollout_step_count"]),
        "leaf_lower_bound": leaf_bound,
        "episode_cap": int(max_steps),
        "profile_compute_time_seconds": (
            _dynamic_solver_wall_time(revisions) + mapf_query_time
        ),
        "fjsp_algorithm": profile_spec["fjsp"]["algorithm"],
        "mapf_algorithm": expected_solver,
        "fjsp_budget_ms": fjsp_budget_ms,
        "mapf_budget_ms": mapf_budget_ms,
        "fjsp_compute_time_seconds": _dynamic_solver_wall_time(revisions),
        "fjsp_request_audit": fjsp_request_audit,
        "fjsp_fallback_used": response.get("status") == "fallback_used",
        "fjsp_fallback_policy": response.get("fallback_policy"),
        "fjsp_fallback_reason": response.get("fallback_reason"),
        "mapf_query_time_seconds": mapf_query_time,
        "mapf_query_count": len(compact_events),
        "mapf_max_solver_runtime_ms": (
            max(solver_runtimes) if solver_runtimes else 0.0
        ),
        "mapf_query_events": compact_events,
        "mapf_fallback_count": len(fallback_events),
        "rollout_wall_time_seconds": float(
            outcome["rollout_wall_time"]
        ),
        "physical_outcome_hash": outcome["physical_outcome_hash"],
        "initial_revision_hash": _initial_revision_hash(revisions),
        "failed_immediate_invariants": failed_invariants,
        "physical_invariants": physical_invariants,
        "failed_physical_invariants": failed_physical_invariants,
        "error": (
            "failed_physical_invariants"
            if failed_physical_invariants
            else None
        ),
        "snapshot_hash": _snapshot_hash(snapshot),
        "fork": {
            "state_schema_version": fork_info["state_schema_version"],
            "exogenous_seed": fork_info["exogenous_seed"],
        },
        "decision": response.get("decision"),
        "profile_activation": response.get("profile_activation"),
        "plan_revisions": revisions,
    }


def run_case(
    *,
    family: str,
    fjsp_path: str,
    topology: str,
    mapf_spec: str,
    seed: int,
    baseline_profile: str,
    profiles: dict[str, dict],
    severity: str,
    num_agv: int,
    max_steps: int,
    due_factor: float,
    exogenous_seed: int,
) -> list[dict]:
    random.seed(seed)
    np.random.seed(seed)
    baseline = profiles[baseline_profile]
    clean_env = _make_env(
        fjsp_path,
        mapf_spec,
        seed,
        num_agv,
        max_steps,
        obs_type="MAPF",
    )
    clean_coordinator = _make_coordinator(baseline, seed)
    clean = _run_clean_reference(
        clean_env,
        clean_coordinator,
        seed,
        max_steps,
    )
    if not clean["done"]:
        raise RuntimeError("joint clean reference did not complete")
    due_dates = reference_due_dates(
        clean["completion_times"],
        due_factor,
    )

    snapshot_env = _make_env(
        fjsp_path,
        mapf_spec,
        seed,
        num_agv,
        max_steps,
        obs_type="MAPF",
    )
    snapshot_coordinator = _make_coordinator(baseline, seed)
    snapshot, target = _capture_target_snapshot(
        snapshot_env,
        snapshot_coordinator,
        seed,
        max_steps,
        due_dates,
        clean["makespan"],
        set(clean["critical_path"]),
        snapshot_predicate=_safe_switch_snapshot,
    )
    if snapshot is None or target is None:
        raise RuntimeError(
            "no safe joint machine-breakdown snapshot found"
        )
    target["safe_switch_loaded_transport_count"] = 0

    rows = []
    snapshot_digest = _snapshot_hash(snapshot)
    for profile_name, profile_spec in profiles.items():
        branch_env = _make_env(
            fjsp_path,
            mapf_spec,
            seed,
            num_agv,
            max_steps,
            obs_type="MAPF",
        )
        branch_coordinator = _make_coordinator(baseline, seed)
        branch_env.reset(seed=seed)
        try:
            row = _run_profile_branch(
                branch_env,
                branch_coordinator,
                snapshot,
                target,
                severity=severity,
                profile_name=profile_name,
                profile_spec=profile_spec,
                solver_seed=seed,
                exogenous_seed=exogenous_seed,
                max_steps=max_steps,
            )
        except Exception as exc:
            row = {
                "solver": profile_name,
                "seed": seed,
                "severity": severity,
                "response_action": (
                    AFFECTED_JOB_PARTIAL_RESCHEDULING
                ),
                "done": False,
                "capped_makespan": float(max_steps),
                "episode_cap": int(max_steps),
                "profile_compute_time_seconds": 0.0,
                "fjsp_algorithm": profile_spec["fjsp"]["algorithm"],
                "mapf_algorithm": profile_spec["mapf"]["algorithm"],
                "fjsp_budget_ms": profile_spec["fjsp"]["budget_ms"],
                "mapf_budget_ms": profile_spec["mapf"]["budget_ms"],
                "fjsp_compute_time_seconds": 0.0,
                "mapf_query_time_seconds": 0.0,
                "mapf_query_count": 0,
                "mapf_max_solver_runtime_ms": 0.0,
                "mapf_query_events": [],
                "rollout_wall_time_seconds": 0.0,
                "physical_outcome_hash": None,
                "initial_revision_hash": None,
                "failed_immediate_invariants": [],
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
                "snapshot_hash": snapshot_digest,
                "fork": {"exogenous_seed": exogenous_seed},
                "decision": None,
                "profile_activation": None,
                "plan_revisions": [],
            }
        row["fjsp_instance"] = family
        row["map"] = topology
        row["target"] = target
        rows.append(row)

    snapshot_hashes = {row["snapshot_hash"] for row in rows}
    initial_hashes = {
        row["initial_revision_hash"]
        for row in rows
        if row["initial_revision_hash"] is not None
    }
    exogenous_seeds = {
        row["fork"]["exogenous_seed"] for row in rows
    }
    if len(snapshot_hashes) != 1:
        raise RuntimeError(
            "joint profile branches did not share one snapshot"
        )
    if len(initial_hashes) > 1:
        raise RuntimeError(
            "joint profile branches did not share one initial schedule"
        )
    if len(exogenous_seeds) != 1:
        raise RuntimeError(
            "joint profile branches did not share one exogenous seed"
        )
    return rows


def _canonical_algorithm(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _health_check(profiles: dict[str, dict]) -> dict:
    health = {"fjsp": {}, "mapf": {}}
    for profile_name, profile in profiles.items():
        for component in ("fjsp", "mapf"):
            spec = profile[component]
            key = spec["service_url"]
            if key in health[component]:
                continue
            response = requests.get(
                f"{key}/health",
                timeout=10,
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") != "ok":
                raise RuntimeError(
                    f"{component} service is not healthy: {payload}"
                )
            observed = payload.get(
                "solver" if component == "fjsp" else "algorithm"
            )
            if (
                observed is not None
                and _canonical_algorithm(observed)
                != _canonical_algorithm(spec["algorithm"])
            ):
                raise RuntimeError(
                    f"{profile_name!r} expected {component} algorithm "
                    f"{spec['algorithm']!r}, got {observed!r}"
                )
            health[component][key] = payload
    return health


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fjsp", action="append", required=True)
    parser.add_argument("--map", action="append", required=True)
    parser.add_argument("--profile-config", type=Path, required=True)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--severity", default="high")
    parser.add_argument("--num-agv", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--due-factor", type=float, default=1.10)
    parser.add_argument("--exogenous-seed-base", type=int, default=88000)
    parser.add_argument("--mapf-budget-ms", type=int)
    parser.add_argument("--mapf-time-limit-ms", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.fjsp_cases = _parse_named(args.fjsp, "--fjsp")
    args.map_cases = _parse_named(args.map, "--map")
    args.baseline_profile, args.profiles = _load_profile_config(
        args.profile_config
    )
    _apply_mapf_budget_override(
        args.profiles,
        budget_ms=args.mapf_budget_ms,
        time_limit_ms=args.mapf_time_limit_ms,
    )
    args.seeds = [
        int(value) for value in args.seeds.split(",") if value.strip()
    ]
    return args


def main() -> None:
    args = _arguments()
    health = _health_check(args.profiles)
    config = {
        "fjsp": args.fjsp_cases,
        "maps": args.map_cases,
        "baseline_profile": args.baseline_profile,
        "profiles": args.profiles,
        "profile_config_path": str(args.profile_config),
        "seeds": args.seeds,
        "severity": args.severity,
        "num_agv": args.num_agv,
        "max_steps": args.max_steps,
        "due_factor": args.due_factor,
        "exogenous_seed_base": args.exogenous_seed_base,
        "mapf_budget_override_ms": args.mapf_budget_ms,
        "mapf_time_limit_override_ms": args.mapf_time_limit_ms,
        "branch_isolation": (
            "same_snapshot_joint_profile_activation_no_loaded_transport"
        ),
    }
    payload = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "config": config,
        "health": health,
        "rows": [],
        "errors": [],
    }
    total = (
        len(args.fjsp_cases)
        * len(args.map_cases)
        * len(args.seeds)
    )
    completed = 0
    for family, fjsp_path in args.fjsp_cases.items():
        for topology, mapf_spec in args.map_cases.items():
            for seed in args.seeds:
                exogenous_seed = (
                    args.exogenous_seed_base
                    + seed
                    + 1000 * sorted(args.fjsp_cases).index(family)
                    + 100 * sorted(args.map_cases).index(topology)
                )
                try:
                    rows = run_case(
                        family=family,
                        fjsp_path=fjsp_path,
                        topology=topology,
                        mapf_spec=mapf_spec,
                        seed=seed,
                        baseline_profile=args.baseline_profile,
                        profiles=args.profiles,
                        severity=args.severity,
                        num_agv=args.num_agv,
                        max_steps=args.max_steps,
                        due_factor=args.due_factor,
                        exogenous_seed=exogenous_seed,
                    )
                    payload["rows"].extend(rows)
                    completed += 1
                    print(
                        f"[{completed}/{total}] "
                        f"{family}/{topology}/seed-{seed}: "
                        f"profiles={len(rows)}",
                        flush=True,
                    )
                except Exception as exc:
                    payload["errors"].append(
                        {
                            "family": family,
                            "topology": topology,
                            "seed": seed,
                            "type": type(exc).__name__,
                            "message": str(exc),
                            "traceback": traceback.format_exc(),
                        }
                    )
                    print(
                        f"[ERROR] {family}/{topology}/seed-{seed}: {exc}",
                        flush=True,
                    )
                _write_output(args.output, payload)
    if not payload["rows"]:
        raise RuntimeError("no joint profile rows were produced")

    input_files = [
        Path(path) for path in args.fjsp_cases.values()
    ] + [
        Path(spec.split("@", 1)[1])
        for spec in args.map_cases.values()
        if "@" in spec
    ] + [args.profile_config]
    manifest_path = args.output.with_name(
        f"{args.output.stem}_manifest.json"
    )
    manifest = build_run_manifest(
        REPO_ROOT,
        config,
        input_files,
        [args.output],
    )
    write_run_manifest(manifest_path, manifest)
    print(f"WROTE {args.output}")
    print(f"WROTE {manifest_path}")
    if payload["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
