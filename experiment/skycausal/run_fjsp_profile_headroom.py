#!/usr/bin/env python3
"""Run same-snapshot FJSP profile branches for machine breakdowns."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import random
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
from experiment.skycausal.run_machine_response_value import _event
from experiment.skycausal.run_partial_repair_value import (
    _capture_target_snapshot,
    _commitment_snapshot,
    _immediate_invariants,
    _make_coordinator,
    _make_env,
    _rollout,
    _run_clean_reference,
)
from experiment.skycausal.solver_profile_activation import (
    FJSPRuntimeProfile,
    SolverProfileActivator,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULT_SCHEMA_VERSION = "skycausal.fjsp-profile-headroom.v1"
PROFILE_CONFIG_SCHEMA_VERSION = "skycausal.fjsp-profile-config.v1"


def _parse_named(values: list[str], option: str) -> dict[str, str]:
    parsed = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{option} must use NAME=VALUE: {value}")
        name, raw = value.split("=", 1)
        if not name or not raw:
            raise ValueError(f"{option} must use NAME=VALUE: {value}")
        parsed[name] = raw
    return parsed


def _normalize_profile_spec(name: str, raw: dict) -> dict:
    if not str(name).strip():
        raise ValueError("profile name must be non-empty")
    if not isinstance(raw, dict):
        raise ValueError(f"profile {name!r} must be an object")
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
            f"profile {name!r} has unknown fields: {unknown}"
        )
    required = {"service_url", "algorithm", "config", "budget_ms"}
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(
            f"profile {name!r} is missing fields: {missing}"
        )
    config = raw["config"]
    if not isinstance(config, dict) or not config:
        raise ValueError(f"profile {name!r} config must be non-empty")
    budget_ms = int(raw["budget_ms"])
    timeout_seconds = float(
        raw.get("timeout_seconds", max(10.0, budget_ms / 1000 + 5.0))
    )
    if budget_ms <= 0 or timeout_seconds <= 0:
        raise ValueError(
            f"profile {name!r} budget/timeout must be positive"
        )
    service_url = str(raw["service_url"]).rstrip("/")
    algorithm = str(raw["algorithm"]).strip()
    if not service_url or not algorithm:
        raise ValueError(
            f"profile {name!r} service_url/algorithm must be non-empty"
        )
    return {
        "service_url": service_url,
        "algorithm": algorithm,
        "config": deepcopy(config),
        "budget_ms": budget_ms,
        "timeout_seconds": timeout_seconds,
        "image_digest": (
            str(raw["image_digest"])
            if raw.get("image_digest") is not None
            else None
        ),
    }


def _parse_profiles(
    values: list[str],
    service_url: str,
) -> dict[str, dict]:
    parsed = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--profile must use NAME=SECONDS: {value}")
        name, raw_seconds = value.split("=", 1)
        seconds = float(raw_seconds)
        if not name or seconds <= 0:
            raise ValueError(f"invalid FJSP profile: {value}")
        if name in parsed:
            raise ValueError(f"duplicate FJSP profile: {name}")
        parsed[name] = _normalize_profile_spec(
            name,
            {
                "service_url": service_url,
                "algorithm": "cp_sat",
                "config": {
                    "time_limit": seconds,
                    "num_workers": 1,
                },
                "budget_ms": max(1, int(seconds * 1000)),
                "timeout_seconds": max(10.0, seconds + 5.0),
            },
        )
    if len(parsed) < 2:
        raise ValueError("at least two FJSP profiles are required")
    return parsed


def _load_profile_config(path: Path) -> dict[str, dict]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load profile config: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("profile config must be an object")
    if payload.get("schema_version") != PROFILE_CONFIG_SCHEMA_VERSION:
        raise ValueError(
            "unsupported FJSP profile config schema: "
            f"{payload.get('schema_version')!r}"
        )
    unknown = sorted(set(payload) - {"schema_version", "profiles"})
    if unknown:
        raise ValueError(
            f"profile config has unknown fields: {unknown}"
        )
    profiles = payload.get("profiles")
    if not isinstance(profiles, dict) or len(profiles) < 2:
        raise ValueError(
            "profile config must declare at least two profiles"
        )
    return {
        str(name): _normalize_profile_spec(str(name), raw)
        for name, raw in profiles.items()
    }


def _snapshot_hash(snapshot: dict) -> str:
    return hashlib.sha256(
        pickle.dumps(snapshot, protocol=4)
    ).hexdigest()


def _dynamic_solver_wall_time(revisions: list[dict]) -> float:
    return sum(
        float(revision.get("solver_wall_time") or 0.0)
        for revision in revisions
        if revision.get("trigger", {}).get("response_action")
        == AFFECTED_JOB_PARTIAL_RESCHEDULING
    )


def _initial_revision_hash(revisions: list[dict]) -> str | None:
    for revision in revisions:
        if revision.get("trigger", {}).get("type") == "initial_schedule":
            return revision.get("output_hash")
    return None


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
) -> dict:
    runtime_name = f"{profile_name}:runtime"
    runtime_config = deepcopy(profile_spec["config"])
    runtime_config["seed"] = solver_seed
    runtime = FJSPRuntimeProfile(
        service_url=profile_spec["service_url"],
        algorithm=profile_spec["algorithm"],
        config=runtime_config,
        timeout_seconds=profile_spec["timeout_seconds"],
        budget_ms=profile_spec["budget_ms"],
    )
    profile = SolverProfile(
        name=profile_name,
        fjsp_profile=runtime_name,
        minimum_budget_ms=profile_spec["budget_ms"],
        supported_event_types=(MACHINE_BREAKDOWN,),
        metadata={
            "algorithm": profile_spec["algorithm"],
            "budget_ms": profile_spec["budget_ms"],
            "image_digest": profile_spec.get("image_digest"),
            "solver_seed": solver_seed,
        },
    )
    portfolio = SolverPortfolio((profile,))
    backend = PortfolioDecisionBackend(
        operator_backend=FixedDecisionBackend(
            preferred_action_id=AFFECTED_JOB_PARTIAL_RESCHEDULING,
        ),
        profile_priority=(profile_name,),
    )
    activator = SolverProfileActivator(
        fjsp_profiles={runtime_name: runtime},
    )
    controller = machine_decision_controller(
        backend=backend,
        budget=DecisionBudget(
            wall_time_ms=profile_spec["budget_ms"],
        ),
        solver_portfolio=portfolio,
        state_builder=machine_decision_state,
        profile_activator=activator,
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
            f"profile branch was not applied: {response}"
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
    solver_wall_time = 0.0
    if active_revision is not None:
        solver_wall_time = float(
            active_revision.output_artifact.get(
                "stats",
                {},
            ).get("wall_time", 0.0)
        )
    if solver_wall_time * 1000 > profile_spec["budget_ms"]:
        raise RuntimeError(
            f"profile {profile_name!r} exceeded compute budget: "
            f"{solver_wall_time * 1000:.3f}ms > "
            f"{profile_spec['budget_ms']}ms"
        )
    outcome = _rollout(
        env,
        coordinator,
        obs,
        max_steps,
        response,
        intervention_result["immediate_invariants"],
    )
    failed_invariants = sorted(
        name
        for name, passed in outcome["immediate_invariants"].items()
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
        "capped_makespan": float(outcome["capped_makespan"]),
        "episode_cap": int(max_steps),
        "profile_budget_ms": int(profile_spec["budget_ms"]),
        "profile_algorithm": profile_spec["algorithm"],
        "profile_service_url": profile_spec["service_url"],
        "profile_image_digest": profile_spec.get("image_digest"),
        "profile_compute_time_seconds": _dynamic_solver_wall_time(
            revisions
        ),
        "fjsp_request_audit": fjsp_request_audit,
        "fallback_used": response.get("status") == "fallback_used",
        "fallback_policy": response.get("fallback_policy"),
        "fallback_reason": response.get("fallback_reason"),
        "rollout_wall_time_seconds": float(
            outcome["rollout_wall_time"]
        ),
        "physical_outcome_hash": outcome["physical_outcome_hash"],
        "initial_revision_hash": _initial_revision_hash(revisions),
        "failed_immediate_invariants": failed_invariants,
        "error": (
            "failed_immediate_invariants"
            if failed_invariants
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
    profiles: dict[str, dict],
    baseline_time_limit: float,
    service_url: str,
    severity: str,
    num_agv: int,
    max_steps: int,
    due_factor: float,
    exogenous_seed: int,
) -> list[dict]:
    random.seed(seed)
    np.random.seed(seed)
    clean_env = _make_env(
        fjsp_path,
        mapf_spec,
        seed,
        num_agv,
        max_steps,
    )
    clean_coordinator = _make_coordinator(
        service_url,
        seed,
        baseline_time_limit,
    )
    clean = _run_clean_reference(
        clean_env,
        clean_coordinator,
        seed,
        max_steps,
    )
    if not clean["done"]:
        raise RuntimeError("clean reference did not complete")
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
    )
    snapshot_coordinator = _make_coordinator(
        service_url,
        seed,
        baseline_time_limit,
    )
    snapshot, target = _capture_target_snapshot(
        snapshot_env,
        snapshot_coordinator,
        seed,
        max_steps,
        due_dates,
        clean["makespan"],
        set(clean["critical_path"]),
    )
    if snapshot is None or target is None:
        raise RuntimeError("no eligible machine-breakdown snapshot found")

    rows = []
    snapshot_digest = _snapshot_hash(snapshot)
    for profile_name, profile_spec in profiles.items():
        branch_env = _make_env(
            fjsp_path,
            mapf_spec,
            seed,
            num_agv,
            max_steps,
        )
        branch_coordinator = _make_coordinator(
            service_url,
            seed,
            baseline_time_limit,
        )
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
                "profile_budget_ms": int(
                    profile_spec["budget_ms"]
                ),
                "profile_algorithm": profile_spec["algorithm"],
                "profile_service_url": profile_spec["service_url"],
                "profile_image_digest": profile_spec.get(
                    "image_digest"
                ),
                "profile_compute_time_seconds": 0.0,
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
    exogenous_seeds = {row["fork"]["exogenous_seed"] for row in rows}
    if len(snapshot_hashes) != 1:
        raise RuntimeError("profile branches did not share one snapshot")
    if len(initial_hashes) > 1:
        raise RuntimeError(
            "profile branches did not share one initial schedule"
        )
    if len(exogenous_seeds) != 1:
        raise RuntimeError(
            "profile branches did not share one exogenous seed"
        )
    return rows


def _write_output(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fjsp", action="append", required=True)
    parser.add_argument("--map", action="append", required=True)
    profile_group = parser.add_mutually_exclusive_group(required=True)
    profile_group.add_argument("--profile", action="append")
    profile_group.add_argument("--profile-config", type=Path)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--severity", default="high")
    parser.add_argument("--baseline-time-limit", type=float, default=1.0)
    parser.add_argument("--num-agv", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--due-factor", type=float, default=1.10)
    parser.add_argument("--exogenous-seed-base", type=int, default=76000)
    parser.add_argument("--fjsp-service-url", required=True)
    parser.add_argument("--fjsp-image-digest")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.fjsp_cases = _parse_named(args.fjsp, "--fjsp")
    args.map_cases = _parse_named(args.map, "--map")
    args.profiles = (
        _load_profile_config(args.profile_config)
        if args.profile_config is not None
        else _parse_profiles(args.profile, args.fjsp_service_url)
    )
    args.seeds = [
        int(value) for value in args.seeds.split(",") if value.strip()
    ]
    return args


def main() -> None:
    args = _arguments()
    if args.fjsp_image_digest:
        os.environ["FJSP_IMAGE_DIGEST"] = args.fjsp_image_digest
    health = {
        "baseline": requests.get(
            f"{args.fjsp_service_url.rstrip('/')}/health",
            timeout=10,
        ).json(),
        "profiles": {},
    }
    for profile_name, profile_spec in args.profiles.items():
        health["profiles"][profile_name] = requests.get(
            f"{profile_spec['service_url']}/health",
            timeout=10,
        ).json()
    config = {
        "fjsp": args.fjsp_cases,
        "maps": args.map_cases,
        "profiles": args.profiles,
        "seeds": args.seeds,
        "severity": args.severity,
        "baseline_time_limit": args.baseline_time_limit,
        "num_agv": args.num_agv,
        "max_steps": args.max_steps,
        "due_factor": args.due_factor,
        "exogenous_seed_base": args.exogenous_seed_base,
        "fjsp_service_url": args.fjsp_service_url,
        "fjsp_image_digest": args.fjsp_image_digest,
        "profile_config_path": (
            str(args.profile_config)
            if args.profile_config is not None
            else None
        ),
        "branch_isolation": "same_snapshot_profile_activation",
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
                        profiles=args.profiles,
                        baseline_time_limit=args.baseline_time_limit,
                        service_url=args.fjsp_service_url,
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
        raise RuntimeError("no FJSP profile rows were produced")

    input_files = [
        Path(path) for path in args.fjsp_cases.values()
    ] + [
        Path(spec.split("@", 1)[1])
        for spec in args.map_cases.values()
        if "@" in spec
    ]
    if args.profile_config is not None:
        input_files.append(args.profile_config)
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
