#!/usr/bin/env python3
"""Run paired R1 disruption-cascade and hierarchical-recovery experiments."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import random
import sys
import traceback
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiment.skycausal.r1_recovery import (
    HierarchicalRecoveryController,
    apply_due_dates,
    cascade_audit,
    choose_r1_targets,
    disruption_event,
    reference_due_dates,
    summarize_trajectory,
)
from experiment.skycausal.reproducibility import (
    build_run_manifest,
    write_run_manifest,
)
from run import create_env_from_instance
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)


RESULT_SCHEMA_VERSION = "skycausal.r1-cascade.v1"
STRATEGIES = ("U0", "U1", "U2", "U3")
EVENT_TYPES = (
    "machine_breakdown",
    "agv_breakdown",
    "temporary_obstacle",
)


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


def _canonical_hash(value) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _make_env(
    fjsp_path: str,
    mapf_spec: str,
    seed: int,
    num_agv: int,
    max_steps: int,
    route_solver: str,
):
    os.environ["SEED"] = str(seed)
    os.environ["NUM_AGV"] = str(num_agv)
    os.environ["NUM_EPOCH"] = str(max_steps)
    use_global_mapf = route_solver in {
        "rolling_mapf_http",
        "reservation_astar",
    }
    use_coordinated_execution = (
        use_global_mapf or route_solver == "liveness_guard"
    )
    os.environ["OBS_TYPE"] = "MAPF" if use_global_mapf else "default"
    os.environ["COLLISION_SYSTEM"] = (
        "soft" if use_coordinated_execution else "priority"
    )
    return create_env_from_instance(
        fjsp_path,
        mapf_spec,
        random_target=False,
        obs_type="MAPF" if use_global_mapf else "default",
        exception_config={"enabled": False},
        processing_time_config={"preset": "no_variance", "random_seed": seed + 1},
    )


def _make_coordinator(
    route_solver: str,
    seed: int,
    service_url: str,
    time_limit_ms: int,
) -> Coordinator:
    if route_solver == "rolling_mapf_http":
        route_kwargs = {
            "service_url": service_url,
            "time_limit_ms": time_limit_ms,
            "seed": seed,
            "max_init_retries": 0,
            "forbid_follow": False,
            "execution_window": 8,
        }
    elif route_solver == "reservation_astar":
        route_kwargs = {"seed": seed, "forbid_follow": False}
    elif route_solver == "liveness_guard":
        route_kwargs = {
            "random_seed": seed,
            "random_rate": 0.2,
            "stall_threshold": 12,
            "recovery_window": 32,
        }
    else:
        route_kwargs = {"random_seed": seed, "random_rate": 0.2}
    return Coordinator(
        job_solver="greedy",
        route_solver=route_solver,
        assigner="nearest",
        route_solver_kwargs=route_kwargs,
    )


def _decide(coordinator, obs):
    with contextlib.redirect_stdout(io.StringIO()):
        return coordinator.decide(obs)


def _step_row(env) -> dict:
    penv = env.pogema_env
    active_destinations = {
        tuple(task.destination)
        for task in penv.active_transfers
        if task.destination is not None
    }
    starvation = sum(
        machine.current_op is None
        and not machine.input_queue
        and tuple(machine.location) in active_destinations
        for machine in penv.machines
    )
    latest = env.metrics_hub.get_latest() or {}
    return {
        "step": int(env.env_timeline),
        "throughput_jobs": int(latest.get("throughput_jobs", 0)),
        "inbound_starvation_count": int(starvation),
        "transport_delay": float(
            max(0.0, latest.get("transport_blocking_delay_mean", 0.0))
        ),
    }


def _rollout(env, coordinator, obs, max_steps: int, audit: dict) -> dict:
    rows = []
    for _ in range(max_steps):
        if env.job_all_done():
            break
        actions = _decide(coordinator, obs)
        obs, _rewards, terminations, _truncated, _info = env.step(actions)
        rows.append(_step_row(env))
        if terminations.get("job_done", False):
            break
    summary = summarize_trajectory(env, rows, audit)
    summary["schedule_nervousness"] = coordinator.get_schedule_nervousness()
    if hasattr(coordinator.route_solver, "get_diagnostics"):
        summary["route_liveness"] = (
            coordinator.route_solver.get_diagnostics()
        )
    return summary


def _run_clean_reference(env, coordinator, seed: int, max_steps: int) -> dict:
    obs, _ = env.reset(seed=seed)
    return _rollout(
        env,
        coordinator,
        obs,
        max_steps,
        HierarchicalRecoveryController("U0").audit.as_dict(),
    )


def _capture_target_snapshots(
    env,
    coordinator,
    seed: int,
    max_steps: int,
    due_dates: dict[int, int],
    critical_path: set[tuple[int, int]],
    earliest_step: int,
) -> tuple[dict, dict]:
    apply_due_dates(env.init_jobs, due_dates)
    obs, _ = env.reset(seed=seed)
    snapshots = {}
    targets = {}
    for _ in range(max_steps):
        if env.job_all_done():
            break
        actions = _decide(coordinator, obs)
        obs, _rewards, terminations, _truncated, _info = env.step(actions)
        if env.env_timeline < earliest_step:
            continue
        candidates = choose_r1_targets(
            env,
            critical_path,
            coordinator=coordinator,
        )
        for event_type in EVENT_TYPES:
            if event_type not in candidates:
                continue
            if (
                event_type == "machine_breakdown"
                and event_type in snapshots
            ):
                continue
            target = dict(candidates[event_type])
            target["branch_step"] = int(env.env_timeline)
            snapshots[event_type] = env.get_state(coordinator=coordinator)
            targets[event_type] = target
        if terminations.get("job_done", False):
            break
    return snapshots, targets


def _compact_outcome(summary: dict) -> dict:
    return {
        key: value
        for key, value in summary.items()
        if key not in {"operations", "step_metrics"}
    }


def _run_branch(
    env,
    coordinator,
    snapshot: dict,
    target: dict,
    severity: str,
    strategy: str,
    exogenous_seed: int,
    max_steps: int,
) -> tuple[dict, dict, dict]:
    controller = HierarchicalRecoveryController(strategy)
    event = disruption_event(target, severity)

    def intervention(branch_env, branch_coordinator):
        injection = branch_env.exception_injector.inject_manual(
            branch_env.pogema_env,
            branch_env.env_timeline,
            event,
        )
        recovery = controller.apply(
            branch_env,
            branch_coordinator,
            event,
        )
        return {"injection": injection, "recovery": recovery}

    obs, fork_info = env.fork(
        snapshot,
        intervention=intervention,
        exogenous_seed=exogenous_seed,
        coordinator=coordinator,
    )
    summary = _rollout(
        env,
        coordinator,
        obs,
        max_steps,
        controller.audit.as_dict(),
    )
    injection = fork_info["intervention_result"]["injection"]
    event_applied = injection.get("status") == "ok"
    return summary, fork_info, {
        "event": event,
        "event_applied": event_applied,
    }


def _run_no_event_twin(
    env,
    coordinator,
    snapshot: dict,
    exogenous_seed: int,
    max_steps: int,
) -> dict:
    obs, _fork_info = env.fork(
        snapshot,
        intervention=None,
        exogenous_seed=exogenous_seed,
        coordinator=coordinator,
    )
    return _rollout(
        env,
        coordinator,
        obs,
        max_steps,
        HierarchicalRecoveryController("U0").audit.as_dict(),
    )


def run_case(
    family: str,
    fjsp_path: str,
    topology: str,
    mapf_spec: str,
    seed: int,
    args,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    env = _make_env(
        fjsp_path,
        mapf_spec,
        seed,
        args.num_agv,
        args.max_steps,
        args.route_solver,
    )
    coordinator = _make_coordinator(
        args.route_solver,
        seed,
        args.service_url,
        args.mapf_time_limit_ms,
    )
    clean = _run_clean_reference(env, coordinator, seed, args.max_steps)
    if not clean["done"]:
        raise RuntimeError("clean reference did not complete")
    due_dates = reference_due_dates(clean["completion_times"], args.due_factor)
    terminal_key = clean["critical_path"][-1]
    terminal_job_id = int(terminal_key.split(":", 1)[0])
    critical_path = {
        (terminal_job_id, int(key.split(":", 1)[1]))
        for key in clean["operations"]
        if int(key.split(":", 1)[0]) == terminal_job_id
    }

    env = _make_env(
        fjsp_path,
        mapf_spec,
        seed,
        args.num_agv,
        args.max_steps,
        args.route_solver,
    )
    coordinator = _make_coordinator(
        args.route_solver,
        seed,
        args.service_url,
        args.mapf_time_limit_ms,
    )
    snapshots, targets = _capture_target_snapshots(
        env,
        coordinator,
        seed,
        args.max_steps,
        due_dates,
        critical_path,
        earliest_step=int(math.floor(0.70 * clean["makespan"])),
    )
    missing = sorted(set(EVENT_TYPES) - set(snapshots))

    case = {
        "family": family,
        "fjsp_path": str(Path(fjsp_path).resolve()),
        "topology": topology,
        "mapf_spec": mapf_spec,
        "seed": seed,
        "route_solver": args.route_solver,
        "clean_reference": _compact_outcome(clean),
        "due_dates": due_dates,
        "target_discovery": {
            "targets": targets,
            "missing_event_types": missing,
        },
        "experiments": [],
    }
    for event_index, event_type in enumerate(EVENT_TYPES):
        if event_type not in snapshots:
            continue
        snapshot = snapshots[event_type]
        target = targets[event_type]
        exogenous_seed = args.exogenous_seed_base + seed * 100 + event_index
        no_event = _run_no_event_twin(
            env,
            coordinator,
            snapshot,
            exogenous_seed,
            args.max_steps,
        )
        baseline_hash = _canonical_hash(_compact_outcome(no_event))
        for severity in args.severities:
            for strategy in STRATEGIES:
                observed, fork_info, event_info = _run_branch(
                    env,
                    coordinator,
                    snapshot,
                    target,
                    severity,
                    strategy,
                    exogenous_seed,
                    args.max_steps,
                )
                cascade = cascade_audit(
                    no_event,
                    observed,
                    target,
                    event_info["event_applied"],
                )
                compact = _compact_outcome(observed)
                case["experiments"].append(
                    {
                        "event_type": event_type,
                        "severity": severity,
                        "strategy": strategy,
                        "branch_step": target["branch_step"],
                        "exogenous_seed": exogenous_seed,
                        "event": event_info["event"],
                        "event_applied": event_info["event_applied"],
                        "baseline_twin_hash": baseline_hash,
                        "outcome_hash": _canonical_hash(compact),
                        "outcome": compact,
                        "cascade": cascade,
                        "fork": {
                            "state_schema_version": fork_info[
                                "state_schema_version"
                            ],
                            "exogenous_seed": fork_info["exogenous_seed"],
                        },
                    }
                )
    return case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fjsp",
        action="append",
        required=True,
        help="NAME=/absolute/path/to/instance.json",
    )
    parser.add_argument(
        "--map",
        action="append",
        required=True,
        help="NAME=INSTANCE@/absolute/path/to/maps.yaml",
    )
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--severities", default="low,medium,high")
    parser.add_argument("--num-agv", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--due-factor", type=float, default=1.10)
    parser.add_argument("--exogenous-seed-base", type=int, default=51000)
    parser.add_argument(
        "--route-solver",
        choices=(
            "astar",
            "liveness_guard",
            "reservation_astar",
            "rolling_mapf_http",
        ),
        default="reservation_astar",
    )
    parser.add_argument(
        "--service-url",
        default="http://localhost:18107",
    )
    parser.add_argument("--mapf-time-limit-ms", type=int, default=200)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.severities = [
        value.strip() for value in args.severities.split(",") if value.strip()
    ]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    fjsp_cases = _parse_named(args.fjsp, "--fjsp")
    map_cases = _parse_named(args.map, "--map")

    results = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "config": {
            "fjsp": fjsp_cases,
            "maps": map_cases,
            "seeds": seeds,
            "severities": args.severities,
            "num_agv": args.num_agv,
            "max_steps": args.max_steps,
            "due_factor": args.due_factor,
            "exogenous_seed_base": args.exogenous_seed_base,
            "route_solver": args.route_solver,
            "service_url": args.service_url,
            "mapf_time_limit_ms": args.mapf_time_limit_ms,
        },
        "cases": [],
        "errors": [],
    }
    total = len(fjsp_cases) * len(map_cases) * len(seeds)
    completed = 0
    for family, fjsp_path in fjsp_cases.items():
        for topology, mapf_spec in map_cases.items():
            for seed in seeds:
                label = f"{family}/{topology}/seed-{seed}"
                try:
                    case = run_case(
                        family,
                        fjsp_path,
                        topology,
                        mapf_spec,
                        seed,
                        args,
                    )
                    results["cases"].append(case)
                    completed += 1
                    print(
                        f"[{completed}/{total}] {label}: "
                        f"{len(case['experiments'])} branches, "
                        f"missing={case['target_discovery']['missing_event_types']}",
                        flush=True,
                    )
                except Exception as exc:
                    results["errors"].append(
                        {
                            "family": family,
                            "topology": topology,
                            "seed": seed,
                            "type": type(exc).__name__,
                            "message": str(exc),
                            "traceback": traceback.format_exc(),
                        }
                    )
                    print(f"[ERROR] {label}: {exc}", flush=True)
                    if args.fail_fast:
                        raise

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest_path = args.output.with_name(f"{args.output.stem}_manifest.json")
    input_files = [
        Path(path) for path in fjsp_cases.values()
    ] + [
        Path(spec.split("@", 1)[1])
        for spec in map_cases.values()
        if "@" in spec
    ]
    manifest = build_run_manifest(
        REPO_ROOT,
        results["config"],
        input_files,
        [args.output],
    )
    write_run_manifest(manifest_path, manifest)
    print(f"WROTE {args.output}")
    print(f"WROTE {manifest_path}")
    if results["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
