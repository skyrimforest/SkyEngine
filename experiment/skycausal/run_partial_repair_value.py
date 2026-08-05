#!/usr/bin/env python3
"""Run paired recovery-level value experiments with online CP-SAT repair."""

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
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import numpy as np
import requests


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiment.skycausal.r1_recovery import (
    HierarchicalRecoveryController,
    apply_due_dates,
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
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    encode_cp_sat_request,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    build_residual_problem,
)


RESULT_SCHEMA_VERSION = "skycausal.partial-repair-value.v1"
RECOVERY_LEVELS = (0, 1, 2, 3)
SEVERITY_DURATION = {"low": 5, "medium": 15, "high": 30}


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
    *,
    obs_type: str = "default",
    processing_time_preset: str = "no_variance",
):
    os.environ["SEED"] = str(seed)
    os.environ["NUM_AGV"] = str(num_agv)
    os.environ["NUM_EPOCH"] = str(max_steps)
    os.environ["OBS_TYPE"] = obs_type
    os.environ["COLLISION_SYSTEM"] = "soft"
    with contextlib.redirect_stdout(io.StringIO()):
        return create_env_from_instance(
            fjsp_path,
            mapf_spec,
            random_target=False,
            obs_type=obs_type,
            exception_config={"enabled": False},
            processing_time_config={
                "preset": processing_time_preset,
                "random_seed": seed + 1,
            },
        )


def _make_coordinator(
    service_url: str,
    seed: int,
    cp_time_limit: int,
) -> Coordinator:
    return Coordinator(
        job_solver="online_fjsp",
        route_solver="liveness_guard",
        assigner="nearest",
        job_solver_kwargs={
            "service_url": service_url,
            "config": {
                "time_limit": cp_time_limit,
                "num_workers": 1,
                "seed": seed,
            },
        },
        route_solver_kwargs={
            "random_seed": seed,
            "random_rate": 0.0,
            "stall_threshold": 12,
            "recovery_window": 32,
        },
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


def _operation_key(operation) -> str:
    return f"{int(operation.job_id)}:{int(operation.op_id)}"


def _finished_tasks(penv) -> list:
    return [
        task
        for tasks in penv.agv_finished_tasks
        for task in tasks
    ]


def _transport_audit(penv, activation: dict | None) -> dict:
    finished = _finished_tasks(penv)
    operation_ids = [
        f"{int(task.job_id)}:{int(task.op_id)}" for task in finished
    ]
    task_ids = [int(task.task_id) for task in finished]
    cancelled = set((activation or {}).get("cancelled_task_ids", []))
    expected_operations = sum(len(job.ops) for job in penv.jobs)
    semantics_valid = all(
        task.pickup_at == task.source
        and task.assign_time >= 0
        and task.pickup_time >= task.assign_time
        and task.finish_time >= task.pickup_time
        for task in finished
    )
    return {
        "expected_operation_count": expected_operations,
        "finished_transport_count": len(finished),
        "finished_operation_ids": operation_ids,
        "finished_task_ids": task_ids,
        "duplicate_operation_delivery": (
            len(operation_ids) != len(set(operation_ids))
        ),
        "duplicate_finished_task_id": len(task_ids) != len(set(task_ids)),
        "cancelled_task_executed": bool(cancelled & set(task_ids)),
        "transport_semantics_valid": semantics_valid,
        "terminal_transport_count_valid": (
            not all(job.is_completed for job in penv.jobs)
            or len(finished) == expected_operations
        ),
    }


def _physical_outcome(summary: dict) -> dict:
    return {
        "done": summary["done"],
        "capped_makespan": summary["capped_makespan"],
        "completion_times": summary["completion_times"],
        "operations": summary["operations"],
        "transport_audit": summary["transport_audit"],
        "event_history": summary["event_history"],
    }


def _compact_revisions(coordinator) -> list[dict]:
    revisions = []
    for revision in coordinator.job_solver.plan_revision_ledger.revisions:
        stats = revision.output_artifact.get("stats", {})
        revisions.append(
            {
                "revision_id": revision.revision_id,
                "parent_revision_id": revision.parent_revision_id,
                "status": revision.status,
                "recovery_level": revision.recovery_level,
                "input_hash": revision.input_hash,
                "output_hash": revision.output_hash,
                "trigger": revision.trigger,
                "frozen_operations": revision.frozen_operations,
                "reschedulable_operations": revision.input_problem.get(
                    "reschedulable_operations",
                    [],
                ),
                "activation": revision.activation,
                "solver_status": stats.get("status"),
                "solver_wall_time": stats.get("wall_time"),
                "planned_makespan": stats.get("makespan"),
            }
        )
    return revisions


def _rollout(
    env,
    coordinator,
    obs,
    max_steps: int,
    recovery_audit: dict,
    immediate_invariants: dict | None = None,
    stop_condition: Callable[[object], bool] | None = None,
    stop_label: str = "custom_physical_milestone",
) -> dict:
    rows = []
    started = time.perf_counter()
    stop_reason = None
    while env.env_timeline < max_steps and not env.job_all_done():
        actions = _decide(coordinator, obs)
        obs, _rewards, terminations, _truncated, _info = env.step(actions)
        rows.append(_step_row(env))
        if terminations.get("job_done", False):
            stop_reason = "job_done"
            break
        if stop_condition is not None and stop_condition(env):
            stop_reason = str(stop_label)
            break
    if stop_reason is None:
        stop_reason = (
            "job_done"
            if env.job_all_done()
            else "episode_cap"
        )
    wall_time = time.perf_counter() - started
    summary = summarize_trajectory(env, rows, recovery_audit)
    summary["capped_makespan"] = (
        float(summary["makespan"])
        if summary["done"]
        else float(max_steps)
    )
    summary["rollout_wall_time"] = wall_time
    summary["rollout_stop_reason"] = stop_reason
    summary["rollout_step_count"] = len(rows)
    summary["schedule_nervousness"] = coordinator.get_schedule_nervousness()
    summary["plan_revisions"] = _compact_revisions(coordinator)
    active = coordinator.job_solver.plan_revision_ledger.latest_activated()
    activation = active.activation if active is not None else None
    summary["transport_audit"] = _transport_audit(
        env.pogema_env,
        activation,
    )
    summary["immediate_invariants"] = dict(immediate_invariants or {})
    summary["job_solver_diagnostics"] = (
        coordinator.job_solver.get_diagnostics()
    )
    if hasattr(coordinator.route_solver, "get_diagnostics"):
        summary["route_liveness"] = (
            coordinator.route_solver.get_diagnostics()
        )
    summary["physical_outcome_hash"] = _canonical_hash(
        _physical_outcome(summary)
    )
    return summary


def _run_clean_reference(
    env,
    coordinator,
    seed: int,
    max_steps: int,
) -> dict:
    obs, _ = env.reset(seed=seed)
    return _rollout(
        env,
        coordinator,
        obs,
        max_steps,
        HierarchicalRecoveryController(0).audit.as_dict(),
    )


def _operation_lookup(penv) -> dict[str, object]:
    return {
        _operation_key(operation): operation
        for job in penv.jobs
        for operation in job.ops
    }


def _candidate_for_machine(
    env,
    coordinator,
    obs: dict,
    machine,
    critical_path: set[str],
) -> dict | None:
    solver = coordinator.job_solver
    solver.set_context(obs["task_observation"])
    scope, frozen = solver._partial_repair_scope(
        obs["job_observation"],
        int(machine.id),
    )
    if not scope:
        return None
    assignments = solver.get_schedule_audit().get(
        "machine_assignments",
        {},
    )
    planned_on_failed = [
        key
        for key in scope
        if assignments.get(key) is not None
        and int(assignments[key]) == int(machine.id)
    ]
    if not planned_on_failed:
        return None
    operations = _operation_lookup(env.pogema_env)
    alternative_operations = []
    for key in planned_on_failed:
        operation = operations[key]
        alternatives = [
            int(machine_id)
            for machine_id, _processing_time in (
                operation.machine_options_with_time or []
            )
            if int(machine_id) != int(machine.id)
            and env.pogema_env.machines[int(machine_id)].status == "OK"
        ]
        if alternatives:
            alternative_operations.append(key)
    if not alternative_operations:
        return None

    problem = build_residual_problem(
        obs["job_observation"],
        obs["task_observation"],
        frozen_operations=frozen,
    )
    _payload, adapter = encode_cp_sat_request(
        problem,
        solver.solver_config,
    )
    if adapter["unresolved_commitments"]:
        return None
    current_key = _operation_key(machine.current_op)
    return {
        "type": "machine_breakdown",
        "machine_id": int(machine.id),
        "current_operation": current_key,
        "current_operation_on_critical_path": current_key in critical_path,
        "repair_scope": scope,
        "frozen_operations": frozen,
        "planned_on_failed_machine": planned_on_failed,
        "alternative_operations": alternative_operations,
        "affected_operations": [
            [int(value) for value in current_key.split(":")]
        ],
    }


def _capture_target_snapshot(
    env,
    coordinator,
    seed: int,
    max_steps: int,
    due_dates: dict[int, int],
    clean_makespan: float,
    critical_path: set[str],
    *,
    snapshot_predicate=None,
) -> tuple[dict | None, dict | None]:
    apply_due_dates(env.init_jobs, due_dates)
    obs, _ = env.reset(seed=seed)
    earliest_step = int(math.ceil(0.20 * clean_makespan))
    while env.env_timeline < max_steps and not env.job_all_done():
        actions = _decide(coordinator, obs)
        obs, _rewards, terminations, _truncated, _info = env.step(actions)
        if env.env_timeline >= earliest_step:
            candidates = []
            for machine in sorted(
                env.pogema_env.machines,
                key=lambda item: int(item.id),
            ):
                if machine.status != "OK" or machine.current_op is None:
                    continue
                candidate = _candidate_for_machine(
                    env,
                    coordinator,
                    obs,
                    machine,
                    critical_path,
                )
                if candidate is not None:
                    candidates.append(candidate)
            if candidates and (
                snapshot_predicate is None
                or snapshot_predicate(env, coordinator)
            ):
                candidates.sort(
                    key=lambda item: (
                        not item["current_operation_on_critical_path"],
                        int(item["machine_id"]),
                    )
                )
                target = candidates[0]
                target["branch_step"] = int(env.env_timeline)
                target["earliest_allowed_step"] = earliest_step
                return env.get_state(coordinator=coordinator), target
        if terminations.get("job_done", False):
            break
    return None, None


def _commitment_snapshot(penv) -> dict:
    loaded = {}
    for task in penv.agv_current_task:
        if task is not None and task.is_loaded:
            loaded[int(task.task_id)] = {
                "operation": f"{task.job_id}:{task.op_id}",
                "source": task.source,
                "destination": task.destination,
                "pickup_time": task.pickup_time,
            }
    queues = {
        int(machine.id): [
            _operation_key(operation) for operation in machine.input_queue
        ]
        for machine in penv.machines
    }
    processing = {
        int(machine.id): (
            _operation_key(machine.current_op)
            if machine.current_op is not None
            else None
        )
        for machine in penv.machines
    }
    elapsed = {
        int(machine_id): float(value)
        for machine_id, value in penv.machine_process_time.items()
    }
    preemptions = {
        _operation_key(operation): int(operation.preemption_count)
        for job in penv.jobs
        for operation in job.ops
    }
    return {
        "loaded": loaded,
        "queues": queues,
        "processing": processing,
        "elapsed": elapsed,
        "preemptions": preemptions,
    }


def _immediate_invariants(before: dict, after: dict) -> dict:
    processing_preserved = all(
        operation is None or after["processing"].get(machine_id) == operation
        for machine_id, operation in before["processing"].items()
    )
    elapsed_preserved = all(
        operation is None
        or after["elapsed"].get(machine_id) == before["elapsed"].get(machine_id)
        for machine_id, operation in before["processing"].items()
    )
    return {
        "processing_operations_preserved": processing_preserved,
        "processing_elapsed_preserved": elapsed_preserved,
        "machine_queues_preserved": before["queues"] == after["queues"],
        "loaded_transports_preserved": before["loaded"] == after["loaded"],
        "preemption_counts_preserved": (
            before["preemptions"] == after["preemptions"]
        ),
    }


def _run_branch(
    env,
    coordinator,
    snapshot: dict,
    target: dict,
    severity: str,
    recovery_level: int,
    exogenous_seed: int,
    max_steps: int,
) -> tuple[dict, dict]:
    controller = HierarchicalRecoveryController(recovery_level)
    event = {
        "type": "machine_breakdown",
        "machine_id": int(target["machine_id"]),
        "duration_steps": int(SEVERITY_DURATION[severity]),
        "reason": f"partial_repair_value_{severity}",
    }

    def intervention(branch_env, branch_coordinator):
        before = _commitment_snapshot(branch_env.pogema_env)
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
        after = _commitment_snapshot(branch_env.pogema_env)
        return {
            "injection": injection,
            "recovery": recovery,
            "immediate_invariants": _immediate_invariants(before, after),
        }

    obs, fork_info = env.fork(
        snapshot,
        intervention=intervention,
        exogenous_seed=exogenous_seed,
        coordinator=coordinator,
    )
    intervention_result = fork_info["intervention_result"]
    summary = _rollout(
        env,
        coordinator,
        obs,
        max_steps,
        controller.audit.as_dict(),
        intervention_result["immediate_invariants"],
    )
    return summary, {
        "event": event,
        "event_applied": (
            intervention_result["injection"].get("status") == "ok"
        ),
        "fork": {
            "state_schema_version": fork_info["state_schema_version"],
            "exogenous_seed": fork_info["exogenous_seed"],
        },
    }


def _run_no_event_twin(
    env,
    coordinator,
    snapshot: dict,
    exogenous_seed: int,
    max_steps: int,
) -> dict:
    obs, _ = env.fork(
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
        HierarchicalRecoveryController(0).audit.as_dict(),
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
    )
    coordinator = _make_coordinator(
        args.fjsp_service_url,
        seed,
        args.cp_time_limit,
    )
    clean = _run_clean_reference(env, coordinator, seed, args.max_steps)
    if not clean["done"]:
        raise RuntimeError("clean reference did not complete")
    due_dates = reference_due_dates(
        clean["completion_times"],
        args.due_factor,
    )

    env = _make_env(
        fjsp_path,
        mapf_spec,
        seed,
        args.num_agv,
        args.max_steps,
    )
    coordinator = _make_coordinator(
        args.fjsp_service_url,
        seed,
        args.cp_time_limit,
    )
    snapshot, target = _capture_target_snapshot(
        env,
        coordinator,
        seed,
        args.max_steps,
        due_dates,
        clean["makespan"],
        set(clean["critical_path"]),
    )
    case = {
        "family": family,
        "fjsp_path": str(Path(fjsp_path).resolve()),
        "topology": topology,
        "mapf_spec": mapf_spec,
        "seed": seed,
        "clean_reference": clean,
        "due_dates": due_dates,
        "target": target,
        "target_found": target is not None,
        "no_event_twin": None,
        "experiments": [],
    }
    if snapshot is None or target is None:
        return case

    exogenous_seed = (
        args.exogenous_seed_base
        + seed
        + 1000 * sorted(args.fjsp_cases).index(family)
        + 100 * sorted(args.map_cases).index(topology)
    )
    no_event = _run_no_event_twin(
        env,
        coordinator,
        snapshot,
        exogenous_seed,
        args.max_steps,
    )
    case["no_event_twin"] = no_event
    case["baseline_twin_hash"] = no_event["physical_outcome_hash"]
    for severity in args.severities:
        for recovery_level in RECOVERY_LEVELS:
            outcome, event_info = _run_branch(
                env,
                coordinator,
                snapshot,
                target,
                severity,
                recovery_level,
                exogenous_seed,
                args.max_steps,
            )
            case["experiments"].append(
                {
                    "severity": severity,
                    "recovery_level": recovery_level,
                    "recovery_action": outcome["recovery_audit"][
                        "recovery_action"
                    ],
                    "branch_step": target["branch_step"],
                    "exogenous_seed": exogenous_seed,
                    "event": event_info["event"],
                    "event_applied": event_info["event_applied"],
                    "fork": event_info["fork"],
                    "outcome": outcome,
                }
            )
    return case


def main() -> None:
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
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--due-factor", type=float, default=1.10)
    parser.add_argument("--exogenous-seed-base", type=int, default=63000)
    parser.add_argument("--cp-time-limit", type=int, default=5)
    parser.add_argument(
        "--fjsp-service-url",
        default="http://localhost:18120",
    )
    parser.add_argument("--fjsp-image-digest")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.seeds = [
        int(value) for value in args.seeds.split(",") if value.strip()
    ]
    args.severities = [
        value.strip() for value in args.severities.split(",") if value.strip()
    ]
    args.fjsp_cases = _parse_named(args.fjsp, "--fjsp")
    args.map_cases = _parse_named(args.map, "--map")
    if args.fjsp_image_digest:
        os.environ["FJSP_IMAGE_DIGEST"] = args.fjsp_image_digest

    health_before = requests.get(
        f"{args.fjsp_service_url.rstrip('/')}/health",
        timeout=10,
    ).json()
    results = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "config": {
            "fjsp": args.fjsp_cases,
            "maps": args.map_cases,
            "seeds": args.seeds,
            "severities": args.severities,
            "num_agv": args.num_agv,
            "max_steps": args.max_steps,
            "due_factor": args.due_factor,
            "exogenous_seed_base": args.exogenous_seed_base,
            "route_solver": "liveness_guard",
            "assigner": "nearest",
            "fjsp_solver": "online_fjsp_cp_sat",
            "fjsp_service_url": args.fjsp_service_url,
            "fjsp_image_digest": args.fjsp_image_digest,
            "cp_time_limit": args.cp_time_limit,
            "cp_num_workers": 1,
        },
        "health_before": health_before,
        "cases": [],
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
                        f"target={case['target_found']}, "
                        f"branches={len(case['experiments'])}",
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
    results["health_after"] = requests.get(
        f"{args.fjsp_service_url.rstrip('/')}/health",
        timeout=10,
    ).json()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest_path = args.output.with_name(
        f"{args.output.stem}_manifest.json"
    )
    input_files = [
        Path(path) for path in args.fjsp_cases.values()
    ] + [
        Path(spec.split("@", 1)[1])
        for spec in args.map_cases.values()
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
