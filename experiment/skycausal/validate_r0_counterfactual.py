#!/usr/bin/env python3
"""Validate exact no-intervention twin replay from one branch point."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiment.skycausal.reproducibility import (
    build_run_manifest,
    write_run_manifest,
)
from run import create_env_from_instance
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)


def _task_key(task):
    if task is None:
        return None
    return [int(task.task_id), int(task.job_id), int(task.op_id)]


def _action_record(actions: dict) -> dict:
    assignments = actions.get("assign_actions", {}).get("assignments", {})
    pending = actions.get("assign_actions", {}).get("pending_transfers", [])
    transfers = actions.get("job_actions", {}).get("transfer_requests", [])
    return {
        "agent_actions": [
            int(action) for action in actions.get("agent_actions", [])
        ],
        "assignments": {
            str(agent): _task_key(task)
            for agent, task in assignments.items()
        },
        "pending_transfers": [_task_key(task) for task in pending],
        "transfer_requests": [_task_key(task) for task in transfers],
    }


def _canonical_hash(value) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _terminal_record(env, coordinator) -> dict:
    penv = env.pogema_env
    return {
        "timeline": int(env.env_timeline),
        "pogema_timeline": int(penv.env_timeline),
        "positions": [list(position) for position in penv.grid.positions_xy],
        "goals": [list(position) for position in penv.grid.finishes_xy],
        "jobs": [
            {
                "job_id": job.job_id,
                "completion_time": job.completion_time,
                "operations": [
                    {
                        "op_id": op.op_id,
                        "status": op.status,
                        "assigned_machine": op.assigned_machine,
                        "start": op.start_process_at,
                        "finish": op.finish_process_at,
                        "sampled_proc_time": op.sampled_proc_time,
                    }
                    for op in job.ops
                ],
            }
            for job in penv.jobs
        ],
        "machine_status": [machine.status for machine in penv.machines],
        "agv_status": list(penv.agv_status),
        "event_history": env.exception_injector.get_event_history(),
        "event_metrics": env.exception_injector.get_metrics(),
        "metrics_history": env.metrics_hub.get_history(),
        "schedule_nervousness": coordinator.get_schedule_nervousness(),
    }


def rollout(env, coordinator, snapshot, horizon: int, exogenous_seed: int):
    obs, fork_info = env.fork(
        snapshot,
        intervention=None,
        exogenous_seed=exogenous_seed,
        coordinator=coordinator,
    )
    actions = []
    events = []
    done = False
    for _ in range(horizon):
        decision = coordinator.decide(obs)
        actions.append(_action_record(decision))
        obs, _rewards, terminations, _truncations, info = env.step(decision)
        events.append(info.get("events", []))
        if terminations.get("job_done", False):
            done = True
            break
    terminal = _terminal_record(env, coordinator)
    trace = {
        "fork": fork_info,
        "done": done,
        "steps": len(actions),
        "actions": actions,
        "events": events,
        "terminal": terminal,
    }
    return {
        "trace_hash": _canonical_hash(trace),
        "action_hash": _canonical_hash(actions),
        "event_hash": _canonical_hash(events),
        "terminal_hash": _canonical_hash(terminal),
        "done": done,
        "steps": len(actions),
        "event_count": len(terminal["event_history"]),
        "resource_loss_recompute_matches": (
            terminal["metrics_history"][-1][
                "resource_loss_recompute_matches"
            ]
            if terminal["metrics_history"]
            else True
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--fjsp", default="J10P5M6.json")
    parser.add_argument("--mapf-file", default="medium_maps.yaml")
    parser.add_argument("--map", default="medium-mazes-seed-0000")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exogenous-seed", type=int, default=1042)
    parser.add_argument("--branch-step", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--num-agv", type=int, default=4)
    parser.add_argument(
        "--route-solver",
        choices=("astar", "rolling_mapf_http"),
        default="astar",
    )
    parser.add_argument(
        "--service-url",
        default="http://localhost:8001",
    )
    parser.add_argument("--mapf-time-limit-ms", type=int, default=200)
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            REPO_ROOT
            / "experiment/skycausal/results/r0_counterfactual/twin_replay.json"
        ),
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    os.environ["DATA_DIR"] = str(args.data_dir)
    os.environ["NUM_AGV"] = str(args.num_agv)
    os.environ["NUM_EPOCH"] = str(
        args.branch_step + args.horizon + 10
    )
    os.environ["SEED"] = str(args.seed)
    use_rolling_mapf = args.route_solver == "rolling_mapf_http"
    observation_type = "MAPF" if use_rolling_mapf else "default"
    os.environ["COLLISION_SYSTEM"] = (
        "soft" if use_rolling_mapf else "priority"
    )
    os.environ["OBS_TYPE"] = observation_type

    exception_config = {
        "enabled": True,
        "random_seed": args.seed + 100,
        "machine_failure": {
            "enabled": True,
            "prob_per_machine_step": 0.01,
            "repair_time": {
                "dist": "discrete_uniform",
                "low": 2,
                "high": 5,
            },
        },
        "agv_failure": {
            "enabled": True,
            "prob_per_agv_step": 0.01,
            "repair_time": {
                "dist": "discrete_uniform",
                "low": 2,
                "high": 5,
            },
        },
    }
    processing_time_config = {
        "preset": "moderate_variance",
        "random_seed": args.seed + 200,
    }
    env = create_env_from_instance(
        args.fjsp,
        f"{args.map}@{args.mapf_file}",
        random_target=False,
        obs_type=observation_type,
        exception_config=exception_config,
        processing_time_config=processing_time_config,
    )
    obs, _ = env.reset(seed=args.seed)
    route_solver_kwargs = (
        {
            "service_url": args.service_url,
            "time_limit_ms": args.mapf_time_limit_ms,
            "seed": args.seed,
            "max_init_retries": 0,
            "forbid_follow": False,
        }
        if use_rolling_mapf
        else {
            "random_seed": args.seed,
            "random_rate": 0.2,
        }
    )
    coordinator = Coordinator(
        job_solver="greedy",
        route_solver=args.route_solver,
        assigner="random",
        route_solver_kwargs=route_solver_kwargs,
    )
    for _ in range(args.branch_step):
        actions = coordinator.decide(obs)
        obs, _rewards, terminations, _truncations, _info = env.step(actions)
        if terminations.get("job_done", False):
            break

    snapshot = env.get_state(coordinator=coordinator)
    route_state = snapshot.get("coordinator", {}).get("route_solver", {})
    route_attributes = route_state.get("attributes", {})
    solver_state_audit = {
        "route_solver": args.route_solver,
        "remote_cache_payload_present": (
            route_attributes.get("_remote_init_payload") is not None
        ),
        "remote_steps_consumed": int(
            route_attributes.get("_remote_steps_consumed", 0)
        ),
    }
    twin_a = rollout(
        env,
        coordinator,
        snapshot,
        args.horizon,
        args.exogenous_seed,
    )
    twin_b = rollout(
        env,
        coordinator,
        snapshot,
        args.horizon,
        args.exogenous_seed,
    )
    exact_match = twin_a == twin_b
    result = {
        "protocol": "R0-no-intervention-twin-replay",
        "state_schema_version": snapshot["schema_version"],
        "branch_timeline": snapshot["env_timeline"],
        "exogenous_seed": args.exogenous_seed,
        "solver_state_audit": solver_state_audit,
        "twin_a": twin_a,
        "twin_b": twin_b,
        "exact_match": exact_match,
        "r0_twin_replay_passed": (
            exact_match
            and twin_a["resource_loss_recompute_matches"]
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest_path = args.output.with_name(
        f"{args.output.stem}_manifest.json"
    )
    manifest = build_run_manifest(
        REPO_ROOT,
        vars(args),
        [
            args.data_dir / "fjsp" / args.fjsp,
            args.data_dir / "mapf" / args.mapf_file,
        ],
        [args.output],
    )
    write_run_manifest(manifest_path, manifest)
    print(json.dumps(result, sort_keys=True))
    print(f"WROTE {args.output}")
    print(f"WROTE {manifest_path}")
    if not result["r0_twin_replay_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
