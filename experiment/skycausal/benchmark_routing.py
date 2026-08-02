#!/usr/bin/env python3
"""Reproducible end-to-end routing benchmark for SkyCausal experiments."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from run import create_env_from_instance
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
from sky_executor.grid_factory.factory.Utils.transfer_estimator import (
    TransferTimeEstimator,
)
from experiment.skycausal.reproducibility import (
    METRIC_SCHEMA_VERSION,
    STATE_SCHEMA_VERSION,
    build_run_manifest,
    write_run_manifest,
)


def parse_csv(value: str, cast=str):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def terminal_capped_makespan(
    done: bool,
    summary: dict,
    steps: int,
    episode_cap: int,
) -> int:
    if not done:
        return int(episode_cap)
    return int(summary.get("completed_makespan", steps))


def transport_execution_audit(penv) -> dict:
    tasks = [
        task
        for agent_tasks in penv.agv_finished_tasks
        for task in agent_tasks
    ]
    empty_times = [
        task.pickup_time - task.assign_time
        for task in tasks
        if task.pickup_time >= 0 and task.assign_time >= 0
    ]
    loaded_times = [
        task.finish_time - task.pickup_time
        for task in tasks
        if task.finish_time >= 0 and task.pickup_time >= 0
    ]
    active_details = [
        {
            "task_id": task.task_id,
            "job_id": task.job_id,
            "op_id": task.op_id,
            "source": task.source,
            "destination": task.destination,
            "current_goal": task.current_goal,
            "assign_time": task.assign_time,
            "pickup_time": task.pickup_time,
            "pickup_at": task.pickup_at,
            "assigned_from": task.assigned_from,
            "assigned_agent_id": task.assigned_agent_id,
        }
        for task in getattr(penv, "active_transfers", [])
    ]
    return {
        "task_count": len(tasks),
        "pickup_recorded_count": sum(
            task.pickup_time >= 0 and task.pickup_at is not None
            for task in tasks
        ),
        "delivery_recorded_count": sum(task.finish_time >= 0 for task in tasks),
        "first_operation_task_count": sum(task.op_id == 0 for task in tasks),
        "inter_machine_task_count": sum(
            task.source is not None and task.source != task.destination
            for task in tasks
        ),
        "invalid_source_pickup_count": sum(
            task.source is not None and task.pickup_at != task.source
            for task in tasks
        ),
        "timestamp_order_violation_count": sum(
            not (
                0 <= task.assign_time <= task.pickup_time <= task.finish_time
            )
            for task in tasks
        ),
        "empty_pickup_time_mean": (
            float(np.mean(empty_times)) if empty_times else 0.0
        ),
        "loaded_transport_time_mean": (
            float(np.mean(loaded_times)) if loaded_times else 0.0
        ),
        "active_task_count": len(
            getattr(penv, "active_transfers", [])
        ),
        "buffered_task_count": len(
            getattr(penv, "buffered_tasks", [])
        ),
        "unassigned_task_count": len(
            getattr(penv, "transfers_to_assign", [])
        ),
        "pending_task_count": len(
            getattr(penv, "pending_transfers", [])
        ),
        "agent_current_task_count": sum(
            task is not None
            for task in getattr(penv, "agv_current_task", [])
        ),
        "agv_assignments": {
            f"{task.job_id}:{task.op_id}": task.assigned_agent_id
            for task in tasks
        },
        "active_task_details": active_details,
        "agent_positions": [
            tuple(int(value) for value in position)
            for position in getattr(
                getattr(penv, "grid", None),
                "positions_xy",
                [],
            )
        ],
        "agent_goals": [
            tuple(int(value) for value in position)
            for position in getattr(
                getattr(penv, "grid", None),
                "finishes_xy",
                [],
            )
        ],
    }


def run_episode(args, solver: str, map_name: str, seed: int) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["DATA_DIR"] = str(args.data_dir)
    os.environ["NUM_AGV"] = str(args.num_agv)
    os.environ["NUM_EPOCH"] = str(args.max_steps)
    os.environ["SEED"] = str(seed)
    os.environ["COLLISION_SYSTEM"] = args.collision_system
    obs_type = "MAPF" if solver == "rolling_mapf_http" else "default"
    os.environ["OBS_TYPE"] = obs_type

    env = create_env_from_instance(
        args.fjsp,
        f"{map_name}@{args.mapf_file}",
        random_target=False,
        obs_type=obs_type,
    )
    obs, _ = env.reset(seed=seed)
    transfer_estimator = None
    if args.transport_mode != "none":
        transfer_estimator = TransferTimeEstimator(
            env.pogema_env.machines,
            env.pogema_env.grid.get_obstacles(),
            use_feedback=args.transport_mode == "bfs_feedback",
        )

    if solver == "astar":
        route_kwargs = {
            "random_seed": seed,
            "random_rate": args.astar_random_rate,
        }
    elif solver == "rolling_mapf_http":
        route_kwargs = {
            "service_url": args.service_url,
            "time_limit_ms": args.mapf_time_limit_ms,
            "flg_star": args.mapf_star,
            "forbid_follow": args.forbid_follow,
            "refine_plan_threshold": args.refine_plan_threshold,
            "refine_time_limit_ms": args.refine_time_limit_ms,
            "probe_refinement_rate": args.probe_refinement_rate,
            "probe_time_limit_ms": args.probe_time_limit_ms,
            "suboptimality": args.mapf_suboptimality,
            "planning_horizon": args.mapf_planning_horizon,
            "execution_window": args.mapf_execution_window,
            "lg_window": args.mapf_lg_window,
            "lns_neighbor_size": args.mapf_lns_neighbor_size,
            "lns_init_algo": args.mapf_lns_init_algo,
            "lns_replan_algo": args.mapf_lns_replan_algo,
            "eecbs_sipp": args.mapf_eecbs_sipp,
            "lns_sipp": args.mapf_lns_sipp,
            "cbsh2_sipp": args.mapf_cbsh2_sipp,
            "seed": seed,
        }
    else:
        route_kwargs = {}

    coordinator = Coordinator(
        job_solver=args.job_solver,
        route_solver=solver,
        assigner=args.assigner,
        route_solver_kwargs=route_kwargs,
        transfer_time_estimator=transfer_estimator,
    )

    done = False
    last_infos = {}
    started = perf_counter()
    error = None
    steps = 0
    updated_transfer_ids = set()
    try:
        for step in range(args.max_steps):
            actions = coordinator.decide(obs)
            obs, _, terminations, _, last_infos = env.step(actions)
            if transfer_estimator is not None and transfer_estimator.use_feedback:
                for tasks in env.pogema_env.agv_finished_tasks:
                    for task in tasks:
                        if task.task_id not in updated_transfer_ids:
                            transfer_estimator.update_from_task(task)
                            updated_transfer_ids.add(task.task_id)
            steps = step + 1
            if terminations.get("job_done", False):
                done = True
                break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    wall_time = perf_counter() - started

    penv = env.pogema_env
    jobs_completed = sum(job.is_completed for job in penv.jobs)
    operations = [op for job in penv.jobs for op in job.ops]
    operations_completed = sum(op.status == "FINISHED" for op in operations)
    summary = env.metrics_hub.get_episode_summary()
    history = env.metrics_hub.get_history()
    route_stats = (
        coordinator.route_solver.get_stats()
        if hasattr(coordinator.route_solver, "get_stats")
        else {}
    )
    schedule_audit = (
        coordinator.job_solver.get_schedule_audit()
        if hasattr(coordinator.job_solver, "get_schedule_audit")
        else {}
    )

    result = {
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "state_schema_version": STATE_SCHEMA_VERSION,
        "solver": args.mapf_label if solver == "rolling_mapf_http" else solver,
        "fjsp_instance": args.fjsp,
        "mapf_file": args.mapf_file,
        "map": map_name,
        "seed": seed,
        "num_agv": args.num_agv,
        "done": done,
        "steps": steps,
        "makespan": summary.get("completed_makespan", 0) if done else None,
        "capped_makespan": terminal_capped_makespan(
            done,
            summary,
            steps,
            args.max_steps,
        ),
        "episode_cap": args.max_steps,
        "jobs_completed": jobs_completed,
        "jobs_total": len(penv.jobs),
        "operations_completed": operations_completed,
        "operations_total": len(operations),
        "job_completion_rate": jobs_completed / max(len(penv.jobs), 1),
        "operation_completion_rate": operations_completed / max(len(operations), 1),
        "wall_time_seconds": wall_time,
        "tasked_stationary_total": sum(
            row.get("tasked_stationary_count", 0) for row in history
        ),
        "swap_conflict_total": sum(
            row.get("swap_conflict_count", 0) for row in history
        ),
        "transport_delay_ratio": (
            history[-1].get("transport_delay_ratio", 0.0) if history else 0.0
        ),
        "transport_blocking_delay_mean": (
            history[-1].get("transport_blocking_delay_mean", 0.0) if history else 0.0
        ),
        "mapf_query_count": route_stats.get("query_count", 0),
        "mapf_query_time_seconds": route_stats.get("query_time_seconds", 0.0),
        "mapf_failure_count": route_stats.get("failure_count", 0),
        "mapf_plan_count": route_stats.get("plan_count", 0),
        "mapf_mean_plan_length": (
            route_stats.get("plan_length_total", 0)
            / max(route_stats.get("plan_count", 0), 1)
        ),
        "mapf_max_plan_length": route_stats.get("max_plan_length", 0),
        "mapf_refinement_count": route_stats.get("refinement_count", 0),
        "mapf_refinement_improved_count": route_stats.get(
            "refinement_improved_count", 0
        ),
        "mapf_probe_count": route_stats.get("probe_count", 0),
        "mapf_probe_success_count": route_stats.get("probe_success_count", 0),
        "mapf_solver_runtime_seconds": (
            route_stats.get("solver_runtime_ms_total", 0.0) / 1000.0
        ),
        "mapf_path_sum_of_costs_total": route_stats.get(
            "path_sum_of_costs_total", 0
        ),
        "mapf_backend": route_stats.get("last_solver_name"),
        "mapf_native_objective": route_stats.get("last_native_objective"),
        "mapf_failure_type_counts": route_stats.get(
            "failure_type_counts", {}
        ),
        "mapf_time_limit_ms": (
            args.mapf_time_limit_ms if solver == "rolling_mapf_http" else None
        ),
        "mapf_suboptimality": (
            args.mapf_suboptimality if solver == "rolling_mapf_http" else None
        ),
        "mapf_planning_horizon": (
            args.mapf_planning_horizon if solver == "rolling_mapf_http" else None
        ),
        "mapf_execution_window": (
            args.mapf_execution_window if solver == "rolling_mapf_http" else None
        ),
        "mapf_lns_init_algo": (
            args.mapf_lns_init_algo if solver == "rolling_mapf_http" else None
        ),
        "mapf_lns_replan_algo": (
            args.mapf_lns_replan_algo if solver == "rolling_mapf_http" else None
        ),
        "mapf_eecbs_sipp": (
            args.mapf_eecbs_sipp if solver == "rolling_mapf_http" else None
        ),
        "mapf_lns_sipp": (
            args.mapf_lns_sipp if solver == "rolling_mapf_http" else None
        ),
        "mapf_cbsh2_sipp": (
            args.mapf_cbsh2_sipp if solver == "rolling_mapf_http" else None
        ),
        "transport_mode": args.transport_mode,
        "transport_feedback_updates": len(updated_transfer_ids),
        "transport_estimator_stats": (
            transfer_estimator.get_stats()
            if transfer_estimator is not None
            else {}
        ),
        "transport_execution_audit": transport_execution_audit(
            env.pogema_env
        ),
        "schedule_audit": schedule_audit,
        "schedule_nervousness": (
            coordinator.get_schedule_nervousness()
        ),
        "error": error,
        "final_metrics": last_infos.get("metrics", {}),
        "query_events": (
            coordinator.route_solver.get_query_events()
            if hasattr(coordinator.route_solver, "get_query_events")
            else []
        ),
    }
    printable = {key: value for key, value in result.items() if key != "query_events"}
    print("RESULT " + json.dumps(printable, ensure_ascii=True, sort_keys=True), flush=True)
    return result


def write_results(
    results: list[dict],
    output: Path,
    manifest_config: dict | None = None,
    input_files=(),
):
    output.parent.mkdir(parents=True, exist_ok=True)
    episode_results = [
        {key: value for key, value in row.items() if key != "query_events"}
        for row in results
    ]
    output.write_text(json.dumps(episode_results, indent=2, sort_keys=True) + "\n")

    query_output = output.with_name(f"{output.stem}_queries.jsonl")
    with query_output.open("w") as handle:
        for row in results:
            metadata = {
                "solver": row["solver"],
                "map": row["map"],
                "seed": row["seed"],
            }
            for query_idx, event in enumerate(row.get("query_events", [])):
                handle.write(
                    json.dumps(
                        {**metadata, "query_idx": query_idx, **event},
                        sort_keys=True,
                    )
                    + "\n"
                )

    csv_output = output.with_suffix(".csv")
    scalar_results = [
        {key: value for key, value in row.items() if key != "final_metrics"}
        for row in episode_results
    ]
    with csv_output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(scalar_results[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(scalar_results)

    if manifest_config is not None:
        manifest_output = output.with_name(f"{output.stem}_manifest.json")
        manifest = build_run_manifest(
            REPO_ROOT,
            manifest_config,
            input_files,
            [output, query_output, csv_output],
        )
        write_run_manifest(manifest_output, manifest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--fjsp", default="J10P5M6.json")
    parser.add_argument("--mapf-file", default="medium_maps.yaml")
    parser.add_argument("--maps", default="medium-mazes-seed-0000")
    parser.add_argument("--solvers", default="astar,rolling_mapf_http")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--num-agv", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--astar-random-rate", type=float, default=0.2)
    parser.add_argument("--service-url", default="http://localhost:8001")
    parser.add_argument("--mapf-label", default="rolling_mapf_http")
    parser.add_argument("--mapf-time-limit-ms", type=int, default=1000)
    parser.add_argument(
        "--mapf-star",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--refine-plan-threshold", type=int, default=0)
    parser.add_argument("--refine-time-limit-ms", type=int, default=200)
    parser.add_argument("--probe-refinement-rate", type=float, default=0.0)
    parser.add_argument("--probe-time-limit-ms", type=int, default=200)
    parser.add_argument("--mapf-suboptimality", type=float, default=1.2)
    parser.add_argument("--mapf-planning-horizon", type=int, default=0)
    parser.add_argument("--mapf-execution-window", type=int, default=0)
    parser.add_argument("--mapf-lg-window", type=int, default=20)
    parser.add_argument("--mapf-lns-neighbor-size", type=int, default=8)
    parser.add_argument("--mapf-lns-init-algo", default="EECBS")
    parser.add_argument("--mapf-lns-replan-algo", default="PP")
    parser.add_argument(
        "--mapf-eecbs-sipp",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--mapf-lns-sipp",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--mapf-cbsh2-sipp",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--forbid-follow",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--collision-system", default="soft")
    parser.add_argument("--job-solver", default="greedy")
    parser.add_argument("--assigner", default="random")
    parser.add_argument(
        "--transport-mode",
        choices=("none", "bfs", "bfs_feedback"),
        default="none",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "experiment/skycausal/results/routing_baseline.json",
    )
    args = parser.parse_args()

    maps = parse_csv(args.maps)
    solvers = parse_csv(args.solvers)
    seeds = parse_csv(args.seeds, int)
    results = [
        run_episode(args, solver, map_name, seed)
        for map_name in maps
        for seed in seeds
        for solver in solvers
    ]
    manifest_config = vars(args)
    input_files = [
        args.data_dir / "fjsp" / args.fjsp,
        args.data_dir / "mapf" / args.mapf_file,
    ]
    write_results(
        results,
        args.output,
        manifest_config=manifest_config,
        input_files=input_files,
    )
    print(f"WROTE {args.output}")
    print(f"WROTE {args.output.with_suffix('.csv')}")
    print(f"WROTE {args.output.with_name(f'{args.output.stem}_queries.jsonl')}")
    print(f"WROTE {args.output.with_name(f'{args.output.stem}_manifest.json')}")


if __name__ == "__main__":
    main()
