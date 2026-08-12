"""Run one development-only online FJSP meta-search episode."""

from __future__ import annotations

import argparse
from dataclasses import replace
from copy import deepcopy
import json
from pathlib import Path
import time
from typing import Any

import requests
from pogema import GridConfig

from experiment.skycausal.online_meta_controller import (
    OnlineFJSPMetaController,
    OnlineMetaBudget,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    payload_sha256,
)
from sky_executor.grid_factory.factory.Utils.structure import (
    JobConfig,
    MachineConfig,
)
from sky_executor.grid_factory.factory.grid_factory_env import (
    GridFactoryEnv,
)


RESULT_SCHEMA_VERSION = "skycausal.online-meta-episode.v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG_DIR = (
    REPO_ROOT / "experiment/skycausal/manifests/fjsp"
)


def _parse_assignments(
    values: list[str] | None,
    name: str,
) -> dict[str, str]:
    parsed = {}
    for value in values or []:
        key, separator, payload = str(value).partition("=")
        key = key.strip()
        payload = payload.strip()
        if not separator or not key or not payload:
            raise ValueError(
                f"{name} must use solver_id=value"
            )
        if key in parsed:
            raise ValueError(f"duplicate {name}: {key}")
        parsed[key] = payload
    return parsed


def _health(service_url: str) -> dict:
    response = requests.get(
        f"{service_url.rstrip('/')}/health",
        timeout=(1.0, 2.0),
    )
    response.raise_for_status()
    payload = response.json()
    active_ids = list(payload.get("active_request_ids", []))
    active_count = int(
        payload.get("active_request_count", len(active_ids))
    )
    return {
        "status": payload.get("status"),
        "solver": payload.get("solver"),
        "active_request_count": active_count,
        "active_request_ids": active_ids,
        "passed": (
            payload.get("status") == "ok"
            and active_count == 0
            and not active_ids
        ),
    }


def _make_development_env(max_steps: int) -> GridFactoryEnv:
    return GridFactoryEnv(
        grid_config=GridConfig(
            map=[[0] * 5 for _ in range(5)],
            num_agents=1,
            seed=7,
            max_episode_steps=max_steps,
            obs_radius=3,
            on_target="restart",
        ),
        machine_config=MachineConfig(
            num_machines=2,
            strategy="custom",
            seed=7,
            custom_positions=[(4, 4), (3, 3)],
        ),
        job_config=JobConfig(
            num_jobs=2,
            total_machines=2,
            strategy="custom",
            custom_jobs=[
                [([0], 8)],
                [([0, 1], 1)],
            ],
        ),
        exception_config={"enabled": False},
    )


def _make_coordinator(
    cp_sat_service_url: str,
    seed: int,
    *,
    time_limit_seconds: float = 3.0,
    max_deterministic_time: float | None = None,
) -> Coordinator:
    solver_config = {
        "time_limit": float(time_limit_seconds),
        "num_workers": 1,
        "seed": seed,
    }
    if max_deterministic_time is not None:
        solver_config["max_deterministic_time"] = float(
            max_deterministic_time
        )
    return Coordinator(
        job_solver="online_fjsp",
        route_solver="liveness_guard",
        assigner="nearest",
        job_solver_kwargs={
            "service_url": cp_sat_service_url,
            "config": solver_config,
        },
        route_solver_kwargs={
            "random_seed": seed,
            "random_rate": 0.0,
            "stall_threshold": 4,
            "recovery_window": 24,
        },
    )


def _transport_audit(env, coordinator) -> dict:
    penv = env.pogema_env
    finished = [
        task
        for tasks in penv.agv_finished_tasks
        for task in tasks
    ]
    operations = [
        f"{int(task.job_id)}:{int(task.op_id)}"
        for task in finished
    ]
    task_ids = [int(task.task_id) for task in finished]
    live = []
    collections = [
        coordinator.job_solver.transfer_requests,
        penv.pending_transfers,
        penv.buffered_tasks,
        penv.transfers_to_assign,
        penv.active_transfers,
        penv.agv_current_task,
    ]
    seen = set()
    for collection in collections:
        for task in collection or []:
            if task is None or id(task) in seen:
                continue
            seen.add(id(task))
            live.append(int(task.task_id))
    return {
        "finished_operation_ids": operations,
        "finished_task_ids": task_ids,
        "unique_operation_delivery": (
            len(operations) == len(set(operations))
        ),
        "unique_finished_task_ids": (
            len(task_ids) == len(set(task_ids))
        ),
        "live_task_ids": sorted(live),
        "live_task_count": len(live),
    }


def _compact_revisions(coordinator) -> list[dict]:
    return [
        {
            "revision_id": revision.revision_id,
            "parent_revision_id": revision.parent_revision_id,
            "status": revision.status,
            "trigger": deepcopy(revision.trigger),
            "solver": deepcopy(revision.solver),
            "input_hash": revision.input_hash,
            "output_hash": revision.output_hash,
            "activation": deepcopy(revision.activation),
            "planned_makespan": revision.schedule_audit().get(
                "planned_makespan"
            ),
        }
        for revision in (
            coordinator.job_solver.plan_revision_ledger.revisions
        )
    ]


def run_episode(
    *,
    catalog: SolverCatalog,
    endpoints: dict[str, str],
    seed: int,
    max_steps: int,
    total_wall_ms: int,
    probe_ms: int,
    commit_reserve_ms: int,
    physical_step_ms: float,
) -> dict:
    env = _make_development_env(max_steps)
    observation, _info = env.reset(seed=seed)
    flexible = env.pogema_env.jobs[1].ops[0]
    flexible.machine_options_with_time = [(0, 1), (1, 20)]
    env.pogema_env.jobs[1].release = 100
    flexible.release = 100
    coordinator = _make_coordinator(
        endpoints["fjsp.cp_sat"],
        seed,
    )

    event_timeline = None
    for _ in range(max_steps):
        actions = coordinator.decide(observation)
        (
            observation,
            _rewards,
            terminations,
            _truncated,
            _step_info,
        ) = env.step(actions)
        if env.pogema_env.jobs[0].ops[0].status == "PROCESSING":
            event_timeline = int(env.env_timeline)
            break
        if terminations.get("job_done", False):
            break
    if event_timeline is None:
        raise RuntimeError(
            "development operation did not enter PROCESSING"
        )
    initial_audit = (
        coordinator.job_solver.plan_revision_ledger.current.schedule_audit()
    )
    if initial_audit["machine_assignments"].get("1:0") != 0:
        raise RuntimeError(
            "development fixture did not place flexible operation "
            "on the future failed machine"
        )

    event = {
        "type": "machine_breakdown",
        "machine_id": 0,
        "duration_steps": 30,
        "reason": "online_meta_development_smoke",
    }
    injection = env.exception_injector.inject_manual(
        env.pogema_env,
        env.env_timeline,
        event,
    )
    if injection.get("status") != "ok":
        raise RuntimeError(f"event injection failed: {injection}")

    budget = OnlineMetaBudget(
        total_wall_ms=total_wall_ms,
        probe_budget_schedule_ms=(probe_ms,),
        commit_reserve_ms=commit_reserve_ms,
        physical_step_period_ms=physical_step_ms,
        max_probes=len(catalog.solver_ids),
    )
    controller = OnlineFJSPMetaController(
        catalog=catalog,
        budget=budget,
        fallback_solver_id="fjsp.cp_sat",
        failure_cost=float(max_steps * 10),
        experiment_id="online-meta-development-v0",
        planning_seed_base=91_000_000 + seed * 100,
    )
    decision = controller.decide_and_commit(
        env=env,
        coordinator=coordinator,
        event=event,
    )

    observation = env.observe()
    while env.env_timeline < max_steps and not env.job_all_done():
        actions = coordinator.decide(observation)
        (
            observation,
            _rewards,
            terminations,
            _truncated,
            _step_info,
        ) = env.step(actions)
        if terminations.get("job_done", False):
            break

    completion_times = {
        str(int(job.job_id)): float(job.completion_time)
        for job in env.pogema_env.jobs
    }
    transport = _transport_audit(env, coordinator)
    result = {
        "seed": seed,
        "event_timeline": event_timeline,
        "event": event,
        "injection": injection,
        "initial_schedule_audit": initial_audit,
        "decision": decision,
        "episode": {
            "done": bool(env.job_all_done()),
            "terminal_timeline": int(env.env_timeline),
            "completion_times": completion_times,
            "transport_audit": transport,
            "plan_revisions": _compact_revisions(coordinator),
            "schedule_nervousness": (
                coordinator.get_schedule_nervousness()
            ),
        },
    }
    result["result_hash"] = payload_sha256(result)
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run one development-only online meta-search episode"
        )
    )
    parser.add_argument(
        "--catalog-dir",
        type=Path,
        default=DEFAULT_CATALOG_DIR,
    )
    parser.add_argument(
        "--endpoint",
        action="append",
        required=True,
        help="solver_id=http://host:port",
    )
    parser.add_argument(
        "--image-digest",
        action="append",
        required=True,
        help="solver_id=sha256:...",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=180)
    parser.add_argument("--total-wall-ms", type=int, default=2500)
    parser.add_argument("--probe-ms", type=int, default=600)
    parser.add_argument("--commit-reserve-ms", type=int, default=500)
    parser.add_argument(
        "--physical-step-ms",
        type=float,
        default=100.0,
    )
    parser.add_argument("--require-activation", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    endpoints = _parse_assignments(args.endpoint, "endpoint")
    images = _parse_assignments(
        args.image_digest,
        "image-digest",
    )
    base_catalog = SolverCatalog.load_directory(
        args.catalog_dir,
        domain="fjsp",
    )
    if set(endpoints) != set(base_catalog.solver_ids):
        raise ValueError(
            "endpoints must exactly cover the FJSP catalog"
        )
    if set(images) != set(base_catalog.solver_ids):
        raise ValueError(
            "image digests must exactly cover the FJSP catalog"
        )
    expected_images = {
        manifest.solver_id: manifest.image_digest
        for manifest in base_catalog.manifests
    }
    normalized_images = {
        solver_id: (
            digest
            if digest.startswith("sha256:")
            else f"sha256:{digest}"
        )
        for solver_id, digest in images.items()
    }
    if normalized_images != expected_images:
        raise ValueError(
            "runtime image digests do not match solver manifests"
        )
    catalog = SolverCatalog(
        replace(
            manifest,
            service_url=endpoints[manifest.solver_id].rstrip("/"),
        )
        for manifest in base_catalog.manifests
    )
    health_before = {
        solver_id: _health(endpoint)
        for solver_id, endpoint in endpoints.items()
    }
    if not all(
        item["passed"] for item in health_before.values()
    ):
        raise RuntimeError("solver services are not initially quiescent")

    started_at_ns = time.time_ns()
    episode = run_episode(
        catalog=catalog,
        endpoints=endpoints,
        seed=args.seed,
        max_steps=args.max_steps,
        total_wall_ms=args.total_wall_ms,
        probe_ms=args.probe_ms,
        commit_reserve_ms=args.commit_reserve_ms,
        physical_step_ms=args.physical_step_ms,
    )
    health_after = {
        solver_id: _health(endpoint)
        for solver_id, endpoint in endpoints.items()
    }
    completed_at_ns = time.time_ns()
    payload: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": (
            "PASS"
            if (
                episode["episode"]["done"]
                and episode["decision"]["status"] == "activated"
                and all(
                    item["passed"]
                    for item in health_after.values()
                )
            )
            else "FAIL"
        ),
        "development_only": True,
        "quality_claim_authorized": False,
        "base_catalog_hash": base_catalog.catalog_hash,
        "execution_catalog_hash": catalog.catalog_hash,
        "endpoints": endpoints,
        "image_digests": normalized_images,
        "budget": {
            "total_wall_ms": args.total_wall_ms,
            "probe_ms": args.probe_ms,
            "commit_reserve_ms": args.commit_reserve_ms,
            "physical_step_ms": args.physical_step_ms,
        },
        "started_at_unix_ns": started_at_ns,
        "completed_at_unix_ns": completed_at_ns,
        "health_before": health_before,
        "health_after": health_after,
        "episode": episode,
    }
    payload["artifact_hash"] = payload_sha256(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": payload["status"],
                "decision_status": episode["decision"]["status"],
                "selected_solver_id": episode["decision"].get(
                    "selected_solver_id"
                ),
                "physical_steps_during_search": (
                    episode["decision"]
                    .get("physical_clock", {})
                    .get("advanced_steps")
                ),
                "terminal_timeline": episode["episode"][
                    "terminal_timeline"
                ],
                "artifact_hash": payload["artifact_hash"],
                "output": str(args.output.resolve()),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    if args.require_activation and payload["status"] != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
