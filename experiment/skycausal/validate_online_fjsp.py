"""Validate the replayable CP-SAT online FJSP boundary against a live service."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests
from pogema import GridConfig

from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    OnlineFJSPGateway,
)
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.replayable_http_job_solver import (
    ReplayableHTTPJobSolver,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
)
from sky_executor.grid_factory.factory.Utils.structure import (
    JobConfig,
    MachineConfig,
)
from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv


RESULT_SCHEMA_VERSION = "skycausal.online-fjsp-validation.v1"


class _FailSession:
    def post(self, *_args, **_kwargs):
        raise AssertionError("remote FJSP service was called during replay")


def _make_env(two_operations: bool) -> GridFactoryEnv:
    custom_jobs = (
        [[([0], 4), ([1], 3)]]
        if two_operations
        else [[([0], 3)]]
    )
    machine_positions = (
        [(4, 4), (3, 3)]
        if two_operations
        else [(4, 4)]
    )
    return GridFactoryEnv(
        grid_config=GridConfig(
            map=[[0] * 5 for _ in range(5)],
            num_agents=1,
            seed=7,
            max_episode_steps=96,
            obs_radius=3,
            on_target="restart",
        ),
        machine_config=MachineConfig(
            num_machines=len(machine_positions),
            strategy="custom",
            seed=7,
            custom_positions=machine_positions,
        ),
        job_config=JobConfig(
            num_jobs=1,
            total_machines=len(machine_positions),
            strategy="custom",
            custom_jobs=custom_jobs,
        ),
        exception_config={"enabled": False},
    )


def _solver(service_url: str, seed: int) -> ReplayableHTTPJobSolver:
    return ReplayableHTTPJobSolver(
        service_url=service_url,
        config={
            "time_limit": 5,
            "num_workers": 1,
            "seed": seed,
        },
    )


def _coordinator(service_url: str, seed: int) -> Coordinator:
    return Coordinator(
        job_solver="online_fjsp",
        route_solver="liveness_guard",
        assigner="nearest",
        job_solver_kwargs={
            "service_url": service_url,
            "config": {
                "time_limit": 5,
                "num_workers": 1,
                "seed": seed,
            },
        },
        route_solver_kwargs={
            "random_seed": seed,
            "random_rate": 0.0,
            "stall_threshold": 4,
            "recovery_window": 24,
        },
    )


def _independent_solve_check(service_url: str, seed: int) -> dict:
    env = _make_env(two_operations=False)
    obs, _ = env.reset(seed=seed)
    first = _solver(service_url, seed)
    second = _solver(service_url, seed)
    first.set_context(obs["task_observation"])
    second.set_context(obs["task_observation"])
    first.plan(obs["job_observation"])
    second.plan(obs["job_observation"])
    first_revision = first.plan_revision_ledger.current
    second_revision = second.plan_revision_ledger.current

    replay_gateway = OnlineFJSPGateway(
        service_url,
        config=first.solver_config,
        session=_FailSession(),
    )
    replay_gateway.set_state(first.gateway.get_state())
    replay_artifact = replay_gateway.solve(
        ResidualFJSPProblem.from_dict(first_revision.input_problem)
    )
    return {
        "same_input_hash": (
            first_revision.input_hash == second_revision.input_hash
        ),
        "same_decision_output_hash": (
            first_revision.output_hash == second_revision.output_hash
        ),
        "local_cache_replay_equal": (
            replay_artifact == first_revision.output_artifact
        ),
        "first_revision_id": first_revision.revision_id,
        "second_revision_id": second_revision.revision_id,
        "input_hash": first_revision.input_hash,
        "decision_output_hash": first_revision.output_hash,
        "artifact_hashes": [
            first_revision.artifact_hash,
            second_revision.artifact_hash,
        ],
    }


def _terminal_smoke(service_url: str, seed: int) -> dict:
    env = _make_env(two_operations=False)
    obs, _ = env.reset(seed=seed)
    coordinator = _coordinator(service_url, seed)
    completed = False
    step = -1
    for step in range(96):
        actions = coordinator.decide(obs)
        if step == 0:
            # The full plan must be executable without another service call.
            coordinator.job_solver.gateway._session = _FailSession()
        obs, _rewards, terminations, _truncations, _info = env.step(actions)
        if terminations.get("job_done", False):
            completed = True
            break
    task_count = sum(
        len(tasks) for tasks in env.pogema_env.agv_finished_tasks
    )
    return {
        "completed": completed,
        "steps": step + 1,
        "job_completion_time": env.pogema_env.jobs[0].completion_time,
        "finished_transport_count": task_count,
        "remote_disabled_after_initial_plan": True,
        "job_solver_diagnostics": (
            coordinator.job_solver.get_diagnostics()
        ),
    }


def _branch_replan_check(service_url: str, seed: int) -> dict:
    env = _make_env(two_operations=True)
    obs, _ = env.reset(seed=seed)
    coordinator = _coordinator(service_url, seed)
    for _ in range(96):
        actions = coordinator.decide(obs)
        obs, _rewards, _terminations, _truncations, _info = env.step(actions)
        if env.pogema_env.jobs[0].ops[0].status == "PROCESSING":
            break
    else:
        raise RuntimeError("first operation never entered PROCESSING")

    solver = coordinator.job_solver
    solver.set_context(obs["task_observation"])
    branch_point = env.get_state(coordinator=coordinator)
    first = solver.request_plan_revision(
        obs["job_observation"],
        recovery_level=3,
        trigger={"type": "validation_partial_schedule_query"},
        activate=False,
    )

    restored_obs, _ = env.fork(branch_point, coordinator=coordinator)
    coordinator.job_solver.set_context(restored_obs["task_observation"])
    second = coordinator.job_solver.request_plan_revision(
        restored_obs["job_observation"],
        recovery_level=3,
        trigger={"type": "validation_partial_schedule_query"},
        activate=False,
    )
    return {
        "timeline": env.env_timeline,
        "frozen_operations": list(first.frozen_operations),
        "reschedulable_operations": list(
            first.input_problem["reschedulable_operations"]
        ),
        "same_input_hash": first.input_hash == second.input_hash,
        "same_decision_output_hash": (
            first.output_hash == second.output_hash
        ),
        "execution_ready": first.output_artifact.get(
            "execution_ready",
            False,
        ),
        "machine_actions": first.output_artifact.get(
            "machine_actions",
            [],
        ),
    }


def validate(
    service_url: str,
    seed: int,
    provenance: dict | None = None,
) -> dict:
    before = requests.get(f"{service_url.rstrip('/')}/health", timeout=10).json()
    independent = _independent_solve_check(service_url, seed)
    terminal = _terminal_smoke(service_url, seed)
    branch = _branch_replan_check(service_url, seed)
    after = requests.get(f"{service_url.rstrip('/')}/health", timeout=10).json()

    checks = {
        "stateless_service_cursor": (
            not before.get("initialized", True)
            and not after.get("initialized", True)
        ),
        "independent_input_hash": independent["same_input_hash"],
        "independent_decision_hash": independent[
            "same_decision_output_hash"
        ],
        "local_cache_replay": independent["local_cache_replay_equal"],
        "terminal_completion": terminal["completed"],
        "branch_input_hash": branch["same_input_hash"],
        "branch_decision_hash": branch["same_decision_output_hash"],
        "processing_operation_frozen": (
            branch["frozen_operations"] == ["0:0"]
        ),
        "successor_rescheduled": (
            branch["reschedulable_operations"] == ["0:1"]
        ),
        "branch_execution_ready": branch["execution_ready"],
    }
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": "PASSED" if all(checks.values()) else "FAILED",
        "service_url": service_url,
        "seed": seed,
        "provenance": dict(provenance or {}),
        "health_before": before,
        "health_after": after,
        "checks": checks,
        "independent_solve": independent,
        "terminal_smoke": terminal,
        "branch_replan": branch,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--service-url",
        default="http://localhost:18120",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output")
    parser.add_argument("--skyengine-commit")
    parser.add_argument("--fjsp-commit")
    parser.add_argument("--image-digest")
    args = parser.parse_args()

    result = validate(
        args.service_url,
        args.seed,
        provenance={
            "skyengine_commit": args.skyengine_commit,
            "fjsp_commit": args.fjsp_commit,
            "image_digest": args.image_digest,
        },
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if result["status"] != "PASSED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
