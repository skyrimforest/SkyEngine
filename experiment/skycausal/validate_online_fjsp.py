"""Validate the replayable CP-SAT online FJSP boundary against a live service."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests
from pogema import GridConfig

from experiment.skycausal.r1_recovery import (
    HierarchicalRecoveryController,
)
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    OnlineFJSPGateway,
)
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.replayable_http_job_solver import (
    ReplayableHTTPJobSolver,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_activation import (
    PlanActivationError,
    PlanRevisionActivator,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
)
from sky_executor.grid_factory.factory.Utils.structure import (
    JobConfig,
    MachineConfig,
)
from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv


RESULT_SCHEMA_VERSION = "skycausal.online-fjsp-validation.v2"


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


def _make_dynamic_env() -> GridFactoryEnv:
    return GridFactoryEnv(
        grid_config=GridConfig(
            map=[[0] * 5 for _ in range(5)],
            num_agents=1,
            seed=7,
            max_episode_steps=160,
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


def _run_dynamic_branch(
    env,
    coordinator,
    branch_point: dict,
    seed: int,
) -> dict:
    controller = HierarchicalRecoveryController(3)

    def activate_repair(branch_env, branch_coordinator):
        event = {
            "type": "machine_breakdown",
            "machine_id": 0,
            "duration_steps": 30,
            "reason": "dynamic_activation_validation",
        }
        injection = branch_env.exception_injector.inject_manual(
            branch_env.pogema_env,
            branch_env.env_timeline,
            event,
        )
        audit = controller.apply(
            branch_env,
            branch_coordinator,
            event,
        )
        return {"injection": injection, "recovery_audit": audit}

    obs, fork_info = env.fork(
        branch_point,
        intervention=activate_repair,
        exogenous_seed=seed,
        coordinator=coordinator,
    )
    revision = coordinator.job_solver.plan_revision_ledger.current
    penv = env.pogema_env
    processing_preserved = (
        penv.machines[0].current_op is not None
        and penv.machines[0].current_op.job_id == 0
        and penv.machines[0].current_op.op_id == 0
        and penv.jobs[0].ops[0].status == "PROCESSING"
        and penv.jobs[0].ops[0].preemption_count == 0
    )
    elapsed_after_activation = int(penv.machine_process_time[0])
    completed = False
    final_info = {}
    step_count = 0
    for step_count in range(1, 161):
        actions = coordinator.decide(obs)
        obs, _rewards, terminations, _truncations, final_info = env.step(
            actions
        )
        if terminations.get("job_done", False):
            completed = True
            break

    finished = [
        task
        for tasks in penv.agv_finished_tasks
        for task in tasks
    ]
    finished_operations = [
        f"{task.job_id}:{task.op_id}" for task in finished
    ]
    cancelled = set(
        (revision.activation or {}).get("cancelled_task_ids", [])
    )
    finished_ids = {int(task.task_id) for task in finished}
    transport_valid = all(
        task.pickup_at == task.source
        and task.pickup_time >= task.assign_time
        and task.finish_time >= task.pickup_time
        for task in finished
    )
    return {
        "completed": completed,
        "steps_after_activation": step_count,
        "revision_id": revision.revision_id,
        "input_hash": revision.input_hash,
        "decision_output_hash": revision.output_hash,
        "status": revision.status,
        "repair_scope": revision.trigger.get("repair_scope", []),
        "activation": revision.activation,
        "effective_schedule": revision.schedule_audit(),
        "processing_operation_preserved": processing_preserved,
        "processing_elapsed_after_activation": elapsed_after_activation,
        "finished_operations": finished_operations,
        "finished_task_ids": sorted(finished_ids),
        "cancelled_tasks_not_executed": not bool(cancelled & finished_ids),
        "unique_operation_delivery": (
            len(finished_operations) == 2
            and len(set(finished_operations)) == 2
        ),
        "transport_semantics_valid": transport_valid,
        "job_completion_times": [
            job.completion_time for job in penv.jobs
        ],
        "event_types": [
            event["type"]
            for event in env.exception_injector.get_event_history()
        ],
        "collision_count": final_info.get("collision_count", 0),
        "recovery_audit": fork_info["intervention_result"][
            "recovery_audit"
        ],
    }


def _physical_execution_signature(env, job_solver) -> dict:
    penv = env.pogema_env

    def task_rows(tasks):
        return [
            (
                int(task.task_id),
                int(task.job_id),
                int(task.op_id),
                float(task.pickup_time),
                float(task.finish_time),
            )
            for task in tasks
            if task is not None
        ]

    return {
        "operations": [
            (
                int(operation.job_id),
                int(operation.op_id),
                str(operation.status),
                operation.assigned_machine,
            )
            for job in penv.jobs
            for operation in job.ops
        ],
        "machines": [
            {
                "id": int(machine.id),
                "status": str(machine.status),
                "repair_remaining": int(machine.repair_remaining),
                "current": (
                    (
                        int(machine.current_op.job_id),
                        int(machine.current_op.op_id),
                    )
                    if machine.current_op is not None
                    else None
                ),
                "queue": [
                    (int(operation.job_id), int(operation.op_id))
                    for operation in machine.input_queue
                ],
                "elapsed": float(
                    penv.machine_process_time.get(machine.id, 0)
                ),
            }
            for machine in penv.machines
        ],
        "pending": task_rows(penv.pending_transfers),
        "buffered": task_rows(penv.buffered_tasks),
        "to_assign": task_rows(penv.transfers_to_assign),
        "active": task_rows(penv.active_transfers),
        "agent_tasks": task_rows(penv.agv_current_task),
        "positions": [
            tuple(position) for position in penv.grid.positions_xy
        ],
        "goals": [
            tuple(position) for position in penv.grid.finishes_xy
        ],
        "future": task_rows(job_solver.transfer_requests),
        "task_idx": int(job_solver.task_idx),
    }


def _live_rollback_check(
    env,
    coordinator,
    branch_point: dict,
) -> dict:
    event = {
        "type": "machine_breakdown",
        "machine_id": 0,
        "duration_steps": 30,
        "reason": "dynamic_rollback_validation",
    }
    obs, _ = env.fork(
        branch_point,
        intervention=event,
        coordinator=coordinator,
    )
    solver = coordinator.job_solver
    solver.set_context(obs["task_observation"])
    scope, frozen = solver._partial_repair_scope(
        obs["job_observation"],
        0,
    )
    revision = solver.request_plan_revision(
        obs["job_observation"],
        recovery_level=3,
        trigger={
            "type": "machine_breakdown",
            "machine_id": 0,
            "repair_scope": scope,
        },
        frozen_operations=frozen,
        activate=False,
    )
    before = _physical_execution_signature(env, solver)
    original_factory = solver._routing_task

    def fail_after_cancellation(_payload):
        raise RuntimeError("injected live activation failure")

    solver._routing_task = fail_after_cancellation
    failure = None
    try:
        PlanRevisionActivator(solver).activate(
            env.pogema_env,
            revision,
            route_solver=coordinator.route_solver,
        )
    except PlanActivationError as exc:
        failure = str(exc)
    finally:
        solver._routing_task = original_factory
    after = _physical_execution_signature(env, solver)
    return {
        "status": revision.status,
        "failure": failure,
        "physical_state_equal": before == after,
        "rollback_reason": (
            revision.activation or {}
        ).get("rollback_reason"),
    }


def _dynamic_activation_check(service_url: str, seed: int) -> dict:
    env = _make_dynamic_env()
    obs, _ = env.reset(seed=seed)
    flexible = env.pogema_env.jobs[1].ops[0]
    flexible.machine_options_with_time = [(0, 1), (1, 20)]
    env.pogema_env.jobs[1].release = 10
    flexible.release = 10
    coordinator = _coordinator(service_url, seed)

    for _ in range(96):
        actions = coordinator.decide(obs)
        obs, _rewards, _terminations, _truncations, _info = env.step(actions)
        if env.pogema_env.jobs[0].ops[0].status == "PROCESSING":
            break
    else:
        raise RuntimeError(
            "dynamic validation operation never entered PROCESSING"
        )

    initial_audit = (
        coordinator.job_solver.plan_revision_ledger.current.schedule_audit()
    )
    if initial_audit["machine_assignments"].get("1:0") != 0:
        raise RuntimeError(
            "dynamic validation did not place the flexible operation on "
            "machine 0 before the breakdown"
        )
    branch_point = env.get_state(coordinator=coordinator)
    rollback = _live_rollback_check(
        env,
        coordinator,
        branch_point,
    )
    first = _run_dynamic_branch(
        env,
        coordinator,
        branch_point,
        seed,
    )
    second = _run_dynamic_branch(
        env,
        coordinator,
        branch_point,
        seed,
    )
    return {
        "branch_timeline": branch_point["env_timeline"],
        "initial_machine_assignments": initial_audit[
            "machine_assignments"
        ],
        "live_rollback": rollback,
        "first": first,
        "second": second,
        "same_input_hash": first["input_hash"] == second["input_hash"],
        "same_decision_output_hash": (
            first["decision_output_hash"]
            == second["decision_output_hash"]
        ),
        "same_activation_audit": (
            first["activation"] == second["activation"]
        ),
        "same_terminal_result": (
            first["completed"] == second["completed"]
            and first["job_completion_times"]
            == second["job_completion_times"]
            and first["finished_operations"]
            == second["finished_operations"]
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
    dynamic = _dynamic_activation_check(service_url, seed)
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
        "dynamic_revision_activated": (
            dynamic["first"]["status"] == "activated"
        ),
        "dynamic_local_scope": (
            dynamic["first"]["repair_scope"] == ["1:0"]
        ),
        "dynamic_machine_reassignment": (
            dynamic["first"]["effective_schedule"][
                "machine_assignments"
            ].get("1:0")
            == 1
        ),
        "dynamic_processing_preserved": dynamic["first"][
            "processing_operation_preserved"
        ],
        "dynamic_terminal_completion": dynamic["first"]["completed"],
        "dynamic_unique_delivery": dynamic["first"][
            "unique_operation_delivery"
        ],
        "dynamic_cancelled_tasks_not_executed": dynamic["first"][
            "cancelled_tasks_not_executed"
        ],
        "dynamic_transport_semantics": dynamic["first"][
            "transport_semantics_valid"
        ],
        "dynamic_input_hash_replay": dynamic["same_input_hash"],
        "dynamic_decision_hash_replay": dynamic[
            "same_decision_output_hash"
        ],
        "dynamic_activation_audit_replay": dynamic[
            "same_activation_audit"
        ],
        "dynamic_terminal_replay": dynamic["same_terminal_result"],
        "dynamic_live_rollback": (
            dynamic["live_rollback"]["status"] == "activation_failed"
            and dynamic["live_rollback"]["physical_state_equal"]
            and dynamic["live_rollback"]["failure"]
            == "injected live activation failure"
        ),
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
        "dynamic_activation": dynamic,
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
