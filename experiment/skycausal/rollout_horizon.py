"""Physical rollout milestones and admissible remaining-work bounds."""

from __future__ import annotations

from dataclasses import asdict, dataclass


HORIZON_SCHEMA_VERSION = "skycausal.physical-rollout-horizon.v1"


@dataclass(frozen=True)
class RepairOperationMilestone:
    target_machine_id: int
    initial_timeline: int
    initial_finished_operations: int
    required_new_finished_operations: int

    def __post_init__(self) -> None:
        if self.target_machine_id < 0:
            raise ValueError("target_machine_id must not be negative")
        if self.initial_timeline < 0:
            raise ValueError("initial_timeline must not be negative")
        if self.initial_finished_operations < 0:
            raise ValueError(
                "initial_finished_operations must not be negative"
            )
        if self.required_new_finished_operations <= 0:
            raise ValueError(
                "required_new_finished_operations must be positive"
            )

    def to_dict(self) -> dict:
        return {
            "schema_version": HORIZON_SCHEMA_VERSION,
            **asdict(self),
        }


def finished_operation_count(env) -> int:
    return sum(
        operation.status == "FINISHED"
        for job in env.pogema_env.jobs
        for operation in job.ops
    )


def capture_repair_operation_milestone(
    env,
    *,
    target_machine_id: int,
    required_new_finished_operations: int,
) -> RepairOperationMilestone:
    return RepairOperationMilestone(
        target_machine_id=int(target_machine_id),
        initial_timeline=int(env.env_timeline),
        initial_finished_operations=finished_operation_count(env),
        required_new_finished_operations=int(
            required_new_finished_operations
        ),
    )


def repair_operation_milestone_status(
    env,
    milestone: RepairOperationMilestone,
) -> dict:
    penv = env.pogema_env
    machine = penv.machines[milestone.target_machine_id]
    current_finished = finished_operation_count(env)
    new_finished = (
        current_finished - milestone.initial_finished_operations
    )
    machine_repaired = (
        machine.status == "OK"
        and int(getattr(machine, "repair_remaining", 0)) == 0
    )
    reached = (
        machine_repaired
        and new_finished
        >= milestone.required_new_finished_operations
    )
    return {
        "schema_version": HORIZON_SCHEMA_VERSION,
        "type": "repair_plus_completed_operations",
        "reached": reached,
        "target_machine_id": milestone.target_machine_id,
        "initial_timeline": milestone.initial_timeline,
        "current_timeline": int(env.env_timeline),
        "elapsed_physical_steps": (
            int(env.env_timeline) - milestone.initial_timeline
        ),
        "machine_repaired": machine_repaired,
        "initial_finished_operations": (
            milestone.initial_finished_operations
        ),
        "current_finished_operations": current_finished,
        "new_finished_operations": new_finished,
        "required_new_finished_operations": (
            milestone.required_new_finished_operations
        ),
    }


def repair_operation_milestone_reached(
    env,
    milestone: RepairOperationMilestone,
) -> bool:
    return bool(
        repair_operation_milestone_status(env, milestone)["reached"]
    )


def _operation_minimum_duration(operation) -> float:
    options = getattr(operation, "machine_options_with_time", None) or ()
    durations = [
        float(duration)
        for _machine_id, duration in options
        if float(duration) >= 0
    ]
    if durations:
        return min(durations)
    nominal = getattr(operation, "nominal_proc_time", None)
    if nominal is not None:
        return max(0.0, float(nominal))
    return max(0.0, float(getattr(operation, "proc_time", 0.0)))


def _processing_remaining(penv, operation) -> float:
    for machine in penv.machines:
        current = machine.current_op
        if (
            current is not None
            and int(current.job_id) == int(operation.job_id)
            and int(current.op_id) == int(operation.op_id)
        ):
            elapsed = float(
                penv.machine_process_time.get(machine.id, 0.0)
            )
            processing = max(
                0.0,
                float(operation.proc_time) - elapsed,
            )
            repair = (
                float(getattr(machine, "repair_remaining", 0.0))
                if machine.status != "OK"
                else 0.0
            )
            return repair + processing
    configured = getattr(operation, "remaining_proc_time", None)
    if configured is not None:
        return max(0.0, float(configured))
    return _operation_minimum_duration(operation)


def remaining_job_chain_lower_bound(env) -> dict:
    """Return an optimistic final makespan bound from physical state.

    The bound keeps job precedence and already sampled processing time, but
    ignores transport, machine contention, and all optional waiting. It is
    therefore intentionally optimistic and must be validated as a ranking
    signal before it is used as a search leaf value.
    """

    penv = env.pogema_env
    remaining_by_job = {}
    remaining_operation_count = 0
    for job in penv.jobs:
        remaining = 0.0
        for operation in job.ops:
            if operation.status == "FINISHED":
                continue
            remaining_operation_count += 1
            if operation.status in {"PROCESSING", "SUSPENDED"}:
                remaining += _processing_remaining(penv, operation)
            else:
                remaining += _operation_minimum_duration(operation)
        remaining_by_job[str(int(job.job_id))] = remaining
    critical_remaining = max(
        remaining_by_job.values(),
        default=0.0,
    )
    timeline = float(env.env_timeline)
    return {
        "schema_version": HORIZON_SCHEMA_VERSION,
        "type": "remaining_job_chain_lower_bound",
        "timeline": timeline,
        "remaining_operation_count": remaining_operation_count,
        "remaining_work_by_job": remaining_by_job,
        "critical_remaining_job_work": critical_remaining,
        "lower_bound_makespan": timeline + critical_remaining,
        "ignored_terms": [
            "future_transport_time",
            "machine_contention",
            "queue_waiting",
            "future_disruptions",
        ],
    }
