"""Industrial delivery and disruption-recovery metrics.

The recovery metrics in this module describe resource-state recovery. They do
not claim that production performance has recovered; paired terminal outcomes
must be used for that conclusion.
"""

from __future__ import annotations

from typing import Any, Iterable


def _job_weight(job: Any) -> float:
    explicit = getattr(job, "weight", None)
    if explicit is not None:
        return max(0.0, float(explicit))
    priority = float(getattr(job, "priority", 0) or 0)
    return max(1.0, priority)


def delivery_collect(penv, t: int) -> dict:
    """Collect due-date and throughput metrics at the current state."""
    jobs = list(getattr(penv, "jobs", []) or [])
    due_jobs = [job for job in jobs if getattr(job, "due", None) is not None]
    completed = [job for job in jobs if getattr(job, "is_completed", False)]

    tardiness = []
    weighted_tardiness = []
    on_time = 0
    due_completed = 0
    for job in due_jobs:
        completion = float(getattr(job, "completion_time", -1))
        is_completed = bool(getattr(job, "is_completed", False)) and completion >= 0
        observed_time = completion if is_completed else float(t)
        value = max(0.0, observed_time - float(job.due))
        tardiness.append(value)
        weighted_tardiness.append(_job_weight(job) * value)
        if is_completed:
            due_completed += 1
            if completion <= float(job.due):
                on_time += 1

    due_count = len(due_jobs)
    return {
        "throughput_jobs": len(completed),
        "due_job_count": due_count,
        "due_job_completion_rate": due_completed / max(due_count, 1),
        "on_time_delivery_rate": on_time / max(due_count, 1),
        "tardy_job_count": sum(value > 0 for value in tardiness),
        "total_tardiness": float(sum(tardiness)),
        "mean_tardiness": (
            float(sum(tardiness) / due_count) if due_count else 0.0
        ),
        "max_tardiness": float(max(tardiness, default=0.0)),
        "total_weighted_tardiness": float(sum(weighted_tardiness)),
    }


def _event_key(event: dict) -> tuple[str, Any] | None:
    payload = event.get("payload") or {}
    event_type = event.get("type")
    if event_type in {"machine_breakdown", "machine_recovery"}:
        return "machine", payload.get("machine_id")
    if event_type in {"agv_breakdown", "agv_recovery"}:
        return "agv", payload.get("agv_id")
    if event_type in {"temporary_obstacle", "obstacle_clear"}:
        cell = payload.get("cell")
        return "obstacle", tuple(cell) if cell is not None else None
    return None


def _recovery_durations(
    events: Iterable[dict],
    current_step: int,
) -> tuple[list[float], list[float]]:
    opened: dict[tuple[str, Any], float] = {}
    completed = []
    starts = {
        "machine_breakdown",
        "agv_breakdown",
        "temporary_obstacle",
    }
    ends = {
        "machine_recovery",
        "agv_recovery",
        "obstacle_clear",
    }
    for event in events:
        key = _event_key(event)
        if key is None or key[1] is None:
            continue
        step = float(event.get("step", 0))
        if event.get("type") in starts:
            opened.setdefault(key, step)
        elif event.get("type") in ends and key in opened:
            completed.append(max(0.0, step - opened.pop(key) + 1.0))
    active_ages = [
        max(0.0, float(current_step) - start + 1.0)
        for start in opened.values()
    ]
    return completed, active_ages


def recovery_collect(
    penv,
    t: int,
    event_history: Iterable[dict],
    event_metrics: dict,
) -> dict:
    """Collect auditable resource outage and recovery metrics."""
    machines = list(getattr(penv, "machines", []) or [])
    agv_status = list(getattr(penv, "agv_status", []) or [])
    active_obstacles = sum(
        int(getattr(penv, "grid", None).obstacles[cell]) == 1
        for cell in getattr(penv, "_active_exception_obstacles", [])
    )
    completed, active_ages = _recovery_durations(event_history, t)

    machine_down = sum(
        getattr(machine, "status", "OK") != "OK"
        for machine in machines
    )
    agv_down = sum(status != "OK" for status in agv_status)
    machine_down_steps = int(event_metrics.get("machine_down_steps_total", 0))
    agv_down_steps = int(event_metrics.get("agv_down_steps_total", 0))
    obstacle_steps = int(
        event_metrics.get("obstacle_blocked_steps_total", 0)
    )
    event_derived_loss_area = int(sum(completed) + sum(active_ages))
    resource_loss_area = (
        machine_down_steps + agv_down_steps + obstacle_steps
    )

    return {
        "machine_availability_ratio": (
            1.0 - machine_down / max(len(machines), 1)
        ),
        "agv_availability_ratio": (
            1.0 - agv_down / max(len(agv_status), 1)
        ),
        "active_disruption_count": machine_down + agv_down + active_obstacles,
        "resource_recovery_completed_count": len(completed),
        "resource_time_to_recover_mean": (
            float(sum(completed) / len(completed)) if completed else 0.0
        ),
        "resource_time_to_recover_max": float(max(completed, default=0.0)),
        "active_recovery_age_max": float(max(active_ages, default=0.0)),
        "machine_down_steps_total": machine_down_steps,
        "agv_down_steps_total": agv_down_steps,
        "obstacle_blocked_steps_total": obstacle_steps,
        "resource_disruption_loss_area": resource_loss_area,
        "event_derived_resource_loss_area": event_derived_loss_area,
        "resource_loss_recompute_matches": (
            resource_loss_area == event_derived_loss_area
        ),
    }


def paired_performance_recovery(
    baseline_history: Iterable[dict],
    observed_history: Iterable[dict],
    performance_key: str,
    recovery_start_step: int | None = None,
    tolerance: float = 0.0,
    stability_window: int = 3,
) -> dict:
    """Compare a disturbed trajectory with its no-disturbance twin.

    The selected performance value must be higher-is-better. Evaluation starts
    at ``recovery_start_step`` when provided. Recovery is the first step after
    which the gap stays within ``tolerance`` for the requested stability
    window. A missing recovery is reported as ``None``.
    """
    baseline_by_step = {
        int(row["step"]): float(row[performance_key])
        for row in baseline_history
        if performance_key in row and "step" in row
    }
    observed_by_step = {
        int(row["step"]): float(row[performance_key])
        for row in observed_history
        if performance_key in row and "step" in row
    }
    common_steps = sorted(set(baseline_by_step) & set(observed_by_step))
    if recovery_start_step is not None:
        common_steps = [
            step for step in common_steps
            if step >= int(recovery_start_step)
        ]
    gaps = [
        max(
            0.0,
            baseline_by_step[step] - observed_by_step[step],
        )
        for step in common_steps
    ]
    window = max(1, int(stability_window))
    recovered_at = None
    for index, step in enumerate(common_steps):
        candidate = gaps[index:index + window]
        if len(candidate) == window and all(
            gap <= tolerance for gap in candidate
        ):
            recovered_at = step
            break
    return {
        "performance_key": performance_key,
        "recovery_start_step": recovery_start_step,
        "paired_step_count": len(common_steps),
        "cumulative_performance_loss": float(sum(gaps)),
        "max_performance_loss": float(max(gaps, default=0.0)),
        "performance_recovered_at": recovered_at,
        "performance_time_to_recover": (
            recovered_at
            - (
                int(recovery_start_step)
                if recovery_start_step is not None
                else common_steps[0]
            )
            if recovered_at is not None and common_steps
            else None
        ),
    }
