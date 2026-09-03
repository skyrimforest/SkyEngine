from experiment.skycausal.monitoring.feature_schema import (
    MonitoringWindow,
    StateFeatureVector,
    StateObservation,
)


def state_sample(
    step,
    *,
    positions=((1, 1), (3, 1)),
    tasked=(False, False),
    operations_completed=0,
    jobs_completed=0,
    completed_transfer_count=0,
    pending=0,
    active=0,
    buffered=0,
    work_times=(0, 0),
    queues=(0, 0),
    runtime_counters=None,
    decision_runtime_ms=1.0,
    fallback=False,
    metrics=None,
):
    completed = tuple(
        {
            "task_id": index,
            "job_id": index,
            "op_id": 0,
            "create_time": 0.0,
            "assign_time": float(max(0, step - 3)),
            "pickup_time": float(max(0, step - 2)),
            "finish_time": float(step),
            "assigned_agent_id": index % max(len(positions), 1),
        }
        for index in range(completed_transfer_count)
    )
    return StateObservation(
        step=step,
        machines=tuple(
            {
                "machine_id": index,
                "status": "OK",
                "has_current_operation": False,
                "current_operation": None,
                "queue_length": queues[index],
                "total_work_time": work_times[index],
                "processed_operations": 0,
                "current_remaining_work": 0.0,
                "remaining_load": float(queues[index] * 3),
            }
            for index in range(len(work_times))
        ),
        agents=tuple(
            {
                "agent_id": index,
                "position": list(position),
                "status": "OK",
                "has_task": bool(tasked[index]),
                "task_id": index if tasked[index] else None,
                "task_loaded": False,
                "current_goal": [5, 5] if tasked[index] else None,
                "distance_total": step,
                "loaded_time_total": 0,
                "empty_time_total": step,
                "idle_time_total": 0,
            }
            for index, position in enumerate(positions)
        ),
        pending_transfer_count=pending,
        active_transfer_count=active,
        buffered_transfer_count=buffered,
        completed_transfers=completed,
        operations_total=6,
        operations_completed=operations_completed,
        jobs_total=3,
        jobs_completed=jobs_completed,
        remaining_work=float(18 - operations_completed * 3),
        metrics=metrics
        or {
            "swap_conflict_count": 0,
            "machine_waiting_for_inbound_transfer_ratio": 0.0,
        },
        runtime_counters=runtime_counters or {},
        runtime_availability={
            key: True for key in (runtime_counters or {})
        },
        decision_runtime_ms=decision_runtime_ms,
        decision_fallback_used=fallback,
        decision_status="SUCCESS",
    )


def monitoring_window(samples, previous=()):
    return MonitoringWindow(
        start_step=samples[0].step,
        end_step=samples[-1].step,
        samples=tuple(samples),
        previous_samples=tuple(previous),
        events=(),
    )


def feature_vector(
    step,
    *,
    production=None,
    transport=None,
    traffic=None,
    solver=None,
    progress=None,
):
    families = {
        "production": production or {},
        "transport": transport or {},
        "traffic": traffic or {},
        "solver": solver or {},
        "progress": progress or {},
    }
    availability = {
        f"{family}.{key}": True
        for family, values in families.items()
        for key in values
    }
    return StateFeatureVector(
        step=step,
        window_size=10,
        availability=availability,
        **families,
    )
