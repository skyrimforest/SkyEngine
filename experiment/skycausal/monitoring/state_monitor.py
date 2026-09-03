"""Read-only sliding-window monitor over the live factory execution."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
import random
from typing import Any

import numpy as np

from experiment.skycausal.monitoring.feature_schema import (
    MonitoringWindow,
    RuntimeEvent,
    StateObservation,
)
from experiment.skycausal.monitoring.solver_behavior_metrics import (
    capture_runtime_counters,
)


def _simple_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _simple_json(item)
            for key, item in sorted(
                value.items(),
                key=lambda pair: str(pair[0]),
            )
        }
    if isinstance(value, (list, tuple)):
        return [_simple_json(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


@contextmanager
def _preserve_rng():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _operation_duration(operation) -> float:
    if getattr(operation, "remaining_proc_time", None) is not None:
        return max(0.0, float(operation.remaining_proc_time))
    options = getattr(operation, "machine_options_with_time", None) or ()
    if options:
        return min(max(0.0, float(item[1])) for item in options)
    nominal = getattr(operation, "nominal_proc_time", None)
    if nominal is not None:
        return max(0.0, float(nominal))
    return max(0.0, float(getattr(operation, "proc_time", 0.0)))


def _remaining_work(penv) -> float:
    return sum(
        _operation_duration(operation)
        for job in penv.jobs
        for operation in job.ops
        if operation.status != "FINISHED"
    )


def _machine_rows(penv) -> tuple[dict[str, Any], ...]:
    rows = []
    for machine in sorted(penv.machines, key=lambda item: int(item.id)):
        current = machine.current_op
        elapsed = float(
            penv.machine_process_time.get(machine.id, 0.0)
        )
        current_remaining = (
            max(0.0, float(current.proc_time) - elapsed)
            if current is not None
            else 0.0
        )
        queue = list(getattr(machine, "input_queue", []) or [])
        queue_work = sum(_operation_duration(item) for item in queue)
        rows.append(
            {
                "machine_id": int(machine.id),
                "status": str(getattr(machine, "status", "OK")),
                "has_current_operation": current is not None,
                "current_operation": (
                    [
                        int(current.job_id),
                        int(current.op_id),
                    ]
                    if current is not None
                    else None
                ),
                "queue_length": len(queue),
                "total_work_time": int(
                    getattr(machine, "total_work_time", 0)
                ),
                "processed_operations": int(
                    getattr(machine, "processed_ops_count", 0)
                ),
                "current_remaining_work": current_remaining,
                "remaining_load": current_remaining + queue_work,
            }
        )
    return tuple(rows)


def _agent_rows(penv) -> tuple[dict[str, Any], ...]:
    rows = []
    stats = getattr(penv, "agv_stats", {}) or {}
    for agent_id, position in enumerate(penv.grid.positions_xy):
        task = penv.agv_current_task[agent_id]
        agent_stats = stats.get(agent_id, {})
        rows.append(
            {
                "agent_id": int(agent_id),
                "position": [int(position[0]), int(position[1])],
                "status": str(penv.agv_status[agent_id]),
                "has_task": task is not None,
                "task_id": (
                    int(task.task_id) if task is not None else None
                ),
                "task_loaded": (
                    bool(task.is_loaded) if task is not None else False
                ),
                "current_goal": (
                    [
                        int(task.current_goal[0]),
                        int(task.current_goal[1]),
                    ]
                    if task is not None and task.current_goal is not None
                    else None
                ),
                "distance_total": int(agent_stats.get("dist", 0)),
                "loaded_time_total": int(agent_stats.get("loaded", 0)),
                "empty_time_total": int(agent_stats.get("empty", 0)),
                "idle_time_total": int(agent_stats.get("idle", 0)),
            }
        )
    return tuple(rows)


def _completed_transfers(penv) -> tuple[dict[str, Any], ...]:
    rows = {}
    for tasks in getattr(penv, "agv_finished_tasks", []) or []:
        for task in tasks:
            identity = (
                int(task.task_id),
                int(task.job_id),
                int(task.op_id),
            )
            rows[identity] = {
                "task_id": identity[0],
                "job_id": identity[1],
                "op_id": identity[2],
                "create_time": float(task.create_time),
                "assign_time": float(task.assign_time),
                "pickup_time": float(task.pickup_time),
                "finish_time": float(task.finish_time),
                "assigned_agent_id": (
                    int(task.assigned_agent_id)
                    if task.assigned_agent_id is not None
                    else None
                ),
            }
    return tuple(rows[key] for key in sorted(rows))


def _runtime_events(
    step: int,
    raw_events: Sequence[Mapping[str, Any]],
) -> tuple[RuntimeEvent, ...]:
    events = []
    for event in raw_events:
        payload = event.get("payload") or {
            key: value
            for key, value in event.items()
            if key not in {"type", "step", "payload"}
        }
        events.append(
            RuntimeEvent(
                step=int(event.get("step", step)),
                event_type=str(event.get("type", "unknown")),
                payload=_simple_json(payload),
            )
        )
    return tuple(events)


class OnlineStateMonitor:
    """Capture deterministic summaries without advancing any component."""

    def __init__(self, window_size: int):
        window = int(window_size)
        if window <= 0:
            raise ValueError("window_size must be positive")
        self.window_size = window
        self._samples: deque[StateObservation] = deque(
            maxlen=2 * window + 1
        )

    @property
    def samples(self) -> tuple[StateObservation, ...]:
        return tuple(self._samples)

    def reset(self) -> None:
        self._samples.clear()

    def observe(
        self,
        env,
        runtime,
        step: int | None = None,
        *,
        decision=None,
        actions: Mapping[str, Any] | None = None,
        events: Sequence[Mapping[str, Any]] | None = None,
    ) -> StateObservation:
        observed_step = int(
            env.env_timeline if step is None else step
        )
        if observed_step != int(env.env_timeline):
            raise ValueError("monitor step does not match environment timeline")
        if self._samples and observed_step <= self._samples[-1].step:
            raise ValueError("monitor observations must be strictly ordered")

        penv = env.pogema_env
        with _preserve_rng():
            counters, counter_availability = capture_runtime_counters(
                runtime
            )
            metrics = _simple_json(env.metrics_hub.get_latest())
            raw_events = (
                list(events)
                if events is not None
                else list(env.exception_injector.get_step_events())
            )
            event_rows = _runtime_events(observed_step, raw_events)
            decision_runtime_ms = (
                float(decision.solver_runtime_ms)
                if decision is not None
                else 0.0
            )
            fallback_used = (
                bool(decision.fallback_used)
                if decision is not None
                else False
            )
            failure = (
                decision.failure if decision is not None else None
            )
            decision_status = (
                failure.status.value
                if failure is not None
                else ("SUCCESS" if decision is not None else "UNKNOWN")
            )
            agent_actions = tuple(
                int(item)
                for item in (
                    (actions or {}).get("agent_actions", ())
                )
            )
            operations = [
                operation
                for job in penv.jobs
                for operation in job.ops
            ]
            sample = StateObservation(
                step=observed_step,
                machines=_machine_rows(penv),
                agents=_agent_rows(penv),
                pending_transfer_count=len(penv.transfers_to_assign),
                active_transfer_count=len(penv.active_transfers),
                buffered_transfer_count=len(penv.buffered_tasks),
                completed_transfers=_completed_transfers(penv),
                operations_total=len(operations),
                operations_completed=sum(
                    operation.status == "FINISHED"
                    for operation in operations
                ),
                jobs_total=len(penv.jobs),
                jobs_completed=sum(
                    bool(job.is_completed) for job in penv.jobs
                ),
                remaining_work=_remaining_work(penv),
                metrics=metrics,
                runtime_counters=counters,
                runtime_availability=counter_availability,
                events=event_rows,
                agent_actions=agent_actions,
                decision_runtime_ms=decision_runtime_ms,
                decision_fallback_used=fallback_used,
                decision_status=decision_status,
            )
        self._samples.append(sample)
        return sample

    def current_window(self) -> MonitoringWindow:
        if not self._samples:
            raise RuntimeError("monitor has no observations")
        end = self._samples[-1].step
        start = max(0, end - self.window_size)
        previous_start = max(0, start - self.window_size)
        current = tuple(
            sample
            for sample in self._samples
            if start <= sample.step <= end
        )
        previous = tuple(
            sample
            for sample in self._samples
            if previous_start <= sample.step <= start
        )
        if start == 0:
            previous = ()
        events = tuple(
            event
            for sample in current
            for event in sample.events
            if start < event.step <= end
        )
        return MonitoringWindow(
            start_step=start,
            end_step=end,
            samples=current,
            events=events,
            previous_samples=previous,
        )
