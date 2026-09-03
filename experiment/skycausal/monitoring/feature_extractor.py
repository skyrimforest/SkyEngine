"""Deterministic, interpretable feature extraction from monitoring windows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from statistics import mean, pstdev
from time import perf_counter

from experiment.skycausal.monitoring.congestion_metrics import (
    congestion_features,
)
from experiment.skycausal.monitoring.feature_schema import (
    MonitoringWindow,
    StateFeatureVector,
    StateObservation,
)
from experiment.skycausal.monitoring.progress_metrics import (
    progress_features,
)
from experiment.skycausal.monitoring.solver_behavior_metrics import (
    solver_behavior_features,
)
from experiment.skycausal.monitoring.traffic_heatmap import (
    TrafficHeatmap,
    executed_traffic_heatmap,
    route_concentration_metrics,
)


def _cv(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    average = mean(values)
    if average == 0:
        return 0.0
    return pstdev(values) / average


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = max(0, int(0.95 * len(ordered) + 0.999999) - 1)
    return ordered[min(index, len(ordered) - 1)]


def _machine_by_id(sample: StateObservation) -> dict[int, Mapping]:
    return {
        int(machine["machine_id"]): machine
        for machine in sample.machines
    }


def _production_features(
    samples: Sequence[StateObservation],
    progress: Mapping[str, float],
) -> tuple[dict[str, float], dict[str, bool]]:
    first = samples[0]
    last = samples[-1]
    elapsed = max(last.step - first.step, 1)
    first_machines = _machine_by_id(first)
    last_machines = _machine_by_id(last)
    machine_ids = sorted(set(first_machines) & set(last_machines))
    utilization = [
        max(
            0.0,
            float(last_machines[machine_id]["total_work_time"])
            - float(first_machines[machine_id]["total_work_time"]),
        )
        / elapsed
        for machine_id in machine_ids
    ]
    machine_samples = [
        machine
        for sample in samples
        for machine in sample.machines
    ]
    healthy = [
        machine
        for machine in machine_samples
        if machine.get("status") == "OK"
    ]
    idle = [
        machine
        for machine in healthy
        if not machine.get("has_current_operation", False)
    ]
    blocked = [
        machine
        for machine in idle
        if int(machine.get("queue_length", 0)) > 0
    ]
    starvation_metrics = [
        float(sample.metrics["machine_waiting_for_inbound_transfer_ratio"])
        for sample in samples
        if "machine_waiting_for_inbound_transfer_ratio" in sample.metrics
    ]
    proxy_starved = [
        machine
        for machine in idle
        if int(machine.get("queue_length", 0)) == 0
        and last.operations_completed < last.operations_total
    ]
    queue_lengths = [
        float(machine.get("queue_length", 0))
        for machine in machine_samples
    ]
    starvation = (
        mean(starvation_metrics)
        if starvation_metrics
        else len(proxy_starved) / max(len(healthy), 1)
    )
    values = {
        "machine_utilization_mean": mean(utilization)
        if utilization
        else 0.0,
        "machine_utilization_std": pstdev(utilization)
        if len(utilization) > 1
        else 0.0,
        "machine_idle_ratio": len(idle) / max(len(healthy), 1),
        "machine_starvation_ratio": starvation,
        "machine_blocked_ratio": len(blocked) / max(len(healthy), 1),
        "machine_queue_mean": mean(queue_lengths)
        if queue_lengths
        else 0.0,
        "machine_queue_max": max(queue_lengths, default=0.0),
        "machine_queue_cv": _cv(queue_lengths),
        "remaining_operations": float(
            last.operations_total - last.operations_completed
        ),
        "remaining_work": last.remaining_work,
        "critical_machine_load": max(
            (
                float(machine.get("remaining_load", 0.0))
                for machine in last.machines
            ),
            default=0.0,
        ),
        "completed_operations_per_step": progress[
            "operations_completed_per_step"
        ],
        "completed_jobs_per_step": progress["jobs_completed_per_step"],
    }
    available = bool(samples) and bool(machine_samples)
    availability = {
        f"production.{key}": available for key in values
    }
    availability["production.machine_starvation_ratio"] = bool(
        starvation_metrics or healthy
    )
    return values, availability


def _agent_movements(
    samples: Sequence[StateObservation],
) -> tuple[int, int, int, int]:
    movement_count = 0
    possible = 0
    idle = 0
    waiting = 0
    for previous, current in zip(samples, samples[1:]):
        previous_by_id = {
            int(agent["agent_id"]): tuple(agent["position"])
            for agent in previous.agents
        }
        for agent in current.agents:
            agent_id = int(agent["agent_id"])
            if agent_id not in previous_by_id:
                continue
            possible += 1
            moved = tuple(agent["position"]) != previous_by_id[agent_id]
            movement_count += moved
            has_task = bool(agent.get("has_task", False))
            idle += not has_task and not moved
            waiting += has_task and not moved
    return movement_count, possible, idle, waiting


def _transport_features(
    samples: Sequence[StateObservation],
) -> tuple[dict[str, float], dict[str, bool]]:
    first = samples[0]
    last = samples[-1]
    elapsed = max(last.step - first.step, 1)
    moved, possible, idle, waiting = _agent_movements(samples)
    completed = [
        row
        for row in last.completed_transfers
        if first.step < float(row.get("finish_time", -1)) <= last.step
    ]
    latencies = [
        max(
            0.0,
            float(row["finish_time"]) - float(row["assign_time"]),
        )
        for row in completed
        if float(row.get("assign_time", -1)) >= 0
    ]
    backlog_first = (
        first.pending_transfer_count
        + first.active_transfer_count
        + first.buffered_transfer_count
    )
    backlog_last = (
        last.pending_transfer_count
        + last.active_transfer_count
        + last.buffered_transfer_count
    )
    values = {
        "agv_utilization": moved / max(possible, 1),
        "agv_idle_ratio": idle / max(possible, 1),
        "agv_wait_ratio": waiting / max(possible, 1),
        "active_transfer_count": float(last.active_transfer_count),
        "pending_transfer_count": float(last.pending_transfer_count),
        "transfer_backlog_growth": (
            float(backlog_last - backlog_first) / elapsed
        ),
        "mean_transfer_latency": mean(latencies) if latencies else 0.0,
        "p95_transfer_latency": _p95(latencies),
        "mean_travel_distance": moved / max(len(last.agents), 1),
        "recent_transport_completion_rate": len(completed) / elapsed,
    }
    availability = {
        f"transport.{key}": len(samples) >= 2 for key in values
    }
    availability["transport.mean_transfer_latency"] = bool(latencies)
    availability["transport.p95_transfer_latency"] = bool(latencies)
    return values, availability


class StateFeatureExtractor:
    """Extract one stable vector and retain heatmap artifacts for audit."""

    def __init__(self, *, directed_edges: bool = True):
        self.directed_edges = bool(directed_edges)
        self.last_heatmap: TrafficHeatmap | None = None
        self.last_runtime_ms: float = 0.0

    def extract(
        self,
        window: MonitoringWindow,
        *,
        env=None,
        runtime=None,
    ) -> StateFeatureVector:
        del env, runtime
        if len(window.samples) < 2 or window.window_size <= 0:
            raise ValueError(
                "feature extraction requires at least two observations"
            )
        started = perf_counter()
        progress, availability = progress_features(
            window.samples,
            window.previous_samples,
        )
        production, production_availability = _production_features(
            window.samples,
            progress,
        )
        transport, transport_availability = _transport_features(
            window.samples
        )
        heatmap = executed_traffic_heatmap(
            window,
            directed=self.directed_edges,
        )
        traffic = route_concentration_metrics(heatmap)
        congestion, congestion_availability = congestion_features(
            window,
            heatmap,
        )
        traffic.update(congestion)
        solver, solver_availability = solver_behavior_features(
            window.samples
        )
        availability.update(production_availability)
        availability.update(transport_availability)
        availability.update(congestion_availability)
        availability.update(solver_availability)
        availability.update(
            {
                f"traffic.{key}": len(window.samples) >= 2
                for key in route_concentration_metrics(heatmap)
            }
        )
        vector = StateFeatureVector(
            step=window.end_step,
            window_size=window.window_size,
            production=production,
            transport=transport,
            traffic=traffic,
            solver=solver,
            progress=progress,
            availability=availability,
        )
        self.last_heatmap = heatmap
        self.last_runtime_ms = (perf_counter() - started) * 1000.0
        if not math.isfinite(self.last_runtime_ms):
            raise RuntimeError("feature runtime is not finite")
        return vector
