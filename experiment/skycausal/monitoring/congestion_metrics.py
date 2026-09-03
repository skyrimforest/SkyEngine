"""Congestion diagnostics derived from executed trajectories."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import mean

from experiment.skycausal.monitoring.feature_schema import (
    MonitoringWindow,
    StateObservation,
)
from experiment.skycausal.monitoring.traffic_heatmap import TrafficHeatmap


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = max(0, int(0.95 * len(ordered) + 0.999999) - 1)
    return ordered[min(index, len(ordered) - 1)]


def _tasked_waits(
    samples: Sequence[StateObservation],
) -> tuple[int, int, int]:
    waits = 0
    tasked = 0
    longest = 0
    streaks: dict[int, int] = {}
    for previous, current in zip(samples, samples[1:]):
        previous_by_id = {
            int(agent["agent_id"]): tuple(agent["position"])
            for agent in previous.agents
        }
        for agent in current.agents:
            agent_id = int(agent["agent_id"])
            has_task = bool(agent.get("has_task", False))
            if not has_task or agent_id not in previous_by_id:
                streaks[agent_id] = 0
                continue
            tasked += 1
            stationary = (
                tuple(agent["position"]) == previous_by_id[agent_id]
            )
            if stationary:
                waits += 1
                streaks[agent_id] = streaks.get(agent_id, 0) + 1
                longest = max(longest, streaks[agent_id])
            else:
                streaks[agent_id] = 0
    return waits, tasked, longest


def _local_density(samples: Sequence[StateObservation]) -> float:
    densities = []
    for sample in samples:
        positions = [tuple(agent["position"]) for agent in sample.agents]
        possible = len(positions) * (len(positions) - 1) // 2
        if possible <= 0:
            densities.append(0.0)
            continue
        close = 0
        for index, left in enumerate(positions):
            for right in positions[index + 1 :]:
                distance = abs(left[0] - right[0]) + abs(left[1] - right[1])
                close += distance <= 2
        densities.append(close / possible)
    return mean(densities) if densities else 0.0


def congestion_features(
    window: MonitoringWindow,
    heatmap: TrafficHeatmap,
) -> tuple[dict[str, float], dict[str, bool]]:
    edge_loads = list(heatmap.edge_count.values())
    p95 = _p95(edge_loads)
    waits, tasked, longest = _tasked_waits(window.samples)
    metric_rows = [
        sample.metrics for sample in window.samples
    ]
    conflict_values = [
        float(row["swap_conflict_count"])
        for row in metric_rows
        if "swap_conflict_count" in row
    ]
    occupancy_values = list(heatmap.occupancy_count.values())
    occupancy_total = sum(occupancy_values)
    values = {
        "edge_peak_load": float(max(edge_loads, default=0)),
        "edge_load_p95": p95,
        "number_of_hot_edges": float(
            sum(value >= p95 and value > 0 for value in edge_loads)
            if p95 > 0
            else 0
        ),
        "agv_local_density": _local_density(window.samples),
        # Executed-trajectory proxy: a tasked AGV did not change node.
        "wait_due_to_blocking_ratio": waits / max(tasked, 1),
        "reservation_conflict_count": sum(conflict_values),
        "conflict_event_rate": (
            sum(conflict_values) / max(window.window_size, 1)
        ),
        "repeated_wait_streak": float(longest),
        "bottleneck_occupancy": (
            max(occupancy_values, default=0) / max(occupancy_total, 1)
        ),
    }
    availability = {
        "traffic.edge_peak_load": len(window.samples) >= 2,
        "traffic.edge_load_p95": len(window.samples) >= 2,
        "traffic.number_of_hot_edges": len(window.samples) >= 2,
        "traffic.agv_local_density": bool(window.samples),
        "traffic.wait_due_to_blocking_ratio": len(window.samples) >= 2,
        "traffic.reservation_conflict_count": bool(conflict_values),
        "traffic.conflict_event_rate": bool(conflict_values),
        "traffic.repeated_wait_streak": len(window.samples) >= 2,
        "traffic.bottleneck_occupancy": bool(window.samples),
    }
    return values, availability
