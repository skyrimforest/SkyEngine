"""Executed-trajectory traffic heatmaps and concentration diagnostics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

from experiment.skycausal.monitoring.feature_schema import MonitoringWindow
from experiment.skycausal.solver_recipe import canonical_hash


TRAFFIC_HEATMAP_SCHEMA_VERSION = "skycausal.traffic-heatmap.v1"


def _cell(value: Any) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"invalid grid cell: {value!r}")
    return int(value[0]), int(value[1])


def _node_key(cell: tuple[int, int]) -> str:
    return f"{cell[0]},{cell[1]}"


def _edge_key(
    edge: tuple[tuple[int, int], tuple[int, int]],
) -> str:
    return f"{_node_key(edge[0])}->{_node_key(edge[1])}"


@dataclass(frozen=True)
class TrafficHeatmap:
    start_step: int
    end_step: int
    directed: bool
    node_count: Mapping[str, int]
    edge_count: Mapping[str, int]
    occupancy_count: Mapping[str, int]
    total_moves: int
    schema_version: str = TRAFFIC_HEATMAP_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TRAFFIC_HEATMAP_SCHEMA_VERSION:
            raise ValueError("unsupported traffic heatmap schema")
        for name in ("node_count", "edge_count", "occupancy_count"):
            values = {
                str(key): int(value)
                for key, value in sorted(getattr(self, name).items())
            }
            if any(value < 0 for value in values.values()):
                raise ValueError("heatmap counts must not be negative")
            object.__setattr__(self, name, values)
        object.__setattr__(self, "start_step", int(self.start_step))
        object.__setattr__(self, "end_step", int(self.end_step))
        object.__setattr__(self, "total_moves", int(self.total_moves))

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "start_step": self.start_step,
            "end_step": self.end_step,
            "directed": self.directed,
            "node_count": dict(self.node_count),
            "edge_count": dict(self.edge_count),
            "occupancy_count": dict(self.occupancy_count),
            "total_moves": self.total_moves,
        }


def executed_traffic_heatmap(
    window: MonitoringWindow,
    *,
    directed: bool = True,
) -> TrafficHeatmap:
    """Count actual moves, never solver-planned paths."""
    node_count: Counter[tuple[int, int]] = Counter()
    edge_count: Counter[
        tuple[tuple[int, int], tuple[int, int]]
    ] = Counter()
    occupancy: Counter[tuple[int, int]] = Counter()

    for sample in window.samples:
        for agent in sample.agents:
            occupancy[_cell(agent["position"])] += 1

    for previous, current in zip(window.samples, window.samples[1:]):
        previous_by_id = {
            int(agent["agent_id"]): _cell(agent["position"])
            for agent in previous.agents
        }
        for agent in current.agents:
            agent_id = int(agent["agent_id"])
            if agent_id not in previous_by_id:
                continue
            origin = previous_by_id[agent_id]
            destination = _cell(agent["position"])
            if origin == destination:
                continue
            edge = origin, destination
            if not directed and destination < origin:
                edge = destination, origin
            edge_count[edge] += 1
            node_count[destination] += 1

    return TrafficHeatmap(
        start_step=window.start_step,
        end_step=window.end_step,
        directed=bool(directed),
        node_count={
            _node_key(key): value
            for key, value in sorted(node_count.items())
        },
        edge_count={
            _edge_key(key): value
            for key, value in sorted(edge_count.items())
        },
        occupancy_count={
            _node_key(key): value
            for key, value in sorted(occupancy.items())
        },
        total_moves=sum(edge_count.values()),
    )


def route_concentration_metrics(
    heatmap: TrafficHeatmap,
) -> dict[str, float]:
    counts = [value for value in heatmap.edge_count.values() if value > 0]
    total = float(sum(counts))
    if total <= 0:
        return {
            "maximum_edge_share": 0.0,
            "edge_hhi": 0.0,
            "path_entropy": 0.0,
            "normalized_path_entropy": 0.0,
        }
    shares = [value / total for value in counts]
    entropy = -sum(share * math.log(share) for share in shares)
    maximum_entropy = math.log(len(shares)) if len(shares) > 1 else 0.0
    return {
        "maximum_edge_share": max(shares),
        "edge_hhi": sum(share * share for share in shares),
        "path_entropy": entropy,
        "normalized_path_entropy": (
            entropy / maximum_entropy if maximum_entropy > 0 else 0.0
        ),
    }
