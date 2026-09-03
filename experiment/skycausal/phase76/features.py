"""Root-observable static feature schema for Phase 7.6."""

from __future__ import annotations

from collections import Counter, deque
import math
from statistics import mean, pstdev
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from experiment.skycausal.causal_factorial.formal_provider import (
    FormalTopology,
    FormalWorkload,
)
from experiment.skycausal.solver_recipe import canonical_hash


PHASE76_FEATURE_SCHEMA_VERSION = "skycausal.phase76-root-features.v1"


def _summary(values: Sequence[float]) -> dict[str, float]:
    rows = [float(item) for item in values]
    if not rows:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "max": 0.0,
        }
    return {
        "mean": mean(rows),
        "std": pstdev(rows),
        "min": min(rows),
        "p50": float(np.quantile(rows, 0.50)),
        "p90": float(np.quantile(rows, 0.90)),
        "max": max(rows),
    }


def _blocked(topology: FormalTopology) -> set[tuple[int, int]]:
    result = set()
    for zone in topology.zones:
        area = zone["area"]
        for x in range(int(area["x"]), int(area["x"]) + int(area["w"])):
            for y in range(
                int(area["y"]),
                int(area["y"]) + int(area["h"]),
            ):
                result.add((x, y))
    return result


def _graph(topology: FormalTopology):
    blocked = _blocked(topology)
    nodes = [
        (x, y)
        for x in range(topology.width)
        for y in range(topology.height)
        if (x, y) not in blocked
    ]
    node_set = set(nodes)
    adjacency = {
        node: tuple(
            neighbor
            for neighbor in (
                (node[0] - 1, node[1]),
                (node[0] + 1, node[1]),
                (node[0], node[1] - 1),
                (node[0], node[1] + 1),
            )
            if neighbor in node_set
        )
        for node in nodes
    }
    return tuple(nodes), adjacency


def _distances(
    source: tuple[int, int],
    adjacency: Mapping[tuple[int, int], Sequence[tuple[int, int]]],
) -> dict[tuple[int, int], int]:
    result = {source: 0}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency[node]:
            if neighbor in result:
                continue
            result[neighbor] = result[node] + 1
            queue.append(neighbor)
    return result


_TOPOLOGY_CACHE: dict[str, dict[str, Any]] = {}


def _topology_metrics(topology_hash: str, topology: FormalTopology):
    if topology_hash in _TOPOLOGY_CACHE:
        return {
            key: value
            for key, value in _TOPOLOGY_CACHE[topology_hash].items()
        }
    nodes, adjacency = _graph(topology)
    node_index = {node: index for index, node in enumerate(nodes)}
    all_distances = {
        node: _distances(node, adjacency) for node in nodes
    }
    finite_pairs = [
        distance
        for index, source in enumerate(nodes)
        for target, distance in all_distances[source].items()
        if node_index[target] > index
    ]
    edge_count = sum(len(adjacency[node]) for node in nodes) // 2
    possible_edges = len(nodes) * (len(nodes) - 1) / 2.0
    degree_centrality = [
        len(adjacency[node]) / max(1, len(nodes) - 1)
        for node in nodes
    ]

    # Brandes betweenness for an unweighted undirected graph.
    betweenness = {node: 0.0 for node in nodes}
    for source in nodes:
        stack = []
        predecessors = {node: [] for node in nodes}
        sigma = dict.fromkeys(nodes, 0.0)
        sigma[source] = 1.0
        distance = dict.fromkeys(nodes, -1)
        distance[source] = 0
        queue = deque([source])
        while queue:
            vertex = queue.popleft()
            stack.append(vertex)
            for neighbor in adjacency[vertex]:
                if distance[neighbor] < 0:
                    queue.append(neighbor)
                    distance[neighbor] = distance[vertex] + 1
                if distance[neighbor] == distance[vertex] + 1:
                    sigma[neighbor] += sigma[vertex]
                    predecessors[neighbor].append(vertex)
        dependency = dict.fromkeys(nodes, 0.0)
        while stack:
            vertex = stack.pop()
            for predecessor in predecessors[vertex]:
                dependency[predecessor] += (
                    sigma[predecessor]
                    / sigma[vertex]
                    * (1.0 + dependency[vertex])
                )
            if vertex != source:
                betweenness[vertex] += dependency[vertex]
    scale = (
        1.0 / ((len(nodes) - 1) * (len(nodes) - 2))
        if len(nodes) > 2
        else 0.0
    )
    normalized_betweenness = [
        value * scale for value in betweenness.values()
    ]
    machine_pair_distances = [
        all_distances[left][right]
        for index, left in enumerate(topology.machine_positions)
        for right in topology.machine_positions[index + 1 :]
    ]
    result = {
        "node_count": float(len(nodes)),
        "edge_count": float(edge_count),
        "graph_density": (
            edge_count / possible_edges if possible_edges else 0.0
        ),
        "diameter": float(max(finite_pairs) if finite_pairs else 0),
        "mean_shortest_path": (
            mean(finite_pairs) if finite_pairs else 0.0
        ),
        "mean_machine_pair_distance": mean(machine_pair_distances),
        "p90_machine_pair_distance": float(
            np.quantile(machine_pair_distances, 0.90)
        ),
        "centrality_concentration": (
            max(degree_centrality) - mean(degree_centrality)
        ),
        "betweenness_concentration": (
            max(normalized_betweenness)
            - mean(normalized_betweenness)
        ),
        "bottleneck_score": max(normalized_betweenness),
        "corridor_score": (
            sum(len(adjacency[node]) <= 2 for node in nodes) / len(nodes)
        ),
        "machine_spatial_dispersion": mean(machine_pair_distances),
        "all_distances": all_distances,
    }
    _TOPOLOGY_CACHE[topology_hash] = result
    return {key: value for key, value in result.items()}


def _entropy(counts: Iterable[int]) -> float:
    values = [float(item) for item in counts if item > 0]
    total = sum(values)
    if total <= 0 or len(values) <= 1:
        return 0.0
    probabilities = [item / total for item in values]
    return -sum(p * math.log(p) for p in probabilities) / math.log(
        len(values)
    )


def feature_schema_payload() -> dict[str, Any]:
    groups = {
        "A_workload": [
            "number_of_jobs",
            "number_of_operations",
            "operations_per_job_mean/std/min/max",
            "processing_time_mean/std/p50/p90/max/coefficient_of_variation",
            "release_time_mean/std/min/max",
            "priority_mean/std/min/max",
            "due_date_mean/std/min/max",
            "slack_mean/std/min/max",
        ],
        "B_precedence": [
            "critical_path_length",
            "normalized_critical_path_length",
            "dag_depth",
            "dag_width",
            "mean_branching_factor",
            "max_branching_factor",
            "parallelism_ratio",
            "precedence_edge_count",
            "precedence_density",
        ],
        "C_machine": [
            "machine_count",
            "machine_type_count",
            "operations_per_machine_type_mean/std/max",
            "compatibility_density",
            "compatibility_entropy",
            "estimated_machine_load_mean/std/max",
            "machine_load_imbalance",
            "bottleneck_machine_fraction",
        ],
        "D_transport": [
            "agv_count",
            "transport_required_operation_fraction",
            "mean_source_destination_distance",
            "p90_source_destination_distance",
            "max_source_destination_distance",
            "expected_transport_time",
            "processing_to_transport_ratio",
            "estimated_agv_demand",
            "agv_demand_per_vehicle",
        ],
        "E_topology": [
            "node_count",
            "edge_count",
            "graph_density",
            "diameter",
            "mean_shortest_path",
            "mean_machine_pair_distance",
            "p90_machine_pair_distance",
            "centrality_concentration",
            "betweenness_concentration",
            "bottleneck_score",
            "corridor_score",
            "machine_spatial_dispersion",
        ],
        "F_interaction": [
            "transport_pressure",
            "weighted_transport_demand",
            "critical_path_transport_ratio",
            "bottleneck_weighted_traffic_demand",
            "machine_load_topology_centrality",
            "parallelism_agv_capacity_ratio",
        ],
        "categorical": ["workload_family", "topology_family"],
    }
    formulas = {
        "processing_time_basis": (
            "all observable machine-option baseline durations"
        ),
        "critical_path": (
            "maximum per-job sum of minimum option durations; jobs "
            "are independent linear chains"
        ),
        "estimated_machine_load": (
            "each operation option duration divided equally across "
            "its compatible machines"
        ),
        "transport_distance": (
            "static-topology shortest path over all compatible "
            "machine pairs for consecutive operations"
        ),
        "practical_tie": "strict relative cost difference below 1%",
    }
    leakage_blacklist = [
        "tape_id",
        "tape_family",
        "future_event_count",
        "future_failure_flag",
        "future_recovery_flag",
        "future_processing_durations",
        "future_obstacle_locations",
        "root_exact_selected_action",
        "root_exact_q_values",
        "context_best_terminal_outcome",
        "solver_rollout_latency",
        "solver_rollout_cost",
        "future_completion_status",
        "future_makespan",
    ]
    payload = {
        "schema_version": PHASE76_FEATURE_SCHEMA_VERSION,
        "availability_time": "before_solver_action_and_future_tape",
        "groups": groups,
        "formulas": formulas,
        "leakage_blacklist": leakage_blacklist,
        "feature_ablation": {
            "A": ["categorical.workload_family"],
            "B": [
                "categorical.workload_family",
                "categorical.topology_family",
            ],
            "C": [
                "A_workload",
                "B_precedence",
                "C_machine",
                "E_topology",
                "categorical",
            ],
            "D": [
                "A_workload",
                "B_precedence",
                "C_machine",
                "D_transport",
                "E_topology",
                "F_interaction",
                "categorical",
            ],
        },
    }
    payload["schema_hash"] = canonical_hash(payload)
    return payload


def extract_root_features(
    workload: FormalWorkload,
    topology: FormalTopology,
) -> dict[str, Any]:
    jobs = list(workload.jobs)
    operations = [
        operation
        for job in jobs
        for operation in job["operations"]
    ]
    operation_counts = [len(job["operations"]) for job in jobs]
    all_option_times = [
        float(value)
        for operation in operations
        for _machine, value in operation[
            "machine_options_with_time"
        ]
    ]
    minimum_times = [
        min(
            float(value)
            for _machine, value in operation[
                "machine_options_with_time"
            ]
        )
        for operation in operations
    ]
    process_summary = _summary(all_option_times)
    releases = [float(job.get("arrival_time", 0)) for job in jobs]
    priorities = [float(job.get("priority", 1)) for job in jobs]
    due_dates = [float(job.get("due_time", 0)) for job in jobs]
    job_min_durations = [
        sum(
            min(float(value) for _machine, value in op[
                "machine_options_with_time"
            ])
            for op in job["operations"]
        )
        for job in jobs
    ]
    slacks = [
        due - release - duration
        for due, release, duration in zip(
            due_dates,
            releases,
            job_min_durations,
        )
    ]
    total_min_processing = sum(minimum_times)
    critical_path = max(job_min_durations)
    operation_count = len(operations)
    edge_count = sum(max(0, count - 1) for count in operation_counts)
    outdegrees = [
        1 if index < count - 1 else 0
        for count in operation_counts
        for index in range(count)
    ]

    machine_count = len(topology.machine_positions)
    option_counts = [
        len(operation["machine_options_with_time"])
        for operation in operations
    ]
    machine_option_frequency = Counter(
        int(machine)
        for operation in operations
        for machine, _value in operation["machine_options_with_time"]
    )
    machine_load = dict.fromkeys(range(machine_count), 0.0)
    for operation in operations:
        options = operation["machine_options_with_time"]
        for machine, value in options:
            machine_load[int(machine)] += float(value) / len(options)
    machine_load_values = list(machine_load.values())

    topology_metrics = _topology_metrics(
        topology.topology_hash,
        topology,
    )
    all_distances = topology_metrics.pop("all_distances")
    transition_distances = []
    transition_count = 0
    for job in jobs:
        for left, right in zip(
            job["operations"],
            job["operations"][1:],
        ):
            transition_count += 1
            for left_machine, _left_value in left[
                "machine_options_with_time"
            ]:
                for right_machine, _right_value in right[
                    "machine_options_with_time"
                ]:
                    left_position = topology.machine_positions[
                        int(left_machine)
                    ]
                    right_position = topology.machine_positions[
                        int(right_machine)
                    ]
                    transition_distances.append(
                        float(all_distances[left_position][right_position])
                    )
    distance_summary = _summary(transition_distances)
    agv_count = len(topology.agv_positions)
    estimated_agv_demand = (
        transition_count * distance_summary["mean"]
    )
    parallelism_ratio = (
        mean(operation_counts) / max(operation_counts)
        if operation_counts
        else 0.0
    )
    workload_features = {
        "number_of_jobs": float(len(jobs)),
        "number_of_operations": float(operation_count),
        **{
            f"operations_per_job_{key}": value
            for key, value in _summary(operation_counts).items()
            if key in {"mean", "std", "min", "max"}
        },
        "processing_time_mean": process_summary["mean"],
        "processing_time_std": process_summary["std"],
        "processing_time_p50": process_summary["p50"],
        "processing_time_p90": process_summary["p90"],
        "processing_time_max": process_summary["max"],
        "processing_time_coefficient_of_variation": (
            process_summary["std"] / process_summary["mean"]
            if process_summary["mean"] > 0
            else 0.0
        ),
        **{
            f"release_time_{key}": value
            for key, value in _summary(releases).items()
            if key in {"mean", "std", "min", "max"}
        },
        **{
            f"priority_{key}": value
            for key, value in _summary(priorities).items()
            if key in {"mean", "std", "min", "max"}
        },
        **{
            f"due_date_{key}": value
            for key, value in _summary(due_dates).items()
            if key in {"mean", "std", "min", "max"}
        },
        **{
            f"slack_{key}": value
            for key, value in _summary(slacks).items()
            if key in {"mean", "std", "min", "max"}
        },
    }
    precedence_features = {
        "critical_path_length": critical_path,
        "normalized_critical_path_length": (
            critical_path / total_min_processing
            if total_min_processing > 0
            else 0.0
        ),
        "dag_depth": float(max(operation_counts)),
        "dag_width": float(len(jobs)),
        "mean_branching_factor": mean(outdegrees),
        "max_branching_factor": float(max(outdegrees)),
        "parallelism_ratio": parallelism_ratio,
        "precedence_edge_count": float(edge_count),
        "precedence_density": (
            edge_count / (operation_count * (operation_count - 1))
            if operation_count > 1
            else 0.0
        ),
    }
    load_summary = _summary(machine_load_values)
    frequency_summary = _summary(
        list(machine_option_frequency.values())
    )
    machine_features = {
        "machine_count": float(machine_count),
        "machine_type_count": float(machine_count),
        "operations_per_machine_type_mean": frequency_summary["mean"],
        "operations_per_machine_type_std": frequency_summary["std"],
        "operations_per_machine_type_max": frequency_summary["max"],
        "compatibility_density": (
            sum(option_counts) / (operation_count * machine_count)
            if operation_count and machine_count
            else 0.0
        ),
        "compatibility_entropy": _entropy(
            machine_option_frequency.values()
        ),
        "estimated_machine_load_mean": load_summary["mean"],
        "estimated_machine_load_std": load_summary["std"],
        "estimated_machine_load_max": load_summary["max"],
        "machine_load_imbalance": (
            load_summary["std"] / load_summary["mean"]
            if load_summary["mean"] > 0
            else 0.0
        ),
        "bottleneck_machine_fraction": (
            sum(
                value >= 0.90 * load_summary["max"]
                for value in machine_load_values
            )
            / machine_count
        ),
    }
    transport_features = {
        "agv_count": float(agv_count),
        "transport_required_operation_fraction": (
            transition_count / operation_count if operation_count else 0.0
        ),
        "mean_source_destination_distance": distance_summary["mean"],
        "p90_source_destination_distance": distance_summary["p90"],
        "max_source_destination_distance": distance_summary["max"],
        "expected_transport_time": distance_summary["mean"],
        "processing_to_transport_ratio": (
            mean(minimum_times) / distance_summary["mean"]
            if distance_summary["mean"] > 0
            else 0.0
        ),
        "estimated_agv_demand": estimated_agv_demand,
        "agv_demand_per_vehicle": (
            estimated_agv_demand / agv_count if agv_count else 0.0
        ),
    }
    interaction_features = {
        "transport_pressure": (
            transition_count
            * topology_metrics["mean_shortest_path"]
            / agv_count
        ),
        "weighted_transport_demand": (
            estimated_agv_demand
            * workload_features["priority_mean"]
        ),
        "critical_path_transport_ratio": (
            distance_summary["mean"]
            * max(operation_counts)
            / critical_path
            if critical_path > 0
            else 0.0
        ),
        "bottleneck_weighted_traffic_demand": (
            estimated_agv_demand
            * topology_metrics["bottleneck_score"]
        ),
        "machine_load_topology_centrality": (
            machine_features["machine_load_imbalance"]
            * topology_metrics["betweenness_concentration"]
        ),
        "parallelism_agv_capacity_ratio": (
            parallelism_ratio * len(jobs) / agv_count
            if agv_count
            else 0.0
        ),
    }
    features = {
        "schema_version": PHASE76_FEATURE_SCHEMA_VERSION,
        "categorical": {
            "workload_family": workload.family,
            "topology_family": topology.family,
        },
        "A_workload": workload_features,
        "B_precedence": precedence_features,
        "C_machine": machine_features,
        "D_transport": transport_features,
        "E_topology": topology_metrics,
        "F_interaction": interaction_features,
    }
    features["feature_hash"] = canonical_hash(features)
    return features
