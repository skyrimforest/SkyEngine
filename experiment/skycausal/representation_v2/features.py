"""Feature extraction V2: RootObservation -> FeatureBundle (F1a+F1b).

Implements the modular contract from FEATURE_V2_DESIGN.md:

    M1 static_context        scene constants
    M2 operation_tokens      per-operation entity tokens      (primary)
    M3 machine_tokens        per-machine entity tokens        (primary)
    M4 transport_tokens      per-AGV / per-task entity tokens (primary)
    M5 graph_structure       explicit edges + DAG invariants  (primary)
    M6 interaction_features  reserved for runtime mapf domain (runtime-only)
    M7 delta_features        decision-point-to-point deltas   (primary)
    M8 aggregation_features  frozen R0 aggregate vector       (auxiliary)

Feature modules are stateless, read-only and deterministic; entity order is
inherited from the exporter's canonical ordering, so a permuted input
snapshot yields a byte-identical bundle. Pooling never happens here.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from experiment.skycausal.representation_v2.exporter import (
    STRUCTURED_STATE_SCHEMA_VERSION,
)

FEATURE_BUNDLE_SCHEMA_VERSION = "skycausal.feature-bundle.v2"

# Frozen cardinality budgets (deterministic truncation only).
MAX_OPS = 128
MAX_MACHINES = 32
MAX_AGVS = 16
MAX_TASKS = 64

STATUS_ONEHOT = ("PENDING", "WAITING", "PROCESSING", "FINISHED")
MACHINE_STATUS_ONEHOT = (
    "OK",
    "BUSY",
    "DOWN",
    "MAINTENANCE",
    "SUSPENDED",
)
AGV_STATUS_ONEHOT = ("IDLE", "MOVING", "LOADED", "DOWN")

D_OP = 29
D_MACHINE = 16
D_AGV = 19
D_TASK = 19


@dataclass(frozen=True)
class ExtractContext:
    """Carries cross-decision-point state; never mutates the observation."""

    decision_index: int = 0
    previous_scalar_summary: Mapping[str, float] | None = None
    workload_family: str | None = None
    topology_family: str | None = None
    formal_workload: Any = None
    formal_topology: Any = None

    @property
    def has_formal_spec(self) -> bool:
        return self.formal_workload is not None and (
            self.formal_topology is not None
        )


def _onehot(status: Any, vocabulary: Sequence[str]) -> list[float]:
    value = str(status).upper() if status is not None else ""
    return [1.0 if value == name else 0.0 for name in vocabulary]


def _norm(value: float | None, scale: float) -> float:
    if value is None or not np.isfinite(value):
        return 0.0
    if scale <= 1e-12:
        return 0.0
    return float(np.clip(value / scale, -8.0, 8.0))


# ---------------------------------------------------------------------------
# grid distance helper (exact BFS on the exported obstacle grid)


def _machine_pair_distances(
    obstacle_grid: Sequence[Sequence[int]],
    locations: Mapping[int, tuple[int, int]],
) -> dict[tuple[int, int], float | None]:
    """BFS shortest-path lengths between machine locations, grid units."""
    distances: dict[tuple[int, int], float | None] = {}
    blocked = {
        (row, col)
        for row, line in enumerate(obstacle_grid)
        for col, cell in enumerate(line)
        if int(cell) == 1
    }
    height = len(obstacle_grid)
    width = len(obstacle_grid[0]) if height else 0

    def bfs(start: tuple[int, int]) -> dict[tuple[int, int], float]:
        if start in blocked or not (
            0 <= start[0] < height and 0 <= start[1] < width
        ):
            return {}
        seen = {start: 0.0}
        queue = deque([start])
        while queue:
            row, col = queue.popleft()
            step = seen[(row, col)]
            for neighbor in (
                (row + 1, col),
                (row - 1, col),
                (row, col + 1),
                (row, col - 1),
            ):
                if (
                    0 <= neighbor[0] < height
                    and 0 <= neighbor[1] < width
                    and neighbor not in blocked
                    and neighbor not in seen
                ):
                    seen[neighbor] = step + 1.0
                    queue.append(neighbor)
        return seen

    reachability = {
        machine_id: bfs(tuple(location))
        for machine_id, location in locations.items()
    }
    ids = sorted(locations)
    for index, first in enumerate(ids):
        for second in ids[index + 1 :]:
            value = reachability[first].get(
                tuple(locations[second])
            )
            distances[(first, second)] = value
            distances[(second, first)] = value
    return distances


# ---------------------------------------------------------------------------
# M1 static context


def extract_static_context(
    payload: Mapping[str, Any], ctx: ExtractContext
) -> dict[str, Any]:
    production = payload["production_graph"]
    return {
        "workload_family": ctx.workload_family,
        "topology_family": ctx.topology_family,
        "job_count": len(production["job_context"]),
        "operation_count": len(production["operation_nodes"]),
        "machine_count": len(production["machine_nodes"]),
        "agv_count": len(payload["agv_mapf"]["agv_nodes"]),
        "sim_timestamp": payload["global_context"]["timestamp_sim"],
    }


# ---------------------------------------------------------------------------
# M2 operation tokens


def _critical_path_flags(
    operation_nodes: Sequence[Mapping[str, Any]],
    precedence: Sequence[Mapping[str, Any]],
) -> dict[tuple[int, int], float]:
    """Longest-path slack with nominal durations; critical = slack <= 0."""
    identity = [
        (node["identity"]["job_id"], node["identity"]["op_id"])
        for node in operation_nodes
    ]
    index_of = {key: position for position, key in enumerate(identity)}
    duration = [
        float(
            node["duration_state"].get("nominal_proc_time")
            or node["duration_state"].get("proc_time")
            or 0.0
        )
        for node in operation_nodes
    ]
    successors: list[list[int]] = [[] for _ in identity]
    indegree = [0] * len(identity)
    for edge in precedence:
        source = index_of[
            (edge["from"]["job_id"], edge["from"]["op_id"])
        ]
        target = index_of[(edge["to"]["job_id"], edge["to"]["op_id"])]
        successors[source].append(target)
        indegree[target] += 1

    earliest = [0.0] * len(identity)
    queue = deque(
        position for position, degree in enumerate(indegree)
        if degree == 0
    )
    topo_order: list[int] = []
    while queue:
        position = queue.popleft()
        topo_order.append(position)
        for target in successors[position]:
            earliest[target] = max(
                earliest[target],
                earliest[position] + duration[position],
            )
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
    makespan = max(
        (earliest[p] + duration[p] for p in topo_order), default=0.0
    )
    latest: list[float] = [
        makespan - duration[position]
        for position in range(len(identity))
    ]
    for position in reversed(topo_order):
        for target in successors[position]:
            latest[position] = min(
                latest[position],
                latest[target] - duration[position],
            )
    return {
        identity[position]: latest[position] - earliest[position]
        for position in range(len(identity))
    }


def extract_operation_tokens(
    payload: Mapping[str, Any],
    grid_distances: Mapping[tuple[int, int], float | None],
) -> tuple[np.ndarray, int]:
    production = payload["production_graph"]
    nodes = production["operation_nodes"]
    edges = production["edges"]
    machines = production["machine_nodes"]
    jobs = production["job_context"]
    timestamp = payload["global_context"]["timestamp_sim"]

    slack = _critical_path_flags(nodes, edges["precedence"])

    machine_load: dict[int, float] = {}
    machine_location: dict[int, tuple[int, int]] = {}
    for machine in machines:
        machine_id = machine["identity"]["id"]
        machine_location[machine_id] = tuple(
            machine["identity"]["location"]
        )
        machine_load[machine_id] = float(
            machine.get("queue_len", 0)
        ) + float(
            production["machine_remaining_busy"].get(
                str(machine_id), 0.0
            )
        ) + (1.0 if machine.get("current_op") else 0.0)

    compatibility: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for edge in edges["compatibility"]:
        compatibility.setdefault(
            (edge["job_id"], edge["op_id"]), []
        ).append(edge)

    max_priority = max(
        (
            float(job["priority"])
            for job in jobs
            if job.get("priority") is not None
        ),
        default=0.0,
    )
    total_work = sum(
        float(
            node["duration_state"].get("nominal_proc_time")
            or node["duration_state"].get("proc_time")
            or 0.0
        )
        for node in nodes
    )
    ops_per_job: dict[int, int] = {}
    position_in_job: dict[tuple[int, int], tuple[int, int]] = {}
    for position, node in enumerate(nodes):
        job_id = node["identity"]["job_id"]
        ops_per_job[job_id] = ops_per_job.get(job_id, 0) + 1
    seen: dict[int, int] = {}
    for node in nodes:
        job_id = node["identity"]["job_id"]
        seen[job_id] = seen.get(job_id, 0) + 1
        position_in_job[
            (job_id, node["identity"]["op_id"])
        ] = (seen[job_id], ops_per_job[job_id])

    tokens = np.zeros((min(len(nodes), MAX_OPS), D_OP), dtype=np.float64)
    for row, node in enumerate(nodes[:MAX_OPS]):
        key = (node["identity"]["job_id"], node["identity"]["op_id"])
        options = compatibility.get(key, [])
        durations = [
            float(edge["proc_time"]) for edge in options
        ]
        best_option = min(durations) if durations else None
        option_machines = sorted(
            int(edge["machine_id"]) for edge in options
        )
        loads = [
            machine_load[mid] for mid in option_machines
        ]
        metadata = node["metadata"]
        due = metadata.get("due")
        release = metadata.get("release")
        before, total = position_in_job[key]
        assigned = node["assignment"].get("assigned_machine")
        if assigned is None:
            assigned_embed = [0.0] * 8
        else:
            assigned_embed = [
                1.0 if (int(assigned) % 8) == slot else 0.0
                for slot in range(8)
            ]
        next_job_ops = [
            other
            for other in nodes
            if other["identity"]["job_id"] == key[0]
            and other["identity"]["op_id"] == key[1] + 1
        ]
        if next_job_ops and option_machines:
            next_options = sorted(
                int(edge["machine_id"])
                for edge in compatibility.get(
                    (
                        key[0],
                        next_job_ops[0]["identity"]["op_id"],
                    ),
                    [],
                )
            )
            pair_values = [
                grid_distances.get((a, b))
                for a in option_machines
                for b in next_options
            ]
            pair_values = [
                value
                for value in pair_values
                if value is not None
            ]
            transport_distance = (
                min(pair_values) if pair_values else 0.0
            )
            transport_required = 1.0 if next_options else 0.0
        else:
            transport_distance = 0.0
            transport_required = 0.0
        uncertainty = node["known_uncertainty"].get(
            "processing_time_config"
        )
        tokens[row] = [
            *_onehot(node.get("status"), STATUS_ONEHOT),
            _norm(
                node["duration_state"].get("remaining_proc_time"),
                max(total_work, 1.0),
            ),
            _norm(best_option, max(total_work, 1.0)),
            1.0 if uncertainty else 0.0,
            _norm(
                None if due is None else due - timestamp,
                max(total_work, 1.0),
            ),
            _norm(metadata.get("priority"), max(max_priority, 1.0)),
            _norm(
                None if release is None else release - timestamp,
                max(total_work, 1.0),
            ),
            float(before - 1),
            float(total - before),
            1.0 if abs(slack.get(key, 0.0)) <= 1e-9 else 0.0,
            *assigned_embed,
            _norm(
                node["execution_state"].get("wait_for_machine_time"),
                max(total_work, 1.0),
            ),
            _norm(
                node["temporal_state"].get("created_at"),
                max(total_work, 1.0),
            ),
            float(node["execution_state"].get("preemption_count", 0)),
            float(len(option_machines)),
            _norm(
                sum(loads) / len(loads) if loads else 0.0, 1e9
            ),
            _norm(
                float(np.std(loads)) if loads else 0.0, 1e9
            ),
            transport_required,
            _norm(transport_distance, 40.0),
        ]
    return tokens, max(len(nodes) - MAX_OPS, 0)


# ---------------------------------------------------------------------------
# M3 machine tokens


def extract_machine_tokens(
    payload: Mapping[str, Any],
) -> tuple[np.ndarray, int]:
    machines = payload["production_graph"]["machine_nodes"]
    remaining = payload["production_graph"]["machine_remaining_busy"]
    tokens = np.zeros(
        (min(len(machines), MAX_MACHINES), D_MACHINE),
        dtype=np.float64,
    )
    total_work = 1.0
    for row, machine in enumerate(machines[:MAX_MACHINES]):
        machine_id = machine["identity"]["id"]
        tokens[row] = [
            *_onehot(
                machine["availability"].get("status"),
                MACHINE_STATUS_ONEHOT,
            ),
            _norm(
                machine["availability"].get("repair_remaining"), 100.0
            ),
            _norm(remaining.get(str(machine_id), 0.0), 100.0),
            float(machine.get("queue_len", 0)),
            float(
                len(machine["control_state"].get("suspended_ops", []))
            ),
            float(
                len(
                    machine["control_state"].get(
                        "urgent_reservations", []
                    )
                )
            ),
            1.0 if machine.get("current_op") else 0.0,
            float(row),  # canonical ordinal (identity-anchored)
            float(bool(machine["availability"].get("down_reason"))),
            float(machine["identity"]["location"][0]),
            float(machine["identity"]["location"][1]),
            _norm(
                float(remaining.get(str(machine_id), 0.0))
                + float(machine.get("queue_len", 0)),
                100.0,
            ),
        ]
    return tokens, max(len(machines) - MAX_MACHINES, 0)


# ---------------------------------------------------------------------------
# M4 transport tokens (AGV + transfer tasks)


def extract_transport_tokens(
    payload: Mapping[str, Any],
) -> tuple[np.ndarray, int, np.ndarray, int]:
    agvs = payload["agv_mapf"]["agv_nodes"]
    tasks = payload["transport_graph"]["transfer_task_nodes"]

    agv_tokens = np.zeros(
        (min(len(agvs), MAX_AGVS), D_AGV), dtype=np.float64
    )
    for row, agv in enumerate(agvs[:MAX_AGVS]):
        history = agv.get("history") or {}
        status_value = (agv["availability"] or {}).get("status")
        agv_tokens[row] = [
            *_onehot(status_value, AGV_STATUS_ONEHOT),
            _norm(
                (agv["availability"] or {}).get("repair_remaining"),
                100.0,
            ),
            float((agv.get("current_vertex") or [0, 0])[0]),
            float((agv.get("current_vertex") or [0, 0])[1]),
            float((agv.get("observation_goal") or [0, 0])[0]),
            float((agv.get("observation_goal") or [0, 0])[1]),
            _norm(_manhattan(agv), 40.0),
            1.0 if agv.get("is_active") else 0.0,
            _norm(_number(history.get("loaded")), 1e4),
            _norm(_number(history.get("empty")), 1e4),
            _norm(_number(history.get("idle")), 1e4),
            _norm(_number(history.get("dist")), 1e6),
            1.0 if agv.get("current_task_id") is not None else 0.0,
            float(row),
            0.0,  # current_path_len_norm (runtime mapf domain, t>0)
            0.0,  # expected_delay_norm (runtime mapf domain, t>0)
        ]

    queue_onehot = (
        "pending",
        "buffered",
        "to_assign",
        "active",
    )
    task_tokens = np.zeros(
        (min(len(tasks), MAX_TASKS), D_TASK), dtype=np.float64
    )
    for row, task in enumerate(tasks[:MAX_TASKS]):
        spatial = task["spatial"]
        temporal = task["temporal_state"]
        assigned = task["assignment"]
        task_tokens[row] = [
            *_onehot(task.get("queue_state"), queue_onehot),
            float((spatial.get("source") or [0, 0])[0]),
            float((spatial.get("source") or [0, 0])[1]),
            float((spatial.get("destination") or [0, 0])[0]),
            float((spatial.get("destination") or [0, 0])[1]),
            float(
                len(spatial.get("candidate_machines") or [])
            ),
            _norm(
                temporal.get("create_time"), 1e4
            ),
            _norm(task["priority_state"].get("priority"), 10.0),
            1.0 if assigned.get("is_loaded") else 0.0,
            1.0 if assigned.get("assigned_agent_id") is not None else 0.0,
            float((assigned.get("assigned_from") or [0, 0])[0]),
            float((assigned.get("assigned_from") or [0, 0])[1]),
            float((assigned.get("pickup_at") or [0, 0])[0]),
            float((assigned.get("pickup_at") or [0, 0])[1]),
            float((spatial.get("current_goal") or [0, 0])[0]),
            float((spatial.get("current_goal") or [0, 0])[1]),
        ]
    return (
        agv_tokens,
        max(len(agvs) - MAX_AGVS, 0),
        task_tokens,
        max(len(tasks) - MAX_TASKS, 0),
    )


def _manhattan(agv: Mapping[str, Any]) -> float:
    current = agv.get("current_vertex") or [0, 0]
    goal = agv.get("observation_goal") or [0, 0]
    return abs(current[0] - goal[0]) + abs(current[1] - goal[1])


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# M5 graph structure (repack + invariants)


def extract_graph_structure(
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    production = payload["production_graph"]
    edges = production["edges"]
    return {
        "edges": {
            "precedence": edges["precedence"],
            "compatibility": edges["compatibility"],
            "assignment": edges["assignment"],
            "machine_queue": edges["machine_queue"],
            "task_op": payload["transport_graph"]["task_agv_edges"],
        },
        "invariants": {
            "operation_count": len(production["operation_nodes"]),
            "machine_count": len(production["machine_nodes"]),
            "precedence_edge_count": len(edges["precedence"]),
            "compatibility_edge_count": len(edges["compatibility"]),
            "assignment_edge_count": len(edges["assignment"]),
            "queue_edge_count": len(edges["machine_queue"]),
            "transfer_task_count": len(
                payload["transport_graph"]["transfer_task_nodes"]
            ),
        },
    }


# ---------------------------------------------------------------------------
# M7 delta features


_DELTA_SCALARS = (
    "completion_ratio",
    "queue_len_mean",
    "queue_len_max",
    "active_transfer_count",
    "machine_down_count",
    "agv_idle_ratio",
    "processed_ops_count_total",
)


def scalar_summary(payload: Mapping[str, Any]) -> dict[str, float]:
    production = payload["production_graph"]
    jobs = production["job_context"]
    machines = production["machine_nodes"]
    agvs = payload["agv_mapf"]["agv_nodes"]
    tasks = payload["transport_graph"]["transfer_task_nodes"]
    total_ops = max(len(production["operation_nodes"]), 1)
    finished_ops = sum(
        1
        for node in production["operation_nodes"]
        if node.get("status") == "FINISHED"
    )
    queue_lens = [m.get("queue_len", 0) for m in machines]
    active = [
        task
        for task in tasks
        if task.get("queue_state") == "active"
    ]
    return {
        "completion_ratio": finished_ops / total_ops,
        "queue_len_mean": (
            sum(queue_lens) / len(queue_lens) if queue_lens else 0.0
        ),
        "queue_len_max": float(max(queue_lens, default=0)),
        "active_transfer_count": float(len(active)),
        "machine_down_count": float(
            sum(
                1
                for machine in machines
                if (machine["availability"] or {}).get("status")
                == "DOWN"
            )
        ),
        "agv_idle_ratio": (
            sum(
                1
                for agv in agvs
                if not agv.get("current_task_id")
            )
            / max(len(agvs), 1)
        ),
        "processed_ops_count_total": float(
            sum(
                entry.get("processed_ops_count", 0)
                for entry in payload["temporal_context"][
                    "machine_history"
                ]
            )
        ),
    }


def extract_delta_features(
    payload: Mapping[str, Any], ctx: ExtractContext
) -> dict[str, Any]:
    current = scalar_summary(payload)
    previous = ctx.previous_scalar_summary
    if previous is None:
        return {
            "valid": False,
            "values": {name: 0.0 for name in _DELTA_SCALARS},
            "current": current,
        }
    return {
        "valid": True,
        "values": {
            name: float(current[name]) - float(previous.get(name, 0.0))
            for name in _DELTA_SCALARS
        },
        "current": current,
    }


# ---------------------------------------------------------------------------
# M8 frozen R0 aggregate vector (auxiliary)


def extract_aggregation_features(
    ctx: ExtractContext,
) -> dict[str, Any]:
    if not ctx.has_formal_spec:
        return {"available": False, "vector": None}
    from experiment.skycausal.phase76.features import (
        extract_root_features,
    )

    features = extract_root_features(
        workload=ctx.formal_workload,
        topology=ctx.formal_topology,
    )
    return {"available": True, "vector": features}


# ---------------------------------------------------------------------------
# FeatureBundle


@dataclass(frozen=True)
class FeatureBundle:
    schema_version: str = FEATURE_BUNDLE_SCHEMA_VERSION
    state_schema_version: str = STRUCTURED_STATE_SCHEMA_VERSION
    static_context: dict[str, Any] = field(default_factory=dict)
    op_tokens: np.ndarray | None = None
    machine_tokens: np.ndarray | None = None
    agv_tokens: np.ndarray | None = None
    task_tokens: np.ndarray | None = None
    graph_structure: dict[str, Any] = field(default_factory=dict)
    delta: dict[str, Any] = field(default_factory=dict)
    aggregation_features: dict[str, Any] = field(default_factory=dict)
    truncation: dict[str, int] = field(default_factory=dict)
    source_schema_version: str = ""

    def semantic_hash(self) -> str:
        import hashlib
        import json

        digest = hashlib.sha256()
        digest.update(
            json.dumps(
                {
                    "schema_version": self.schema_version,
                    "state_schema_version": self.state_schema_version,
                    "static_context": self.static_context,
                    "graph_structure": self.graph_structure,
                    "delta_valid": self.delta.get("valid"),
                    "delta_values": self.delta.get("values"),
                    "aggregation_available": (
                        self.aggregation_features.get("available")
                    ),
                    "truncation": self.truncation,
                },
                sort_keys=True,
                allow_nan=False,
            ).encode("utf-8")
        )
        for name in (
            "op_tokens",
            "machine_tokens",
            "agv_tokens",
            "task_tokens",
        ):
            block = getattr(self, name)
            if block is None:
                digest.update(f"{name}:null:".encode("utf-8"))
                continue
            digest.update(
                f"{name}:{block.dtype.str}:{block.shape}:".encode(
                    "utf-8"
                )
            )
            digest.update(
                np.ascontiguousarray(block).tobytes()
            )
        return digest.hexdigest()

    def padding_masks(self) -> dict[str, np.ndarray]:
        return {
            name: np.ones(len(getattr(self, name)), dtype=bool)
            for name in (
                "op_tokens",
                "machine_tokens",
                "agv_tokens",
                "task_tokens",
            )
            if getattr(self, name) is not None
        }


def extract_features(
    observation, ctx: ExtractContext | None = None
) -> FeatureBundle:
    """Build the full FeatureBundle from a RootObservation."""
    ctx = ctx or ExtractContext()
    payload = observation.payload
    locations = {
        machine["identity"]["id"]: tuple(
            machine["identity"]["location"]
        )
        for machine in payload["production_graph"]["machine_nodes"]
    }
    grid_distances = _machine_pair_distances(
        payload["agv_mapf"]["map_graph"]["obstacle_grid"],
        locations,
    )
    op_tokens, op_truncated = extract_operation_tokens(
        payload, grid_distances
    )
    machine_tokens, machine_truncated = extract_machine_tokens(payload)
    (
        agv_tokens,
        agv_truncated,
        task_tokens,
        task_truncated,
    ) = extract_transport_tokens(payload)
    return FeatureBundle(
        static_context=extract_static_context(payload, ctx),
        op_tokens=op_tokens,
        machine_tokens=machine_tokens,
        agv_tokens=agv_tokens,
        task_tokens=task_tokens,
        graph_structure=extract_graph_structure(payload),
        delta=extract_delta_features(payload, ctx),
        aggregation_features=extract_aggregation_features(ctx),
        truncation={
            "op_tokens": op_truncated,
            "machine_tokens": machine_truncated,
            "agv_tokens": agv_truncated,
            "task_tokens": task_truncated,
        },
        source_schema_version=observation.schema_version,
    )
