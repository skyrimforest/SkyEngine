"""StructuredStateExporter: RootObservation V2 (P1b).

Consumes read-only environment/runtime snapshots and produces the six
model-input domains defined in REPRESENTATION_V2_P1_DESIGN.md:

    global_context / production_graph / transport_graph /
    agv_mapf / mapf_interaction / control_context / temporal_context

Forbidden domains (replay RNG, wall-clock telemetry, future labels) are
never emitted; the firewall is asserted on every export.

The exporter accepts both live snapshots (entities are dataclass objects)
and frozen root artifacts (entities are mappings); field access goes
through one adapter. Input snapshots are never mutated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from experiment.skycausal.solver_recipe import canonical_hash

STRUCTURED_STATE_SCHEMA_VERSION = "skycausal.structured-state.v2"

# Firewalled substrings: any output key containing one of these is a
# contract violation (source snapshots legitimately carry them).
_FORBIDDEN_KEY_SUBSTRINGS = (
    "random_state",
    "rng_state",
    "random_generator",
    "action_sampler",
    "wall_time",
    "perf_counter",
    "solver_runtime_ms",
    "query_time_seconds",
    "exogenous",
    "tape",
)

RUNTIME_DOMAINS = ("mapf_interaction", "temporal_context")


@dataclass(frozen=True)
class ExportBudget:
    max_bytes: int = 2_000_000


@dataclass(frozen=True)
class RootObservation:
    payload: Mapping[str, Any]

    @property
    def schema_version(self) -> str:
        return str(self.payload["schema_version"])

    def canonical_json(self) -> str:
        import json

        return json.dumps(
            self.payload, sort_keys=True, ensure_ascii=True,
            separators=(",", ":"), allow_nan=False,
        )

    def semantic_hash(self) -> str:
        return canonical_hash(dict(self.payload))

    def availability(self) -> dict[str, bool]:
        """Runtime-domain content flags (True iff the domain holds data)."""
        availability = {}
        for name in RUNTIME_DOMAINS:
            domain = self.payload[name]
            if name == "mapf_interaction":
                availability[name] = any(
                    bool(domain[key]) for key in domain
                )
            else:
                availability[name] = any(
                    bool(value)
                    for value in domain.values()
                )
        return availability

    def domain_of(self, dotted_key: str) -> str:
        return dotted_key.split(".", 1)[0]


def _field(entity: Any, name: str, default: Any = None) -> Any:
    if isinstance(entity, Mapping):
        return entity.get(name, default)
    return getattr(entity, name, default)


def _lookup(mapping: Any, key: int | str) -> Any:
    """Mapping lookup tolerant of int/str key drift across snapshot ages."""
    if not isinstance(mapping, Mapping):
        return None
    if key in mapping:
        return mapping[key]
    for candidate in (str(key), int(key) if str(key).lstrip("-").isdigit() else key):
        try:
            if candidate in mapping:
                return mapping[candidate]
        except TypeError:
            continue
    return None


def _num(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result


def _opt_num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _ij(value: Any) -> list[int]:
    """JSON-safe [x, y] from tuple/list/ndarray."""
    if value is None:
        return []
    return [int(value[0]), int(value[1])]


def _assert_firewall(payload: Any, path: str = "") -> None:
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_str = str(key)
            lowered = key_str.lower()
            for pattern in _FORBIDDEN_KEY_SUBSTRINGS:
                if pattern in lowered:
                    raise ValueError(
                        "StructuredStateExporter firewall violation at "
                        f"{path}.{key_str}: forbidden key pattern "
                        f"{pattern!r}."
                    )
            _assert_firewall(value, f"{path}.{key_str}")
    elif isinstance(payload, (list, tuple)):
        for index, item in enumerate(payload):
            _assert_firewall(item, f"{path}[{index}]")


def _operation_node(op: Any) -> dict[str, Any]:
    return {
        "identity": {
            "job_id": int(_field(op, "job_id")),
            "op_id": int(_field(op, "op_id")),
        },
        "status": _field(op, "status"),
        "duration_state": {
            "proc_time": _opt_num(_field(op, "proc_time")),
            "nominal_proc_time": _opt_num(
                _field(op, "nominal_proc_time")
            ),
            "sampled_proc_time": _opt_num(
                _field(op, "sampled_proc_time")
            ),
        },
        "known_uncertainty": {
            "processing_time_config": _field(
                op, "processing_time_config"
            ),
            "processing_time_distribution": _field(
                op, "processing_time_distribution"
            ),
        },
        "metadata": {
            "release": _opt_num(_field(op, "release")),
            "due": _opt_num(_field(op, "due")),
            "priority": (
                int(_field(op, "priority"))
                if _field(op, "priority") is not None
                else None
            ),
        },
        "assignment": {
            "assigned_machine": _field(op, "assigned_machine"),
            "assigned_robot": _field(op, "assigned_robot"),
            "assigned_node": _field(op, "assigned_node"),
        },
        "temporal_state": {
            "created_at": _opt_num(_field(op, "created_at")),
            "arrive_machine_at": _opt_num(
                _field(op, "arrive_machine_at")
            ),
            "start_process_at": _opt_num(
                _field(op, "start_process_at")
            ),
            "finish_process_at": _opt_num(
                _field(op, "finish_process_at")
            ),
        },
        "execution_state": {
            "wait_for_machine_time": _opt_num(
                _field(op, "wait_for_machine_time")
            ),
            "remaining_proc_time": _opt_num(
                _field(op, "remaining_proc_time")
            ),
            "accumulated_process_time": _opt_num(
                _field(op, "accumulated_process_time")
            ),
            "preemption_count": (
                int(_field(op, "preemption_count") or 0)
            ),
        },
    }


def _machine_node(machine: Any) -> dict[str, Any]:
    history_ops = _field(machine, "history_ops") or []
    return {
        "identity": {
            "id": int(_field(machine, "id")),
            "location": _ij(_field(machine, "location", ())),
        },
        "availability": {
            "status": _field(machine, "status"),
            "repair_remaining": (
                int(_field(machine, "repair_remaining") or 0)
            ),
            "down_reason": _field(machine, "down_reason"),
        },
        "control_state": {
            "suspended_ops": [
                {
                    "job_id": int(_field(item, "job_id")),
                    "op_id": int(_field(item, "op_id")),
                }
                for item in (_field(machine, "suspended_ops") or [])
            ],
            "urgent_reservations": sorted(
                [list(map(int, item)) for item in
                 (_field(machine, "urgent_reservations") or [])]
            ),
        },
        "queue_len": len(_field(machine, "input_queue") or []),
        "current_op": (
            None
            if _field(machine, "current_op") is None
            else {
                "job_id": int(
                    _field(_field(machine, "current_op"), "job_id")
                ),
                "op_id": int(
                    _field(_field(machine, "current_op"), "op_id")
                ),
            }
        ),
    }


def _production_graph(pogema: Mapping[str, Any]) -> dict[str, Any]:
    jobs = sorted(
        list(_field(pogema, "jobs") or []),
        key=lambda job: int(_field(job, "job_id")),
    )
    machines = sorted(
        list(_field(pogema, "machines") or []),
        key=lambda machine: int(_field(machine, "id")),
    )

    job_context = []
    operation_nodes = []
    precedence_edges = []
    compatibility_edges = []
    assignment_edges = []
    for job in jobs:
        job_id = int(_field(job, "job_id"))
        ops = sorted(
            list(_field(job, "ops") or []),
            key=lambda op: int(_field(op, "op_id")),
        )
        job_context.append(
            {
                "job_id": job_id,
                "name": _field(job, "name"),
                "release": _opt_num(_field(job, "release")),
                "due": _opt_num(_field(job, "due")),
                "priority": (
                    int(_field(job, "priority"))
                    if _field(job, "priority") is not None
                    else None
                ),
                "request_id": _field(job, "request_id"),
                "completion_time": _opt_num(
                    _field(job, "completion_time")
                ),
                "is_completed": bool(
                    ops
                    and all(
                        _field(op, "status") == "FINISHED" for op in ops
                    )
                ),
            }
        )
        for op in ops:
            node = _operation_node(op)
            operation_nodes.append(node)
            for machine_id, proc_time in (
                _field(op, "machine_options_with_time") or []
            ):
                compatibility_edges.append(
                    {
                        "job_id": node["identity"]["job_id"],
                        "op_id": node["identity"]["op_id"],
                        "machine_id": int(machine_id),
                        "proc_time": _num(proc_time),
                    }
                )
            if _field(op, "assigned_machine") is not None:
                assignment_edges.append(
                    {
                        "job_id": node["identity"]["job_id"],
                        "op_id": node["identity"]["op_id"],
                        "machine_id": int(_field(op, "assigned_machine")),
                    }
                )
        for earlier, later in zip(ops, ops[1:]):
            precedence_edges.append(
                {
                    "from": {
                        "job_id": job_id,
                        "op_id": int(_field(earlier, "op_id")),
                    },
                    "to": {
                        "job_id": job_id,
                        "op_id": int(_field(later, "op_id")),
                    },
                }
            )

    machine_nodes = [_machine_node(machine) for machine in machines]
    queue_edges = []
    for machine in machines:
        machine_id = int(_field(machine, "id"))
        for position, op in enumerate(
            _field(machine, "input_queue") or []
        ):
            queue_edges.append(
                {
                    "machine_id": machine_id,
                    "job_id": int(_field(op, "job_id")),
                    "op_id": int(_field(op, "op_id")),
                    "position": position,
                }
            )
    remaining_busy = {
        str(int(machine_id)): _num(value)
        for machine_id, value in sorted(
            (_field(pogema, "machine_process_time") or {}).items(),
            key=lambda pair: int(pair[0]),
        )
    }

    return {
        "job_context": job_context,
        "operation_nodes": operation_nodes,
        "machine_nodes": machine_nodes,
        "edges": {
            "precedence": precedence_edges,
            "compatibility": compatibility_edges,
            "assignment": assignment_edges,
            "machine_queue": queue_edges,
        },
        "machine_remaining_busy": remaining_busy,
    }


def _transfer_task_node(task: Any, queue_state: str) -> dict[str, Any]:
    return {
        "queue_state": queue_state,
        "identity": {
            "task_id": _field(task, "task_id"),
            "job_id": _field(task, "job_id"),
            "op_id": _field(task, "op_id"),
        },
        "spatial": {
            "source": _ij(_field(task, "source")),
            "destination": _ij(_field(task, "destination")),
            "candidate_machines": (
                _field(task, "candidate_machines")
                if not isinstance(
                    _field(task, "candidate_machines"), (list, tuple)
                )
                else [
                    (
                        _ij(item)
                        if isinstance(item, (list, tuple))
                        else item
                    )
                    for item in _field(task, "candidate_machines")
                ]
            ),
            "current_goal": _ij(_field(task, "current_goal")),
        },
        "temporal_state": {
            "create_time": _opt_num(_field(task, "create_time")),
            "assign_time": _opt_num(_field(task, "assign_time")),
            "pickup_time": _opt_num(_field(task, "pickup_time")),
            "finish_time": _opt_num(_field(task, "finish_time")),
            "ready_time": _opt_num(_field(task, "ready_time")),
        },
        "priority_state": {
            "priority": _field(task, "priority"),
            "request_id": _field(task, "request_id"),
        },
        "assignment": {
            "assigned_agent_id": _field(task, "assigned_agent_id"),
            "assigned_from": _ij(_field(task, "assigned_from")),
            "pickup_at": _ij(_field(task, "pickup_at")),
            "is_loaded": bool(_field(task, "is_loaded")),
        },
    }


def _transport_graph(pogema: Mapping[str, Any]) -> dict[str, Any]:
    task_nodes = []
    task_agv_edges = []
    for queue_state in (
        "pending",
        "buffered",
        "to_assign",
        "active",
    ):
        source_key = {
            "pending": "pending_transfers",
            "buffered": "buffered_tasks",
            "to_assign": "transfers_to_assign",
            "active": "active_transfers",
        }[queue_state]
        tasks = list(_field(pogema, source_key) or [])
        tasks.sort(
            key=lambda task: str(_field(task, "task_id")),
        )
        for task in tasks:
            task_nodes.append(_transfer_task_node(task, queue_state))
            agent_id = _field(task, "assigned_agent_id")
            if agent_id is not None:
                task_agv_edges.append(
                    {
                        "task_id": _field(task, "task_id"),
                        "agv_id": int(agent_id),
                    }
                )
    finished = _field(pogema, "agv_finished_tasks") or {}
    finished_counts = {
        str(int(agv_id)): int(len(items) if isinstance(items, (list, tuple)) else items)
        for agv_id, items in sorted(
            finished.items(), key=lambda pair: int(pair[0])
        )
    } if isinstance(finished, Mapping) else {}
    return {
        "transfer_task_nodes": task_nodes,
        "task_agv_edges": task_agv_edges,
        "agv_finished_task_counts": finished_counts,
    }


def _agv_mapf(pogema: Mapping[str, Any]) -> dict[str, Any]:
    grid = _field(pogema, "grid_state") or {}
    positions = list(grid.get("positions_xy") or [])
    finishes = list(grid.get("finishes_xy") or [])
    is_active = grid.get("is_active")
    if isinstance(is_active, Mapping):
        active_flags = [
            bool(is_active[key])
            for key in sorted(is_active, key=lambda item: int(item))
        ]
    else:
        active_flags = [bool(item) for item in (is_active or [])]
    was_on_goal = [bool(item) for item in (grid.get("was_on_goal") or [])]

    agv_status = _field(pogema, "agv_status") or {}
    repair = _field(pogema, "agv_repair_remaining") or {}
    down_reason = _field(pogema, "agv_down_reason") or {}
    stats = _field(pogema, "agv_stats") or {}
    current_task = _field(pogema, "agv_current_task") or {}

    agv_nodes = []
    for index in range(len(positions)):
        agv_nodes.append(
            {
                "agv_id": index,
                "current_vertex": _ij(positions[index]),
                "observation_goal": (
                    _ij(finishes[index])
                    if index < len(finishes)
                    else []
                ),
                "is_active": (
                    active_flags[index]
                    if index < len(active_flags)
                    else True
                ),
                "was_on_goal": (
                    was_on_goal[index]
                    if index < len(was_on_goal)
                    else None
                ),
                "availability": {
                    "status": _lookup(agv_status, index),
                    "repair_remaining": (
                        int(_lookup(repair, index) or 0)
                        if isinstance(repair, Mapping)
                        else None
                    ),
                    "down_reason": _lookup(down_reason, index),
                },
                "history": _lookup(stats, index),
                "current_task_id": _lookup(current_task, index),
            }
        )
    obstacles = grid.get("obstacles")
    if obstacles is None:
        obstacle_rows = []
    else:
        obstacle_rows = [
            [int(bool(cell)) for cell in row] for row in obstacles
        ]
    return {
        "agv_nodes": agv_nodes,
        "map_graph": {
            "obstacle_grid": obstacle_rows,
            "active_exception_obstacles": [
                _ij(item)
                for item in (
                    _field(pogema, "active_exception_obstacles") or []
                )
            ],
        },
    }


def _mapf_interaction(runtime_snapshot: Any) -> dict[str, Any]:
    """Runtime-only domain: current MAPF plan context, empty at t=0."""
    if runtime_snapshot is None:
        return {"paths": {}, "assigned_goals": {}, "counters": {}}
    mapf_state = _field(runtime_snapshot, "mapf_state") or {}
    solver_state = (
        mapf_state.get("solver_state")
        if isinstance(mapf_state, Mapping)
           and isinstance(mapf_state.get("solver_state"), Mapping)
        else mapf_state
    )
    paths = _field(solver_state, "_paths") or {}
    serialized_paths = {}
    if isinstance(paths, Mapping):
        for key in sorted(paths, key=str):
            path = paths[key]
            serialized_paths[str(key)] = (
                [_ij(point) for point in path]
                if isinstance(path, (list, tuple))
                else None
            )
    counters = {}
    for counter_name in (
        "query_count",
        "failure_count",
        "plan_count",
        "last_plan_length",
        "steps_since_replan",
        "fallback_count",
        "planning_failure_count",
        "no_path_count",
    ):
        value = _field(solver_state, counter_name)
        if value is not None:
            counters[counter_name] = int(value)
    return {
        "paths": serialized_paths,
        "assigned_goals": {
            str(key): _ij(value)
            for key, value in sorted(
                (_field(solver_state, "_assigned_goals") or {}).items(),
                key=lambda pair: str(pair[0]),
            )
        }
        if isinstance(
            _field(solver_state, "_assigned_goals"), Mapping
        )
        else {},
        "counters": counters,
    }


def _control_context(runtime_snapshot: Any) -> dict[str, Any]:
    if runtime_snapshot is None:
        return {"current_solver": {}, "fjsp_runtime": {}}
    fjsp_state = _field(runtime_snapshot, "fjsp_state") or {}
    solver_state = (
        fjsp_state.get("solver_state")
        if isinstance(fjsp_state, Mapping)
           and isinstance(fjsp_state.get("solver_state"), Mapping)
        else fjsp_state
    )
    fjsp_projection = {}
    for key in (
        "initialized",
        "time_stamp",
        "task_idx",
        "fixed_plan",
        "transfer_requests",
        "plan_revision_ledger",
    ):
        value = _field(solver_state, key)
        if isinstance(value, (list, tuple, Mapping)):
            fjsp_projection[key] = len(value)
        else:
            fjsp_projection[key] = value
    return {
        "current_solver": {
            "recipe_id": _field(runtime_snapshot, "recipe_id"),
            "recipe_hash": _field(runtime_snapshot, "recipe_hash"),
        },
        "fjsp_runtime": fjsp_projection,
    }


def _temporal_context(
    pogema: Mapping[str, Any], env_snapshot: Mapping[str, Any]
) -> dict[str, Any]:
    machines = sorted(
        list(_field(pogema, "machines") or []),
        key=lambda machine: int(_field(machine, "id")),
    )
    machine_history = []
    for machine in machines:
        history_ops = _field(machine, "history_ops") or []
        machine_history.append(
            {
                "machine_id": int(_field(machine, "id")),
                "total_work_time": int(
                    _field(machine, "total_work_time") or 0
                ),
                "processed_ops_count": int(
                    _field(machine, "processed_ops_count") or 0
                ),
                "history_ops_count": len(history_ops),
            }
        )
    metrics_hub = env_snapshot.get("metrics_hub") or {}
    metrics_projection = {
        "step": _field(metrics_hub, "step"),
        "ideal_makespan": _field(metrics_hub, "ideal_makespan"),
        "has_prev_positions": bool(
            _field(metrics_hub, "prev_positions")
        ),
        "history_len": (
            len(_field(metrics_hub, "history"))
            if isinstance(_field(metrics_hub, "history"), (list, tuple))
            else 0
        ),
    }
    return {
        "machine_history": machine_history,
        "metrics_history": metrics_projection,
    }


def export_root_observation(
    env_snapshot: Mapping[str, Any],
    runtime_snapshot: Any = None,
    *,
    budget: ExportBudget | None = None,
) -> RootObservation:
    budget = budget or ExportBudget()
    pogema = env_snapshot.get("pogema_env") or {}
    if not isinstance(pogema, Mapping):
        raise TypeError(
            "env_snapshot.pogema_env must be a mapping; pass a snapshot "
            "dict (env.export_snapshot()), not the live env object."
        )
    payload = {
        "schema_version": STRUCTURED_STATE_SCHEMA_VERSION,
        "global_context": {
            "timestamp_sim": int(
                env_snapshot.get("env_timeline") or 0
            ),
            "current_event_state": {
                "last_events": list(
                    _field(pogema, "last_events") or []
                ),
                "event_metrics": dict(
                    _field(pogema, "event_metrics") or {}
                ),
            },
        },
        "production_graph": _production_graph(pogema),
        "transport_graph": _transport_graph(pogema),
        "agv_mapf": _agv_mapf(pogema),
        "mapf_interaction": _mapf_interaction(runtime_snapshot),
        "control_context": _control_context(runtime_snapshot),
        "temporal_context": _temporal_context(pogema, env_snapshot),
    }
    _assert_firewall(payload)
    observation = RootObservation(payload=payload)
    size = len(observation.canonical_json().encode("utf-8"))
    if size > budget.max_bytes:
        raise ValueError(
            "RootObservation exceeds export budget: "
            f"{size} bytes > {budget.max_bytes} bytes."
        )
    return observation
