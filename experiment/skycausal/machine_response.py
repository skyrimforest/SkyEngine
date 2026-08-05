"""Machine-breakdown-specific response actions.

The actions in this module are primitive treatments. Selection policies such
as a wait-versus-reassign cost threshold are intentionally kept separate.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy

from experiment.skycausal.decision_backend import (
    DecisionBackend,
    DecisionBudget,
    SolverPortfolio,
)
from experiment.skycausal.event_response import (
    ActionEligibility,
    EventResponseController,
    EventResponseRegistry,
    ResponseActionSpec,
)
from experiment.skycausal.event_decision import EventDecisionController
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    OnlineFJSPGatewayError,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_activation import (
    PlanRevisionActivator,
    invalidate_route_solver,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    build_residual_problem,
    operation_key,
)


MACHINE_BREAKDOWN = "machine_breakdown"
WAIT_FOR_REPAIR = "wait_for_repair"
HOLD_UNPICKED_AT_SOURCE = "hold_unpicked_material_at_source"
SINGLE_OPERATION_REASSIGNMENT = "single_operation_reassignment"
PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT = (
    "physical_cost_single_operation_reassignment"
)
PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT = (
    "physical_cost_operation_machine_reassignment"
)
GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT = (
    "global_makespan_operation_machine_reassignment"
)
AFFECTED_JOB_PARTIAL_RESCHEDULING = "affected_job_partial_rescheduling"


def _penv(env):
    candidate = getattr(env, "pogema_env", env)
    return getattr(candidate, "unwrapped", candidate)


def _observation(env) -> dict:
    if not hasattr(env, "observe"):
        raise RuntimeError("event response requires an observable environment")
    return env.observe()


def _failed_machine(penv, event: dict):
    machine_id = event.get("machine_id")
    if isinstance(machine_id, bool):
        return None
    try:
        machine_id = int(machine_id)
    except (TypeError, ValueError):
        return None
    return next(
        (
            machine
            for machine in getattr(penv, "machines", [])
            if int(machine.id) == machine_id
        ),
        None,
    )


def _task_key(task) -> str:
    return operation_key(task.job_id, task.op_id)


def _task_references(penv, job_solver) -> dict[int, dict]:
    references: dict[int, dict] = {}

    def add(task, collection: str, agent_id: int | None = None):
        if task is None:
            return
        record = references.setdefault(
            id(task),
            {
                "task": task,
                "collections": set(),
                "agent_ids": set(),
            },
        )
        record["collections"].add(collection)
        if agent_id is not None:
            record["agent_ids"].add(int(agent_id))

    for attribute in (
        "pending_transfers",
        "buffered_tasks",
        "transfers_to_assign",
        "active_transfers",
    ):
        for task in getattr(penv, attribute, []) or []:
            add(task, attribute)
    for agent_id, task in enumerate(
        getattr(penv, "agv_current_task", []) or []
    ):
        add(task, "agv_current_task", agent_id)
    for task in getattr(job_solver, "transfer_requests", []) or []:
        add(task, "job_solver.transfer_requests")
    return references


def _logical_task_references(penv, job_solver) -> list[dict]:
    grouped = {}
    environment_collections = {
        "agv_current_task",
        "active_transfers",
        "transfers_to_assign",
        "buffered_tasks",
        "pending_transfers",
    }
    for record in _task_references(penv, job_solver).values():
        task = record["task"]
        key = (int(task.task_id), _task_key(task))
        logical = grouped.setdefault(
            key,
            {
                "task_id": int(task.task_id),
                "operation": _task_key(task),
                "tasks": [],
                "collections": set(),
                "agent_ids": set(),
            },
        )
        logical["tasks"].append(task)
        logical["collections"].update(record["collections"])
        logical["agent_ids"].update(record["agent_ids"])
        if (
            record["collections"] & environment_collections
            and "task" not in logical
        ):
            logical["task"] = task
    for logical in grouped.values():
        logical.setdefault("task", logical["tasks"][0])
    return sorted(
        grouped.values(),
        key=lambda item: (item["operation"], item["task_id"]),
    )


def _task_targets_machine(task, machine) -> bool:
    destination = getattr(task, "destination", None)
    if destination is not None:
        destination = tuple(destination)
        if destination in {
            tuple(machine.location),
            (int(machine.id), 0),
        }:
            return True
    candidates = {
        int(value)
        for value in (getattr(task, "candidate_machines", []) or [])
    }
    return candidates == {int(machine.id)}


def _operation_lookup(penv) -> dict[str, object]:
    return {
        operation_key(job.job_id, operation.op_id): operation
        for job in getattr(penv, "jobs", [])
        for operation in job.ops
    }


def _physical_state(machine, references: list[dict]) -> dict:
    target_records = [
        record
        for record in references
        if _task_targets_machine(record["task"], machine)
    ]
    return {
        "machine_id": int(machine.id),
        "machine_status": str(machine.status),
        "repair_remaining": float(machine.repair_remaining),
        "processing_operation": (
            _task_key(machine.current_op)
            if machine.current_op is not None
            else None
        ),
        "machine_queue_operations": [
            _task_key(operation)
            for operation in getattr(machine, "input_queue", [])
        ],
        "target_transport_count": len(target_records),
        "unpicked_target_transport_count": sum(
            not record["task"].is_loaded for record in target_records
        ),
        "loaded_target_transport_count": sum(
            record["task"].is_loaded for record in target_records
        ),
    }


def _base_eligibility(env, coordinator, event: dict):
    penv = _penv(env)
    machine = _failed_machine(penv, event)
    if machine is None:
        return None, None, ActionEligibility.denied(
            "unknown_failed_machine"
        )
    if str(getattr(machine, "status", "OK")) == "OK":
        return penv, machine, ActionEligibility.denied(
            "machine_not_failed",
            machine_id=int(machine.id),
        )
    job_solver = getattr(coordinator, "job_solver", None)
    if job_solver is None:
        return penv, machine, ActionEligibility.denied(
            "missing_job_solver",
            machine_id=int(machine.id),
        )
    return penv, machine, None


def _wait_eligibility(env, coordinator, event: dict) -> ActionEligibility:
    penv, machine, denied = _base_eligibility(env, coordinator, event)
    if denied is not None:
        return denied
    references = _logical_task_references(penv, coordinator.job_solver)
    return ActionEligibility.allowed(
        physical_state=_physical_state(machine, references)
    )


def _wait_handler(_env, _coordinator, event, _eligibility) -> dict:
    del _env, _coordinator, _eligibility
    return {
        "status": "applied",
        "actions": [
            {
                "type": WAIT_FOR_REPAIR,
                "machine_id": int(event["machine_id"]),
            }
        ],
    }


def _hold_candidates(penv, machine, job_solver) -> list[dict]:
    release_at = float(penv.env_timeline) + float(machine.repair_remaining)
    candidates = []
    for record in _logical_task_references(penv, job_solver):
        task = record["task"]
        if not _task_targets_machine(task, machine):
            continue
        if task.is_loaded or float(getattr(task, "finish_time", -1)) >= 0:
            continue
        if float(getattr(task, "ready_time", 0.0)) >= release_at:
            continue
        candidates.append(
            {
                **record,
            }
        )
    return sorted(
        candidates,
        key=lambda item: (item["operation"], item["task_id"]),
    )


def _hold_eligibility(env, coordinator, event: dict) -> ActionEligibility:
    penv, machine, denied = _base_eligibility(env, coordinator, event)
    if denied is not None:
        return denied
    job_solver = coordinator.job_solver
    if not hasattr(job_solver, "transfer_requests"):
        return ActionEligibility.denied(
            "job_solver_has_no_replayable_transfer_queue"
        )
    references = _logical_task_references(penv, job_solver)
    candidates = _hold_candidates(penv, machine, job_solver)
    if not candidates:
        return ActionEligibility.denied(
            "no_unpicked_transport_before_repair",
            physical_state=_physical_state(machine, references),
            release_at=(
                float(penv.env_timeline)
                + float(machine.repair_remaining)
            ),
        )
    return ActionEligibility.allowed(
        scope=[item["operation"] for item in candidates],
        task_ids=[item["task_id"] for item in candidates],
        release_at=(
            float(penv.env_timeline) + float(machine.repair_remaining)
        ),
        physical_state=_physical_state(machine, references),
    )


def _remove_tasks_by_id(collection, identifiers: set[int]) -> list:
    return [
        task
        for task in (collection or [])
        if id(task) not in identifiers
    ]


def _hold_handler(env, coordinator, event, eligibility) -> dict:
    snapshot = (
        env.get_state(coordinator=coordinator)
        if hasattr(env, "get_state") and hasattr(env, "set_state")
        else None
    )
    try:
        return _apply_source_hold(
            env,
            coordinator,
            event,
            eligibility,
        )
    except Exception:
        if snapshot is not None:
            env.set_state(snapshot, coordinator=coordinator)
        raise


def _apply_source_hold(env, coordinator, event, eligibility) -> dict:
    penv = _penv(env)
    job_solver = coordinator.job_solver
    machine = _failed_machine(penv, event)
    task_ids = {
        int(value) for value in eligibility.details["task_ids"]
    }
    references = _logical_task_references(penv, job_solver)
    selected_records = [
        record
        for record in references
        if int(record["task_id"]) in task_ids
    ]
    if len(selected_records) != len(task_ids):
        raise RuntimeError("held transports changed after eligibility check")

    selected = [record["task"] for record in selected_records]
    selected_copies = [
        task
        for record in selected_records
        for task in record["tasks"]
    ]
    identifier_set = {id(task) for task in selected_copies}
    released_agents = []
    for attribute in (
        "pending_transfers",
        "buffered_tasks",
        "transfers_to_assign",
        "active_transfers",
    ):
        setattr(
            penv,
            attribute,
            _remove_tasks_by_id(
                getattr(penv, attribute, []),
                identifier_set,
            ),
        )
    for agent_id, task in enumerate(list(penv.agv_current_task)):
        if task is None or id(task) not in identifier_set:
            continue
        if task.is_loaded:
            raise RuntimeError("source hold cannot release loaded material")
        penv.agv_current_task[agent_id] = None
        position = tuple(penv.grid.positions_xy[agent_id])
        penv.grid.finishes_xy[agent_id] = position
        released_agents.append(agent_id)

    job_solver.transfer_requests = _remove_tasks_by_id(
        job_solver.transfer_requests,
        identifier_set,
    )
    release_at = float(eligibility.details["release_at"])
    for task in selected:
        task.ready_time = max(float(task.ready_time), release_at)
        task.assign_time = -1
        task.assigned_from = None
        task.assigned_agent_id = None
        job_solver.transfer_requests.append(task)
    job_solver.transfer_requests.sort(
        key=lambda task: (
            float(task.ready_time),
            int(task.job_id),
            int(task.op_id),
            int(task.task_id),
        )
    )
    affected = {
        (int(task.job_id), int(task.op_id)) for task in selected
    }
    for item in penv.machines:
        item.urgent_reservations.difference_update(affected)
    invalidate_route_solver(getattr(coordinator, "route_solver", None))

    return {
        "status": "applied",
        "actions": [
            {
                "type": HOLD_UNPICKED_AT_SOURCE,
                "machine_id": int(machine.id),
                "held_task_ids": sorted(task_ids),
                "held_operations": sorted(
                    _task_key(task) for task in selected
                ),
                "release_at": release_at,
                "released_agent_ids": sorted(released_agents),
            }
        ],
        "held_transport_count": len(selected),
        "released_agent_ids": sorted(released_agents),
        "route_cache_invalidated": True,
    }


def _source_coordinate(penv, task) -> tuple[int, int] | None:
    source = getattr(task, "source", None)
    if source is None:
        return None
    source = tuple(int(value) for value in source)
    if len(source) != 2:
        return None
    if source == (-1, 0):
        if not hasattr(penv, "_raw_material_depot"):
            return None
        return tuple(penv._raw_material_depot(int(task.job_id)))
    if (
        source[1] == 0
        and 0 <= source[0] < len(getattr(penv, "machines", []))
    ):
        return tuple(penv.machines[source[0]].location)
    return source


def _bfs_distances(
    obstacles,
    start: tuple[int, int],
    extra_free=(),
) -> dict:
    if start is None:
        return {}
    extra_free = {
        tuple(int(value) for value in cell)
        for cell in extra_free
    }
    height, width = obstacles.shape
    if not (0 <= start[0] < height and 0 <= start[1] < width):
        return {}
    if obstacles[start[0], start[1]] and start not in extra_free:
        return {}
    distances = {start: 0}
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = row + d_row, col + d_col
            if (
                0 <= nxt[0] < height
                and 0 <= nxt[1] < width
                and (
                    not obstacles[nxt[0], nxt[1]]
                    or nxt in extra_free
                )
                and nxt not in distances
            ):
                distances[nxt] = distances[(row, col)] + 1
                queue.append(nxt)
    return distances


def _processing_time(operation, machine_id: int) -> float:
    for candidate_id, duration in (
        operation.machine_options_with_time or []
    ):
        if int(candidate_id) == int(machine_id):
            return float(duration)
    return float(operation.proc_time)


def _machine_alternatives(operation) -> list[tuple[int, float]]:
    configured = list(operation.machine_options_with_time or [])
    if configured:
        return [
            (int(machine_id), float(duration))
            for machine_id, duration in configured
        ]
    return [
        (int(machine_id), float(operation.proc_time))
        for machine_id in (operation.machine_options or [])
    ]


def _machine_available_at(penv, machine) -> float:
    now = float(penv.env_timeline)
    ready = now + max(0.0, float(machine.repair_remaining))
    current = machine.current_op
    if current is not None:
        elapsed = float(penv.machine_process_time.get(machine.id, 0.0))
        remaining = (
            float(current.remaining_proc_time)
            if current.remaining_proc_time is not None
            else max(0.0, float(current.proc_time) - elapsed)
        )
        ready += remaining
    for operation in getattr(machine, "input_queue", []):
        ready += _processing_time(operation, machine.id)
    for operation in getattr(machine, "suspended_ops", []):
        ready += (
            float(operation.remaining_proc_time)
            if operation.remaining_proc_time is not None
            else _processing_time(operation, machine.id)
        )
    return ready


def _route_distance(
    penv,
    start: tuple[int, int] | None,
    goal: tuple[int, int] | None,
) -> int | None:
    if start is None or goal is None:
        return None
    start = tuple(int(value) for value in start)
    goal = tuple(int(value) for value in goal)
    return _bfs_distances(
        penv.grid.obstacles,
        start,
        extra_free=(start, goal),
    ).get(goal)


def _route_path(
    penv,
    start: tuple[int, int] | None,
    goal: tuple[int, int] | None,
) -> list[tuple[int, int]] | None:
    if start is None or goal is None:
        return None
    start = tuple(int(value) for value in start)
    goal = tuple(int(value) for value in goal)
    obstacles = penv.grid.obstacles
    height, width = obstacles.shape
    if not (
        0 <= start[0] < height
        and 0 <= start[1] < width
        and 0 <= goal[0] < height
        and 0 <= goal[1] < width
    ):
        return None
    extra_free = {start, goal}
    parents = {start: None}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = parents[current]
            return list(reversed(path))
        row, col = current
        for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = row + d_row, col + d_col
            if (
                0 <= nxt[0] < height
                and 0 <= nxt[1] < width
                and (
                    not obstacles[nxt[0], nxt[1]]
                    or nxt in extra_free
                )
                and nxt not in parents
            ):
                parents[nxt] = current
                queue.append(nxt)
    return None


def _heatmap_value(matrix, cell: tuple[int, int]) -> float:
    if matrix is None:
        return 0.0
    # MAPF metrics store positions_xy=(x, y) at heatmap[y, x].
    row, col = int(cell[1]), int(cell[0])
    height, width = matrix.shape
    if not (0 <= row < height and 0 <= col < width):
        return 0.0
    return float(matrix[row, col])


def _route_profile(
    penv,
    start: tuple[int, int] | None,
    goal: tuple[int, int] | None,
    excluded_agent_id: int | None = None,
) -> dict | None:
    path = _route_path(penv, start, goal)
    if path is None:
        return None
    distance = max(0, len(path) - 1)
    heatmaps = getattr(penv, "_mapf_heatmaps", None)
    occupancy = (
        heatmaps.get("occupancy")
        if isinstance(heatmaps, dict)
        else None
    )
    transit = (
        heatmaps.get("transit")
        if isinstance(heatmaps, dict)
        else None
    )
    elapsed = max(1.0, float(penv.env_timeline))
    sampled_cells = path[1:] if len(path) > 1 else path
    occupancy_rates = [
        _heatmap_value(occupancy, cell) / elapsed
        for cell in sampled_cells
    ]
    transit_rates = [
        _heatmap_value(transit, cell) / elapsed
        for cell in sampled_cells
    ]
    mean_occupancy_rate = (
        sum(occupancy_rates) / len(occupancy_rates)
        if occupancy_rates
        else 0.0
    )
    mean_transit_rate = (
        sum(transit_rates) / len(transit_rates)
        if transit_rates
        else 0.0
    )
    path_cells = set(path)
    on_route = 0
    near_route = 0
    for agent_id, position in enumerate(penv.grid.positions_xy):
        if (
            excluded_agent_id is not None
            and int(agent_id) == int(excluded_agent_id)
        ):
            continue
        position = tuple(int(value) for value in position)
        if position in path_cells:
            on_route += 1
        elif any(
            abs(position[0] - cell[0])
            + abs(position[1] - cell[1])
            == 1
            for cell in path
        ):
            near_route += 1
    historical_delay = float(distance) * (
        mean_occupancy_rate + mean_transit_rate
    )
    current_conflict_delay = float(on_route if distance > 0 else 0)
    return {
        "distance": int(distance),
        "path_cell_count": len(path),
        "mean_occupancy_rate": float(mean_occupancy_rate),
        "mean_transit_rate": float(mean_transit_rate),
        "max_occupancy_rate": float(
            max(occupancy_rates, default=0.0)
        ),
        "current_agents_on_route": int(on_route),
        "current_agents_near_route": int(near_route),
        "historical_congestion_delay": float(historical_delay),
        "current_conflict_delay": current_conflict_delay,
        "estimated_duration": float(
            distance + historical_delay + current_conflict_delay
        ),
    }


def _destination_coordinate(penv, task) -> tuple[int, int] | None:
    destination = getattr(task, "destination", None)
    if destination is None:
        return None
    destination = tuple(int(value) for value in destination)
    if (
        destination[1] == 0
        and 0 <= destination[0] < len(getattr(penv, "machines", []))
    ):
        return tuple(penv.machines[destination[0]].location)
    return destination


def _earliest_pickup_estimate(
    penv,
    source: tuple[int, int],
    ready_time: float,
    selected_operation: str,
) -> dict | None:
    now = float(penv.env_timeline)
    estimates = []
    for agent in penv.get_agv_info():
        if str(getattr(agent, "status", "OK")) != "OK":
            continue
        position = tuple(int(value) for value in agent.pos)
        available_at = now
        available_position = position
        current = getattr(agent, "current_task", None)
        if current is not None:
            same_unpicked_task = (
                _task_key(current) == selected_operation
                and not current.is_loaded
            )
            if not same_unpicked_task:
                route_points = [position]
                if current.pickup_time < 0:
                    current_source = _source_coordinate(penv, current)
                    if current_source is None:
                        continue
                    route_points.append(current_source)
                current_destination = _destination_coordinate(penv, current)
                if current_destination is None:
                    continue
                route_points.append(current_destination)
                remaining_distance = 0
                reachable = True
                for start, goal in zip(
                    route_points,
                    route_points[1:],
                ):
                    distance = _route_distance(penv, start, goal)
                    if distance is None:
                        reachable = False
                        break
                    remaining_distance += int(distance)
                if not reachable:
                    continue
                available_at += float(remaining_distance)
                available_position = current_destination
        empty_distance = _route_distance(
            penv,
            available_position,
            source,
        )
        if empty_distance is None:
            continue
        pickup_at = max(
            float(ready_time),
            available_at + float(empty_distance),
        )
        estimates.append(
            {
                "agent_id": int(agent.id),
                "available_at": float(available_at),
                "available_position": list(available_position),
                "empty_distance": int(empty_distance),
                "estimated_pickup_at": float(pickup_at),
            }
        )
    if not estimates:
        return None
    return min(
        estimates,
        key=lambda item: (
            item["estimated_pickup_at"],
            item["empty_distance"],
            item["agent_id"],
        ),
    )


def _planned_workload_before(
    penv,
    machine_id: int,
    selected_operation: str,
    selected_planned_start: float,
    assignments: dict,
    planned_starts: dict,
    operations: dict,
) -> dict:
    machine = penv.machines[int(machine_id)]
    physically_committed = set()
    if machine.current_op is not None:
        physically_committed.add(_task_key(machine.current_op))
    physically_committed.update(
        _task_key(operation)
        for operation in getattr(machine, "input_queue", [])
    )
    physically_committed.update(
        _task_key(operation)
        for operation in getattr(machine, "suspended_ops", [])
    )
    included = []
    workload = 0.0
    for key, assigned_machine in assignments.items():
        if key == selected_operation:
            continue
        if int(assigned_machine) != int(machine_id):
            continue
        if key in physically_committed:
            continue
        if float(planned_starts.get(key, float("inf"))) > float(
            selected_planned_start
        ):
            continue
        operation = operations.get(key)
        if operation is None or str(operation.status) != "PENDING":
            continue
        duration = _processing_time(operation, machine_id)
        workload += float(duration)
        included.append(key)
    return {
        "operation_count": len(included),
        "operations": sorted(included),
        "processing_time": float(workload),
    }


def _machine_future_commitments(
    penv,
    machine_id: int,
    selected_operation: str,
    selected_planned_start: float,
    assignments: dict,
    planned_starts: dict,
    planned_finishes: dict,
    operations: dict,
) -> dict:
    machine = penv.machines[int(machine_id)]
    physically_committed = set()
    if machine.current_op is not None:
        physically_committed.add(_task_key(machine.current_op))
    physically_committed.update(
        _task_key(operation)
        for operation in getattr(machine, "input_queue", [])
    )
    physically_committed.update(
        _task_key(operation)
        for operation in getattr(machine, "suspended_ops", [])
    )
    before = []
    after = []
    missing_schedule = []
    for key, assigned_machine in assignments.items():
        if key == selected_operation:
            continue
        if int(assigned_machine) != int(machine_id):
            continue
        if key in physically_committed:
            continue
        operation = operations.get(key)
        if operation is None or str(operation.status) != "PENDING":
            continue
        if key not in planned_starts:
            missing_schedule.append(key)
            continue
        planned_start = float(planned_starts[key])
        duration = _processing_time(operation, machine_id)
        entry = {
            "operation": key,
            "planned_start": planned_start,
            "planned_finish": float(
                planned_finishes.get(key, planned_start + duration)
            ),
            "processing_time": float(duration),
        }
        if planned_start <= float(selected_planned_start):
            before.append(entry)
        else:
            after.append(entry)
    sort_key = lambda item: (
        item["planned_start"],
        item["operation"],
    )
    before.sort(key=sort_key)
    after.sort(key=sort_key)
    return {
        "before_target": {
            "operation_count": len(before),
            "processing_time": float(
                sum(item["processing_time"] for item in before)
            ),
            "operations": before,
        },
        "after_target": {
            "operation_count": len(after),
            "processing_time": float(
                sum(item["processing_time"] for item in after)
            ),
            "operations": after,
        },
        "total_operation_count": len(before) + len(after),
        "total_processing_time": float(
            sum(item["processing_time"] for item in before + after)
        ),
        "missing_schedule_operations": sorted(missing_schedule),
    }


def _machine_commitment_projection(
    commitments: list[dict],
    available_at: float,
) -> dict:
    cursor = float(available_at)
    rows = []
    for commitment in commitments:
        projected_start = max(
            float(commitment["planned_start"]),
            cursor,
        )
        projected_finish = (
            projected_start + float(commitment["processing_time"])
        )
        completion_delay = max(
            0.0,
            projected_finish - float(commitment["planned_finish"]),
        )
        rows.append(
            {
                "operation": commitment["operation"],
                "planned_start": float(commitment["planned_start"]),
                "planned_finish": float(commitment["planned_finish"]),
                "projected_start": float(projected_start),
                "projected_finish": float(projected_finish),
                "completion_delay": float(completion_delay),
            }
        )
        cursor = projected_finish
    return {
        "operation_count": len(rows),
        "projected_operations": rows,
        "projected_finish": float(cursor),
        "total_completion_delay": float(
            sum(row["completion_delay"] for row in rows)
        ),
        "max_completion_delay": float(
            max(
                (row["completion_delay"] for row in rows),
                default=0.0,
            )
        ),
    }


def _project_job_tail(
    penv,
    selected_operation: str,
    selected_machine_id: int,
    selected_completion: float,
    assignments: dict,
    planned_starts: dict,
    planned_finishes: dict,
    operations: dict,
) -> dict:
    job_id, selected_op_id = (
        int(value) for value in selected_operation.split(":", 1)
    )
    previous_machine_id = int(selected_machine_id)
    previous_completion = float(selected_completion)
    rows = []
    successor_keys = sorted(
        (
            key
            for key in operations
            if int(key.split(":", 1)[0]) == job_id
            and int(key.split(":", 1)[1]) > selected_op_id
        ),
        key=lambda key: int(key.split(":", 1)[1]),
    )
    for key in successor_keys:
        operation = operations[key]
        if str(operation.status) == "FINISHED":
            continue
        if key not in assignments or key not in planned_starts:
            return {
                "available": False,
                "reason": "successor_schedule_unavailable",
                "operation": key,
            }
        machine_id = int(assignments[key])
        route = _route_profile(
            penv,
            tuple(penv.machines[previous_machine_id].location),
            tuple(penv.machines[machine_id].location),
        )
        if route is None:
            return {
                "available": False,
                "reason": "successor_route_unavailable",
                "operation": key,
            }
        planned_start = float(planned_starts[key])
        duration = _processing_time(operation, machine_id)
        planned_finish = float(
            planned_finishes.get(key, planned_start + duration)
        )
        estimated_arrival = (
            previous_completion + float(route["estimated_duration"])
        )
        estimated_start = max(
            planned_start,
            estimated_arrival,
            _machine_available_at(penv, penv.machines[machine_id]),
        )
        estimated_completion = estimated_start + duration
        rows.append(
            {
                "operation": key,
                "machine_id": machine_id,
                "route": route,
                "planned_start": planned_start,
                "planned_finish": planned_finish,
                "estimated_arrival": float(estimated_arrival),
                "estimated_start": float(estimated_start),
                "estimated_completion": float(estimated_completion),
                "completion_delay": float(
                    max(0.0, estimated_completion - planned_finish)
                ),
            }
        )
        previous_machine_id = machine_id
        previous_completion = estimated_completion
    return {
        "available": True,
        "successor_count": len(rows),
        "successors": rows,
        "estimated_job_completion": float(previous_completion),
        "total_successor_completion_delay": float(
            sum(row["completion_delay"] for row in rows)
        ),
        "max_successor_completion_delay": float(
            max(
                (row["completion_delay"] for row in rows),
                default=0.0,
            )
        ),
    }


def _remaining_system_scale(
    assignments: dict,
    operations: dict,
) -> dict:
    remaining = []
    total_processing_time = 0.0
    for key, operation in operations.items():
        if str(operation.status) == "FINISHED":
            continue
        machine_id = assignments.get(key)
        if machine_id is None:
            alternatives = _machine_alternatives(operation)
            duration = min(
                (candidate[1] for candidate in alternatives),
                default=float(operation.proc_time),
            )
        else:
            duration = _processing_time(operation, int(machine_id))
        remaining.append(key)
        total_processing_time += float(duration)
    return {
        "remaining_operation_count": len(remaining),
        "remaining_processing_time": float(total_processing_time),
        "remaining_job_count": len(
            {
                int(key.split(":", 1)[0])
                for key in remaining
            }
        ),
    }


def _diagnostic_estimate_v2(
    penv,
    task,
    operation,
    selected_operation: str,
    failed_machine,
    alternative_machine,
    alternative_processing_time: float,
    planned_start: float,
    assignments: dict,
    planned_starts: dict,
    operations: dict,
) -> dict:
    source = _source_coordinate(penv, task)
    pickup = _earliest_pickup_estimate(
        penv,
        source,
        float(task.ready_time),
        selected_operation,
    )
    failed_destination = tuple(failed_machine.location)
    alternative_destination = tuple(alternative_machine.location)
    failed_loaded_distance = _route_distance(
        penv,
        source,
        failed_destination,
    )
    alternative_loaded_distance = _route_distance(
        penv,
        source,
        alternative_destination,
    )
    if (
        pickup is None
        or failed_loaded_distance is None
        or alternative_loaded_distance is None
    ):
        return {
            "estimator_version": "v2_diagnostic",
            "available": False,
            "reason": "transport_estimate_unavailable",
        }
    wait_arrival = (
        float(pickup["estimated_pickup_at"])
        + float(failed_loaded_distance)
    )
    reassignment_arrival = (
        float(pickup["estimated_pickup_at"])
        + float(alternative_loaded_distance)
    )
    workload = _planned_workload_before(
        penv,
        int(alternative_machine.id),
        selected_operation,
        planned_start,
        assignments,
        planned_starts,
        operations,
    )
    wait_machine_available = _machine_available_at(
        penv,
        failed_machine,
    )
    reassignment_machine_available = (
        _machine_available_at(penv, alternative_machine)
        + float(workload["processing_time"])
    )
    wait_start = max(
        wait_arrival,
        wait_machine_available,
        float(planned_start),
    )
    reassignment_start = max(
        reassignment_arrival,
        reassignment_machine_available,
    )
    wait_completion = wait_start + _processing_time(
        operation,
        failed_machine.id,
    )
    reassignment_completion = (
        reassignment_start + float(alternative_processing_time)
    )
    job_id, op_id = (
        int(value) for value in selected_operation.split(":", 1)
    )
    successor_key = operation_key(job_id, op_id + 1)
    successor_planned_start = planned_starts.get(successor_key)
    if successor_planned_start is None:
        wait_impact = wait_completion
        reassignment_impact = reassignment_completion
    else:
        wait_impact = max(
            0.0,
            wait_completion - float(successor_planned_start),
        )
        reassignment_impact = max(
            0.0,
            reassignment_completion - float(successor_planned_start),
        )
    return {
        "estimator_version": "v2_diagnostic",
        "available": True,
        "selected_agent": pickup,
        "wait": {
            "loaded_distance": int(failed_loaded_distance),
            "estimated_arrival": float(wait_arrival),
            "machine_available_at": float(wait_machine_available),
            "estimated_start": float(wait_start),
            "estimated_completion": float(wait_completion),
            "slack_adjusted_impact": float(wait_impact),
        },
        "reassignment": {
            "loaded_distance": int(alternative_loaded_distance),
            "estimated_arrival": float(reassignment_arrival),
            "machine_available_at": float(
                reassignment_machine_available
            ),
            "planned_workload_before": workload,
            "estimated_start": float(reassignment_start),
            "estimated_completion": float(reassignment_completion),
            "slack_adjusted_impact": float(reassignment_impact),
        },
        "successor_planned_start": (
            float(successor_planned_start)
            if successor_planned_start is not None
            else None
        ),
        "estimated_reassignment_advantage": float(
            wait_impact - reassignment_impact
        ),
    }


def _diagnostic_estimate_v3(
    penv,
    task,
    operation,
    selected_operation: str,
    failed_machine,
    alternative_machine,
    alternative_processing_time: float,
    planned_start: float,
    assignments: dict,
    planned_starts: dict,
    planned_finishes: dict,
    operations: dict,
) -> dict:
    source = _source_coordinate(penv, task)
    pickup = _earliest_pickup_estimate(
        penv,
        source,
        float(task.ready_time),
        selected_operation,
    )
    if pickup is None:
        return {
            "estimator_version": "v3_physical_cost",
            "available": False,
            "reason": "pickup_estimate_unavailable",
        }
    agent_id = int(pickup["agent_id"])
    empty_route = _route_profile(
        penv,
        tuple(pickup["available_position"]),
        source,
        excluded_agent_id=agent_id,
    )
    wait_route = _route_profile(
        penv,
        source,
        tuple(failed_machine.location),
        excluded_agent_id=agent_id,
    )
    reassignment_route = _route_profile(
        penv,
        source,
        tuple(alternative_machine.location),
        excluded_agent_id=agent_id,
    )
    if (
        empty_route is None
        or wait_route is None
        or reassignment_route is None
    ):
        return {
            "estimator_version": "v3_physical_cost",
            "available": False,
            "reason": "congestion_route_estimate_unavailable",
        }

    pickup_at = max(
        float(task.ready_time),
        float(pickup["available_at"])
        + float(empty_route["estimated_duration"]),
    )
    wait_arrival = pickup_at + float(wait_route["estimated_duration"])
    reassignment_arrival = (
        pickup_at + float(reassignment_route["estimated_duration"])
    )

    failed_commitments = _machine_future_commitments(
        penv,
        int(failed_machine.id),
        selected_operation,
        planned_start,
        assignments,
        planned_starts,
        planned_finishes,
        operations,
    )
    alternative_commitments = _machine_future_commitments(
        penv,
        int(alternative_machine.id),
        selected_operation,
        planned_start,
        assignments,
        planned_starts,
        planned_finishes,
        operations,
    )
    if (
        failed_commitments["missing_schedule_operations"]
        or alternative_commitments["missing_schedule_operations"]
    ):
        return {
            "estimator_version": "v3_physical_cost",
            "available": False,
            "reason": "future_commitment_schedule_unavailable",
            "failed_machine_missing": failed_commitments[
                "missing_schedule_operations"
            ],
            "alternative_machine_missing": alternative_commitments[
                "missing_schedule_operations"
            ],
        }

    failed_base_available = (
        _machine_available_at(penv, failed_machine)
        + float(
            failed_commitments["before_target"]["processing_time"]
        )
    )
    alternative_base_available = (
        _machine_available_at(penv, alternative_machine)
        + float(
            alternative_commitments["before_target"]["processing_time"]
        )
    )
    wait_start = max(
        wait_arrival,
        failed_base_available,
        float(planned_start),
    )
    reassignment_start = max(
        reassignment_arrival,
        alternative_base_available,
    )
    wait_completion = wait_start + _processing_time(
        operation,
        failed_machine.id,
    )
    reassignment_completion = (
        reassignment_start + float(alternative_processing_time)
    )

    wait_job = _project_job_tail(
        penv,
        selected_operation,
        int(failed_machine.id),
        wait_completion,
        assignments,
        planned_starts,
        planned_finishes,
        operations,
    )
    reassignment_job = _project_job_tail(
        penv,
        selected_operation,
        int(alternative_machine.id),
        reassignment_completion,
        assignments,
        planned_starts,
        planned_finishes,
        operations,
    )
    if not wait_job["available"] or not reassignment_job["available"]:
        return {
            "estimator_version": "v3_physical_cost",
            "available": False,
            "reason": "job_tail_projection_unavailable",
            "wait": wait_job,
            "reassignment": reassignment_job,
        }

    failed_after = failed_commitments["after_target"]["operations"]
    alternative_after = alternative_commitments["after_target"][
        "operations"
    ]
    failed_wait_projection = _machine_commitment_projection(
        failed_after,
        wait_completion,
    )
    failed_reassignment_projection = _machine_commitment_projection(
        failed_after,
        failed_base_available,
    )
    alternative_wait_projection = _machine_commitment_projection(
        alternative_after,
        alternative_base_available,
    )
    alternative_reassignment_projection = (
        _machine_commitment_projection(
            alternative_after,
            reassignment_completion,
        )
    )

    wait_job_completion = float(
        wait_job["estimated_job_completion"]
    )
    reassignment_job_completion = float(
        reassignment_job["estimated_job_completion"]
    )
    failed_externality_advantage = (
        float(failed_wait_projection["max_completion_delay"])
        - float(
            failed_reassignment_projection["max_completion_delay"]
        )
    )
    alternative_externality_cost = (
        float(
            alternative_reassignment_projection[
                "max_completion_delay"
            ]
        )
        - float(
            alternative_wait_projection["max_completion_delay"]
        )
    )
    job_completion_advantage = (
        wait_job_completion - reassignment_job_completion
    )
    estimated_advantage = (
        job_completion_advantage
        + failed_externality_advantage
        - alternative_externality_cost
    )
    wait_transport_duration = (
        float(empty_route["estimated_duration"])
        + float(wait_route["estimated_duration"])
    )
    reassignment_transport_duration = (
        float(empty_route["estimated_duration"])
        + float(reassignment_route["estimated_duration"])
    )
    return {
        "estimator_version": "v3_physical_cost",
        "available": True,
        "selected_agent": {
            **pickup,
            "estimated_pickup_at_with_congestion": float(pickup_at),
        },
        "routes": {
            "empty_to_source": empty_route,
            "wait_loaded": wait_route,
            "reassignment_loaded": reassignment_route,
            "wait_transport_duration": wait_transport_duration,
            "reassignment_transport_duration": (
                reassignment_transport_duration
            ),
            "transport_duration_delta": float(
                reassignment_transport_duration
                - wait_transport_duration
            ),
        },
        "wait": {
            "estimated_arrival": float(wait_arrival),
            "machine_available_at": float(failed_base_available),
            "estimated_start": float(wait_start),
            "estimated_completion": float(wait_completion),
            "job_tail": wait_job,
            "future_commitment_projection": (
                failed_wait_projection
            ),
        },
        "reassignment": {
            "estimated_arrival": float(reassignment_arrival),
            "machine_available_at": float(
                alternative_base_available
            ),
            "estimated_start": float(reassignment_start),
            "estimated_completion": float(reassignment_completion),
            "job_tail": reassignment_job,
            "future_commitment_projection": (
                alternative_reassignment_projection
            ),
        },
        "machine_commitments": {
            "failed_machine": failed_commitments,
            "alternative_machine": alternative_commitments,
            "failed_machine_without_selected_operation": (
                failed_reassignment_projection
            ),
            "alternative_machine_without_selected_operation": (
                alternative_wait_projection
            ),
        },
        "plan_change": {
            "machine_assignment_change_count": 1,
            "transport_rebuild_count": 1,
            "estimated_temporal_penalty": 0.0,
            "temporal_effect_already_in_routes": True,
        },
        "system_scale": _remaining_system_scale(assignments, operations),
        "components": {
            "job_completion_advantage": float(
                job_completion_advantage
            ),
            "failed_machine_externality_advantage": float(
                failed_externality_advantage
            ),
            "alternative_machine_externality_cost": float(
                alternative_externality_cost
            ),
            "estimated_reassignment_advantage": float(
                estimated_advantage
            ),
        },
        "estimated_reassignment_advantage": float(
            estimated_advantage
        ),
    }


def _project_global_schedule(
    penv,
    selected_operation: str,
    selected_machine_id: int,
    selected_processing_time: float,
    selected_release: float,
    selected_start_hint: float,
    assignments: dict,
    planned_starts: dict,
    planned_finishes: dict,
    operation_order: dict,
    operations: dict,
) -> dict:
    branch_assignments = {
        key: int(machine_id)
        for key, machine_id in assignments.items()
    }
    branch_assignments[selected_operation] = int(selected_machine_id)
    physically_committed = set()
    for machine in penv.machines:
        if machine.current_op is not None:
            physically_committed.add(_task_key(machine.current_op))
        physically_committed.update(
            _task_key(operation)
            for operation in getattr(machine, "input_queue", [])
        )
        physically_committed.update(
            _task_key(operation)
            for operation in getattr(machine, "suspended_ops", [])
        )
    nodes = {
        key
        for key, operation in operations.items()
        if str(operation.status) == "PENDING"
        and key not in physically_committed
        and key in branch_assignments
        and key in planned_starts
    }
    if selected_operation not in nodes:
        return {
            "available": False,
            "reason": "selected_operation_not_projectable",
        }

    durations = {}
    releases = {}
    order_hints = {}
    for key in nodes:
        machine_id = branch_assignments[key]
        durations[key] = (
            float(selected_processing_time)
            if key == selected_operation
            else _processing_time(operations[key], machine_id)
        )
        if key == selected_operation:
            releases[key] = float(selected_release)
            order_hints[key] = float(selected_start_hint)
        else:
            releases[key] = float(planned_starts[key])
            order_hints[key] = float(planned_starts[key])

    predecessors = {key: [] for key in nodes}
    successors = {key: [] for key in nodes}

    def add_edge(source: str, destination: str, lag: float) -> None:
        edge = (source, float(lag))
        if edge in predecessors[destination]:
            return
        predecessors[destination].append(edge)
        successors[source].append(destination)

    by_machine = {}
    for key in nodes:
        by_machine.setdefault(branch_assignments[key], []).append(key)
    for machine_id, keys in by_machine.items():
        authoritative = [
            key
            for key in operation_order.get(str(machine_id), [])
            if key in nodes and branch_assignments[key] == machine_id
        ]
        missing = sorted(
            (key for key in keys if key not in authoritative),
            key=lambda key: (
                order_hints[key],
                key,
            ),
        )
        for key in missing:
            insertion = next(
                (
                    index
                    for index, existing in enumerate(authoritative)
                    if order_hints[key] < order_hints[existing]
                ),
                len(authoritative),
            )
            authoritative.insert(insertion, key)
        keys = authoritative
        for source, destination in zip(keys, keys[1:]):
            add_edge(source, destination, 0.0)

    route_cache = {}
    for key in sorted(nodes):
        job_id, op_id = (int(value) for value in key.split(":", 1))
        predecessor_key = operation_key(job_id, op_id - 1)
        if predecessor_key not in nodes:
            continue
        from_machine = branch_assignments[predecessor_key]
        to_machine = branch_assignments[key]
        route_key = (from_machine, to_machine)
        if route_key not in route_cache:
            if from_machine == to_machine:
                route_cache[route_key] = 0.0
            else:
                profile = _route_profile(
                    penv,
                    tuple(penv.machines[from_machine].location),
                    tuple(penv.machines[to_machine].location),
                )
                if profile is None:
                    return {
                        "available": False,
                        "reason": "job_precedence_route_unavailable",
                        "operation": key,
                    }
                route_cache[route_key] = float(
                    profile["estimated_duration"]
                )
        add_edge(
            predecessor_key,
            key,
            route_cache[route_key],
        )

    indegree = {
        key: len(predecessors[key]) for key in nodes
    }
    ready = sorted(
        (key for key in nodes if indegree[key] == 0),
        key=lambda key: (order_hints[key], key),
    )
    starts = {}
    completions = {}
    while ready:
        key = ready.pop(0)
        machine_id = branch_assignments[key]
        estimated_start = max(
            releases[key],
            _machine_available_at(penv, penv.machines[machine_id]),
        )
        for predecessor, lag in predecessors[key]:
            estimated_start = max(
                estimated_start,
                completions[predecessor] + lag,
            )
        starts[key] = float(estimated_start)
        completions[key] = float(
            estimated_start + durations[key]
        )
        for destination in successors[key]:
            indegree[destination] -= 1
            if indegree[destination] == 0:
                ready.append(destination)
                ready.sort(
                    key=lambda item: (order_hints[item], item)
                )
    if len(completions) != len(nodes):
        return {
            "available": False,
            "reason": "projected_schedule_cycle",
            "cyclic_operations": sorted(
                key for key in nodes if key not in completions
            ),
        }

    planned_job_completions = {}
    for key, planned_finish in planned_finishes.items():
        job_id = int(key.split(":", 1)[0])
        planned_job_completions[job_id] = max(
            planned_job_completions.get(job_id, 0.0),
            float(planned_finish),
        )
    projected_job_completions = dict(planned_job_completions)
    for key, completion in completions.items():
        job_id = int(key.split(":", 1)[0])
        projected_job_completions[job_id] = max(
            projected_job_completions.get(job_id, 0.0),
            float(completion),
        )
    planned_global_makespan = max(
        planned_job_completions.values(),
        default=float(penv.env_timeline),
    )
    projected_global_makespan = max(
        projected_job_completions.values(),
        default=float(penv.env_timeline),
    )
    selected_job_id = int(selected_operation.split(":", 1)[0])
    other_job_planned_max = max(
        (
            completion
            for job_id, completion in planned_job_completions.items()
            if job_id != selected_job_id
        ),
        default=float(penv.env_timeline),
    )
    operation_rows = [
        {
            "operation": key,
            "machine_id": int(branch_assignments[key]),
            "planned_start": float(planned_starts[key]),
            "planned_finish": float(
                planned_finishes.get(
                    key,
                    planned_starts[key] + durations[key],
                )
            ),
            "projected_start": starts[key],
            "projected_finish": completions[key],
            "completion_delay": max(
                0.0,
                completions[key]
                - float(
                    planned_finishes.get(
                        key,
                        planned_starts[key] + durations[key],
                    )
                ),
            ),
        }
        for key in sorted(
            nodes,
            key=lambda item: (starts[item], item),
        )
    ]
    return {
        "available": True,
        "planned_global_makespan": float(planned_global_makespan),
        "projected_global_makespan": float(
            projected_global_makespan
        ),
        "projected_global_delay": float(
            max(0.0, projected_global_makespan - planned_global_makespan)
        ),
        "planned_job_completions": {
            str(key): float(value)
            for key, value in sorted(planned_job_completions.items())
        },
        "projected_job_completions": {
            str(key): float(value)
            for key, value in sorted(projected_job_completions.items())
        },
        "selected_job_id": selected_job_id,
        "selected_job_planned_completion": float(
            planned_job_completions.get(
                selected_job_id,
                planned_global_makespan,
            )
        ),
        "selected_job_planned_slack": float(
            planned_global_makespan
            - planned_job_completions.get(
                selected_job_id,
                planned_global_makespan,
            )
        ),
        "other_job_planned_max": float(other_job_planned_max),
        "projected_operation_count": len(operation_rows),
        "operations": operation_rows,
    }


def _diagnostic_global_makespan(
    penv,
    operation,
    selected_operation: str,
    failed_machine,
    alternative_machine,
    alternative_processing_time: float,
    assignments: dict,
    planned_starts: dict,
    planned_finishes: dict,
    operation_order: dict,
    operations: dict,
    diagnostic_v3: dict,
) -> dict:
    if not diagnostic_v3.get("available"):
        return {
            "estimator_version": "global_makespan_projection",
            "available": False,
            "reason": "v3_physical_cost_unavailable",
        }
    wait = _project_global_schedule(
        penv,
        selected_operation,
        int(failed_machine.id),
        _processing_time(operation, int(failed_machine.id)),
        float(diagnostic_v3["wait"]["estimated_arrival"]),
        float(diagnostic_v3["wait"]["estimated_start"]),
        assignments,
        planned_starts,
        planned_finishes,
        operation_order,
        operations,
    )
    reassignment = _project_global_schedule(
        penv,
        selected_operation,
        int(alternative_machine.id),
        float(alternative_processing_time),
        float(diagnostic_v3["reassignment"]["estimated_arrival"]),
        float(diagnostic_v3["reassignment"]["estimated_start"]),
        assignments,
        planned_starts,
        planned_finishes,
        operation_order,
        operations,
    )
    if not wait.get("available") or not reassignment.get("available"):
        return {
            "estimator_version": "global_makespan_projection",
            "available": False,
            "reason": "global_schedule_projection_unavailable",
            "wait": wait,
            "reassignment": reassignment,
        }
    advantage = (
        float(wait["projected_global_makespan"])
        - float(reassignment["projected_global_makespan"])
    )
    return {
        "estimator_version": "global_makespan_projection",
        "available": True,
        "wait": wait,
        "reassignment": reassignment,
        "selected_job_planned_slack": float(
            wait["selected_job_planned_slack"]
        ),
        "other_job_planned_max": float(
            wait["other_job_planned_max"]
        ),
        "estimated_reassignment_advantage": float(advantage),
    }


def _single_reassignment_candidates(
    env,
    coordinator,
    event: dict,
) -> tuple[list[dict], dict]:
    penv = _penv(env)
    machine = _failed_machine(penv, event)
    job_solver = coordinator.job_solver
    observation = _observation(env)
    job_solver.set_context(observation["task_observation"])
    problem = build_residual_problem(
        observation["job_observation"],
        observation["task_observation"],
    )
    reschedulable = set(problem.reschedulable_operations)
    schedule = job_solver.get_schedule_audit()
    assignments = schedule.get("machine_assignments", {})
    planned_starts = schedule.get("planned_start_times", {})
    planned_finishes = schedule.get("planned_finish_times", {})
    operation_order = schedule.get("operation_order", {})
    operations = _operation_lookup(penv)
    references = _logical_task_references(penv, job_solver)
    by_operation: dict[str, list[dict]] = {}
    for record in references:
        by_operation.setdefault(_task_key(record["task"]), []).append(record)

    candidates = []
    for key in sorted(reschedulable):
        if assignments.get(key) is None:
            continue
        if int(assignments[key]) != int(machine.id):
            continue
        operation = operations.get(key)
        task_records = by_operation.get(key, [])
        if operation is None or len(task_records) != 1:
            continue
        task = task_records[0]["task"]
        if task.is_loaded:
            continue
        source = _source_coordinate(penv, task)
        alternatives = []
        for machine_id, duration in _machine_alternatives(operation):
            machine_id = int(machine_id)
            if machine_id == int(machine.id):
                continue
            alternative = penv.machines[machine_id]
            if str(alternative.status) != "OK":
                continue
            destination = tuple(alternative.location)
            distance = _bfs_distances(
                penv.grid.obstacles,
                source,
                extra_free=(source, destination),
            ).get(destination)
            if distance is None:
                continue
            start_time = max(
                _machine_available_at(penv, alternative),
                float(penv.env_timeline)
                + float(distance),
                float(task.ready_time) + float(distance),
            )
            expected_end = start_time + float(duration)
            alternatives.append(
                {
                    "machine_id": machine_id,
                    "processing_time": float(duration),
                    "loaded_distance": int(distance),
                    "estimated_start": float(start_time),
                    "estimated_completion": float(expected_end),
                }
            )
        if not alternatives:
            continue
        alternatives.sort(
            key=lambda item: (
                item["estimated_completion"],
                item["loaded_distance"],
                item["processing_time"],
                item["machine_id"],
            )
        )
        failed_destination = tuple(machine.location)
        failed_distance = _bfs_distances(
            penv.grid.obstacles,
            source,
            extra_free=(source, failed_destination),
        ).get(failed_destination, 0)
        wait_start = max(
            _machine_available_at(penv, machine),
            float(task.ready_time) + float(failed_distance),
        )
        wait_completion = wait_start + _processing_time(
            operation,
            machine.id,
        )
        evaluated_alternatives = []
        for alternative_estimate in alternatives:
            alternative_machine = penv.machines[
                int(alternative_estimate["machine_id"])
            ]
            diagnostic_v2 = _diagnostic_estimate_v2(
                penv,
                task,
                operation,
                key,
                machine,
                alternative_machine,
                float(alternative_estimate["processing_time"]),
                float(planned_starts.get(key, float("inf"))),
                assignments,
                planned_starts,
                operations,
            )
            diagnostic_v3 = _diagnostic_estimate_v3(
                penv,
                task,
                operation,
                key,
                machine,
                alternative_machine,
                float(alternative_estimate["processing_time"]),
                float(planned_starts.get(key, float("inf"))),
                assignments,
                planned_starts,
                planned_finishes,
                operations,
            )
            diagnostic_global = _diagnostic_global_makespan(
                penv,
                operation,
                key,
                machine,
                alternative_machine,
                float(alternative_estimate["processing_time"]),
                assignments,
                planned_starts,
                planned_finishes,
                operation_order,
                operations,
                diagnostic_v3,
            )
            evaluated_alternatives.append(
                {
                    **alternative_estimate,
                    "diagnostic_estimate_v2": diagnostic_v2,
                    "diagnostic_estimate_v3": diagnostic_v3,
                    "diagnostic_global_makespan": diagnostic_global,
                }
            )
        v1_selected = evaluated_alternatives[0]
        available_v3 = [
            alternative
            for alternative in evaluated_alternatives
            if alternative["diagnostic_estimate_v3"].get("available")
        ]
        v3_selected = (
            min(
                available_v3,
                key=lambda item: (
                    -float(
                        item["diagnostic_estimate_v3"][
                            "estimated_reassignment_advantage"
                        ]
                    ),
                    item["estimated_completion"],
                    item["loaded_distance"],
                    item["processing_time"],
                    item["machine_id"],
                ),
            )
            if available_v3
            else None
        )
        available_global = [
            alternative
            for alternative in evaluated_alternatives
            if alternative["diagnostic_global_makespan"].get(
                "available"
            )
        ]
        global_selected = (
            min(
                available_global,
                key=lambda item: (
                    -float(
                        item["diagnostic_global_makespan"][
                            "estimated_reassignment_advantage"
                        ]
                    ),
                    item["estimated_completion"],
                    item["loaded_distance"],
                    item["processing_time"],
                    item["machine_id"],
                ),
            )
            if available_global
            else None
        )

        def selection_variant(selected, strategy):
            if selected is None:
                return None
            if strategy == "v3_physical_cost":
                estimated_advantage = float(
                    selected["diagnostic_estimate_v3"][
                        "estimated_reassignment_advantage"
                    ]
                )
            elif strategy == "global_makespan_cost":
                estimated_advantage = float(
                    selected["diagnostic_global_makespan"][
                        "estimated_reassignment_advantage"
                    ]
                )
            else:
                estimated_advantage = float(
                    wait_completion - selected["estimated_completion"]
                )
            return {
                "to_machine": int(selected["machine_id"]),
                "processing_time": float(selected["processing_time"]),
                "estimated_start": float(selected["estimated_start"]),
                "estimated_completion": float(
                    selected["estimated_completion"]
                ),
                "estimated_reassignment_advantage": (
                    estimated_advantage
                ),
                "diagnostic_estimate_v2": deepcopy(
                    selected["diagnostic_estimate_v2"]
                ),
                "diagnostic_estimate_v3": deepcopy(
                    selected["diagnostic_estimate_v3"]
                ),
                "diagnostic_global_makespan": deepcopy(
                    selected["diagnostic_global_makespan"]
                ),
            }

        candidates.append(
            {
                "operation": key,
                "task_id": int(task.task_id),
                "source": (
                    list(task.source)
                    if task.source is not None
                    else None
                ),
                "from_machine": int(machine.id),
                "ready_time": float(task.ready_time),
                "estimated_wait_completion": float(wait_completion),
                "alternative_estimates": alternatives,
                "candidate_machine_estimates": evaluated_alternatives,
                "v1_selected_machine_id": int(
                    v1_selected["machine_id"]
                ),
                "v3_selected_machine_id": (
                    int(v3_selected["machine_id"])
                    if v3_selected is not None
                    else None
                ),
                "v1_v3_machine_disagreement": (
                    v3_selected is not None
                    and int(v1_selected["machine_id"])
                    != int(v3_selected["machine_id"])
                ),
                "global_selected_machine_id": (
                    int(global_selected["machine_id"])
                    if global_selected is not None
                    else None
                ),
                "v3_global_machine_disagreement": (
                    v3_selected is not None
                    and global_selected is not None
                    and int(v3_selected["machine_id"])
                    != int(global_selected["machine_id"])
                ),
                "_selection_variants": {
                    "v1_local_completion": selection_variant(
                        v1_selected,
                        "v1_local_completion",
                    ),
                    "v3_physical_cost": selection_variant(
                        v3_selected,
                        "v3_physical_cost",
                    ),
                    "global_makespan_cost": selection_variant(
                        global_selected,
                        "global_makespan_cost",
                    ),
                },
                "planned_start": float(
                    planned_starts.get(key, float("inf"))
                ),
            }
        )
    candidates.sort(
        key=lambda item: (
            item["planned_start"],
            item["operation"],
        )
    )
    return candidates, {
        "problem": problem,
        "observation": observation,
        "physical_state": _physical_state(machine, references),
    }


def _materialize_reassignment_candidate(
    candidate: dict,
    selection_strategy: str,
) -> dict | None:
    selected = deepcopy(candidate)
    variants = selected.pop("_selection_variants")
    variant = variants.get(selection_strategy)
    if variant is None:
        return None
    selected.update(variant)
    selected["selection_strategy"] = selection_strategy
    return selected


def _select_reassignment_candidate(
    candidates: list[dict],
    selection_strategy: str,
) -> dict | None:
    if not candidates:
        return None
    v3_candidate_pairs = []
    for candidate in candidates:
        materialized = _materialize_reassignment_candidate(
            candidate,
            "v3_physical_cost",
        )
        if materialized is not None:
            v3_candidate_pairs.append((candidate, materialized))
    v3_by_operation = [
        pair[1] for pair in v3_candidate_pairs
    ]
    global_pair = (
        min(
            v3_by_operation,
            key=lambda item: (
                -float(item["estimated_reassignment_advantage"]),
                float(item["planned_start"]),
                item["operation"],
                int(item["to_machine"]),
            ),
        )
        if v3_by_operation
        else None
    )
    global_candidate_pairs = []
    for candidate in candidates:
        materialized = _materialize_reassignment_candidate(
            candidate,
            "global_makespan_cost",
        )
        if materialized is not None:
            global_candidate_pairs.append((candidate, materialized))
    global_by_operation = [
        pair[1] for pair in global_candidate_pairs
    ]
    global_makespan_pair = (
        min(
            global_by_operation,
            key=lambda item: (
                -float(item["estimated_reassignment_advantage"]),
                float(item["planned_start"]),
                item["operation"],
                int(item["to_machine"]),
            ),
        )
        if global_by_operation
        else None
    )
    if selection_strategy == "v1_local_completion":
        selected = _materialize_reassignment_candidate(
            candidates[0],
            "v1_local_completion",
        )
    elif selection_strategy == "v3_physical_cost":
        selected = _materialize_reassignment_candidate(
            candidates[0],
            "v3_physical_cost",
        )
    elif selection_strategy == "v3_operation_machine_pair":
        selected = deepcopy(global_pair)
    elif selection_strategy == "global_operation_machine_pair":
        selected = deepcopy(global_makespan_pair)
    else:
        raise ValueError(
            f"unknown reassignment selection strategy: "
            f"{selection_strategy}"
        )
    if selected is None:
        return None
    selected["selection_strategy"] = selection_strategy
    selected["eligible_operation_count"] = len(candidates)
    selected["eligible_operation_machine_pair_count"] = sum(
        len(candidate["candidate_machine_estimates"])
        for candidate in candidates
    )
    selected["v1_selected_operation"] = candidates[0]["operation"]
    selected["pair_selected_operation"] = (
        global_pair["operation"] if global_pair is not None else None
    )
    selected["pair_selected_machine_id"] = (
        int(global_pair["to_machine"])
        if global_pair is not None
        else None
    )
    selected["v1_pair_operation_disagreement"] = (
        global_pair is not None
        and candidates[0]["operation"] != global_pair["operation"]
    )
    selected["global_pair_selected_operation"] = (
        global_makespan_pair["operation"]
        if global_makespan_pair is not None
        else None
    )
    selected["global_pair_selected_machine_id"] = (
        int(global_makespan_pair["to_machine"])
        if global_makespan_pair is not None
        else None
    )
    selected["v3_global_pair_operation_disagreement"] = (
        global_pair is not None
        and global_makespan_pair is not None
        and global_pair["operation"]
        != global_makespan_pair["operation"]
    )
    selected["operation_machine_estimates"] = [
        {
            "operation": candidate["operation"],
            "planned_start": float(candidate["planned_start"]),
            "alternative_machine_count": len(
                candidate["candidate_machine_estimates"]
            ),
            "v3_selected_machine_id": int(item["to_machine"]),
            "estimated_reassignment_advantage": float(
                item["estimated_reassignment_advantage"]
            ),
        }
        for candidate, item in v3_candidate_pairs
    ]
    selected["global_operation_machine_estimates"] = [
        {
            "operation": candidate["operation"],
            "planned_start": float(candidate["planned_start"]),
            "alternative_machine_count": len(
                candidate["candidate_machine_estimates"]
            ),
            "global_selected_machine_id": int(item["to_machine"]),
            "estimated_reassignment_advantage": float(
                item["estimated_reassignment_advantage"]
            ),
            "selected_job_planned_slack": float(
                item["diagnostic_global_makespan"][
                    "selected_job_planned_slack"
                ]
            ),
        }
        for candidate, item in global_candidate_pairs
    ]
    return selected


def _single_reassignment_eligibility_for_strategy(
    env,
    coordinator,
    event: dict,
    selection_strategy: str,
) -> ActionEligibility:
    denied = _base_eligibility(env, coordinator, event)[2]
    if denied is not None:
        return denied
    job_solver = coordinator.job_solver
    required = (
        "set_context",
        "get_schedule_audit",
        "plan_revision_ledger",
        "_routing_task",
        "_merge_effective_schedule",
    )
    missing = [name for name in required if not hasattr(job_solver, name)]
    if missing:
        return ActionEligibility.denied(
            "job_solver_does_not_support_targeted_plan_revision",
            missing_capabilities=missing,
        )
    try:
        candidates, context = _single_reassignment_candidates(
            env,
            coordinator,
            event,
        )
    except Exception as exc:
        return ActionEligibility.denied(
            "single_reassignment_context_unavailable",
            error=str(exc),
        )
    if not candidates:
        return ActionEligibility.denied(
            "no_uncommitted_operation_with_healthy_alternative",
            physical_state=context["physical_state"],
        )
    selected = _select_reassignment_candidate(
        candidates,
        selection_strategy,
    )
    if selected is None:
        return ActionEligibility.denied(
            "no_alternative_with_available_physical_cost",
            physical_state=context["physical_state"],
        )
    return ActionEligibility.allowed(
        scope=[selected["operation"]],
        selected=selected,
        candidate_count=len(candidates),
        alternative_machine_count=len(
            selected["candidate_machine_estimates"]
        ),
        physical_state=context["physical_state"],
    )


def _single_reassignment_eligibility(
    env,
    coordinator,
    event: dict,
) -> ActionEligibility:
    return _single_reassignment_eligibility_for_strategy(
        env,
        coordinator,
        event,
        "v1_local_completion",
    )


def _physical_cost_single_reassignment_eligibility(
    env,
    coordinator,
    event: dict,
) -> ActionEligibility:
    return _single_reassignment_eligibility_for_strategy(
        env,
        coordinator,
        event,
        "v3_physical_cost",
    )


def _physical_cost_operation_machine_eligibility(
    env,
    coordinator,
    event: dict,
) -> ActionEligibility:
    return _single_reassignment_eligibility_for_strategy(
        env,
        coordinator,
        event,
        "v3_operation_machine_pair",
    )


def _global_makespan_operation_machine_eligibility(
    env,
    coordinator,
    event: dict,
) -> ActionEligibility:
    return _single_reassignment_eligibility_for_strategy(
        env,
        coordinator,
        event,
        "global_operation_machine_pair",
    )


def _single_reassignment_handler_for_action(
    env,
    coordinator,
    event,
    eligibility,
    response_action: str,
) -> dict:
    penv = _penv(env)
    job_solver = coordinator.job_solver
    selected = deepcopy(eligibility.details["selected"])
    key = selected["operation"]
    job_id, op_id = (int(value) for value in key.split(":"))
    observation = _observation(env)
    job_solver.set_context(observation["task_observation"])
    full_problem = build_residual_problem(
        observation["job_observation"],
        observation["task_observation"],
    )
    frozen = [
        operation
        for operation in full_problem.reschedulable_operations
        if operation != key
    ]
    problem = build_residual_problem(
        observation["job_observation"],
        observation["task_observation"],
        frozen_operations=frozen,
    )
    if problem.reschedulable_operations != [key]:
        raise RuntimeError(
            "single-operation revision scope changed after eligibility check"
        )

    artifact = {
        "machine_actions": [
            {
                "machine_id": int(selected["to_machine"]),
                "job_id": job_id,
                "op_id": op_id,
                "start_time": float(selected["estimated_start"]),
                "expected_end": float(selected["estimated_completion"]),
            }
        ],
        "transfer_requests": [
            {
                "task_id": 0,
                "job_id": job_id,
                "op_id": op_id,
                "source": deepcopy(selected["source"]),
                "destination": [int(selected["to_machine"]), 0],
                "candidate_machines": [int(selected["to_machine"])],
                "ready_time": float(selected["ready_time"]),
            }
        ],
        "stats": {
            "status": "RULE_BASED",
            "makespan": float(selected["estimated_completion"]),
        },
        "execution_ready": True,
        "unresolved_commitments": [],
    }
    job_solver._merge_effective_schedule(artifact, {key})
    revision = job_solver.plan_revision_ledger.append(
        problem=problem,
        output_artifact=artifact,
        solver={
            "solver_type": "single_operation_reassignment",
            "algorithm": selected["selection_strategy"],
        },
        trigger={
            "type": MACHINE_BREAKDOWN,
            "timeline": int(penv.env_timeline),
            "machine_id": int(event["machine_id"]),
            "response_action": response_action,
            "response_scope": [key],
            "online_estimates": {
                name: deepcopy(selected[name])
                for name in (
                    "estimated_completion",
                    "estimated_wait_completion",
                    "estimated_reassignment_advantage",
                    "alternative_estimates",
                    "candidate_machine_estimates",
                    "selection_strategy",
                    "v1_selected_machine_id",
                    "v3_selected_machine_id",
                    "v1_v3_machine_disagreement",
                    "global_selected_machine_id",
                    "v3_global_machine_disagreement",
                    "eligible_operation_count",
                    "eligible_operation_machine_pair_count",
                    "v1_selected_operation",
                    "pair_selected_operation",
                    "pair_selected_machine_id",
                    "v1_pair_operation_disagreement",
                    "operation_machine_estimates",
                    "global_pair_selected_operation",
                    "global_pair_selected_machine_id",
                    "v3_global_pair_operation_disagreement",
                    "global_operation_machine_estimates",
                    "diagnostic_estimate_v2",
                    "diagnostic_estimate_v3",
                    "diagnostic_global_makespan",
                )
            },
        },
        recovery_level=None,
    )
    activation = PlanRevisionActivator(job_solver).activate(
        penv,
        revision,
        route_solver=getattr(coordinator, "route_solver", None),
    )
    return {
        "status": "applied",
        "plan_revision_id": revision.revision_id,
        "actions": [
            {
                "type": response_action,
                "operation": key,
                "from_machine": int(selected["from_machine"]),
                "to_machine": int(selected["to_machine"]),
                "online_estimates": {
                    "selection_strategy": selected[
                        "selection_strategy"
                    ],
                    "v1_selected_machine_id": selected[
                        "v1_selected_machine_id"
                    ],
                    "v3_selected_machine_id": selected[
                        "v3_selected_machine_id"
                    ],
                    "v1_v3_machine_disagreement": selected[
                        "v1_v3_machine_disagreement"
                    ],
                    "global_selected_machine_id": selected[
                        "global_selected_machine_id"
                    ],
                    "v3_global_machine_disagreement": selected[
                        "v3_global_machine_disagreement"
                    ],
                    "eligible_operation_count": selected[
                        "eligible_operation_count"
                    ],
                    "eligible_operation_machine_pair_count": selected[
                        "eligible_operation_machine_pair_count"
                    ],
                    "v1_selected_operation": selected[
                        "v1_selected_operation"
                    ],
                    "pair_selected_operation": selected[
                        "pair_selected_operation"
                    ],
                    "pair_selected_machine_id": selected[
                        "pair_selected_machine_id"
                    ],
                    "v1_pair_operation_disagreement": selected[
                        "v1_pair_operation_disagreement"
                    ],
                    "global_pair_selected_operation": selected[
                        "global_pair_selected_operation"
                    ],
                    "global_pair_selected_machine_id": selected[
                        "global_pair_selected_machine_id"
                    ],
                    "v3_global_pair_operation_disagreement": selected[
                        "v3_global_pair_operation_disagreement"
                    ],
                    "estimated_completion": selected[
                        "estimated_completion"
                    ],
                    "estimated_wait_completion": selected[
                        "estimated_wait_completion"
                    ],
                    "estimated_reassignment_advantage": selected[
                        "estimated_reassignment_advantage"
                    ],
                    "diagnostic_estimate_v2": deepcopy(
                        selected["diagnostic_estimate_v2"]
                    ),
                    "diagnostic_estimate_v3": deepcopy(
                        selected["diagnostic_estimate_v3"]
                    ),
                    "diagnostic_global_makespan": deepcopy(
                        selected["diagnostic_global_makespan"]
                    ),
                },
                "activation": deepcopy(activation),
            }
        ],
        "activation": deepcopy(activation),
    }


def _single_reassignment_handler(
    env,
    coordinator,
    event,
    eligibility,
) -> dict:
    return _single_reassignment_handler_for_action(
        env,
        coordinator,
        event,
        eligibility,
        SINGLE_OPERATION_REASSIGNMENT,
    )


def _physical_cost_single_reassignment_handler(
    env,
    coordinator,
    event,
    eligibility,
) -> dict:
    return _single_reassignment_handler_for_action(
        env,
        coordinator,
        event,
        eligibility,
        PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
    )


def _physical_cost_operation_machine_handler(
    env,
    coordinator,
    event,
    eligibility,
) -> dict:
    return _single_reassignment_handler_for_action(
        env,
        coordinator,
        event,
        eligibility,
        PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
    )


def _global_makespan_operation_machine_handler(
    env,
    coordinator,
    event,
    eligibility,
) -> dict:
    return _single_reassignment_handler_for_action(
        env,
        coordinator,
        event,
        eligibility,
        GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT,
    )


def _partial_rescheduling_eligibility(
    env,
    coordinator,
    event: dict,
) -> ActionEligibility:
    penv, machine, denied = _base_eligibility(env, coordinator, event)
    if denied is not None:
        return denied
    job_solver = coordinator.job_solver
    required = (
        "set_context",
        "_partial_repair_scope",
        "request_partial_schedule_repair",
    )
    missing = [name for name in required if not hasattr(job_solver, name)]
    if missing:
        return ActionEligibility.denied(
            "job_solver_does_not_support_partial_rescheduling",
            missing_capabilities=missing,
        )
    observation = _observation(env)
    job_solver.set_context(observation["task_observation"])
    scope, frozen = job_solver._partial_repair_scope(
        observation["job_observation"],
        int(machine.id),
    )
    if not scope:
        return ActionEligibility.denied("empty_partial_repair_scope")
    references = _logical_task_references(penv, job_solver)
    return ActionEligibility.allowed(
        scope=scope,
        frozen_operations=frozen,
        physical_state=_physical_state(machine, references),
    )


def _partial_rescheduling_handler(
    env,
    coordinator,
    event,
    eligibility,
) -> dict:
    penv = _penv(env)
    job_solver = coordinator.job_solver
    observation = _observation(env)
    job_solver.set_context(observation["task_observation"])
    try:
        revision = job_solver.request_partial_schedule_repair(
            observation["job_observation"],
            execution_env=penv,
            route_solver=getattr(coordinator, "route_solver", None),
            failed_machine_id=int(event["machine_id"]),
            trigger={
                "type": MACHINE_BREAKDOWN,
                "timeline": int(penv.env_timeline),
                "machine_id": int(event["machine_id"]),
                "response_action": AFFECTED_JOB_PARTIAL_RESCHEDULING,
            },
        )
    except OnlineFJSPGatewayError as exc:
        if exc.failure_type not in {
            "hard_deadline",
            "solver_cancelled",
            "transport_timeout",
            "request_error",
            "worker_error",
            "no_solution",
        }:
            raise
        active_revision = (
            job_solver.plan_revision_ledger.latest_activated()
            if hasattr(job_solver, "plan_revision_ledger")
            else None
        )
        return {
            "status": "fallback_used",
            "fallback_policy": WAIT_FOR_REPAIR,
            "fallback_reason": exc.failure_type,
            "requested_action": AFFECTED_JOB_PARTIAL_RESCHEDULING,
            "retained_plan_revision_id": (
                active_revision.revision_id
                if active_revision is not None
                else None
            ),
            "actions": [
                {
                    "type": WAIT_FOR_REPAIR,
                    "machine_id": int(event["machine_id"]),
                    "fallback_for": AFFECTED_JOB_PARTIAL_RESCHEDULING,
                    "failure_type": exc.failure_type,
                }
            ],
        }
    if revision is None:
        raise RuntimeError("partial repair scope disappeared during activation")
    return {
        "status": "applied",
        "plan_revision_id": revision.revision_id,
        "actions": [
            {
                "type": AFFECTED_JOB_PARTIAL_RESCHEDULING,
                "plan_revision_id": revision.revision_id,
                "repair_scope": list(eligibility.scope),
                "activation": deepcopy(revision.activation),
            }
        ],
        "activation": deepcopy(revision.activation),
    }


def build_machine_response_registry() -> EventResponseRegistry:
    registry = EventResponseRegistry()
    for action, rank, eligibility, handler in (
        (WAIT_FOR_REPAIR, 0, _wait_eligibility, _wait_handler),
        (
            HOLD_UNPICKED_AT_SOURCE,
            1,
            _hold_eligibility,
            _hold_handler,
        ),
        (
            SINGLE_OPERATION_REASSIGNMENT,
            2,
            _single_reassignment_eligibility,
            _single_reassignment_handler,
        ),
        (
            PHYSICAL_COST_SINGLE_OPERATION_REASSIGNMENT,
            3,
            _physical_cost_single_reassignment_eligibility,
            _physical_cost_single_reassignment_handler,
        ),
        (
            PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
            4,
            _physical_cost_operation_machine_eligibility,
            _physical_cost_operation_machine_handler,
        ),
        (
            GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT,
            5,
            _global_makespan_operation_machine_eligibility,
            _global_makespan_operation_machine_handler,
        ),
        (
            AFFECTED_JOB_PARTIAL_RESCHEDULING,
            6,
            _partial_rescheduling_eligibility,
            _partial_rescheduling_handler,
        ),
    ):
        registry.register(
            ResponseActionSpec(
                event_type=MACHINE_BREAKDOWN,
                response_action=action,
                rank_within_event=rank,
                eligibility=eligibility,
                handler=handler,
            )
        )
    return registry


MACHINE_RESPONSE_REGISTRY = build_machine_response_registry()
MACHINE_RESPONSE_ACTIONS = tuple(
    spec.response_action
    for spec in MACHINE_RESPONSE_REGISTRY.actions_for(MACHINE_BREAKDOWN)
)


def machine_response_controller(response_action: str) -> EventResponseController:
    return EventResponseController(
        MACHINE_RESPONSE_REGISTRY,
        MACHINE_BREAKDOWN,
        response_action,
    )


def machine_decision_controller(
    backend: DecisionBackend,
    budget: DecisionBudget,
    solver_portfolio: SolverPortfolio | None = None,
    state_builder=None,
    profile_activator=None,
) -> EventDecisionController:
    """Build a backend-driven controller over all legal machine responses."""

    return EventDecisionController(
        registry=MACHINE_RESPONSE_REGISTRY,
        event_type=MACHINE_BREAKDOWN,
        backend=backend,
        budget=budget,
        solver_portfolio=solver_portfolio,
        state_builder=state_builder,
        profile_activator=profile_activator,
    )
