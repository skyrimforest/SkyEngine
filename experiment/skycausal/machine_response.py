"""Machine-breakdown-specific response actions.

The actions in this module are primitive treatments. Selection policies such
as a wait-versus-reassign cost threshold are intentionally kept separate.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy

from experiment.skycausal.event_response import (
    ActionEligibility,
    EventResponseController,
    EventResponseRegistry,
    ResponseActionSpec,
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
        selected = alternatives[0]
        diagnostic_v2 = _diagnostic_estimate_v2(
            penv,
            task,
            operation,
            key,
            machine,
            penv.machines[int(selected["machine_id"])],
            float(selected["processing_time"]),
            float(planned_starts.get(key, float("inf"))),
            assignments,
            planned_starts,
            operations,
        )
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
                "to_machine": int(selected["machine_id"]),
                "processing_time": selected["processing_time"],
                "ready_time": float(task.ready_time),
                "estimated_start": selected["estimated_start"],
                "estimated_completion": selected[
                    "estimated_completion"
                ],
                "estimated_wait_completion": float(wait_completion),
                "estimated_reassignment_advantage": float(
                    wait_completion - selected["estimated_completion"]
                ),
                "alternative_estimates": alternatives,
                "diagnostic_estimate_v2": diagnostic_v2,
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


def _single_reassignment_eligibility(
    env,
    coordinator,
    event: dict,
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
    selected = candidates[0]
    return ActionEligibility.allowed(
        scope=[selected["operation"]],
        selected=selected,
        candidate_count=len(candidates),
        physical_state=context["physical_state"],
    )


def _single_reassignment_handler(
    env,
    coordinator,
    event,
    eligibility,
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
            "algorithm": "deterministic_online_estimate",
        },
        trigger={
            "type": MACHINE_BREAKDOWN,
            "timeline": int(penv.env_timeline),
            "machine_id": int(event["machine_id"]),
            "response_action": SINGLE_OPERATION_REASSIGNMENT,
            "response_scope": [key],
            "online_estimates": {
                name: deepcopy(selected[name])
                for name in (
                    "estimated_completion",
                    "estimated_wait_completion",
                    "estimated_reassignment_advantage",
                    "alternative_estimates",
                    "diagnostic_estimate_v2",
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
                "type": SINGLE_OPERATION_REASSIGNMENT,
                "operation": key,
                "from_machine": int(selected["from_machine"]),
                "to_machine": int(selected["to_machine"]),
                "online_estimates": {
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
                },
                "activation": deepcopy(activation),
            }
        ],
        "activation": deepcopy(activation),
    }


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
            AFFECTED_JOB_PARTIAL_RESCHEDULING,
            3,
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
