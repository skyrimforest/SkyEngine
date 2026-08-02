"""Deterministic R1 recovery actions and disruption-cascade auditing."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Iterable

from experiment.skycausal.recovery_levels import (
    legacy_level_mapping,
    legacy_recovery_label,
    normalize_recovery_level,
    recovery_action,
)
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask


RECOVERY_LEVELS = legacy_level_mapping(max_level=3)
DISRUPTION_DURATIONS = {
    "machine_breakdown": {"low": 5, "medium": 15, "high": 30},
    "agv_breakdown": {"low": 5, "medium": 15, "high": 30},
    "temporary_obstacle": {"low": 5, "medium": 12, "high": 24},
}


def reference_due_dates(
    completion_times: dict[int, float],
    tightness_factor: float = 1.10,
) -> dict[int, int]:
    """Generate deterministic due dates from a completed reference trajectory."""
    if tightness_factor <= 0:
        raise ValueError("tightness_factor must be positive")
    if not completion_times:
        raise ValueError("reference trajectory has no completed jobs")
    due_dates = {}
    for job_id, completion in completion_times.items():
        if float(completion) < 0:
            raise ValueError(f"job {job_id} is incomplete in reference trajectory")
        due_dates[int(job_id)] = int(math.ceil(tightness_factor * float(completion)))
    return due_dates


def apply_due_dates(jobs: Iterable, due_dates: dict[int, int]) -> None:
    """Attach one frozen due date to each job and all its operations."""
    for job in jobs:
        due = due_dates[int(job.job_id)]
        job.due = due
        for operation in job.ops:
            operation.due = due


def disruption_event(target: dict, severity: str) -> dict:
    """Build the exact manual event specified by an R1 target descriptor."""
    event_type = str(target["type"])
    try:
        duration = DISRUPTION_DURATIONS[event_type][severity]
    except KeyError as exc:
        raise ValueError(
            f"unsupported R1 event/severity: {event_type}/{severity}"
        ) from exc
    event = {
        "type": event_type,
        "duration_steps": duration,
        "reason": f"r1_{severity}",
    }
    for key in ("machine_id", "agv_id", "cell"):
        if key in target:
            event[key] = target[key]
    return event


def _task_key(task) -> tuple[int, int]:
    return int(task.job_id), int(task.op_id)


def _deduplicated_tasks(penv, job_solver=None) -> list:
    collections = [
        getattr(penv, "pending_transfers", []),
        getattr(penv, "buffered_tasks", []),
        getattr(penv, "transfers_to_assign", []),
        getattr(penv, "active_transfers", []),
        getattr(penv, "agv_current_task", []),
    ]
    if job_solver is not None:
        collections.append(getattr(job_solver, "transfer_requests", []))
    seen = set()
    tasks = []
    for collection in collections:
        for task in collection or []:
            if task is None or id(task) in seen:
                continue
            seen.add(id(task))
            tasks.append(task)
    return tasks


def _machine_for_destination(penv, destination):
    if destination is None:
        return None
    destination = tuple(destination)
    machine = penv.hash_machines.get(destination)
    if machine is not None:
        return machine
    if (
        len(destination) == 2
        and destination[1] == 0
        and 0 <= destination[0] < len(penv.machines)
    ):
        return penv.machines[destination[0]]
    return None


def _bfs_distances(obstacles, start) -> dict[tuple[int, int], int]:
    start = tuple(start)
    distances = {start: 0}
    queue = deque([start])
    height, width = obstacles.shape
    while queue:
        row, col = queue.popleft()
        for d_row, d_col in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = row + d_row, col + d_col
            if (
                0 <= nxt[0] < height
                and 0 <= nxt[1] < width
                and int(obstacles[nxt]) == 0
                and nxt not in distances
            ):
                distances[nxt] = distances[(row, col)] + 1
                queue.append(nxt)
    return distances


def _shortest_path(obstacles, start, goal) -> list[tuple[int, int]]:
    start = tuple(start)
    goal = tuple(goal)
    parents = {start: None}
    queue = deque([start])
    height, width = obstacles.shape
    while queue and goal not in parents:
        row, col = queue.popleft()
        for d_row, d_col in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = row + d_row, col + d_col
            if (
                0 <= nxt[0] < height
                and 0 <= nxt[1] < width
                and int(obstacles[nxt]) == 0
                and nxt not in parents
            ):
                parents[nxt] = (row, col)
                queue.append(nxt)
    if goal not in parents:
        return []
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = parents[node]
    return list(reversed(path))


def _preserves_connectivity(obstacles, cell) -> bool:
    def component_count(blocked_cell=None):
        visited = set()
        count = 0
        height, width = obstacles.shape
        for row in range(height):
            for col in range(width):
                start = row, col
                if (
                    start in visited
                    or int(obstacles[start]) != 0
                    or start == blocked_cell
                ):
                    continue
                count += 1
                visited.add(start)
                queue = deque([start])
                while queue:
                    cur_row, cur_col = queue.popleft()
                    for d_row, d_col in (
                        (1, 0),
                        (-1, 0),
                        (0, 1),
                        (0, -1),
                    ):
                        nxt = cur_row + d_row, cur_col + d_col
                        if (
                            0 <= nxt[0] < height
                            and 0 <= nxt[1] < width
                            and nxt not in visited
                            and nxt != blocked_cell
                            and int(obstacles[nxt]) == 0
                        ):
                            visited.add(nxt)
                            queue.append(nxt)
        return count

    return component_count(tuple(cell)) <= component_count()


def choose_r1_targets(
    env,
    critical_path: set[tuple[int, int]],
    coordinator=None,
) -> dict[str, dict]:
    """Choose currently affected critical-path resources for each event type."""
    penv = env.pogema_env
    targets = {}

    for machine in penv.machines:
        operation = machine.current_op
        if operation is None or _task_key(operation) not in critical_path:
            continue
        healthy_alternatives = [
            machine_id
            for machine_id, _ in (operation.machine_options_with_time or [])
            if machine_id != machine.id
            and penv.machines[machine_id].status == "OK"
        ]
        if healthy_alternatives:
            targets["machine_breakdown"] = {
                "type": "machine_breakdown",
                "machine_id": int(machine.id),
                "affected_operations": [list(_task_key(operation))],
            }
            break

    critical_transfers = []
    for agent_id, task in enumerate(penv.agv_current_task):
        if (
            task is not None
            and penv.agv_status[agent_id] == "OK"
            and task.is_loaded
            and _task_key(task) in critical_path
        ):
            critical_transfers.append((agent_id, task))
    critical_transfers.sort(key=lambda item: (not item[1].is_loaded, item[0]))
    if critical_transfers:
        agent_id, task = critical_transfers[0]
        targets["agv_breakdown"] = {
            "type": "agv_breakdown",
            "agv_id": int(agent_id),
            "affected_operations": [list(_task_key(task))],
            "task_id": int(task.task_id),
            "loaded_at_branch": bool(task.is_loaded),
        }

    occupied = {tuple(position) for position in penv.grid.positions_xy}
    machine_cells = {tuple(machine.location) for machine in penv.machines}
    for agent_id, task in critical_transfers:
        goal = task.current_goal
        if goal is None:
            continue
        cached_paths = getattr(
            getattr(coordinator, "route_solver", None),
            "_paths",
            None,
        )
        if (
            cached_paths is not None
            and agent_id < len(cached_paths)
            and cached_paths[agent_id]
        ):
            path = [tuple(cell) for cell in cached_paths[agent_id]]
        else:
            path = _shortest_path(
                penv.grid.obstacles,
                tuple(penv.grid.positions_xy[agent_id]),
                tuple(goal),
            )
        for cell in path[1:-1]:
            if cell in occupied or cell in machine_cells:
                continue
            if not _preserves_connectivity(penv.grid.obstacles, cell):
                continue
            targets["temporary_obstacle"] = {
                "type": "temporary_obstacle",
                "cell": list(cell),
                "agv_id": int(agent_id),
                "affected_operations": [list(_task_key(task))],
                "task_id": int(task.task_id),
            }
            return targets
    return targets


@dataclass
class RecoveryAudit:
    recovery_level: int
    recovery_action: str
    legacy_strategy: str
    actions: list[dict] = field(default_factory=list)
    route_replan_count: int = 0
    agv_reassignment_count: int = 0
    machine_reassignment_count: int = 0
    migrated_operation_count: int = 0
    lost_processing_steps: float = 0.0

    def as_dict(self) -> dict:
        return {
            "recovery_level": int(self.recovery_level),
            "recovery_action": self.recovery_action,
            "legacy_strategy": self.legacy_strategy,
            # Frozen result readers still group branches by ``strategy``.
            "strategy": self.legacy_strategy,
            "actions": list(self.actions),
            "route_replan_count": self.route_replan_count,
            "agv_reassignment_count": self.agv_reassignment_count,
            "machine_reassignment_count": self.machine_reassignment_count,
            "migrated_operation_count": self.migrated_operation_count,
            "lost_processing_steps": float(self.lost_processing_steps),
        }


class HierarchicalRecoveryController:
    """Apply the preregistered nested recovery levels 0-3."""

    def __init__(self, strategy: int | str):
        level = normalize_recovery_level(strategy)
        if int(level) > 3:
            raise ValueError(
                "joint full rescheduling is not implemented by this controller"
            )
        self.level = int(level)
        self.strategy = legacy_recovery_label(level)
        self.audit = RecoveryAudit(
            recovery_level=self.level,
            recovery_action=recovery_action(level),
            legacy_strategy=self.strategy,
        )

    def apply(self, env, coordinator, event: dict) -> dict:
        if self.level >= 1:
            self._force_route_replan(coordinator)
        if self.level >= 2 and event["type"] == "agv_breakdown":
            self._handoff_broken_agv(env, int(event["agv_id"]))
        if self.level >= 3 and event["type"] == "machine_breakdown":
            self._repair_failed_machine(
                env,
                coordinator,
                int(event["machine_id"]),
            )
        return self.audit.as_dict()

    def _force_route_replan(self, coordinator) -> None:
        solver = coordinator.route_solver
        if hasattr(solver, "_goal_signature"):
            solver._goal_signature = None
        if hasattr(solver, "_expected_positions"):
            solver._expected_positions = None
        if hasattr(solver, "_steps_since_replan"):
            solver._steps_since_replan = 0
        if hasattr(solver, "_pibt_signature"):
            solver._pibt_signature = None
        fallback = getattr(solver, "fallback", None)
        if fallback is not None:
            fallback._goal_signature = None
            fallback._expected_positions = None
            fallback._pibt_signature = None
        for agent in getattr(solver, "agents", None) or []:
            if hasattr(agent, "reset"):
                agent.reset()
        self.audit.route_replan_count += 1
        self.audit.actions.append({"type": "route_replan"})

    def _handoff_broken_agv(self, env, agv_id: int) -> None:
        penv = env.pogema_env
        task = penv.agv_current_task[agv_id]
        if task is None:
            self.audit.actions.append(
                {"type": "agv_reassignment_skipped", "agv_id": agv_id}
            )
            return
        was_loaded = bool(task.is_loaded)
        handoff_cell = tuple(penv.grid.positions_xy[agv_id])
        idle_alternatives = [
            idx
            for idx, current in enumerate(penv.agv_current_task)
            if (
                idx != agv_id
                and current is None
                and penv.agv_status[idx] == "OK"
            )
        ]
        distances = _bfs_distances(penv.grid.obstacles, handoff_cell)
        alternative_pickup = min(
            (
                distances.get(
                    tuple(penv.grid.positions_xy[idx]),
                    float("inf"),
                )
                for idx in idle_alternatives
            ),
            default=float("inf"),
        )
        repair_remaining = float(penv.agv_repair_remaining[agv_id])
        if not was_loaded or alternative_pickup >= repair_remaining:
            self.audit.actions.append(
                {
                    "type": "agv_reassignment_skipped",
                    "agv_id": agv_id,
                    "was_loaded": was_loaded,
                    "alternative_pickup_steps": alternative_pickup,
                    "repair_remaining": repair_remaining,
                }
            )
            return
        if task in penv.active_transfers:
            penv.active_transfers.remove(task)
        penv.agv_current_task[agv_id] = None
        penv.grid.finishes_xy[agv_id] = handoff_cell

        if was_loaded:
            task.source = handoff_cell
            task.pickup_time = -1
            task.pickup_at = None
        task.assign_time = -1
        task.assigned_from = None
        task.assigned_agent_id = None
        if task not in penv.transfers_to_assign:
            penv.transfers_to_assign.insert(0, task)
        self.audit.agv_reassignment_count += 1
        self.audit.actions.append(
            {
                "type": "agv_material_handoff",
                "agv_id": agv_id,
                "task": list(_task_key(task)),
                "was_loaded": was_loaded,
                "handoff_cell": list(handoff_cell),
            }
        )

    @staticmethod
    def _alternative_machine(penv, operation, source, failed_machine_id):
        distances = (
            _bfs_distances(penv.grid.obstacles, source)
            if source is not None
            else {}
        )
        candidates = []
        for machine_id, processing_time in (
            operation.machine_options_with_time or []
        ):
            if machine_id == failed_machine_id:
                continue
            machine = penv.machines[machine_id]
            if machine.status != "OK":
                continue
            distance = distances.get(tuple(machine.location), float("inf"))
            if math.isfinite(distance):
                candidates.append(
                    (
                        float(processing_time) + distance,
                        float(processing_time),
                        int(machine_id),
                    )
                )
        return min(candidates, default=None)

    @staticmethod
    def _processing_time(operation, machine_id: int) -> float:
        for candidate_id, processing_time in (
            operation.machine_options_with_time or []
        ):
            if int(candidate_id) == int(machine_id):
                return float(processing_time)
        return float(operation.proc_time)

    @staticmethod
    def _next_task_id(penv, job_solver) -> int:
        if hasattr(job_solver, "task_idx"):
            task_id = int(job_solver.task_idx)
            job_solver.task_idx += 1
            return task_id
        task_ids = [
            int(task.task_id)
            for task in _deduplicated_tasks(penv, job_solver)
        ]
        return max(task_ids, default=-1) + 1

    def _migrate_operation(
        self,
        penv,
        job_solver,
        operation,
        failed_machine,
        alternative_id: int,
        elapsed: float,
    ) -> RoutingTask:
        operation.status = "PENDING"
        operation.assigned_machine = alternative_id
        operation.remaining_proc_time = None
        operation.sampled_proc_time = None
        operation.processing_time_distribution = None
        operation.preemption_count += int(elapsed > 0)
        operation.accumulated_process_time += max(0.0, elapsed)
        task = RoutingTask(
            task_id=self._next_task_id(penv, job_solver),
            job_id=int(operation.job_id),
            op_id=int(operation.op_id),
            source=tuple(failed_machine.location),
            destination=tuple(penv.machines[alternative_id].location),
            candidate_machines=[alternative_id],
            ready_time=float(penv.env_timeline),
            priority=int(getattr(operation, "priority", 0)),
            create_time=float(penv.env_timeline),
        )
        penv.transfers_to_assign.insert(0, task)
        self.audit.migrated_operation_count += 1
        self.audit.machine_reassignment_count += 1
        self.audit.lost_processing_steps += max(0.0, elapsed)
        self.audit.actions.append(
            {
                "type": "operation_restart_migration",
                "operation": list(_task_key(operation)),
                "from_machine": int(failed_machine.id),
                "to_machine": int(alternative_id),
                "lost_processing_steps": max(0.0, elapsed),
            }
        )
        return task

    def _retarget_task(
        self,
        penv,
        task,
        alternative_id: int,
    ) -> None:
        task.destination = tuple(penv.machines[alternative_id].location)
        task.candidate_machines = [alternative_id]
        task.assigned_agent_id = getattr(task, "assigned_agent_id", None)
        for agent_id, current in enumerate(penv.agv_current_task):
            if current is task:
                penv.grid.finishes_xy[agent_id] = task.current_goal

    @staticmethod
    def _update_schedule_audit(job_solver, key, alternative_id, processing_time):
        plan = getattr(job_solver, "fixed_plan", None)
        if plan is None or key not in plan.op_meta:
            return
        metadata = plan.op_meta[key]
        old_machine = int(metadata["assigned_machine"])
        if old_machine == alternative_id:
            return
        metadata["assigned_machine"] = int(alternative_id)
        metadata["proc_time"] = float(processing_time)
        old_entry = None
        old_tasks = plan.machine_schedule.get(old_machine, [])
        for entry in list(old_tasks):
            if (int(entry[2]), int(entry[3])) == key:
                old_tasks.remove(entry)
                old_entry = entry
                break
        if old_entry is not None:
            start = max(float(old_entry[0]), float(job_solver.time_stamp))
            replacement = (
                start,
                start + float(processing_time),
                key[0],
                key[1],
            )
            plan.machine_schedule.setdefault(alternative_id, []).append(
                replacement
            )
            plan.machine_schedule[alternative_id].sort()
        plan.stats["makespan"] = max(
            (
                entry[1]
                for entries in plan.machine_schedule.values()
                for entry in entries
            ),
            default=0.0,
        )

    def _repair_failed_machine(self, env, coordinator, machine_id: int) -> None:
        penv = env.pogema_env
        failed_machine = penv.machines[machine_id]
        job_solver = coordinator.job_solver
        if hasattr(job_solver, "request_partial_schedule_repair"):
            observation = env.observe()
            job_solver.set_context(observation["task_observation"])
            try:
                revision = job_solver.request_partial_schedule_repair(
                    observation["job_observation"],
                    execution_env=penv,
                    route_solver=coordinator.route_solver,
                    failed_machine_id=machine_id,
                    trigger={
                        "type": "machine_breakdown",
                        "timeline": int(penv.env_timeline),
                        "machine_id": int(machine_id),
                    },
                )
            except Exception as exc:
                self.audit.actions.append(
                    {
                        "type": "partial_schedule_repair_failed",
                        "machine_id": int(machine_id),
                        "message": str(exc),
                    }
                )
                return
            if revision is None:
                self.audit.actions.append(
                    {
                        "type": "partial_schedule_repair_skipped",
                        "machine_id": int(machine_id),
                        "reason": "empty_repair_scope",
                    }
                )
                return
            activation = revision.activation or {}
            changes = activation.get("machine_assignment_changes", [])
            self.audit.machine_reassignment_count += len(changes)
            self.audit.migrated_operation_count += len(changes)
            self.audit.actions.append(
                {
                    "type": "partial_schedule_repair_activated",
                    "machine_id": int(machine_id),
                    "plan_revision_id": revision.revision_id,
                    "repair_scope": revision.trigger.get(
                        "repair_scope",
                        [],
                    ),
                    "activation": deepcopy(activation),
                }
            )
            return

        represented = {}
        for task in _deduplicated_tasks(penv, job_solver):
            machine = _machine_for_destination(penv, task.destination)
            if machine is not None and machine.id == machine_id:
                represented[_task_key(task)] = task

        if failed_machine.current_op is not None:
            operation = failed_machine.current_op
            elapsed = float(penv.machine_process_time.get(machine_id, 0))
            alternative = self._alternative_machine(
                penv,
                operation,
                failed_machine.location,
                machine_id,
            )
            if alternative is not None:
                alternative_cost, processing_time, alternative_id = alternative
                remaining_processing = max(
                    0.0,
                    self._processing_time(operation, machine_id) - elapsed,
                )
                wait_cost = (
                    float(failed_machine.repair_remaining)
                    + remaining_processing
                )
                if alternative_cost >= wait_cost:
                    self.audit.actions.append(
                        {
                            "type": "operation_migration_skipped",
                            "operation": list(_task_key(operation)),
                            "alternative_cost": alternative_cost,
                            "wait_cost": wait_cost,
                        }
                    )
                    alternative = None
            if alternative is not None:
                alternative_cost, processing_time, alternative_id = alternative
                failed_machine.current_op = None
                penv.machine_process_time[machine_id] = 0
                self._migrate_operation(
                    penv,
                    job_solver,
                    operation,
                    failed_machine,
                    alternative_id,
                    elapsed,
                )
                self._update_schedule_audit(
                    job_solver,
                    _task_key(operation),
                    alternative_id,
                    processing_time,
                )

        for operation in list(failed_machine.input_queue):
            alternative = self._alternative_machine(
                penv,
                operation,
                failed_machine.location,
                machine_id,
            )
            if alternative is None:
                continue
            alternative_cost, processing_time, alternative_id = alternative
            wait_cost = (
                float(failed_machine.repair_remaining)
                + self._processing_time(operation, machine_id)
            )
            if alternative_cost >= wait_cost:
                self.audit.actions.append(
                    {
                        "type": "operation_migration_skipped",
                        "operation": list(_task_key(operation)),
                        "alternative_cost": alternative_cost,
                        "wait_cost": wait_cost,
                    }
                )
                continue
            failed_machine.input_queue.remove(operation)
            self._migrate_operation(
                penv,
                job_solver,
                operation,
                failed_machine,
                alternative_id,
                0.0,
            )
            self._update_schedule_audit(
                job_solver,
                _task_key(operation),
                alternative_id,
                processing_time,
            )

        for key, task in represented.items():
            operation = penv.hash_operations[key]
            source = task.source
            if source is None:
                source = tuple(penv.grid.positions_xy[
                    task.assigned_agent_id
                ]) if task.assigned_agent_id is not None else None
            alternative = self._alternative_machine(
                penv,
                operation,
                source,
                machine_id,
            )
            if alternative is None:
                continue
            alternative_cost, processing_time, alternative_id = alternative
            wait_cost = (
                float(failed_machine.repair_remaining)
                + self._processing_time(operation, machine_id)
            )
            if alternative_cost >= wait_cost:
                self.audit.actions.append(
                    {
                        "type": "operation_retarget_skipped",
                        "operation": list(key),
                        "alternative_cost": alternative_cost,
                        "wait_cost": wait_cost,
                    }
                )
                continue
            self._retarget_task(penv, task, alternative_id)
            operation.assigned_machine = alternative_id
            self.audit.machine_reassignment_count += 1
            self.audit.actions.append(
                {
                    "type": "undelivered_operation_retarget",
                    "operation": list(key),
                    "from_machine": machine_id,
                    "to_machine": alternative_id,
                }
            )
            self._update_schedule_audit(
                job_solver,
                key,
                alternative_id,
                processing_time,
            )

        plan = getattr(job_solver, "fixed_plan", None)
        if plan is not None:
            assignments = {
                key: int(metadata["assigned_machine"])
                for key, metadata in plan.op_meta.items()
            }
            for task in _deduplicated_tasks(penv, job_solver):
                if task.pickup_time >= 0 or task.op_id <= 0:
                    continue
                previous_machine = assignments.get(
                    (int(task.job_id), int(task.op_id) - 1)
                )
                if previous_machine is not None:
                    task.source = tuple(
                        penv.machines[previous_machine].location
                    )


def operation_records(penv) -> dict[str, dict]:
    records = {}
    for job in penv.jobs:
        for operation in job.ops:
            key = f"{job.job_id}:{operation.op_id}"
            records[key] = {
                "job_id": int(job.job_id),
                "op_id": int(operation.op_id),
                "status": str(operation.status),
                "machine": operation.assigned_machine,
                "arrive": float(operation.arrive_machine_at),
                "start": float(operation.start_process_at),
                "finish": float(operation.finish_process_at),
                "preemption_count": int(operation.preemption_count),
                "accumulated_process_time": float(
                    operation.accumulated_process_time
                ),
            }
    return records


def realized_critical_path(
    records: dict[str, dict],
) -> list[str]:
    """Trace one realized disjunctive critical chain from the latest finish."""
    completed = {
        key: row
        for key, row in records.items()
        if row["finish"] >= 0 and row["start"] >= 0
    }
    if not completed:
        return []
    machine_order = defaultdict(list)
    for key, row in completed.items():
        if row["machine"] is not None:
            machine_order[int(row["machine"])].append(key)
    machine_predecessor = {}
    for keys in machine_order.values():
        keys.sort(key=lambda key: (completed[key]["start"], completed[key]["finish"]))
        for previous, current in zip(keys, keys[1:]):
            machine_predecessor[current] = previous

    current = max(completed, key=lambda key: completed[key]["finish"])
    path = []
    while current is not None and current not in path:
        path.append(current)
        row = completed[current]
        candidates = []
        if row["op_id"] > 0:
            job_previous = f"{row['job_id']}:{row['op_id'] - 1}"
            if job_previous in completed:
                candidates.append(job_previous)
        if current in machine_predecessor:
            candidates.append(machine_predecessor[current])
        candidates = [
            key
            for key in candidates
            if completed[key]["finish"] <= row["start"]
        ]
        current = (
            max(candidates, key=lambda key: completed[key]["finish"])
            if candidates
            else None
        )
    return list(reversed(path))


def summarize_trajectory(env, step_rows: list[dict], recovery_audit: dict) -> dict:
    penv = env.pogema_env
    records = operation_records(penv)
    completion_times = {
        int(job.job_id): float(job.completion_time)
        for job in penv.jobs
    }
    latest = env.metrics_hub.get_latest() or {}
    completed = all(job.is_completed for job in penv.jobs)
    return {
        "done": completed,
        "timeline": int(env.env_timeline),
        "makespan": (
            max(completion_times.values(), default=float(env.env_timeline))
            if completed
            else float(env.env_timeline)
        ),
        "job_completion_rate": sum(job.is_completed for job in penv.jobs)
        / max(len(penv.jobs), 1),
        "completion_times": completion_times,
        "total_weighted_tardiness": float(
            latest.get("total_weighted_tardiness", 0.0)
        ),
        "on_time_delivery_rate": float(
            latest.get("on_time_delivery_rate", 0.0)
        ),
        "starvation_area": float(
            sum(row.get("inbound_starvation_count", 0.0) for row in step_rows)
        ),
        "transport_delay_area": float(
            sum(row.get("transport_delay", 0.0) for row in step_rows)
        ),
        "operations": records,
        "critical_path": realized_critical_path(records),
        "step_metrics": step_rows,
        "event_history": env.exception_injector.get_event_history(),
        "resource_metrics": env.exception_injector.get_metrics(),
        "recovery_audit": recovery_audit,
    }


def cascade_audit(
    baseline: dict,
    observed: dict,
    target: dict,
    event_applied: bool,
) -> dict:
    affected = {
        f"{int(key[0])}:{int(key[1])}"
        for key in target.get("affected_operations", [])
    }
    downstream = set()
    for affected_key in affected:
        job_id, op_id = (int(value) for value in affected_key.split(":"))
        downstream.update(
            key
            for key, row in observed["operations"].items()
            if row["job_id"] == job_id and row["op_id"] >= op_id
        )

    delayed = set()
    material_lateness = {}
    finish_delay = {}
    for key in downstream:
        base = baseline["operations"].get(key, {})
        actual = observed["operations"].get(key, {})
        base_arrive = float(base.get("arrive", -1))
        actual_arrive = float(actual.get("arrive", -1))
        base_finish = float(base.get("finish", -1))
        actual_finish = float(actual.get("finish", -1))
        arrival_gap = (
            max(0.0, actual_arrive - base_arrive)
            if base_arrive >= 0 and actual_arrive >= 0
            else 0.0
        )
        finish_gap = (
            max(0.0, actual_finish - base_finish)
            if base_finish >= 0 and actual_finish >= 0
            else 0.0
        )
        material_lateness[key] = arrival_gap
        finish_delay[key] = finish_gap
        if arrival_gap > 0 or finish_gap > 0:
            delayed.add(key)

    critical_delayed = delayed & set(observed["critical_path"])
    starvation_delta = max(
        0.0,
        observed["starvation_area"] - baseline["starvation_area"],
    )
    makespan_loss = observed["makespan"] - baseline["makespan"]
    twt_loss = (
        observed["total_weighted_tardiness"]
        - baseline["total_weighted_tardiness"]
    )
    processing_interrupted = any(
        observed["operations"].get(key, {}).get("preemption_count", 0) > 0
        for key in affected
    ) or observed["recovery_audit"].get("lost_processing_steps", 0) > 0
    if target.get("type") == "machine_breakdown":
        processing_interrupted = processing_interrupted or any(
            finish_delay.get(key, 0.0) > 0 for key in affected
        )
    mechanism_visible = (
        max(material_lateness.values(), default=0.0) > 0
        or starvation_delta > 0
        or processing_interrupted
    )
    return {
        "event_applied": bool(event_applied),
        "affected_operations": sorted(affected),
        "downstream_operations": sorted(downstream),
        "delayed_operations": sorted(delayed),
        "critical_delayed_operations": sorted(critical_delayed),
        "material_lateness_by_operation": material_lateness,
        "finish_delay_by_operation": finish_delay,
        "starvation_area_delta": starvation_delta,
        "makespan_loss_vs_twin": float(makespan_loss),
        "twt_loss_vs_twin": float(twt_loss),
        "processing_interrupted": processing_interrupted,
        "auditable_cascade": bool(
            event_applied
            and delayed
            and critical_delayed
            and mechanism_visible
            and (makespan_loss > 0 or twt_loss > 0)
        ),
    }
