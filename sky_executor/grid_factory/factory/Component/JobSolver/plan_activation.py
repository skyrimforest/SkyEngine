"""Atomic activation of a partial online FJSP plan revision."""

from __future__ import annotations

from copy import deepcopy

from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    PlanRevision,
    operation_key,
)


class PlanActivationError(RuntimeError):
    pass


def _task_operation(task) -> str:
    return operation_key(task.job_id, task.op_id)


def _execution_environment(penv):
    current = penv
    while not {
        "jobs",
        "buffered_tasks",
        "agv_current_task",
    }.issubset(vars(current)):
        wrapped = getattr(current, "env", None)
        if wrapped is None:
            # GridFactoryEnv 包装层暴露的是 pogema_env 而非 env
            wrapped = getattr(current, "pogema_env", None)
        if wrapped is None:
            raise PlanActivationError(
                "cannot locate the task execution environment"
            )
        current = wrapped
    return current


def _component_state(component):
    if component is None:
        return None
    if hasattr(component, "get_state"):
        return ("state", deepcopy(component.get_state()))
    return ("attributes", deepcopy(vars(component)))


def _restore_component(component, snapshot) -> None:
    if component is None or snapshot is None:
        return
    kind, state = snapshot
    if kind == "state":
        component.set_state(deepcopy(state))
        return
    vars(component).clear()
    vars(component).update(deepcopy(state))


def invalidate_route_solver(route_solver) -> None:
    """Drop cached goals, paths and stall state after task replacement."""
    if route_solver is None:
        return
    seen = set()
    stack = [route_solver]
    while stack:
        solver = stack.pop()
        if solver is None or id(solver) in seen:
            continue
        seen.add(id(solver))
        for child_name in ("primary", "fallback"):
            child = getattr(solver, child_name, None)
            if child is not None:
                stack.append(child)
        for attribute, value in (
            ("_goal_signature", None),
            ("_expected_positions", None),
            ("_obstacle_signature", None),
            ("_pibt_signature", None),
            ("_assigned_goals", None),
            ("_steps_since_replan", 0),
            ("_fallback_remaining", 0),
            ("_fallback_reason", None),
        ):
            if hasattr(solver, attribute):
                setattr(solver, attribute, value)
        if hasattr(solver, "_paths"):
            solver._paths = None
        if hasattr(solver, "_progress"):
            solver._progress = {}
        for agent in getattr(solver, "agents", None) or []:
            if hasattr(agent, "reset"):
                agent.reset()


class PlanRevisionActivator:
    """Replace cancellable transports while preserving physical commitments."""

    def __init__(self, job_solver):
        self.job_solver = job_solver

    @staticmethod
    def _affected_operations(revision: PlanRevision) -> set[str]:
        return set(
            revision.input_problem.get("reschedulable_operations", [])
        )

    @staticmethod
    def _operation_lookup(penv) -> dict[str, object]:
        return {
            operation_key(job.job_id, operation.op_id): operation
            for job in penv.jobs
            for operation in job.ops
        }

    @staticmethod
    def _all_live_tasks(penv, job_solver) -> list:
        tasks = []
        seen = set()
        collections = [
            getattr(job_solver, "transfer_requests", []),
            getattr(penv, "pending_transfers", []),
            getattr(penv, "buffered_tasks", []),
            getattr(penv, "transfers_to_assign", []),
            getattr(penv, "active_transfers", []),
            getattr(penv, "agv_current_task", []),
        ]
        for collection in collections:
            for task in collection or []:
                if task is None or id(task) in seen:
                    continue
                seen.add(id(task))
                tasks.append(task)
        return tasks

    def _preflight(self, penv, revision: PlanRevision) -> dict:
        affected = self._affected_operations(revision)
        if not affected:
            raise PlanActivationError(
                "plan revision has no reschedulable operations"
            )
        artifact = revision.output_artifact
        if not artifact.get("execution_ready", False):
            raise PlanActivationError(
                "plan revision has unresolved physical commitments"
            )

        actions = artifact.get("machine_actions", [])
        transfers = artifact.get("transfer_requests", [])
        action_map = {
            operation_key(action["job_id"], action["op_id"]): action
            for action in actions
        }
        transfer_map = {
            operation_key(task["job_id"], task["op_id"]): task
            for task in transfers
        }
        if len(action_map) != len(actions) or len(transfer_map) != len(
            transfers
        ):
            raise PlanActivationError(
                "plan revision contains duplicate operation decisions"
            )
        if set(action_map) != affected or set(transfer_map) != affected:
            raise PlanActivationError(
                "plan revision does not exactly cover its repair scope"
            )

        operations = self._operation_lookup(penv)
        missing = affected - set(operations)
        if missing:
            raise PlanActivationError(
                f"unknown operations in repair scope: {sorted(missing)}"
            )

        queued = {
            operation_key(operation.job_id, operation.op_id)
            for machine in penv.machines
            for operation in getattr(machine, "input_queue", [])
        }
        processing = {
            operation_key(machine.current_op.job_id, machine.current_op.op_id)
            for machine in penv.machines
            if machine.current_op is not None
        }
        forbidden = affected & (queued | processing)
        if forbidden:
            raise PlanActivationError(
                "repair scope contains queued or processing operations: "
                f"{sorted(forbidden)}"
            )

        for key in affected:
            operation = operations[key]
            if operation.status != "PENDING":
                raise PlanActivationError(
                    f"{key} is {operation.status}, expected PENDING"
                )
            action = action_map[key]
            candidate_ids = {
                int(machine_id)
                for machine_id, _processing_time in (
                    operation.machine_options_with_time or []
                )
            } or {
                int(machine_id)
                for machine_id in (operation.machine_options or [])
            }
            if int(action["machine_id"]) not in candidate_ids:
                raise PlanActivationError(
                    f"{key} assigned to a non-candidate machine"
                )
            transfer = transfer_map[key]
            machine_id = int(action["machine_id"])
            machine = next(
                (
                    item
                    for item in penv.machines
                    if int(item.id) == machine_id
                ),
                None,
            )
            if machine is None:
                raise PlanActivationError(
                    f"{key} assigned to unknown machine {machine_id}"
                )
            destination = tuple(transfer.get("destination") or ())
            valid_destinations = {
                (machine_id, 0),
                tuple(machine.location),
            }
            if destination not in valid_destinations:
                raise PlanActivationError(
                    f"{key} transfer destination does not match machine action"
                )
            transfer_candidates = {
                int(candidate)
                for candidate in transfer.get("candidate_machines", [])
            }
            if transfer_candidates and machine_id not in transfer_candidates:
                raise PlanActivationError(
                    f"{key} transfer candidates do not contain machine action"
                )

        for task in self._all_live_tasks(penv, self.job_solver):
            if (
                _task_operation(task) in affected
                and bool(getattr(task, "is_loaded", False))
            ):
                raise PlanActivationError(
                    f"{_task_operation(task)} already has loaded material"
                )
        return {
            "affected": affected,
            "action_map": action_map,
            "transfer_map": transfer_map,
            "operations": operations,
        }

    @staticmethod
    def _filter_tasks(tasks: list, affected: set[str]) -> tuple[list, list]:
        retained = []
        cancelled = []
        for task in tasks or []:
            if _task_operation(task) in affected:
                cancelled.append(task)
            else:
                retained.append(task)
        return retained, cancelled

    @staticmethod
    def _parent_assignments(job_solver, revision: PlanRevision) -> dict:
        parent = job_solver.plan_revision_ledger.latest_activated(
            before_revision=revision.revision_number,
        )
        if parent is None:
            return {}
        return parent.schedule_audit().get("machine_assignments", {})

    def _apply(
        self,
        penv,
        route_solver,
        revision: PlanRevision,
        prepared: dict,
    ) -> dict:
        affected = prepared["affected"]
        cancelled_tasks = []
        released_agents = []
        existing_task_ids = {
            int(task.task_id)
            for task in self._all_live_tasks(penv, self.job_solver)
        }
        existing_task_ids.update(
            int(task.task_id)
            for tasks in getattr(penv, "agv_finished_tasks", [])
            for task in tasks
        )

        for attribute in (
            "pending_transfers",
            "buffered_tasks",
            "transfers_to_assign",
            "active_transfers",
        ):
            retained, cancelled = self._filter_tasks(
                list(getattr(penv, attribute, [])),
                affected,
            )
            setattr(penv, attribute, retained)
            cancelled_tasks.extend(cancelled)

        for agent_id, task in enumerate(list(penv.agv_current_task)):
            if task is None or _task_operation(task) not in affected:
                continue
            if task.is_loaded:
                raise PlanActivationError(
                    f"{_task_operation(task)} became loaded during activation"
                )
            penv.agv_current_task[agent_id] = None
            position = tuple(penv.grid.positions_xy[agent_id])
            penv.grid.finishes_xy[agent_id] = position
            released_agents.append(agent_id)
            cancelled_tasks.append(task)

        retained, cancelled = self._filter_tasks(
            list(self.job_solver.transfer_requests),
            affected,
        )
        self.job_solver.transfer_requests = retained
        cancelled_tasks.extend(cancelled)

        affected_tuples = {
            tuple(int(value) for value in key.split(":"))
            for key in affected
        }
        for machine in penv.machines:
            machine.urgent_reservations.difference_update(affected_tuples)

        parent_assignments = self._parent_assignments(
            self.job_solver,
            revision,
        )
        machine_changes = []
        for key, action in prepared["action_map"].items():
            machine_id = int(action["machine_id"])
            operation = prepared["operations"][key]
            operation.assigned_machine = machine_id
            old_machine = parent_assignments.get(key)
            if old_machine is None or int(old_machine) != machine_id:
                machine_changes.append(
                    {
                        "operation": key,
                        "from_machine": old_machine,
                        "to_machine": machine_id,
                    }
                )

        replacements = []
        for key in sorted(affected):
            task = self.job_solver._routing_task(
                prepared["transfer_map"][key]
            )
            operation = prepared["operations"][key]
            task.priority = int(getattr(operation, "priority", 0))
            task.create_time = float(penv.env_timeline)
            replacements.append(task)
        replacement_ids = [int(task.task_id) for task in replacements]
        if (
            len(replacement_ids) != len(set(replacement_ids))
            or set(replacement_ids) & existing_task_ids
        ):
            raise PlanActivationError(
                "replacement task ids are not globally unique"
            )
        self.job_solver.transfer_requests.extend(replacements)
        self.job_solver.transfer_requests.sort(
            key=lambda task: (
                float(task.ready_time),
                int(task.job_id),
                int(task.op_id),
            )
        )

        invalidate_route_solver(route_solver)
        cancelled_by_id = {
            int(task.task_id): task for task in cancelled_tasks
        }
        return {
            "status": "activated",
            "timeline": int(penv.env_timeline),
            "affected_operations": sorted(affected),
            "cancelled_task_ids": sorted(cancelled_by_id),
            "released_agent_ids": sorted(set(released_agents)),
            "replacement_task_ids": [
                int(task.task_id) for task in replacements
            ],
            "machine_assignment_changes": machine_changes,
            "route_cache_invalidated": route_solver is not None,
            "rollback_reason": None,
        }

    def activate(
        self,
        penv,
        revision: PlanRevision,
        route_solver=None,
    ) -> dict:
        penv = _execution_environment(penv)
        try:
            prepared = self._preflight(penv, revision)
        except Exception as exc:
            revision.status = "activation_failed"
            revision.activation = {
                "status": "activation_failed",
                "timeline": int(penv.env_timeline),
                "rollback_reason": str(exc),
            }
            if isinstance(exc, PlanActivationError):
                raise
            raise PlanActivationError(str(exc)) from exc

        environment_state = deepcopy(penv.get_state())
        future_transfers = deepcopy(self.job_solver.transfer_requests)
        task_idx = int(self.job_solver.task_idx)
        route_state = _component_state(route_solver)
        try:
            activation = self._apply(
                penv,
                route_solver,
                revision,
                prepared,
            )
        except Exception as exc:
            penv.set_state(environment_state)
            self.job_solver.transfer_requests = future_transfers
            self.job_solver.task_idx = task_idx
            _restore_component(route_solver, route_state)
            revision.status = "activation_failed"
            revision.activation = {
                "status": "activation_failed",
                "timeline": int(penv.env_timeline),
                "affected_operations": sorted(prepared["affected"]),
                "rollback_reason": str(exc),
            }
            if isinstance(exc, PlanActivationError):
                raise
            raise PlanActivationError(str(exc)) from exc

        revision.status = "activated"
        revision.activation = activation
        return deepcopy(activation)
