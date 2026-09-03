"""Replayable online FJSP solver backed by stateless plan artifacts."""

from __future__ import annotations

import os
from copy import deepcopy

from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    OnlineFJSPGateway,
)
from sky_executor.grid_factory.factory.Component.JobSolver.job_solver_factory import (
    JobSolverFactory,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_activation import (
    PlanRevisionActivator,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    PlanRevision,
    PlanRevisionLedger,
    build_residual_problem,
    next_transport_task_id,
    operation_key,
)
from sky_executor.grid_factory.factory.Component.JobSolver.template_solver.job_solver import (
    JobSolver,
)
from sky_executor.grid_factory.factory.Component.solver_protocol import (
    ExpectedSolverFailure,
    SolverStatus,
)
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask


@JobSolverFactory.register_solver("online_fjsp")
class ReplayableHTTPJobSolver(JobSolver):
    """Fetch complete schedules once and replay them from local state."""

    STATE_SCHEMA_VERSION = "skycausal.replayable-http-job-solver-state.v1"

    def __init__(
        self,
        service_url: str = os.getenv(
            "FJSP_SERVICE_URL",
            "http://localhost:8002",
        ),
        algorithm: str = "cp_sat",
        config: dict | None = None,
        timeout: float = float(os.getenv("HTTP_TIMEOUT", 600)),
        gateway: OnlineFJSPGateway | None = None,
        request_id_prefix: str | None = None,
        **_kwargs,
    ):
        super().__init__()
        self.algorithm = algorithm
        requested_config = {
            "time_limit": 30,
            "num_workers": 1,
            "seed": 42,
            **(config or {}),
        }
        if gateway is not None:
            self.gateway = gateway
            self.service_url = gateway.service_url
            self.solver_config = deepcopy(gateway.config)
            self.timeout = gateway.timeout
        else:
            self.service_url = service_url.rstrip("/")
            self.solver_config = requested_config
            self.timeout = float(timeout)
            self.gateway = OnlineFJSPGateway(
                service_url=self.service_url,
                config=self.solver_config,
                timeout=self.timeout,
                request_id_prefix=request_id_prefix,
            )
        self.plan_revision_ledger = PlanRevisionLedger()
        self.initialized = False
        self.transfer_requests: list[RoutingTask] = []
        self.time_stamp = 0
        self.task_idx = 0
        self._task_context = None
        self.repair_failure_count = 0
        self.repair_failure_events = []

    def set_context(self, task_context: dict) -> None:
        self._task_context = task_context
        self.task_idx = next_transport_task_id(
            task_context,
            minimum=self.task_idx,
        )

    def _routing_task(self, payload: dict) -> RoutingTask:
        source = payload.get("source")
        destination = payload.get("destination")
        task = RoutingTask(
            task_id=self.task_idx,
            job_id=int(payload["job_id"]),
            op_id=int(payload["op_id"]),
            source=tuple(source) if source is not None else None,
            destination=(
                tuple(destination) if destination is not None else None
            ),
            candidate_machines=[
                int(machine_id)
                for machine_id in payload.get("candidate_machines", [])
            ],
            ready_time=float(payload["ready_time"]),
        )
        self.task_idx += 1
        return task

    @staticmethod
    def _schedule_audit(machine_actions: list[dict]) -> dict:
        actions = sorted(
            machine_actions,
            key=lambda item: (
                int(item["machine_id"]),
                float(item["start_time"]),
                int(item["job_id"]),
                int(item["op_id"]),
            ),
        )
        operation_order = {}
        for action in actions:
            operation_order.setdefault(
                str(action["machine_id"]),
                [],
            ).append(operation_key(action["job_id"], action["op_id"]))
        return {
            "initialized": True,
            "machine_assignments": {
                operation_key(action["job_id"], action["op_id"]): int(
                    action["machine_id"]
                )
                for action in actions
            },
            "operation_order": operation_order,
            "planned_start_times": {
                operation_key(action["job_id"], action["op_id"]): float(
                    action["start_time"]
                )
                for action in actions
            },
            "planned_finish_times": {
                operation_key(action["job_id"], action["op_id"]): float(
                    action["expected_end"]
                )
                for action in actions
            },
            "planned_makespan": max(
                (
                    float(action["expected_end"])
                    for action in actions
                ),
                default=0.0,
            ),
        }

    def _merge_effective_schedule(self, artifact: dict, affected: set[str]) -> None:
        current = self.plan_revision_ledger.latest_activated()
        if current is None:
            return
        base = current.output_artifact.get(
            "effective_machine_actions",
            current.output_artifact.get("machine_actions", []),
        )
        effective = [
            deepcopy(action)
            for action in base
            if operation_key(action["job_id"], action["op_id"])
            not in affected
        ]
        effective.extend(
            deepcopy(artifact.get("machine_actions", []))
        )
        effective.sort(
            key=lambda item: (
                float(item["start_time"]),
                int(item["job_id"]),
                int(item["op_id"]),
            )
        )
        artifact["effective_machine_actions"] = effective
        artifact["schedule_audit"] = self._schedule_audit(effective)

    def request_plan_revision(
        self,
        job_observation: dict,
        recovery_level: int | str | None,
        trigger: dict,
        frozen_operations=None,
        activate: bool = False,
        activation_env=None,
        route_solver=None,
    ) -> PlanRevision:
        if activate and self.initialized and activation_env is None:
            raise RuntimeError(
                "dynamic plan activation requires the execution environment"
            )
        problem = build_residual_problem(
            job_observation,
            self._task_context,
            frozen_operations=frozen_operations,
        )
        artifact = self.gateway.solve(problem)
        self._merge_effective_schedule(
            artifact,
            set(problem.reschedulable_operations),
        )
        revision = self.plan_revision_ledger.append(
            problem=problem,
            output_artifact=artifact,
            solver={
                "solver_type": "online_fjsp_gateway",
                "algorithm": self.algorithm,
                "service_url": self.service_url,
                "config": deepcopy(self.solver_config),
            },
            trigger=trigger,
            recovery_level=recovery_level,
        )
        if activate:
            if not artifact.get("execution_ready", False):
                revision.status = "activation_failed"
                revision.activation = {
                    "status": "activation_failed",
                    "timeline": int(problem.current_time),
                    "rollback_reason": (
                        "plan revision has unresolved commitments"
                    ),
                }
                raise ExpectedSolverFailure(
                    SolverStatus.INFEASIBLE,
                    "plan revision has unresolved commitments and cannot "
                    "be activated",
                    diagnostics={
                        "failure_type": "unsafe_unresolved_commitments",
                        "unresolved_commitments": deepcopy(
                            artifact.get("unresolved_commitments", [])
                        ),
                        "revision_id": revision.revision_id,
                    },
                )
            if self.initialized:
                PlanRevisionActivator(self).activate(
                    activation_env,
                    revision,
                    route_solver=route_solver,
                )
            else:
                self.transfer_requests = [
                    self._routing_task(payload)
                    for payload in artifact.get("transfer_requests", [])
                ]
                self.transfer_requests.sort(key=lambda task: task.ready_time)
                revision.status = "activated"
        return revision

    def _partial_repair_scope(
        self,
        job_observation: dict,
        failed_machine_id: int,
    ) -> tuple[list[str], list[str]]:
        problem = build_residual_problem(
            job_observation,
            self._task_context,
        )
        reschedulable = set(problem.reschedulable_operations)
        active_revision = self.plan_revision_ledger.latest_activated()
        assignments = (
            active_revision.schedule_audit().get(
                "machine_assignments",
                {},
            )
            if active_revision is not None
            else {}
        )
        affected_start = {}
        for job in problem.jobs:
            job_id = int(job["job_id"])
            for operation in job["operations"]:
                key = operation["operation"]
                if (
                    key in reschedulable
                    and assignments.get(key) is not None
                    and int(assignments[key]) == int(failed_machine_id)
                ):
                    affected_start[job_id] = min(
                        affected_start.get(job_id, int(operation["op_id"])),
                        int(operation["op_id"]),
                    )

        failed_machine = next(
            (
                machine
                for machine in problem.machines
                if int(machine["machine_id"]) == int(failed_machine_id)
            ),
            None,
        )
        if failed_machine is not None:
            committed_keys = [
                failed_machine.get("current_operation"),
                *failed_machine.get("input_queue", []),
            ]
            for committed_key in committed_keys:
                if committed_key is None:
                    continue
                job_id, op_id = (
                    int(value) for value in committed_key.split(":")
                )
                successors = [
                    int(key.split(":")[1])
                    for key in reschedulable
                    if int(key.split(":")[0]) == job_id
                    and int(key.split(":")[1]) > op_id
                ]
                if successors:
                    affected_start[job_id] = min(
                        affected_start.get(job_id, min(successors)),
                        min(successors),
                    )

        scope = set()
        for job_id in affected_start:
            job_operations = sorted(
                (
                    key
                    for key in reschedulable
                    if int(key.split(":")[0]) == job_id
                ),
                key=lambda key: int(key.split(":")[1]),
            )
            if job_operations:
                scope.update(job_operations)
        frozen = sorted(reschedulable - scope)
        return sorted(scope), frozen

    def request_partial_schedule_repair(
        self,
        job_observation: dict,
        execution_env,
        route_solver,
        failed_machine_id: int,
        trigger: dict,
    ) -> PlanRevision | None:
        scope, frozen = self._partial_repair_scope(
            job_observation,
            failed_machine_id,
        )
        if not scope:
            return None
        scoped_trigger = {
            **deepcopy(trigger),
            "repair_scope": scope,
            "failed_machine_id": int(failed_machine_id),
        }
        revision = self.request_plan_revision(
            job_observation,
            recovery_level=3,
            trigger=scoped_trigger,
            frozen_operations=frozen,
            activate=True,
            activation_env=execution_env,
            route_solver=route_solver,
        )
        return revision

    def handle_events(
        self,
        events,
        *,
        job_observation: dict,
        execution_env,
        route_solver,
    ) -> list[dict]:
        """Apply explicit residual repair for machine-breakdown events."""
        results = []
        for event in events:
            if event.get("type") != "machine_breakdown":
                continue
            payload = event.get("payload", event)
            machine_id = int(payload["machine_id"])
            trigger = {
                **deepcopy(dict(event)),
                "machine_id": machine_id,
            }
            try:
                revision = self.request_partial_schedule_repair(
                    job_observation,
                    execution_env,
                    route_solver,
                    machine_id,
                    trigger=trigger,
                )
            except RuntimeError as exc:
                current = self.plan_revision_ledger.current
                if (
                    current is None
                    or current.status != "activation_failed"
                    or not current.output_artifact.get(
                        "unresolved_commitments"
                    )
                ):
                    raise
                failed = self.plan_revision_ledger.revisions.pop()
                self.repair_failure_count += 1
                failure = {
                    "event_type": "machine_breakdown",
                    "machine_id": machine_id,
                    "repair_applied": False,
                    "failure_type": "unsafe_unresolved_commitments",
                    "unresolved_commitments": deepcopy(
                        failed.output_artifact.get(
                            "unresolved_commitments",
                            [],
                        )
                    ),
                    "message": str(exc),
                }
                self.repair_failure_events.append(deepcopy(failure))
                results.append(failure)
                continue
            results.append(
                {
                    "event_type": "machine_breakdown",
                    "machine_id": machine_id,
                    "repair_applied": revision is not None,
                    "revision_id": (
                        revision.revision_id
                        if revision is not None
                        else None
                    ),
                }
            )
        return results

    def plan(self, obs: dict) -> dict:
        if self._task_context is not None:
            self.time_stamp = int(
                self._task_context.get("env_timeline", self.time_stamp)
            )
        else:
            self.time_stamp += 1
        if not self.initialized:
            self.request_plan_revision(
                obs,
                recovery_level=None,
                trigger={"type": "initial_schedule"},
                activate=True,
            )
            self.initialized = True

        ready = []
        while (
            self.transfer_requests
            and self.transfer_requests[0].ready_time
            <= float(self.time_stamp) + 1e-6
        ):
            ready.append(self.transfer_requests.pop(0))
        return {"transfer_requests": ready}

    def get_schedule_audit(self) -> dict:
        current = self.plan_revision_ledger.latest_activated()
        if current is None:
            return {
                "initialized": False,
                "machine_assignments": {},
                "operation_order": {},
                "planned_makespan": None,
            }
        return current.schedule_audit()

    def get_plan_revisions(self) -> list[dict]:
        return [
            revision.to_dict()
            for revision in self.plan_revision_ledger.revisions
        ]

    def get_diagnostics(self) -> dict:
        active = self.plan_revision_ledger.latest_activated()
        return {
            **self.gateway.diagnostics(),
            "plan_revision_count": len(
                self.plan_revision_ledger.revisions
            ),
            "current_plan_revision_id": (
                self.plan_revision_ledger.current.revision_id
                if self.plan_revision_ledger.current is not None
                else None
            ),
            "active_plan_revision_id": (
                active.revision_id if active is not None else None
            ),
            "pending_transfer_count": len(self.transfer_requests),
            "repair_failure_count": self.repair_failure_count,
            "repair_failure_events": deepcopy(
                self.repair_failure_events
            ),
        }

    def get_state(self) -> dict:
        return {
            "schema_version": self.STATE_SCHEMA_VERSION,
            "service_url": self.service_url,
            "algorithm": self.algorithm,
            "solver_config": deepcopy(self.solver_config),
            "timeout": self.timeout,
            "initialized": self.initialized,
            "transfer_requests": deepcopy(self.transfer_requests),
            "time_stamp": self.time_stamp,
            "task_idx": self.task_idx,
            "repair_failure_count": self.repair_failure_count,
            "repair_failure_events": deepcopy(
                self.repair_failure_events
            ),
            "plan_revision_ledger": (
                self.plan_revision_ledger.get_state()
            ),
            "gateway": self.gateway.get_state(),
        }

    def set_state(self, state: dict) -> None:
        if state.get("schema_version") != self.STATE_SCHEMA_VERSION:
            raise ValueError(
                "unsupported replayable HTTP job-solver state schema: "
                f"{state.get('schema_version')!r}"
            )
        self.service_url = str(state["service_url"]).rstrip("/")
        self.algorithm = str(state.get("algorithm", self.algorithm))
        self.solver_config = deepcopy(state.get("solver_config", {}))
        self.timeout = float(state.get("timeout", self.timeout))
        self.initialized = bool(state.get("initialized", False))
        self.transfer_requests = deepcopy(
            state.get("transfer_requests", [])
        )
        self.time_stamp = int(state.get("time_stamp", 0))
        self.task_idx = int(state.get("task_idx", 0))
        self.repair_failure_count = int(
            state.get("repair_failure_count", 0)
        )
        self.repair_failure_events = deepcopy(
            state.get("repair_failure_events", [])
        )
        self.plan_revision_ledger.set_state(
            state.get("plan_revision_ledger", {})
        )
        self.gateway.set_state(state.get("gateway", {}))
        self._task_context = None
