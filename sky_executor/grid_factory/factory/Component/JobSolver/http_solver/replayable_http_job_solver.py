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
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    PlanRevision,
    PlanRevisionLedger,
    build_residual_problem,
)
from sky_executor.grid_factory.factory.Component.JobSolver.template_solver.job_solver import (
    JobSolver,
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
            )
        self.plan_revision_ledger = PlanRevisionLedger()
        self.initialized = False
        self.transfer_requests: list[RoutingTask] = []
        self.time_stamp = 0
        self.task_idx = 0
        self._task_context = None

    def set_context(self, task_context: dict) -> None:
        self._task_context = task_context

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

    def request_plan_revision(
        self,
        job_observation: dict,
        recovery_level: int | str | None,
        trigger: dict,
        frozen_operations=None,
        activate: bool = False,
    ) -> PlanRevision:
        if activate and self.initialized:
            raise RuntimeError(
                "activating a dynamic plan revision requires the pending-task "
                "replacement protocol, which is not implemented yet"
            )
        problem = build_residual_problem(
            job_observation,
            self._task_context,
            frozen_operations=frozen_operations,
        )
        artifact = self.gateway.solve(problem)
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
                raise RuntimeError(
                    "plan revision has unresolved commitments and cannot "
                    "be activated"
                )
            self.transfer_requests = [
                self._routing_task(payload)
                for payload in artifact.get("transfer_requests", [])
            ]
            self.transfer_requests.sort(key=lambda task: task.ready_time)
        return revision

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
        current = self.plan_revision_ledger.current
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
            "pending_transfer_count": len(self.transfer_requests),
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
        self.plan_revision_ledger.set_state(
            state.get("plan_revision_ledger", {})
        )
        self.gateway.set_state(state.get("gateway", {}))
        self._task_context = None
