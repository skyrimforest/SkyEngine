"""Replayable residual FJSP inputs and immutable plan revisions."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from sky_executor.grid_factory.factory.Utils.recovery_level import (
    normalize_recovery_level,
    recovery_action,
)


RESIDUAL_SCHEMA_VERSION = "skycausal.residual-fjsp-problem.v1"
PLAN_REVISION_SCHEMA_VERSION = "skycausal.plan-revision.v1"
PLAN_LEDGER_SCHEMA_VERSION = "skycausal.plan-revision-ledger.v1"


def canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )


def payload_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def operation_key(job_id: int, op_id: int) -> str:
    return f"{int(job_id)}:{int(op_id)}"


def plan_decision_payload(output_artifact: dict) -> dict:
    """Exclude runtime telemetry from the reproducible plan decision hash."""
    stats = output_artifact.get("stats", {})
    return {
        "machine_actions": deepcopy(
            output_artifact.get(
                "effective_machine_actions",
                output_artifact.get("machine_actions", []),
            )
        ),
        "transfer_requests": deepcopy(
            output_artifact.get("transfer_requests", [])
        ),
        "execution_ready": output_artifact.get("execution_ready"),
        "unresolved_commitments": deepcopy(
            output_artifact.get("unresolved_commitments", [])
        ),
        "solver_status": stats.get("status"),
        "planned_makespan": stats.get("makespan"),
    }


def _task_record(
    task,
    agent_id: int | None = None,
    queue: str | None = None,
) -> dict | None:
    if task is None:
        return None
    source = getattr(task, "source", None)
    destination = getattr(task, "destination", None)
    pickup_time = float(getattr(task, "pickup_time", -1))
    finish_time = float(getattr(task, "finish_time", -1))
    if finish_time >= 0:
        phase = "finished"
    elif pickup_time >= 0:
        phase = "loaded"
    else:
        phase = "waiting_pickup"
    return {
        "task_id": int(getattr(task, "task_id", -1)),
        "operation": operation_key(task.job_id, task.op_id),
        "agent_id": agent_id,
        "queue": queue,
        "phase": phase,
        "committed": phase == "loaded",
        "source": list(source) if source is not None else None,
        "destination": (
            list(destination) if destination is not None else None
        ),
        "ready_time": float(getattr(task, "ready_time", 0.0)),
        "assign_time": float(getattr(task, "assign_time", -1.0)),
        "pickup_time": pickup_time,
        "finish_time": finish_time,
    }


def _transport_records(task_context: dict | None) -> list[dict]:
    if not task_context:
        return []
    records = []
    seen = set()
    for agent in task_context.get("agents", []) or []:
        task = getattr(agent, "current_task", None)
        if task is None:
            continue
        seen.add(id(task))
        records.append(
            _task_record(
                task,
                int(agent.id),
                queue="agent_current_task",
            )
        )
    collections = (
        ("active_transfers", task_context.get("active_transfers", [])),
        (
            "transfers_to_assign",
            task_context.get("transfers_to_assign", []),
        ),
        ("buffered_tasks", task_context.get("buffered_tasks", [])),
        ("pending_transfers", task_context.get("pending_transfers", [])),
    )
    for queue, collection in collections:
        for task in collection or []:
            identifier = id(task)
            if identifier in seen:
                continue
            seen.add(identifier)
            record = _task_record(task, queue=queue)
            if record is not None:
                records.append(record)
    return sorted(
        records,
        key=lambda item: (item["operation"], item["task_id"]),
    )


def next_transport_task_id(
    task_context: dict | None,
    *,
    minimum: int = 0,
) -> int:
    """Return an unused task ID above all observable live and historical IDs."""
    if not task_context:
        return int(minimum)

    task_ids = []
    seen = set()

    def collect(task) -> None:
        if task is None or id(task) in seen:
            return
        seen.add(id(task))
        task_id = getattr(task, "task_id", None)
        if task_id is not None and int(task_id) >= 0:
            task_ids.append(int(task_id))

    for agent in task_context.get("agents", []) or []:
        collect(getattr(agent, "current_task", None))
        for task in getattr(agent, "finished_tasks", []) or []:
            collect(task)
    for key in (
        "active_transfers",
        "transfers_to_assign",
        "buffered_tasks",
        "pending_transfers",
    ):
        for task in task_context.get(key, []) or []:
            collect(task)

    return max([int(minimum) - 1, *task_ids]) + 1


def _remaining_processing(operation, machine, elapsed: float) -> float:
    configured_remaining = getattr(operation, "remaining_proc_time", None)
    if configured_remaining is not None:
        return max(0.0, float(configured_remaining))
    duration = float(
        getattr(operation, "sampled_proc_time", None)
        or getattr(operation, "proc_time", 0.0)
    )
    if machine is not None and machine.current_op is operation:
        return max(0.0, duration - float(elapsed))
    return duration


@dataclass
class ResidualFJSPProblem:
    current_time: float
    jobs: list[dict]
    machines: list[dict]
    transports: list[dict]
    frozen_operations: list[str]
    reschedulable_operations: list[str]
    schema_version: str = RESIDUAL_SCHEMA_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def input_hash(self) -> str:
        return payload_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, payload: dict) -> "ResidualFJSPProblem":
        if payload.get("schema_version") != RESIDUAL_SCHEMA_VERSION:
            raise ValueError(
                "unsupported residual FJSP schema: "
                f"{payload.get('schema_version')!r}"
            )
        return cls(
            current_time=float(payload["current_time"]),
            jobs=deepcopy(payload.get("jobs", [])),
            machines=deepcopy(payload.get("machines", [])),
            transports=deepcopy(payload.get("transports", [])),
            frozen_operations=list(payload.get("frozen_operations", [])),
            reschedulable_operations=list(
                payload.get("reschedulable_operations", [])
            ),
        )


def build_residual_problem(
    job_observation: dict,
    task_context: dict | None = None,
    current_time: float | None = None,
    frozen_operations: Iterable[str | tuple[int, int]] | None = None,
) -> ResidualFJSPProblem:
    """Capture the complete scheduling state visible at one branch point."""
    task_context = task_context or {}
    if current_time is None:
        current_time = float(task_context.get("env_timeline", 0.0))
    transports = _transport_records(task_context)
    committed = {
        record["operation"]
        for record in transports
        if record["committed"] and record["phase"] != "finished"
    }
    explicit_frozen = set()
    for item in frozen_operations or []:
        if isinstance(item, str):
            explicit_frozen.add(item)
        else:
            explicit_frozen.add(operation_key(item[0], item[1]))

    elapsed_by_machine = {
        int(key): float(value)
        for key, value in (
            task_context.get("machine_process_time", {}) or {}
        ).items()
    }
    queue_keys = set()
    for machine in job_observation.get("machines", []):
        queue_keys.update(
            operation_key(operation.job_id, operation.op_id)
            for operation in getattr(machine, "input_queue", [])
        )

    jobs_payload = []
    frozen = set(explicit_frozen)
    reschedulable = []
    for job in sorted(
        job_observation.get("jobs", []),
        key=lambda item: int(item.job_id),
    ):
        operations = []
        for operation in sorted(job.ops, key=lambda item: int(item.op_id)):
            key = operation_key(job.job_id, operation.op_id)
            status = str(getattr(operation, "status", "PENDING"))
            if status == "FINISHED":
                commitment = "completed"
            elif status in {"PROCESSING", "SUSPENDED"}:
                commitment = "processing"
            elif key in queue_keys:
                commitment = "machine_queue"
            elif key in committed:
                commitment = "transport"
            else:
                commitment = "none"
            is_frozen = commitment != "none" or key in explicit_frozen
            if is_frozen:
                frozen.add(key)
            elif status == "PENDING":
                reschedulable.append(key)

            alternatives = [
                {
                    "machine_id": int(machine_id),
                    "processing_time": float(processing_time),
                }
                for machine_id, processing_time in (
                    operation.machine_options_with_time or []
                )
            ]
            if not alternatives:
                alternatives = [
                    {
                        "machine_id": int(machine_id),
                        "processing_time": float(operation.proc_time),
                    }
                    for machine_id in (operation.machine_options or [])
                ]
            operations.append(
                {
                    "operation": key,
                    "op_id": int(operation.op_id),
                    "predecessor": (
                        operation_key(job.job_id, operation.op_id - 1)
                        if operation.op_id > 0
                        else None
                    ),
                    "status": status,
                    "commitment": commitment,
                    "frozen": is_frozen,
                    "assigned_machine": getattr(
                        operation,
                        "assigned_machine",
                        None,
                    ),
                    "release": float(getattr(operation, "release", 0.0)),
                    "due": getattr(operation, "due", None),
                    "remaining_processing_time": (
                        float(operation.remaining_proc_time)
                        if operation.remaining_proc_time is not None
                        else None
                    ),
                    "alternatives": alternatives,
                }
            )
        jobs_payload.append(
            {
                "job_id": int(job.job_id),
                "release": float(getattr(job, "release", 0.0)),
                "due": getattr(job, "due", None),
                "priority": int(getattr(job, "priority", 0)),
                "completion_time": float(
                    getattr(job, "completion_time", -1.0)
                ),
                "operations": operations,
            }
        )

    machines_payload = []
    for machine in sorted(
        job_observation.get("machines", []),
        key=lambda item: int(item.id),
    ):
        current_operation = getattr(machine, "current_op", None)
        elapsed = elapsed_by_machine.get(int(machine.id), 0.0)
        remaining = (
            _remaining_processing(current_operation, machine, elapsed)
            if current_operation is not None
            else 0.0
        )
        repair_remaining = float(
            getattr(machine, "repair_remaining", 0.0)
        )
        machines_payload.append(
            {
                "machine_id": int(machine.id),
                "location": list(machine.location),
                "status": str(getattr(machine, "status", "OK")),
                "repair_remaining": repair_remaining,
                "current_operation": (
                    operation_key(
                        current_operation.job_id,
                        current_operation.op_id,
                    )
                    if current_operation is not None
                    else None
                ),
                "current_operation_elapsed": elapsed,
                "available_at": float(current_time)
                + repair_remaining
                + remaining,
                "input_queue": [
                    operation_key(operation.job_id, operation.op_id)
                    for operation in getattr(machine, "input_queue", [])
                ],
            }
        )

    return ResidualFJSPProblem(
        current_time=float(current_time),
        jobs=jobs_payload,
        machines=machines_payload,
        transports=transports,
        frozen_operations=sorted(frozen),
        reschedulable_operations=sorted(reschedulable),
    )


@dataclass
class PlanRevision:
    revision_id: str
    revision_number: int
    parent_revision_id: str | None
    created_at: float
    trigger: dict
    recovery_level: int | None
    recovery_action: str | None
    solver: dict
    input_problem: dict
    input_hash: str
    output_artifact: dict
    output_hash: str
    artifact_hash: str
    frozen_operations: list[str]
    activation: dict | None = None
    status: str = "solved"
    schema_version: str = PLAN_REVISION_SCHEMA_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "PlanRevision":
        if payload.get("schema_version") != PLAN_REVISION_SCHEMA_VERSION:
            raise ValueError(
                "unsupported plan revision schema: "
                f"{payload.get('schema_version')!r}"
            )
        values = deepcopy(payload)
        values.pop("schema_version", None)
        values.setdefault("activation", None)
        return cls(**values)

    def schedule_audit(self) -> dict:
        artifact = self.output_artifact
        if artifact.get("schedule_audit"):
            audit = deepcopy(artifact["schedule_audit"])
        else:
            actions = artifact.get("machine_actions", [])
            audit = {
                "machine_assignments": {
                    operation_key(action["job_id"], action["op_id"]): int(
                        action["machine_id"]
                    )
                    for action in actions
                },
                "operation_order": {},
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
            by_machine = {}
            for action in sorted(
                actions,
                key=lambda item: (
                    int(item["machine_id"]),
                    float(item["start_time"]),
                ),
            ):
                by_machine.setdefault(str(action["machine_id"]), []).append(
                    operation_key(action["job_id"], action["op_id"])
                )
            audit["operation_order"] = by_machine
        return {
            "initialized": True,
            "plan_revision_id": self.revision_id,
            **audit,
        }


@dataclass
class PlanRevisionLedger:
    revisions: list[PlanRevision] = field(default_factory=list)

    @property
    def current(self) -> PlanRevision | None:
        return self.revisions[-1] if self.revisions else None

    def latest_activated(
        self,
        before_revision: int | None = None,
    ) -> PlanRevision | None:
        candidates = (
            self.revisions
            if before_revision is None
            else self.revisions[: int(before_revision)]
        )
        for revision in reversed(candidates):
            if revision.status == "activated":
                return revision
            if (
                revision.revision_number == 0
                and revision.status == "solved"
                and revision.trigger.get("type") == "initial_schedule"
            ):
                # Backward compatibility for snapshots created before the
                # explicit activation status was introduced.
                return revision
        return None

    def append(
        self,
        problem: ResidualFJSPProblem,
        output_artifact: dict,
        solver: dict,
        trigger: dict,
        recovery_level: int | str | None,
        status: str = "solved",
    ) -> PlanRevision:
        level = (
            normalize_recovery_level(recovery_level)
            if recovery_level is not None
            else None
        )
        revision_number = len(self.revisions)
        output = deepcopy(output_artifact)
        output_hash = payload_sha256(plan_decision_payload(output))
        artifact_hash = payload_sha256(output)
        revision = PlanRevision(
            revision_id=(
                f"revision-{revision_number:04d}-{output_hash[:12]}"
            ),
            revision_number=revision_number,
            parent_revision_id=(
                self.current.revision_id if self.current is not None else None
            ),
            created_at=float(problem.current_time),
            trigger=deepcopy(trigger),
            recovery_level=int(level) if level is not None else None,
            recovery_action=(
                recovery_action(level) if level is not None else None
            ),
            solver=deepcopy(solver),
            input_problem=problem.to_dict(),
            input_hash=problem.input_hash,
            output_artifact=output,
            output_hash=output_hash,
            artifact_hash=artifact_hash,
            frozen_operations=list(problem.frozen_operations),
            status=status,
        )
        self.revisions.append(revision)
        return revision

    def get_state(self) -> dict:
        return {
            "schema_version": PLAN_LEDGER_SCHEMA_VERSION,
            "revisions": [
                revision.to_dict() for revision in self.revisions
            ],
        }

    def set_state(self, state: dict) -> None:
        if state.get("schema_version") != PLAN_LEDGER_SCHEMA_VERSION:
            raise ValueError(
                "unsupported plan ledger schema: "
                f"{state.get('schema_version')!r}"
            )
        self.revisions = [
            PlanRevision.from_dict(payload)
            for payload in state.get("revisions", [])
        ]
