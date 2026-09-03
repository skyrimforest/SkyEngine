"""Branch certification and depth-1 counterfactual rollout evaluation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
import random
from time import perf_counter
from typing import Any

import numpy as np

from experiment.skycausal.rollout_horizon import (
    finished_operation_count,
    remaining_job_chain_lower_bound,
)
from experiment.skycausal.solver_recipe import (
    SolverRecipe,
    canonical_hash,
)
from experiment.skycausal.sequential.search_state import (
    RecipeRuntimeSnapshot,
)
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)
from sky_executor.grid_factory.factory.Component.solver_protocol import (
    LegacySolverAdapter,
    SolverResult,
    SolverStatus,
)
from sky_executor.grid_factory.factory.snapshot import (
    ExogenousTape,
    normalize_exogenous_tape,
)


CERTIFICATION_SCHEMA_VERSION = "skycausal.branch-certification.v1"
EVALUATION_SCHEMA_VERSION = "skycausal.candidate-evaluation.v1"
ROLLOUT_CONFIG_SCHEMA_VERSION = "skycausal.rollout-config.v1"


class RolloutStatus(str, Enum):
    TERMINAL_SUCCESS = "TERMINAL_SUCCESS"
    HORIZON_REACHED = "HORIZON_REACHED"
    DEADLOCK = "DEADLOCK"
    INFEASIBLE = "INFEASIBLE"
    NO_PATH = "NO_PATH"
    NO_ASSIGNMENT = "NO_ASSIGNMENT"
    TIMEOUT = "TIMEOUT"
    UNSUPPORTED = "UNSUPPORTED"
    ERROR = "ERROR"
    MAX_STEPS = "MAX_STEPS"


_SOLVER_TO_ROLLOUT_STATUS = {
    SolverStatus.INFEASIBLE: RolloutStatus.INFEASIBLE,
    SolverStatus.NO_PATH: RolloutStatus.NO_PATH,
    SolverStatus.NO_ASSIGNMENT: RolloutStatus.NO_ASSIGNMENT,
    SolverStatus.TIMEOUT: RolloutStatus.TIMEOUT,
    SolverStatus.UNSUPPORTED: RolloutStatus.UNSUPPORTED,
    SolverStatus.ERROR: RolloutStatus.ERROR,
    SolverStatus.INVALID_INPUT: RolloutStatus.ERROR,
}


@dataclass(frozen=True)
class RolloutConfig:
    until_terminal: bool = False
    horizon_steps: int | None = 20
    max_steps: int = 256
    deadlock_patience_steps: int = 24
    unfinished_job_weight: float = 100.0
    unfinished_operation_weight: float = 10.0
    pending_transfer_weight: float = 2.0
    active_transfer_weight: float = 1.0
    remaining_work_weight: float = 1.0
    remaining_transport_weight: float = 0.1

    def __post_init__(self) -> None:
        if int(self.max_steps) <= 0:
            raise ValueError("max_steps must be positive")
        if int(self.deadlock_patience_steps) <= 0:
            raise ValueError("deadlock_patience_steps must be positive")
        object.__setattr__(self, "max_steps", int(self.max_steps))
        object.__setattr__(
            self,
            "deadlock_patience_steps",
            int(self.deadlock_patience_steps),
        )
        if self.until_terminal:
            if self.horizon_steps is not None:
                raise ValueError(
                    "terminal rollout must set horizon_steps=None"
                )
        else:
            if self.horizon_steps is None or int(self.horizon_steps) <= 0:
                raise ValueError(
                    "truncated rollout requires positive horizon_steps"
                )
            if int(self.horizon_steps) > self.max_steps:
                raise ValueError(
                    "horizon_steps must not exceed max_steps"
                )
            object.__setattr__(
                self,
                "horizon_steps",
                int(self.horizon_steps),
            )
        for name in (
            "unfinished_job_weight",
            "unfinished_operation_weight",
            "pending_transfer_weight",
            "active_transfer_weight",
            "remaining_work_weight",
            "remaining_transport_weight",
        ):
            value = float(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must not be negative")
            object.__setattr__(self, name, value)

    @classmethod
    def terminal(
        cls,
        *,
        max_steps: int = 256,
        deadlock_patience_steps: int = 24,
    ) -> "RolloutConfig":
        return cls(
            until_terminal=True,
            horizon_steps=None,
            max_steps=max_steps,
            deadlock_patience_steps=deadlock_patience_steps,
        )

    @classmethod
    def truncated(
        cls,
        horizon_steps: int,
        *,
        max_steps: int | None = None,
        deadlock_patience_steps: int = 24,
    ) -> "RolloutConfig":
        return cls(
            until_terminal=False,
            horizon_steps=horizon_steps,
            max_steps=(
                int(max_steps)
                if max_steps is not None
                else int(horizon_steps)
            ),
            deadlock_patience_steps=deadlock_patience_steps,
        )

    @property
    def config_hash(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ROLLOUT_CONFIG_SCHEMA_VERSION,
            "until_terminal": self.until_terminal,
            "horizon_steps": self.horizon_steps,
            "max_steps": self.max_steps,
            "deadlock_patience_steps": self.deadlock_patience_steps,
            "score_weights": {
                "unfinished_job": self.unfinished_job_weight,
                "unfinished_operation": self.unfinished_operation_weight,
                "pending_transfer": self.pending_transfer_weight,
                "active_transfer": self.active_transfer_weight,
                "remaining_work": self.remaining_work_weight,
                "remaining_transport": self.remaining_transport_weight,
            },
        }


@dataclass
class RuntimeDecision:
    actions: dict[str, Any] | None
    job_result: SolverResult
    assigner_result: SolverResult | None
    mapf_result: SolverResult | None

    @property
    def results(self) -> tuple[SolverResult, ...]:
        return tuple(
            result
            for result in (
                self.job_result,
                self.assigner_result,
                self.mapf_result,
            )
            if result is not None
        )

    @property
    def solver_runtime_ms(self) -> float:
        return sum(
            float(result.runtime_ms or 0.0)
            for result in self.results
        )

    @property
    def fallback_used(self) -> bool:
        return any(result.fallback_used for result in self.results)

    @property
    def failure(self) -> SolverResult | None:
        return next(
            (
                result
                for result in self.results
                if result.status is not SolverStatus.SUCCESS
            ),
            None,
        )


class RecipeRuntime:
    """Three independent Phase 2 adapters for one solver recipe."""

    def __init__(
        self,
        recipe: SolverRecipe,
        *,
        catalog,
    ):
        serialized = recipe.to_dict()
        self.recipe = recipe
        self.fjsp = catalog.create_solver(
            recipe.fjsp_solver_id,
            **serialized["fjsp_config"],
        )
        self.assigner = catalog.create_solver(
            recipe.assigner_solver_id,
            **serialized["assigner_config"],
        )
        self.mapf = catalog.create_solver(
            recipe.mapf_solver_id,
            **serialized["mapf_config"],
        )

    @property
    def adapters(self) -> tuple[LegacySolverAdapter, ...]:
        return self.fjsp, self.assigner, self.mapf

    def verify_state_roundtrip(self) -> None:
        for adapter in self.adapters:
            state = adapter.export_state()
            adapter.import_state(state)

    def export_snapshot(self) -> RecipeRuntimeSnapshot:
        return RecipeRuntimeSnapshot(
            recipe_id=self.recipe.recipe_id,
            recipe_hash=self.recipe.recipe_hash,
            fjsp_state=self.fjsp.export_state(),
            assigner_state=self.assigner.export_state(),
            mapf_state=self.mapf.export_state(),
        )

    def import_snapshot(
        self,
        snapshot: RecipeRuntimeSnapshot,
    ) -> None:
        if snapshot.recipe_id != self.recipe.recipe_id:
            raise ValueError(
                "runtime snapshot recipe_id does not match runtime recipe"
            )
        if snapshot.recipe_hash != self.recipe.recipe_hash:
            raise ValueError(
                "runtime snapshot recipe_hash does not match runtime recipe"
            )
        self.fjsp.import_state(snapshot.fjsp_state)
        self.assigner.import_state(snapshot.assigner_state)
        self.mapf.import_state(snapshot.mapf_state)

    def handle_events(
        self,
        events: Sequence[Mapping[str, Any]],
        *,
        observation: Mapping[str, Any],
        execution_env,
    ) -> list[dict[str, Any]]:
        """Let capable solvers react after an explicitly applied event."""
        handler = getattr(self.fjsp.solver, "handle_events", None)
        if not callable(handler) or not events:
            return []
        result = handler(
            events,
            job_observation=observation["job_observation"],
            execution_env=execution_env,
            route_solver=self.mapf.solver,
        )
        if result is None:
            return []
        if not isinstance(result, list):
            raise TypeError("solver handle_events must return a list")
        return deepcopy(result)

    def set_request_namespace(self, namespace: str) -> None:
        """Assign deterministic request IDs to branch-local remote adapters."""
        for adapter in self.adapters:
            gateway = getattr(adapter.solver, "gateway", None)
            setter = getattr(gateway, "set_request_id_prefix", None)
            if callable(setter):
                setter(f"{namespace}-{adapter.solver_id.replace('.', '-')}")

    def decide(self, observation: Mapping[str, Any]) -> RuntimeDecision:
        job_observation = observation.get("job_observation")
        task_observation = observation.get("task_observation")
        agent_observation = observation.get("agent_observation")
        if job_observation is None:
            raise ValueError("observation lacks job_observation")
        if task_observation is None:
            raise ValueError("observation lacks task_observation")
        if agent_observation is None:
            raise ValueError("observation lacks agent_observation")

        job_result = self.fjsp.solve(
            job_observation,
            context=task_observation,
        )
        if job_result.status is not SolverStatus.SUCCESS:
            return RuntimeDecision(None, job_result, None, None)

        assigner_result = self.assigner.solve(task_observation)
        if assigner_result.status is not SolverStatus.SUCCESS:
            return RuntimeDecision(
                None,
                job_result,
                assigner_result,
                None,
            )

        route_observation = agent_observation
        if getattr(self.mapf.solver, "observation_mode", "local") == "global":
            route_observation = Coordinator._global_route_observation(
                task_observation,
                len(agent_observation),
            )
        mapf_result = self.mapf.solve(
            route_observation,
            context=task_observation,
        )
        if mapf_result.status is not SolverStatus.SUCCESS:
            return RuntimeDecision(
                None,
                job_result,
                assigner_result,
                mapf_result,
            )
        return RuntimeDecision(
            actions={
                "job_actions": job_result.decision,
                "assign_actions": assigner_result.decision,
                "agent_actions": list(mapf_result.decision),
            },
            job_result=job_result,
            assigner_result=assigner_result,
            mapf_result=mapf_result,
        )


@dataclass
class CertificationResult:
    recipe_id: str
    certified: bool
    status: SolverStatus | None
    fallback_used: bool
    reasons: list[str]
    diagnostics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CERTIFICATION_SCHEMA_VERSION,
            "recipe_id": self.recipe_id,
            "certified": self.certified,
            "status": self.status.value if self.status is not None else None,
            "fallback_used": self.fallback_used,
            "reasons": list(self.reasons),
            "diagnostics": deepcopy(self.diagnostics),
        }


def _solver_result_summary(result: SolverResult | None) -> dict | None:
    if result is None:
        return None
    return {
        "status": result.status.value,
        "feasible": result.feasible,
        "runtime_ms": result.runtime_ms,
        "fallback_used": result.fallback_used,
        "diagnostics": deepcopy(result.diagnostics),
    }


@contextmanager
def preserve_process_rng():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _task_identity(task: Any) -> tuple[int, int, int]:
    return (
        int(getattr(task, "task_id")),
        int(getattr(task, "job_id")),
        int(getattr(task, "op_id")),
    )


def _validate_fjsp_decision(
    env,
    runtime: RecipeRuntime,
    result: SolverResult,
) -> list[str]:
    reasons: list[str] = []
    if result.status is not SolverStatus.SUCCESS:
        return [f"FJSP returned {result.status.value}"]
    decision = result.decision
    if not isinstance(decision, Mapping):
        return ["FJSP decision must be a mapping"]

    jobs = {
        int(job.job_id): job
        for job in env.pogema_env.jobs
    }
    machine_ids = {
        int(machine.id)
        for machine in env.pogema_env.machines
    }
    for task in decision.get("transfer_requests", []) or []:
        job_id = int(getattr(task, "job_id", -1))
        op_id = int(getattr(task, "op_id", -1))
        if job_id not in jobs or not 0 <= op_id < len(jobs[job_id].ops):
            reasons.append(
                f"FJSP emitted unknown transfer operation {job_id}:{op_id}"
            )
        candidates = set(getattr(task, "candidate_machines", []) or [])
        if not candidates.issubset(machine_ids):
            reasons.append(
                f"FJSP transfer {job_id}:{op_id} has unknown machine"
            )

    audit_method = getattr(runtime.fjsp.solver, "get_schedule_audit", None)
    if not callable(audit_method):
        return reasons
    audit = audit_method()
    assignments = audit.get("machine_assignments", {})
    starts = audit.get("planned_start_times", {})
    finishes = audit.get("planned_finish_times", {})
    for operation_key, machine_id in assignments.items():
        try:
            job_id, op_id = (
                int(value) for value in str(operation_key).split(":", 1)
            )
        except (TypeError, ValueError):
            reasons.append(
                f"FJSP audit has invalid operation key {operation_key!r}"
            )
            continue
        if job_id not in jobs or not 0 <= op_id < len(jobs[job_id].ops):
            reasons.append(
                f"FJSP audit references unknown operation {operation_key}"
            )
            continue
        operation = jobs[job_id].ops[op_id]
        candidates = {
            int(item[0])
            for item in (
                operation.machine_options_with_time
                or [
                    (machine, operation.proc_time)
                    for machine in (operation.machine_options or [])
                ]
            )
        }
        if int(machine_id) not in machine_ids:
            reasons.append(
                f"FJSP audit assigns {operation_key} to unknown machine "
                f"{machine_id}"
            )
        elif candidates and int(machine_id) not in candidates:
            reasons.append(
                f"FJSP audit assigns {operation_key} outside candidates"
            )
        if op_id > 0:
            predecessor = f"{job_id}:{op_id - 1}"
            if (
                operation_key in starts
                and predecessor in finishes
                and float(starts[operation_key])
                < float(finishes[predecessor])
            ):
                reasons.append(
                    f"FJSP precedence violation {predecessor} -> "
                    f"{operation_key}"
                )
    return reasons


def _validate_assigner_decision(
    env,
    task_observation: Mapping[str, Any],
    result: SolverResult,
) -> list[str]:
    if result.status is not SolverStatus.SUCCESS:
        return [f"Assigner returned {result.status.value}"]
    decision = result.decision
    if not isinstance(decision, Mapping):
        return ["Assigner decision must be a mapping"]
    assignments = decision.get("assignments")
    pending = decision.get("pending_transfers")
    if not isinstance(assignments, Mapping):
        return ["Assigner assignments must be a mapping"]
    if not isinstance(pending, (list, tuple)):
        return ["Assigner pending_transfers must be a sequence"]

    reasons: list[str] = []
    agents = {
        int(agent.id): agent
        for agent in task_observation.get("agents", [])
    }
    original_tasks = list(
        task_observation.get("pending_transfers", []) or []
    )
    original_ids = [_task_identity(task) for task in original_tasks]
    emitted_ids: list[tuple[int, int, int]] = []
    for raw_agent_id, task in assignments.items():
        agent_id = int(raw_agent_id)
        if agent_id not in agents:
            reasons.append(f"Assigner emitted unknown AGV {agent_id}")
            continue
        if task is None:
            continue
        emitted_ids.append(_task_identity(task))
        if str(getattr(agents[agent_id], "status", "OK")).upper() != "OK":
            reasons.append(
                f"Assigner assigned unavailable AGV {agent_id}"
            )
    emitted_ids.extend(_task_identity(task) for task in pending)
    if sorted(emitted_ids) != sorted(original_ids):
        reasons.append(
            "Assigner decision does not conserve pending transfer tasks"
        )
    if len(emitted_ids) != len(set(emitted_ids)):
        reasons.append("Assigner decision duplicates a transfer task")
    return reasons


def _validate_mapf_decision(
    env,
    task_observation: Mapping[str, Any],
    agent_observation: Sequence[Any],
    result: SolverResult,
) -> list[str]:
    if result.status is not SolverStatus.SUCCESS:
        return [f"MAPF returned {result.status.value}"]
    decision = result.decision
    if not isinstance(decision, (list, tuple)):
        return ["MAPF decision must be an action sequence"]
    if len(decision) != len(agent_observation):
        return [
            "MAPF action count does not match agent observation count"
        ]
    action_count = len(env.pogema_env.grid_config.MOVES)
    reasons = []
    agents = {
        int(agent.id): agent
        for agent in task_observation.get("agents", [])
    }
    for agent_id, action in enumerate(decision):
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            reasons.append(f"MAPF action for AGV {agent_id} is not integer")
            continue
        if not 0 <= int(action) < action_count:
            reasons.append(
                f"MAPF action {action} for AGV {agent_id} is outside "
                "the action space"
            )
        agent = agents.get(agent_id)
        if (
            agent is not None
            and str(getattr(agent, "status", "OK")).upper() != "OK"
            and int(action) != 0
        ):
            reasons.append(
                f"MAPF moved unavailable AGV {agent_id}"
            )
    return reasons


class BranchCertifier:
    """One decision probe on a temporary clone, not a future rollout."""

    def __init__(
        self,
        *,
        runtime_factory: Callable[..., RecipeRuntime] = RecipeRuntime,
    ):
        self.runtime_factory = runtime_factory

    def certify(
        self,
        *,
        env_template,
        root_snapshot: Mapping[str, Any],
        recipe: SolverRecipe,
        catalog,
    ) -> CertificationResult:
        reasons: list[str] = []
        diagnostics: dict[str, Any] = {
            "recipe_hash": recipe.recipe_hash,
        }
        status: SolverStatus | None = None
        fallback_used = False
        with preserve_process_rng():
            branch = env_template.clone_from_snapshot(root_snapshot)
            initial_hash = branch.snapshot_hash()
            diagnostics["initial_snapshot_hash"] = initial_hash
            try:
                runtime = self.runtime_factory(recipe, catalog=catalog)
                runtime.set_request_namespace(
                    "cert-"
                    + canonical_hash(
                        {
                            "root": initial_hash,
                            "recipe": recipe.recipe_hash,
                        }
                    )[:20]
                )
                runtime.verify_state_roundtrip()
            except (ImportError, TypeError, ValueError) as exc:
                reasons.append(
                    "solver initialization/state restore failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                diagnostics["initialization_error"] = (
                    f"{type(exc).__name__}: {exc}"
                )
                return CertificationResult(
                    recipe_id=recipe.recipe_id,
                    certified=False,
                    status=None,
                    fallback_used=False,
                    reasons=reasons,
                    diagnostics=diagnostics,
                )

            observation = branch.observe()
            decision = runtime.decide(observation)
            fallback_used = decision.fallback_used
            failure = decision.failure
            status = (
                failure.status
                if failure is not None
                else SolverStatus.SUCCESS
            )
            diagnostics["solver_results"] = {
                "fjsp": _solver_result_summary(decision.job_result),
                "assigner": _solver_result_summary(
                    decision.assigner_result
                ),
                "mapf": _solver_result_summary(decision.mapf_result),
            }
            reasons.extend(
                _validate_fjsp_decision(
                    branch,
                    runtime,
                    decision.job_result,
                )
            )
            if decision.assigner_result is not None:
                reasons.extend(
                    _validate_assigner_decision(
                        branch,
                        observation["task_observation"],
                        decision.assigner_result,
                    )
                )
            if decision.mapf_result is not None:
                reasons.extend(
                    _validate_mapf_decision(
                        branch,
                        observation["task_observation"],
                        observation["agent_observation"],
                        decision.mapf_result,
                    )
                )
            final_hash = branch.snapshot_hash()
            diagnostics["final_snapshot_hash"] = final_hash
            if final_hash != initial_hash:
                reasons.append(
                    "solver decision probe mutated the physical environment"
                )
        return CertificationResult(
            recipe_id=recipe.recipe_id,
            certified=not reasons and status is SolverStatus.SUCCESS,
            status=status,
            fallback_used=fallback_used,
            reasons=reasons,
            diagnostics=diagnostics,
        )


@dataclass
class CandidateEvaluation:
    recipe_id: str
    recipe_hash: str
    certification: CertificationResult
    rollout_status: RolloutStatus
    score: float | None
    metrics: dict[str, Any]
    solver_runtime_ms: float
    rollout_runtime_ms: float
    fallback_used: bool
    failure_reason: str | None
    initial_snapshot_hash: str
    final_snapshot_hash: str | None
    diagnostics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "recipe_id": self.recipe_id,
            "recipe_hash": self.recipe_hash,
            "certification": self.certification.to_dict(),
            "rollout_status": self.rollout_status.value,
            "score": self.score,
            "metrics": deepcopy(self.metrics),
            "solver_runtime_ms": self.solver_runtime_ms,
            "rollout_runtime_ms": self.rollout_runtime_ms,
            "fallback_used": self.fallback_used,
            "failure_reason": self.failure_reason,
            "initial_snapshot_hash": self.initial_snapshot_hash,
            "final_snapshot_hash": self.final_snapshot_hash,
            "diagnostics": deepcopy(self.diagnostics),
        }

    def deterministic_signature(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "recipe_hash": self.recipe_hash,
            "certification": {
                "certified": self.certification.certified,
                "status": (
                    self.certification.status.value
                    if self.certification.status is not None
                    else None
                ),
                "fallback_used": self.certification.fallback_used,
                "reasons": list(self.certification.reasons),
            },
            "rollout_status": self.rollout_status.value,
            "score": self.score,
            "metrics": deepcopy(self.metrics),
            "fallback_used": self.fallback_used,
            "failure_reason": self.failure_reason,
            "initial_snapshot_hash": self.initial_snapshot_hash,
            "final_snapshot_hash": self.final_snapshot_hash,
            "trajectory_hash": self.diagnostics.get("trajectory_hash"),
        }


def _action_signature(actions: Mapping[str, Any]) -> dict[str, Any]:
    job_actions = actions.get("job_actions") or {}
    assign_actions = actions.get("assign_actions") or {}
    return {
        "job_transfers": [
            _task_identity(task)
            for task in job_actions.get("transfer_requests", []) or []
        ],
        "assignments": {
            str(agent_id): (
                _task_identity(task) if task is not None else None
            )
            for agent_id, task in sorted(
                (assign_actions.get("assignments") or {}).items(),
                key=lambda item: int(item[0]),
            )
        },
        "pending_transfers": [
            _task_identity(task)
            for task in assign_actions.get("pending_transfers", []) or []
        ],
        "agent_actions": [
            int(action)
            for action in actions.get("agent_actions", []) or []
        ],
    }


def _progress_signature(env) -> tuple[Any, ...]:
    penv = env.pogema_env
    operation_state = tuple(
        (
            int(operation.job_id),
            int(operation.op_id),
            str(operation.status),
            operation.assigned_machine,
        )
        for job in penv.jobs
        for operation in job.ops
    )
    machine_state = tuple(
        (
            int(machine.id),
            str(machine.status),
            (
                None
                if machine.current_op is None
                else (
                    int(machine.current_op.job_id),
                    int(machine.current_op.op_id),
                )
            ),
            float(penv.machine_process_time.get(machine.id, 0.0)),
        )
        for machine in penv.machines
    )
    agent_state = tuple(
        (
            tuple(int(value) for value in position),
            str(penv.agv_status[index]),
            (
                None
                if penv.agv_current_task[index] is None
                else (
                    int(penv.agv_current_task[index].task_id),
                    bool(penv.agv_current_task[index].is_loaded),
                )
            ),
        )
        for index, position in enumerate(penv.grid.positions_xy)
    )
    transfer_state = tuple(
        sorted(
            _task_identity(task)
            for collection in (
                penv.transfers_to_assign,
                penv.active_transfers,
                penv.buffered_tasks,
            )
            for task in collection
        )
    )
    return operation_state, machine_state, agent_state, transfer_state


def _remaining_transport_distance(env) -> float:
    penv = env.pogema_env
    total = 0.0
    for agent_id, task in enumerate(penv.agv_current_task):
        if task is None or task.current_goal is None:
            continue
        position = penv.grid.positions_xy[agent_id]
        total += abs(position[0] - task.current_goal[0])
        total += abs(position[1] - task.current_goal[1])
    for task in penv.transfers_to_assign:
        if task.source is not None and task.destination is not None:
            total += abs(task.source[0] - task.destination[0])
            total += abs(task.source[1] - task.destination[1])
    return float(total)


def _collect_metrics(env) -> dict[str, Any]:
    penv = env.pogema_env
    jobs_total = len(penv.jobs)
    jobs_completed = sum(job.is_completed for job in penv.jobs)
    operations_total = sum(len(job.ops) for job in penv.jobs)
    operations_completed = finished_operation_count(env)
    lower_bound = remaining_job_chain_lower_bound(env)
    latest = env.metrics_hub.get_latest()
    return {
        "timeline": int(env.env_timeline),
        "jobs_total": jobs_total,
        "jobs_completed": jobs_completed,
        "unfinished_jobs": jobs_total - jobs_completed,
        "operations_total": operations_total,
        "operations_completed": operations_completed,
        "unfinished_operations": operations_total - operations_completed,
        "pending_transfers": len(penv.transfers_to_assign),
        "active_transfers": len(penv.active_transfers),
        "buffered_transfers": len(penv.buffered_tasks),
        "remaining_transport_distance": _remaining_transport_distance(env),
        "critical_remaining_job_work": float(
            lower_bound["critical_remaining_job_work"]
        ),
        "machine_busy_ratio": float(
            latest.get("machine_utilization", 0.0)
        ),
        "tasked_stationary_count": int(
            latest.get("tasked_stationary_count", 0)
        ),
        "event_metrics": env.exception_injector.get_metrics(),
    }


def terminal_makespan(
    summary: Mapping[str, Any],
    *,
    timeline: int | float,
) -> float:
    """Return physical terminal time when completion telemetry is absent."""
    raw = summary.get("completed_makespan")
    if raw is not None:
        value = float(raw)
        if np.isfinite(value) and value > 0:
            return value
    return float(timeline)


def _truncated_score(
    metrics: Mapping[str, Any],
    config: RolloutConfig,
) -> tuple[float, dict[str, float]]:
    components = {
        "unfinished_jobs": (
            float(metrics["unfinished_jobs"])
            * config.unfinished_job_weight
        ),
        "unfinished_operations": (
            float(metrics["unfinished_operations"])
            * config.unfinished_operation_weight
        ),
        "pending_transfers": (
            float(metrics["pending_transfers"])
            * config.pending_transfer_weight
        ),
        "active_transfers": (
            float(metrics["active_transfers"])
            * config.active_transfer_weight
        ),
        "critical_remaining_job_work": (
            float(metrics["critical_remaining_job_work"])
            * config.remaining_work_weight
        ),
        "remaining_transport_distance": (
            float(metrics["remaining_transport_distance"])
            * config.remaining_transport_weight
        ),
    }
    return sum(components.values()), components


class CounterfactualRolloutEvaluator:
    """Evaluate each certified recipe on an independent branch clone."""

    def __init__(
        self,
        *,
        env_template,
        catalog,
        runtime_factory: Callable[..., RecipeRuntime] = RecipeRuntime,
    ):
        self.env_template = env_template
        self.catalog = catalog
        self.runtime_factory = runtime_factory

    def evaluate(
        self,
        *,
        root_snapshot: Mapping[str, Any],
        exogenous_tape: ExogenousTape | Mapping[str, Any],
        recipes: Sequence[SolverRecipe],
        rollout_config: RolloutConfig,
        certifications: Mapping[str, CertificationResult],
    ) -> list[CandidateEvaluation]:
        tape = normalize_exogenous_tape(exogenous_tape)
        return [
            self._evaluate_one(
                root_snapshot=root_snapshot,
                tape=tape,
                recipe=recipe,
                rollout_config=rollout_config,
                certification=certifications[recipe.recipe_id],
            )
            for recipe in recipes
        ]

    def _evaluate_one(
        self,
        *,
        root_snapshot: Mapping[str, Any],
        tape: ExogenousTape,
        recipe: SolverRecipe,
        rollout_config: RolloutConfig,
        certification: CertificationResult,
    ) -> CandidateEvaluation:
        initial_hash = self.env_template.snapshot_hash(root_snapshot)
        if not certification.certified:
            rollout_status = _SOLVER_TO_ROLLOUT_STATUS.get(
                certification.status,
                RolloutStatus.ERROR,
            )
            return CandidateEvaluation(
                recipe_id=recipe.recipe_id,
                recipe_hash=recipe.recipe_hash,
                certification=certification,
                rollout_status=rollout_status,
                score=None,
                metrics={},
                solver_runtime_ms=0.0,
                rollout_runtime_ms=0.0,
                fallback_used=certification.fallback_used,
                failure_reason=(
                    "; ".join(certification.reasons)
                    or "candidate was not certified"
                ),
                initial_snapshot_hash=initial_hash,
                final_snapshot_hash=None,
                diagnostics={
                    "tape_hash": tape.digest,
                    "rollout_config_hash": rollout_config.config_hash,
                    "trajectory_hash": None,
                },
            )

        with preserve_process_rng():
            branch = self.env_template.clone_from_snapshot(root_snapshot)
            branch.apply_exogenous_tape(tape)
            runtime = self.runtime_factory(recipe, catalog=self.catalog)
            runtime.set_request_namespace(
                "rollout-"
                + canonical_hash(
                    {
                        "root": initial_hash,
                        "recipe": recipe.recipe_hash,
                        "tape": tape.digest,
                        "rollout": rollout_config.config_hash,
                    }
                )[:20]
            )
            observation = branch.observe()
            trace: list[dict[str, Any]] = []
            solver_runtime_ms = 0.0
            fallback_used = certification.fallback_used
            failure_reason = None
            status: RolloutStatus | None = None
            previous_progress = _progress_signature(branch)
            stalled_steps = 0
            rollout_started = perf_counter()

            for branch_step in range(1, rollout_config.max_steps + 1):
                decision = runtime.decide(observation)
                solver_runtime_ms += decision.solver_runtime_ms
                fallback_used = fallback_used or decision.fallback_used
                failure = decision.failure
                if failure is not None:
                    status = _SOLVER_TO_ROLLOUT_STATUS.get(
                        failure.status,
                        RolloutStatus.ERROR,
                    )
                    failure_reason = str(
                        failure.diagnostics.get(
                            "reason",
                            failure.diagnostics.get(
                                "error",
                                failure.status.value,
                            ),
                        )
                    )
                    trace.append(
                        {
                            "branch_step": branch_step,
                            "solver_status": failure.status.value,
                            "fallback_used": decision.fallback_used,
                        }
                    )
                    break
                if decision.actions is None:
                    status = RolloutStatus.ERROR
                    failure_reason = "successful solver results lack actions"
                    break

                observation, _rewards, terminations, truncations, info = (
                    branch.step(decision.actions)
                )
                events = deepcopy(info.get("events", []))
                try:
                    event_responses = runtime.handle_events(
                        events,
                        observation=observation,
                        execution_env=branch.pogema_env,
                    )
                except Exception as exc:
                    expected = runtime.fjsp._expected_exception_result(
                        exc,
                        0.0,
                    )
                    if expected is None:
                        raise
                    status = _SOLVER_TO_ROLLOUT_STATUS.get(
                        expected.status,
                        RolloutStatus.ERROR,
                    )
                    failure_reason = str(
                        expected.diagnostics.get(
                            "error",
                            expected.status.value,
                        )
                    )
                    event_responses = []
                current_hash = branch.snapshot_hash()
                trace.append(
                    {
                        "branch_step": branch_step,
                        "solver_status": [
                            result.status.value
                            for result in decision.results
                        ],
                        "fallback_used": decision.fallback_used,
                        "actions": _action_signature(decision.actions),
                        "events": events,
                        "event_responses": event_responses,
                        "snapshot_hash": current_hash,
                    }
                )
                if status is not None:
                    break
                if bool(terminations.get("job_done", False)):
                    status = RolloutStatus.TERMINAL_SUCCESS
                    break
                if any(
                    bool(value)
                    for value in truncations.values()
                    if isinstance(value, (bool, np.bool_))
                ):
                    status = RolloutStatus.MAX_STEPS
                    failure_reason = "environment reported truncation"
                    break

                progress = _progress_signature(branch)
                if progress == previous_progress:
                    stalled_steps += 1
                else:
                    stalled_steps = 0
                    previous_progress = progress
                if stalled_steps >= rollout_config.deadlock_patience_steps:
                    status = RolloutStatus.DEADLOCK
                    failure_reason = (
                        "physical state made no progress for "
                        f"{stalled_steps} steps"
                    )
                    break
                if (
                    not rollout_config.until_terminal
                    and branch_step >= int(rollout_config.horizon_steps)
                ):
                    status = RolloutStatus.HORIZON_REACHED
                    break
            if status is None:
                status = RolloutStatus.MAX_STEPS
                failure_reason = (
                    f"rollout reached max_steps={rollout_config.max_steps}"
                )

            rollout_runtime_ms = (
                perf_counter() - rollout_started
            ) * 1000.0
            metrics = _collect_metrics(branch)
            summary = (
                branch.metrics_hub.get_episode_summary()
                if status is RolloutStatus.TERMINAL_SUCCESS
                else {}
            )
            score_components: dict[str, float] = {}
            failure_cap = float(
                int(root_snapshot["env_timeline"])
                + rollout_config.max_steps
            )
            if status is RolloutStatus.TERMINAL_SUCCESS:
                score = terminal_makespan(
                    summary,
                    timeline=branch.env_timeline,
                )
                metrics["completed_makespan"] = score
            elif status is RolloutStatus.HORIZON_REACHED:
                score, score_components = _truncated_score(
                    metrics,
                    rollout_config,
                )
            elif status in {
                RolloutStatus.DEADLOCK,
                RolloutStatus.INFEASIBLE,
                RolloutStatus.NO_PATH,
                RolloutStatus.NO_ASSIGNMENT,
                RolloutStatus.TIMEOUT,
                RolloutStatus.MAX_STEPS,
            }:
                score = failure_cap
                score_components = {"explicit_failure_cap": failure_cap}
            else:
                score = None

            final_hash = branch.snapshot_hash()
            trajectory_hash = canonical_hash(trace)
            return CandidateEvaluation(
                recipe_id=recipe.recipe_id,
                recipe_hash=recipe.recipe_hash,
                certification=certification,
                rollout_status=status,
                score=score,
                metrics=metrics,
                solver_runtime_ms=solver_runtime_ms,
                rollout_runtime_ms=rollout_runtime_ms,
                fallback_used=fallback_used,
                failure_reason=failure_reason,
                initial_snapshot_hash=initial_hash,
                final_snapshot_hash=final_hash,
                diagnostics={
                    "tape_hash": tape.digest,
                    "rollout_config_hash": rollout_config.config_hash,
                    "trajectory_hash": trajectory_hash,
                    "trajectory": trace,
                    "score_components": score_components,
                    "failure_score_cap": failure_cap,
                },
            )
