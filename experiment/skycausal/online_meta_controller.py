"""Minimal online FJSP meta-search with a continuously advancing factory."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import math
from threading import Event, RLock, Thread
import time
import traceback
from typing import Any

from experiment.skycausal.fjsp_orchestration_adapter import (
    audit_fjsp_schedule,
)
from experiment.skycausal.orchestration_probe_evaluator import (
    FJSPOrchestrationProbeEvaluator,
)
from experiment.skycausal.meta_action import (
    PortfolioMetaAction,
    build_portfolio_meta_actions,
)
from experiment.skycausal.portfolio_sampling import (
    PortfolioSamplingBudget,
    PortfolioSamplingDecision,
    ProgressiveWideningPortfolioMCTS,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_orchestration_contract import (
    PortableIncumbentBundle,
)
from experiment.skycausal.state_execution_value import (
    ExecutionValueProbeDecorator,
    safe_execution_value_prediction,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_activation import (
    PlanActivationError,
    PlanRevisionActivator,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
    build_residual_problem,
    operation_key,
    payload_sha256,
)


ONLINE_META_DECISION_SCHEMA_VERSION = (
    "skycausal.online-meta-decision.v2"
)
PHYSICAL_CLOCK_AUDIT_SCHEMA_VERSION = (
    "skycausal.online-physical-clock-audit.v1"
)


def _finite_positive(value: Any, name: str) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be positive") from exc
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} must be positive")
    return normalized


def _task_signature(task) -> dict | None:
    if task is None:
        return None
    return {
        "task_id": int(task.task_id),
        "operation": operation_key(task.job_id, task.op_id),
        "loaded": bool(task.is_loaded),
        "source": (
            None
            if task.source is None
            else [int(value) for value in task.source]
        ),
        "destination": (
            None
            if task.destination is None
            else [int(value) for value in task.destination]
        ),
    }


def physical_state_signature(
    env,
    problem: ResidualFJSPProblem,
) -> dict:
    """Return an action-independent signature of the current physical state."""
    penv = env.pogema_env
    return {
        "timeline": int(env.env_timeline),
        "residual_problem_hash": problem.input_hash,
        "agent_positions": [
            [int(value) for value in position]
            for position in penv.grid.positions_xy
        ],
        "agent_tasks": [
            _task_signature(task) for task in penv.agv_current_task
        ],
        "machines": [
            {
                "machine_id": int(machine.id),
                "status": str(machine.status),
                "repair_remaining": float(
                    getattr(machine, "repair_remaining", 0.0)
                ),
                "current_operation": (
                    None
                    if machine.current_op is None
                    else operation_key(
                        machine.current_op.job_id,
                        machine.current_op.op_id,
                    )
                ),
                "queue": [
                    operation_key(operation.job_id, operation.op_id)
                    for operation in machine.input_queue
                ],
            }
            for machine in penv.machines
        ],
        "jobs": [
            {
                "job_id": int(job.job_id),
                "operations": [
                    {
                        "operation": operation_key(
                            operation.job_id,
                            operation.op_id,
                        ),
                        "status": str(operation.status),
                        "assigned_machine": (
                            None
                            if getattr(
                                operation,
                                "assigned_machine",
                                None,
                            )
                            is None
                            else int(operation.assigned_machine)
                        ),
                    }
                    for operation in job.ops
                ],
            }
            for job in penv.jobs
        ],
    }


@dataclass(frozen=True)
class OnlineMetaBudget:
    total_wall_ms: int
    probe_budget_schedule_ms: tuple[int, ...]
    commit_reserve_ms: int
    physical_step_period_ms: float
    max_probes: int | None = None

    def __post_init__(self) -> None:
        sampling = PortfolioSamplingBudget(
            total_wall_time_ms=int(self.total_wall_ms),
            probe_budget_schedule_ms=tuple(
                int(value)
                for value in self.probe_budget_schedule_ms
            ),
            commit_reserve_ms=int(self.commit_reserve_ms),
            max_probes=self.max_probes,
        )
        object.__setattr__(
            self,
            "total_wall_ms",
            sampling.total_wall_time_ms,
        )
        object.__setattr__(
            self,
            "probe_budget_schedule_ms",
            sampling.probe_budget_schedule_ms,
        )
        object.__setattr__(
            self,
            "commit_reserve_ms",
            sampling.commit_reserve_ms,
        )
        object.__setattr__(
            self,
            "max_probes",
            sampling.max_probes,
        )
        object.__setattr__(
            self,
            "physical_step_period_ms",
            _finite_positive(
                self.physical_step_period_ms,
                "physical_step_period_ms",
            ),
        )

    @property
    def sampling_budget(self) -> PortfolioSamplingBudget:
        return PortfolioSamplingBudget(
            total_wall_time_ms=self.total_wall_ms,
            probe_budget_schedule_ms=self.probe_budget_schedule_ms,
            commit_reserve_ms=self.commit_reserve_ms,
            max_probes=self.max_probes,
        )

    def to_dict(self) -> dict:
        return {
            **self.sampling_budget.to_dict(),
            "physical_step_period_ms": self.physical_step_period_ms,
        }


class RealtimePhysicalAdvancer:
    """Advance an existing safe plan while shadow solvers are running."""

    def __init__(
        self,
        *,
        env,
        coordinator,
        observation: Mapping[str, Any],
        step_period_ms: float,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ):
        self.env = env
        self.coordinator = coordinator
        self._observation = observation
        self.step_period_ms = _finite_positive(
            step_period_ms,
            "step_period_ms",
        )
        self._clock_ns = clock_ns
        self._lock = RLock()
        self._stop = Event()
        self._thread: Thread | None = None
        self._started_at_ns: int | None = None
        self._stopped_at_ns: int | None = None
        self._start_timeline = int(env.env_timeline)
        self._step_records: list[dict] = []
        self._failure: dict | None = None
        self._job_done = bool(env.job_all_done())

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("physical advancer already started")
        self._started_at_ns = self._clock_ns()
        self._thread = Thread(
            target=self._run,
            name="skycausal-online-physical-clock",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        period_ns = int(self.step_period_ms * 1_000_000.0)
        next_step_ns = int(self._started_at_ns) + period_ns
        try:
            while not self._stop.is_set() and not self._job_done:
                wait_seconds = max(
                    0.0,
                    (next_step_ns - self._clock_ns())
                    / 1_000_000_000.0,
                )
                if self._stop.wait(wait_seconds):
                    break
                step_started_ns = self._clock_ns()
                with self._lock:
                    timeline_before = int(self.env.env_timeline)
                    actions = self.coordinator.decide(
                        self._observation
                    )
                    (
                        self._observation,
                        _rewards,
                        terminations,
                        _truncated,
                        _info,
                    ) = self.env.step(actions)
                    timeline_after = int(self.env.env_timeline)
                    self._job_done = bool(
                        terminations.get("job_done", False)
                        or self.env.job_all_done()
                    )
                step_completed_ns = self._clock_ns()
                self._step_records.append(
                    {
                        "timeline_before": timeline_before,
                        "timeline_after": timeline_after,
                        "scheduled_at_ns": next_step_ns,
                        "started_at_ns": step_started_ns,
                        "completed_at_ns": step_completed_ns,
                        "start_lag_ms": (
                            step_started_ns - next_step_ns
                        )
                        / 1_000_000.0,
                        "wall_ms": (
                            step_completed_ns - step_started_ns
                        )
                        / 1_000_000.0,
                        "job_done": self._job_done,
                    }
                )
                next_step_ns += period_ns
                if step_completed_ns > next_step_ns:
                    missed = (
                        step_completed_ns - next_step_ns
                    ) // period_ns
                    next_step_ns += int(missed) * period_ns
        except Exception as exc:
            self._failure = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
            self._stop.set()

    def stop(self, timeout_seconds: float = 5.0) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=float(timeout_seconds))
            if self._thread.is_alive():
                raise RuntimeError(
                    "physical advancer did not stop within timeout"
                )
        self._stopped_at_ns = self._clock_ns()
        return self.audit()

    def latest_observation(self) -> Mapping[str, Any]:
        with self._lock:
            return self._observation

    def audit(self) -> dict:
        started = self._started_at_ns
        stopped = self._stopped_at_ns or self._clock_ns()
        return {
            "schema_version": PHYSICAL_CLOCK_AUDIT_SCHEMA_VERSION,
            "step_period_ms": self.step_period_ms,
            "started_at_ns": started,
            "stopped_at_ns": stopped,
            "wall_ms": (
                None
                if started is None
                else (stopped - started) / 1_000_000.0
            ),
            "start_timeline": self._start_timeline,
            "end_timeline": int(self.env.env_timeline),
            "advanced_steps": (
                int(self.env.env_timeline) - self._start_timeline
            ),
            "step_records": deepcopy(self._step_records),
            "job_done": self._job_done,
            "failure": deepcopy(self._failure),
            "passed": self._failure is None,
        }


def _problem_for_machine_failure(
    env,
    coordinator,
    failed_machine_id: int,
) -> tuple[Mapping[str, Any], ResidualFJSPProblem, tuple[str, ...]]:
    observation = env.observe()
    solver = coordinator.job_solver
    if not hasattr(solver, "_partial_repair_scope"):
        raise TypeError(
            "online meta-search requires a replayable FJSP job solver"
        )
    solver.set_context(observation["task_observation"])
    scope, frozen = solver._partial_repair_scope(
        observation["job_observation"],
        int(failed_machine_id),
    )
    problem = build_residual_problem(
        observation["job_observation"],
        observation["task_observation"],
        frozen_operations=frozen,
    )
    if set(problem.reschedulable_operations) != set(scope):
        raise RuntimeError(
            "partial repair scope does not match residual problem"
        )
    return observation, problem, tuple(sorted(scope))


def _feasible_bundle_candidates(
    decision: PortfolioSamplingDecision,
    candidates: Sequence[Any],
) -> tuple[dict, ...]:
    """Return the best certified probe bundle exposed by each option."""
    options = {
        candidate.option_id: candidate for candidate in candidates
    }
    best_by_option = {}
    for attempt in decision.attempts:
        option_id = str(attempt.get("option_id", ""))
        option = options.get(option_id)
        if option is None or not attempt.get("accepted_for_backup"):
            continue
        result = attempt.get("result", {})
        if not result.get("feasible"):
            continue
        instrumentation = result.get("metadata", {}).get(
            "instrumentation",
            {},
        )
        payload = instrumentation.get("final_bundle")
        if not isinstance(payload, Mapping):
            continue
        bundle = PortableIncumbentBundle.from_dict(payload)
        record = {
            "option": option,
            "bundle": bundle,
            "probe_budget_ms": int(
                attempt.get("admitted_probe_budget_ms", 0)
            ),
            "elapsed_ms": float(
                result.get(
                    "elapsed_ms",
                    attempt.get("measured_elapsed_ms", 0.0),
                )
            ),
            "probe_index": int(attempt.get("probe_index", -1)),
        }
        previous = best_by_option.get(option_id)
        rank = (
            float(bundle.objective_value),
            bundle.bundle_hash,
            record["probe_index"],
        )
        if previous is None:
            best_by_option[option_id] = record
            continue
        previous_bundle = previous["bundle"]
        previous_rank = (
            float(previous_bundle.objective_value),
            previous_bundle.bundle_hash,
            previous["probe_index"],
        )
        if rank < previous_rank:
            best_by_option[option_id] = record
    return tuple(
        best_by_option[option_id]
        for option_id in sorted(best_by_option)
    )


def _rebased_bundle_for_value(
    *,
    source_bundle: PortableIncumbentBundle,
    artifact: Mapping[str, Any],
    problem: ResidualFJSPProblem,
    snapshot_hash: str,
    scope_hash: str,
) -> PortableIncumbentBundle:
    """Create a certified latest-state bundle used only for Q features."""
    schedule = deepcopy(list(artifact["machine_actions"]))
    transfers = deepcopy(list(artifact["transfer_requests"]))
    machine_assignments = {
        operation_key(action["job_id"], action["op_id"]): int(
            action["machine_id"]
        )
        for action in schedule
    }
    terminal = max(
        (
            float(action["expected_end"])
            for action in schedule
        ),
        default=float(problem.current_time),
    )
    certificate = deepcopy(dict(artifact["schedule_audit"]))
    return PortableIncumbentBundle(
        domain="fjsp",
        problem_hash=problem.input_hash,
        snapshot_hash=snapshot_hash,
        scope_hash=scope_hash,
        incumbent_id=(
            f"{source_bundle.incumbent_id}:rebased:"
            f"{snapshot_hash[:12]}"
        ),
        parent_incumbent_id=source_bundle.incumbent_id,
        payload={
            "schedule": schedule,
            "machine_assignments": machine_assignments,
            "transfer_requests": transfers,
        },
        objective_name="remaining_makespan",
        objective_value=max(
            0.0,
            terminal - float(problem.current_time),
        ),
        producer_solver=source_bundle.producer_solver,
        producer_config_hash=source_bundle.producer_config_hash,
        created_at_monotonic_ns=(
            source_bundle.created_at_monotonic_ns
        ),
        feasibility_status="certified",
        feasibility_certificate=certificate,
        certificate_scope="latest_state_rebased_residual_fjsp",
        certificate_hash=payload_sha256(certificate),
        metadata={
            **deepcopy(dict(source_bundle.metadata)),
            "execution_ready": True,
            "source_bundle_hash": source_bundle.bundle_hash,
            "rebased_for_execution_value": True,
        },
    )


def _screen_commit_candidates(
    *,
    decision: PortfolioSamplingDecision,
    bundle_candidates: Sequence[Mapping[str, Any]],
    current_problem: ResidualFJSPProblem,
    current_state_context: Mapping[str, Any],
    current_snapshot_hash: str,
    current_scope_hash: str,
    execution_value_predictor=None,
) -> tuple[dict | None, dict]:
    """Freshness-filter every feasible bundle, then rank survivors."""
    keep_current_action = PortfolioMetaAction.keep_current()
    evaluations = {
        str(record["option_id"]): record
        for record in decision.evaluations
    }
    survivors = []
    candidate_audits = []
    for record in bundle_candidates:
        option = record["option"]
        bundle = record["bundle"]
        action = PortfolioMetaAction.for_solver_option(
            option,
            probe_budget_ms=int(record["probe_budget_ms"]),
        )
        artifact, rebase_audit = rebase_bundle_for_commit(
            bundle=bundle,
            problem=current_problem,
        )
        audit = {
            "option_id": option.option_id,
            "solver_id": option.solver_id,
            "source_bundle_hash": bundle.bundle_hash,
            "source_objective_value": bundle.objective_value,
            "action": action.to_dict(),
            "rebase": deepcopy(rebase_audit),
            "eligible_after_freshness": artifact is not None,
            "execution_value_prediction": None,
            "selected": False,
        }
        candidate_audits.append(audit)
        if artifact is None:
            continue
        value_bundle = _rebased_bundle_for_value(
            source_bundle=bundle,
            artifact=artifact,
            problem=current_problem,
            snapshot_hash=current_snapshot_hash,
            scope_hash=current_scope_hash,
        )
        prediction = None
        if execution_value_predictor is not None:
            prediction = safe_execution_value_prediction(
                execution_value_predictor,
                state_context=current_state_context,
                problem=current_problem,
                option=option,
                bundle=value_bundle,
                probe_budget_ms=int(record["probe_budget_ms"]),
                elapsed_ms=float(record["elapsed_ms"]),
            )
        audit["execution_value_prediction"] = deepcopy(prediction)
        audit["value_bundle_hash"] = value_bundle.bundle_hash
        evaluation = evaluations.get(option.option_id, {})
        survivors.append(
            {
                **dict(record),
                "action": action,
                "artifact": artifact,
                "rebase": rebase_audit,
                "value_bundle": value_bundle,
                "execution_value_prediction": prediction,
                "sampler_mean_cost": evaluation.get("mean_cost"),
                "audit": audit,
            }
        )

    all_value_authorized = bool(
        survivors
        and execution_value_predictor is not None
        and all(
            record["execution_value_prediction"] is not None
            and record["execution_value_prediction"].get(
                "selection_authorized"
            )
            is True
            for record in survivors
        )
    )
    selected = None
    ranking_source = "keep_current_no_fresh_bundle"
    if all_value_authorized:
        selected = min(
            survivors,
            key=lambda record: (
                float(
                    record["execution_value_prediction"][
                        "selection_cost"
                    ]
                ),
                float(record["bundle"].objective_value),
                record["option"].option_id,
            ),
        )
        ranking_source = "latest_state_execution_value"
    else:
        sampler_selected_id = decision.selected_option.option_id
        selected = next(
            (
                record
                for record in survivors
                if record["option"].option_id == sampler_selected_id
            ),
            None,
        )
        if selected is not None:
            ranking_source = "sampler_selection_after_freshness"
        elif survivors:
            selected = min(
                survivors,
                key=lambda record: (
                    math.inf
                    if record["sampler_mean_cost"] is None
                    else float(record["sampler_mean_cost"]),
                    float(record["bundle"].objective_value),
                    record["option"].option_id,
                ),
            )
            ranking_source = "sampler_backup_after_stale_selection"

    if selected is not None:
        selected["audit"]["selected"] = True
    selected_action = (
        keep_current_action
        if selected is None
        else selected["action"]
    )
    selection_audit = {
        "candidate_count": len(bundle_candidates),
        "fresh_candidate_count": len(survivors),
        "stale_candidate_count": (
            len(bundle_candidates) - len(survivors)
        ),
        "keep_current_available": True,
        "all_value_predictions_authorized": all_value_authorized,
        "ranking_source": ranking_source,
        "selected_action": selected_action.to_dict(),
        "selected_action_id": selected_action.action_id,
        "selected_action_kind": selected_action.action_kind,
        "selected_option_id": (
            None if selected is None else selected["option"].option_id
        ),
        "selected_bundle_hash": (
            None if selected is None else selected["bundle"].bundle_hash
        ),
        "selected_execution_value_prediction": (
            None
            if selected is None
            else deepcopy(
                selected["execution_value_prediction"]
            )
        ),
        "candidates": candidate_audits,
    }
    return selected, selection_audit


def _operation_specs(
    problem: ResidualFJSPProblem,
) -> dict[str, dict]:
    return {
        str(operation["operation"]): operation
        for job in problem.jobs
        for operation in job["operations"]
    }


def _frozen_predecessor_ready_time(
    *,
    predecessor: str | None,
    problem: ResidualFJSPProblem,
    operation_specs: Mapping[str, Mapping[str, Any]],
) -> float:
    if predecessor is None:
        return float(problem.current_time)
    spec = operation_specs.get(predecessor)
    if spec is None or str(spec.get("status")) == "FINISHED":
        return float(problem.current_time)
    commitment = str(spec.get("commitment", "none"))
    if commitment == "processing":
        for machine in problem.machines:
            if machine.get("current_operation") == predecessor:
                return float(machine["available_at"])
    raise ValueError(
        "cannot safely rebase across unresolved predecessor "
        f"{predecessor}:{commitment}"
    )


def rebase_bundle_for_commit(
    *,
    bundle: PortableIncumbentBundle,
    problem: ResidualFJSPProblem,
) -> tuple[dict | None, dict]:
    """Re-time a certified assignment against the latest physical state."""
    schedule = deepcopy(bundle.payload.get("schedule", []))
    transfers = deepcopy(
        bundle.payload.get("transfer_requests", [])
    )
    expected = set(problem.reschedulable_operations)
    action_by_key = {
        operation_key(item["job_id"], item["op_id"]): item
        for item in schedule
    }
    transfer_by_key = {
        operation_key(item["job_id"], item["op_id"]): item
        for item in transfers
    }
    reasons = []
    if set(action_by_key) != expected:
        reasons.append("repair_scope_changed")
    if set(transfer_by_key) != expected:
        reasons.append("transfer_scope_changed")
    if reasons:
        return None, {
            "passed": False,
            "reasons": reasons,
            "current_problem_hash": problem.input_hash,
            "source_problem_hash": bundle.problem_hash,
        }

    operation_specs = _operation_specs(problem)
    machine_specs = {
        int(machine["machine_id"]): machine
        for machine in problem.machines
    }
    machine_ready = {
        machine_id: max(
            float(problem.current_time),
            float(machine["available_at"]),
        )
        for machine_id, machine in machine_specs.items()
    }
    original_order = sorted(
        expected,
        key=lambda key: (
            float(action_by_key[key]["start_time"]),
            int(key.split(":")[0]),
            int(key.split(":")[1]),
        ),
    )
    pending = set(expected)
    rebased = {}
    job_finish = {}
    while pending:
        ready = [
            key
            for key in original_order
            if key in pending
            and operation_specs[key].get("predecessor") not in pending
        ]
        if not ready:
            return None, {
                "passed": False,
                "reasons": ["cyclic_or_unresolved_precedence"],
                "current_problem_hash": problem.input_hash,
                "source_problem_hash": bundle.problem_hash,
            }
        key = ready[0]
        action = action_by_key[key]
        machine_id = int(action["machine_id"])
        if machine_id not in machine_specs:
            return None, {
                "passed": False,
                "reasons": [f"unknown_machine:{key}:{machine_id}"],
                "current_problem_hash": problem.input_hash,
                "source_problem_hash": bundle.problem_hash,
            }
        duration = float(action["expected_end"]) - float(
            action["start_time"]
        )
        if not math.isfinite(duration) or duration <= 0:
            return None, {
                "passed": False,
                "reasons": [f"invalid_duration:{key}"],
                "current_problem_hash": problem.input_hash,
                "source_problem_hash": bundle.problem_hash,
            }
        spec = operation_specs[key]
        predecessor = spec.get("predecessor")
        try:
            if predecessor in job_finish:
                predecessor_ready = job_finish[predecessor]
            else:
                predecessor_ready = (
                    _frozen_predecessor_ready_time(
                        predecessor=predecessor,
                        problem=problem,
                        operation_specs=operation_specs,
                    )
                )
        except ValueError as exc:
            return None, {
                "passed": False,
                "reasons": [str(exc)],
                "current_problem_hash": problem.input_hash,
                "source_problem_hash": bundle.problem_hash,
            }
        start = max(
            float(problem.current_time),
            float(machine_ready[machine_id]),
            float(predecessor_ready),
            float(spec.get("release", problem.current_time)),
        )
        end = start + duration
        rebased_action = {
            **action,
            "start_time": start,
            "expected_end": end,
        }
        rebased[key] = rebased_action
        machine_ready[machine_id] = end
        job_finish[key] = end
        pending.remove(key)

    rebased_transfers = []
    for key in original_order:
        transfer = transfer_by_key[key]
        action = rebased[key]
        original_action = action_by_key[key]
        shift = float(action["start_time"]) - float(
            original_action["start_time"]
        )
        machine = machine_specs[int(action["machine_id"])]
        ready_time = max(
            float(problem.current_time),
            float(transfer.get("ready_time", problem.current_time))
            + shift,
        )
        rebased_transfers.append(
            {
                **transfer,
                "destination": list(machine["location"]),
                "candidate_machines": [
                    int(action["machine_id"])
                ],
                "ready_time": min(
                    ready_time,
                    float(action["start_time"]),
                ),
            }
        )

    rebased_schedule = [
        rebased[key] for key in original_order
    ]
    artifact = {
        "machine_actions": rebased_schedule,
        "transfer_requests": rebased_transfers,
        "execution_ready": bool(
            bundle.metadata.get("execution_ready", True)
        ),
        "unresolved_commitments": [],
        "stats": {
            "status": "PORTFOLIO_REBASED",
            "makespan": max(
                (
                    float(action["expected_end"])
                    for action in rebased_schedule
                ),
                default=float(problem.current_time),
            ),
            "producer_solver": bundle.producer_solver,
            "source_bundle_hash": bundle.bundle_hash,
        },
    }
    schedule_audit = audit_fjsp_schedule(problem, artifact)
    if not schedule_audit["passed"]:
        return None, {
            "passed": False,
            "reasons": [
                "rebased_schedule_audit_failed",
                *schedule_audit["reasons"],
            ],
            "schedule_audit": schedule_audit,
            "current_problem_hash": problem.input_hash,
            "source_problem_hash": bundle.problem_hash,
        }
    artifact["schedule_audit"] = schedule_audit
    return artifact, {
        "passed": True,
        "reasons": [],
        "schedule_audit": schedule_audit,
        "current_problem_hash": problem.input_hash,
        "source_problem_hash": bundle.problem_hash,
        "snapshot_changed": problem.input_hash != bundle.problem_hash,
        "rebased_operation_count": len(rebased_schedule),
    }


class OnlineFJSPMetaController:
    """Run short probes, select one solver, then safely activate its plan."""

    def __init__(
        self,
        *,
        catalog: SolverCatalog,
        budget: OnlineMetaBudget,
        fallback_solver_id: str,
        failure_cost: float,
        experiment_id: str,
        solver_ids: Sequence[str] | None = None,
        planning_seed_base: int = 0,
        probe_evaluator_factory: Callable[..., Any] = (
            FJSPOrchestrationProbeEvaluator
        ),
        sampler_factory: Callable[..., Any] = (
            ProgressiveWideningPortfolioMCTS
        ),
        physical_advancer_factory: Callable[..., Any] = (
            RealtimePhysicalAdvancer
        ),
        minimum_informative_probe_ms: Mapping[str, int] | None = None,
        execution_value_predictor=None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ):
        if not isinstance(catalog, SolverCatalog):
            raise TypeError("catalog must be a SolverCatalog")
        if fallback_solver_id not in catalog.solver_ids:
            raise ValueError(
                "fallback_solver_id must exist in catalog"
            )
        selected_ids = tuple(solver_ids or catalog.solver_ids)
        if not selected_ids or len(set(selected_ids)) != len(
            selected_ids
        ):
            raise ValueError("solver_ids must be unique and non-empty")
        for solver_id in selected_ids:
            manifest = catalog.get(solver_id)
            if manifest.domain != "fjsp":
                raise ValueError(
                    "online FJSP meta controller accepts FJSP solvers only"
                )
        if fallback_solver_id not in selected_ids:
            raise ValueError(
                "fallback solver must be in the active solver set"
            )
        self.catalog = catalog
        self.budget = budget
        self.fallback_solver_id = str(fallback_solver_id)
        self.failure_cost = float(failure_cost)
        self.experiment_id = str(experiment_id)
        self.solver_ids = selected_ids
        self.planning_seed_base = int(planning_seed_base)
        self.probe_evaluator_factory = probe_evaluator_factory
        self.sampler_factory = sampler_factory
        self.physical_advancer_factory = physical_advancer_factory
        declared_probe_floors = dict(
            minimum_informative_probe_ms or {}
        )
        unknown_probe_floors = sorted(
            set(declared_probe_floors) - set(selected_ids)
        )
        if unknown_probe_floors:
            raise ValueError(
                "minimum informative probe budget references unknown "
                f"solvers: {unknown_probe_floors}"
            )
        schedule = set(self.budget.probe_budget_schedule_ms)
        self.minimum_informative_probe_ms = {}
        for solver_id in selected_ids:
            floor = int(
                declared_probe_floors.get(
                    solver_id,
                    self.budget.probe_budget_schedule_ms[0],
                )
            )
            if floor not in schedule:
                raise ValueError(
                    "minimum informative probe budget must be one of "
                    "the controller probe budget levels"
                )
            self.minimum_informative_probe_ms[solver_id] = floor
        self.execution_value_predictor = execution_value_predictor
        self._clock_ns = clock_ns

    def _candidates(self):
        option_budget_ms = max(
            self.budget.probe_budget_schedule_ms
        )
        return tuple(
            self.catalog.create_option(
                solver_id,
                budget_ms=option_budget_ms,
                metadata={
                    "role": "online_shadow_probe",
                    "experiment_id": self.experiment_id,
                    "minimum_informative_probe_ms": (
                        self.minimum_informative_probe_ms[solver_id]
                    ),
                },
            )
            for solver_id in self.solver_ids
        )

    def _meta_actions(
        self,
        candidates: Sequence[Any] | None = None,
    ) -> tuple[PortfolioMetaAction, ...]:
        options = (
            self._candidates()
            if candidates is None
            else tuple(candidates)
        )
        return build_portfolio_meta_actions(
            options,
            self.budget.probe_budget_schedule_ms,
        )

    def _fallback(
        self,
        *,
        started_at_ns: int,
        status: str,
        reason: str,
        event: Mapping[str, Any],
        event_state: Mapping[str, Any] | None = None,
        sampling_decision: Mapping[str, Any] | None = None,
        physical_clock: Mapping[str, Any] | None = None,
        freshness: Mapping[str, Any] | None = None,
        meta_actions: Sequence[PortfolioMetaAction] | None = None,
    ) -> dict:
        completed_at_ns = self._clock_ns()
        available_actions = tuple(
            self._meta_actions()
            if meta_actions is None
            else meta_actions
        )
        selected_action = next(
            action
            for action in available_actions
            if action.action_kind == "keep_current"
        )
        return {
            "schema_version": ONLINE_META_DECISION_SCHEMA_VERSION,
            "status": status,
            "reason": reason,
            "event": deepcopy(dict(event)),
            "event_state": (
                None
                if event_state is None
                else deepcopy(dict(event_state))
            ),
            "sampling_decision": (
                None
                if sampling_decision is None
                else deepcopy(dict(sampling_decision))
            ),
            "physical_clock": (
                None
                if physical_clock is None
                else deepcopy(dict(physical_clock))
            ),
            "freshness": (
                None
                if freshness is None
                else deepcopy(dict(freshness))
            ),
            "activation": None,
            "available_actions": [
                action.to_dict() for action in available_actions
            ],
            "selected_action": selected_action.to_dict(),
            "selected_action_id": selected_action.action_id,
            "selected_action_kind": selected_action.action_kind,
            "selected_solver_id": None,
            "selected_option_id": None,
            "selected_option_hash": None,
            "selected_bundle_hash": None,
            "fallback_preserved_current_plan": True,
            "started_at_ns": started_at_ns,
            "completed_at_ns": completed_at_ns,
            "end_to_end_wall_ms": (
                completed_at_ns - started_at_ns
            )
            / 1_000_000.0,
            "budget": self.budget.to_dict(),
        }

    def decide_and_commit(
        self,
        *,
        env,
        coordinator,
        event: Mapping[str, Any],
    ) -> dict:
        started_at_ns = self._clock_ns()
        if event.get("type") != "machine_breakdown":
            return self._fallback(
                started_at_ns=started_at_ns,
                status="fallback_unsupported_event",
                reason="v0 supports machine_breakdown only",
                event=event,
            )
        failed_machine_id = int(event["machine_id"])
        observation, event_problem, event_scope = (
            _problem_for_machine_failure(
                env,
                coordinator,
                failed_machine_id,
            )
        )
        if not event_scope:
            return self._fallback(
                started_at_ns=started_at_ns,
                status="no_repair_scope",
                reason="event has no reschedulable affected operations",
                event=event,
            )
        event_signature = physical_state_signature(
            env,
            event_problem,
        )
        event_snapshot_hash = payload_sha256(event_signature)
        value_state_context = {
            **event_signature,
            "snapshot_hash": event_snapshot_hash,
        }
        scope_hash = payload_sha256(
            {
                "problem_hash": event_problem.input_hash,
                "reschedulable_operations": list(event_scope),
                "failed_machine_id": failed_machine_id,
            }
        )
        event_state = {
            "timeline": int(env.env_timeline),
            "snapshot_hash": event_snapshot_hash,
            "problem_hash": event_problem.input_hash,
            "scope_hash": scope_hash,
            "repair_scope": list(event_scope),
        }

        candidates = self._candidates()
        meta_actions = self._meta_actions(candidates)
        fallback_option = next(
            option
            for option in candidates
            if option.solver_id == self.fallback_solver_id
        )
        evaluator = self.probe_evaluator_factory(
            catalog=self.catalog,
            problem=event_problem,
            snapshot_hash=event_snapshot_hash,
            scope_hash=scope_hash,
            experiment_id=self.experiment_id,
            cluster_id=(
                f"online/timeline-{int(env.env_timeline)}"
            ),
        )
        if self.execution_value_predictor is not None:
            evaluator = ExecutionValueProbeDecorator(
                evaluator,
                predictor=(
                    self.execution_value_predictor
                ),
                state_context=value_state_context,
                problem=event_problem,
            )
        sampler = self.sampler_factory(
            evaluator,
            fallback_option_id=fallback_option.option_id,
            failure_cost=self.failure_cost,
            planning_seed_base=self.planning_seed_base,
            initial_candidate_count=min(3, len(candidates)),
            clock_ns=self._clock_ns,
        )
        advancer = self.physical_advancer_factory(
            env=env,
            coordinator=coordinator,
            observation=observation,
            step_period_ms=self.budget.physical_step_period_ms,
            clock_ns=self._clock_ns,
        )
        sampling_decision = None
        sampling_failure = None
        advancer.start()
        try:
            sampling_decision = sampler.sample(
                candidates,
                self.budget.sampling_budget,
            )
        except Exception as exc:
            sampling_failure = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
        finally:
            physical_clock = advancer.stop()

        if sampling_failure is not None:
            return self._fallback(
                started_at_ns=started_at_ns,
                status="fallback_sampling_exception",
                reason=str(sampling_failure["message"]),
                event=event,
                event_state=event_state,
                physical_clock=physical_clock,
                meta_actions=meta_actions,
            )
        sampling_payload = sampling_decision.to_dict()
        if not physical_clock["passed"]:
            return self._fallback(
                started_at_ns=started_at_ns,
                status="fallback_physical_clock_failure",
                reason=str(physical_clock["failure"]),
                event=event,
                event_state=event_state,
                sampling_decision=sampling_payload,
                physical_clock=physical_clock,
                meta_actions=meta_actions,
            )
        if sampling_decision.status != "selected":
            return self._fallback(
                started_at_ns=started_at_ns,
                status="fallback_sampler_status",
                reason=(
                    f"{sampling_decision.status}:"
                    f"{sampling_decision.reason}"
                ),
                event=event,
                event_state=event_state,
                sampling_decision=sampling_payload,
                physical_clock=physical_clock,
                meta_actions=meta_actions,
            )
        bundle_candidates = _feasible_bundle_candidates(
            sampling_decision,
            candidates,
        )
        if not bundle_candidates:
            return self._fallback(
                started_at_ns=started_at_ns,
                status="fallback_no_selected_bundle",
                reason="sampler exposed no certified feasible bundle",
                event=event,
                event_state=event_state,
                sampling_decision=sampling_payload,
                physical_clock=physical_clock,
                meta_actions=meta_actions,
            )

        commit_started_at_ns = self._clock_ns()
        try:
            (
                latest_observation,
                current_problem,
                current_scope,
            ) = _problem_for_machine_failure(
                env,
                coordinator,
                failed_machine_id,
            )
        except Exception as exc:
            return self._fallback(
                started_at_ns=started_at_ns,
                status="fallback_commit_state_failure",
                reason=str(exc),
                event=event,
                event_state=event_state,
                sampling_decision=sampling_payload,
                physical_clock=physical_clock,
                meta_actions=meta_actions,
            )
        current_signature = physical_state_signature(
            env,
            current_problem,
        )
        current_snapshot_hash = payload_sha256(
            current_signature
        )
        current_scope_hash = payload_sha256(
            {
                "problem_hash": current_problem.input_hash,
                "reschedulable_operations": list(current_scope),
                "failed_machine_id": failed_machine_id,
            }
        )
        current_state_context = {
            **current_signature,
            "snapshot_hash": current_snapshot_hash,
        }
        freshness = {
            "event_timeline": event_state["timeline"],
            "commit_timeline": int(env.env_timeline),
            "advanced_steps": (
                int(env.env_timeline) - event_state["timeline"]
            ),
            "event_snapshot_hash": event_snapshot_hash,
            "commit_snapshot_hash": current_snapshot_hash,
            "event_problem_hash": event_problem.input_hash,
            "commit_problem_hash": current_problem.input_hash,
            "snapshot_changed": (
                current_snapshot_hash != event_snapshot_hash
            ),
            "event_scope": list(event_scope),
            "commit_scope": list(current_scope),
        }
        selected, selection_audit = _screen_commit_candidates(
            decision=sampling_decision,
            bundle_candidates=bundle_candidates,
            current_problem=current_problem,
            current_state_context=current_state_context,
            current_snapshot_hash=current_snapshot_hash,
            current_scope_hash=current_scope_hash,
            execution_value_predictor=(
                self.execution_value_predictor
            ),
        )
        freshness["selection"] = selection_audit
        if selected is None:
            freshness["rebase"] = {
                "passed": False,
                "reasons": ["no_candidate_survived_freshness"],
                "current_problem_hash": current_problem.input_hash,
            }
            return self._fallback(
                started_at_ns=started_at_ns,
                status="fallback_stale_plan",
                reason=(
                    "no certified candidate can be safely rebased; "
                    "keep current plan"
                ),
                event=event,
                event_state=event_state,
                sampling_decision=sampling_payload,
                physical_clock=physical_clock,
                freshness=freshness,
                meta_actions=meta_actions,
            )
        selected_option = selected["option"]
        bundle = selected["bundle"]
        artifact = selected["artifact"]
        freshness["rebase"] = deepcopy(selected["rebase"])

        preactivation_at_ns = self._clock_ns()
        preactivation_commit_ms = (
            preactivation_at_ns - commit_started_at_ns
        ) / 1_000_000.0
        preactivation_total_ms = (
            preactivation_at_ns - started_at_ns
        ) / 1_000_000.0
        if (
            preactivation_commit_ms > self.budget.commit_reserve_ms
            or preactivation_total_ms > self.budget.total_wall_ms
        ):
            freshness["preactivation_deadline"] = {
                "commit_wall_ms": preactivation_commit_ms,
                "end_to_end_wall_ms": preactivation_total_ms,
            }
            return self._fallback(
                started_at_ns=started_at_ns,
                status="fallback_before_activation_deadline",
                reason="commit reserve exhausted before activation",
                event=event,
                event_state=event_state,
                sampling_decision=sampling_payload,
                physical_clock=physical_clock,
                freshness=freshness,
                meta_actions=meta_actions,
            )

        solver = coordinator.job_solver
        solver.set_context(latest_observation["task_observation"])
        affected = set(current_problem.reschedulable_operations)
        solver._merge_effective_schedule(artifact, affected)
        revision = solver.plan_revision_ledger.append(
            problem=current_problem,
            output_artifact=artifact,
            solver={
                "solver_type": "online_portfolio_meta_search",
                "solver_id": selected_option.solver_id,
                "solver_version": selected_option.solver_version,
                "option_hash": selected_option.option_hash,
                "bundle_hash": bundle.bundle_hash,
            },
            trigger={
                **deepcopy(dict(event)),
                "type": "online_meta_machine_breakdown",
                "event_snapshot_hash": event_snapshot_hash,
                "commit_snapshot_hash": current_snapshot_hash,
                "sampling_status": sampling_decision.status,
                "commit_ranking_source": (
                    selection_audit["ranking_source"]
                ),
            },
            recovery_level=3,
        )
        try:
            activation = PlanRevisionActivator(solver).activate(
                env.pogema_env,
                revision,
                route_solver=coordinator.route_solver,
            )
        except PlanActivationError as exc:
            freshness["activation_preflight_failure"] = str(exc)
            return self._fallback(
                started_at_ns=started_at_ns,
                status="fallback_activation_rejected",
                reason=str(exc),
                event=event,
                event_state=event_state,
                sampling_decision=sampling_payload,
                physical_clock=physical_clock,
                freshness=freshness,
                meta_actions=meta_actions,
            )

        completed_at_ns = self._clock_ns()
        commit_wall_ms = (
            completed_at_ns - commit_started_at_ns
        ) / 1_000_000.0
        deadline_overrun = (
            completed_at_ns - started_at_ns
            > self.budget.total_wall_ms * 1_000_000
        )
        commit_reserve_overrun = (
            commit_wall_ms > self.budget.commit_reserve_ms
        )
        activation_status = (
            "activated_deadline_violation"
            if deadline_overrun or commit_reserve_overrun
            else "activated"
        )
        selected_action = selected["action"]
        return {
            "schema_version": ONLINE_META_DECISION_SCHEMA_VERSION,
            "status": activation_status,
            "reason": (
                "freshness-filtered certified bundle safely rebased; "
                f"ranking={selection_audit['ranking_source']}"
            ),
            "event": deepcopy(dict(event)),
            "event_state": event_state,
            "sampling_decision": sampling_payload,
            "physical_clock": physical_clock,
            "freshness": freshness,
            "activation": deepcopy(activation),
            "available_actions": [
                action.to_dict() for action in meta_actions
            ],
            "selected_action": selected_action.to_dict(),
            "selected_action_id": selected_action.action_id,
            "selected_action_kind": selected_action.action_kind,
            "selected_solver_id": selected_option.solver_id,
            "selected_option_id": selected_option.option_id,
            "selected_option_hash": selected_option.option_hash,
            "selected_bundle_hash": bundle.bundle_hash,
            "plan_revision_id": revision.revision_id,
            "fallback_preserved_current_plan": False,
            "started_at_ns": started_at_ns,
            "commit_started_at_ns": commit_started_at_ns,
            "completed_at_ns": completed_at_ns,
            "commit_wall_ms": commit_wall_ms,
            "end_to_end_wall_ms": (
                completed_at_ns - started_at_ns
            )
            / 1_000_000.0,
            "deadline_overrun": deadline_overrun,
            "commit_reserve_overrun": commit_reserve_overrun,
            "budget": self.budget.to_dict(),
        }
