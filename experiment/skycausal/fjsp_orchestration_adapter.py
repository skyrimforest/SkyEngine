"""Concrete fixed-stage orchestration adapter for stateless FJSP services."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
from time import perf_counter_ns, sleep
from typing import Any

from experiment.skycausal.solver_orchestration_contract import (
    AdapterCapability,
    AdapterOperationAudit,
    NativeSolverCheckpoint,
    OperationStatus,
    PORTABLE_INCUMBENT_SCHEMA_VERSION,
    PortableIncumbentBundle,
    SolverAdapterDescriptor,
    SolverDomain,
    SolverOrchestrationAdapter,
)
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    OnlineFJSPGatewayError,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
    operation_key,
    payload_sha256,
)


FJSP_SCHEDULE_AUDIT_SCHEMA_VERSION = (
    "skycausal.fjsp-schedule-audit.v1"
)
FJSP_SOLVER_PROGRESS_TRACE_SCHEMA_VERSION = (
    "skyengine.fjsp-solver-progress-trace.v1"
)
FJSP_SOLVER_PROGRESS_AUDIT_SCHEMA_VERSION = (
    "skycausal.fjsp-solver-progress-audit.v1"
)


def _unsupported_audit(
    solver_id: str,
    operation: AdapterCapability,
) -> AdapterOperationAudit:
    now = perf_counter_ns()
    return AdapterOperationAudit(
        solver_id=solver_id,
        operation=operation,
        supported=False,
        status=OperationStatus.UNSUPPORTED,
        started_at_monotonic_ns=now,
        completed_at_monotonic_ns=now,
    )


def _request_ids(audits: list[dict]) -> tuple[str, ...]:
    return tuple(
        str(audit["request_id"])
        for audit in audits
        if audit.get("request_id")
    )


def audit_solver_progress_trace(
    stats: Mapping[str, Any],
) -> dict:
    reasons = []
    trace = stats.get("solver_progress_trace")
    if not isinstance(trace, Mapping):
        trace = {}
        reasons.append("solver_progress_trace_not_mapping")
    if (
        trace.get("schema_version")
        != FJSP_SOLVER_PROGRESS_TRACE_SCHEMA_VERSION
    ):
        reasons.append("unsupported_schema_version")
    if trace.get("objective_name") != "makespan":
        reasons.append("objective_name_not_makespan")
    if trace.get("objective_sense") != "minimize":
        reasons.append("objective_sense_not_minimize")
    if not isinstance(trace.get("time_origin"), str):
        reasons.append("time_origin_not_string")
    if not isinstance(trace.get("sampling"), str):
        reasons.append("sampling_not_string")

    events = trace.get("events")
    if not isinstance(events, list) or not events:
        events = []
        reasons.append("events_not_nonempty_list")

    previous_elapsed = -math.inf
    previous_objective = math.inf
    improvement_count = 0
    last_improvement_elapsed_ms = None
    normalized_events = []
    allowed_event_types = {
        "initial",
        "incumbent",
        "improvement",
        "checkpoint",
        "final",
    }
    for expected_index, event in enumerate(events):
        if not isinstance(event, Mapping):
            reasons.append(f"event_not_mapping:{expected_index}")
            continue
        try:
            event_index = int(event["event_index"])
            event_type = str(event["event_type"])
            elapsed_ms = float(event["elapsed_ms"])
            objective = float(event["incumbent_objective"])
        except (KeyError, TypeError, ValueError):
            reasons.append(f"event_invalid_fields:{expected_index}")
            continue
        if event_index != expected_index:
            reasons.append(f"event_index_mismatch:{expected_index}")
        if event_type not in allowed_event_types:
            reasons.append(
                f"event_type_invalid:{expected_index}:{event_type}"
            )
        if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
            reasons.append(f"elapsed_invalid:{expected_index}")
        elif elapsed_ms + 1e-9 < previous_elapsed:
            reasons.append(f"elapsed_decreased:{expected_index}")
        if not math.isfinite(objective):
            reasons.append(f"objective_invalid:{expected_index}")
        elif objective > previous_objective + 1e-9:
            reasons.append(f"incumbent_worsened:{expected_index}")
        elif (
            normalized_events
            and objective < previous_objective - 1e-9
        ):
            improvement_count += 1
            last_improvement_elapsed_ms = elapsed_ms
        bound = event.get("best_bound")
        if bound is not None:
            try:
                bound = float(bound)
            except (TypeError, ValueError):
                reasons.append(f"bound_invalid:{expected_index}")
            else:
                if not math.isfinite(bound):
                    reasons.append(f"bound_invalid:{expected_index}")
        work = event.get("work")
        if not isinstance(work, Mapping):
            reasons.append(f"work_not_mapping:{expected_index}")
            work = {}
        normalized_events.append(
            {
                "event_index": event_index,
                "event_type": event_type,
                "elapsed_ms": elapsed_ms,
                "incumbent_objective": objective,
                "best_bound": bound,
                "work": deepcopy(dict(work)),
            }
        )
        previous_elapsed = elapsed_ms
        previous_objective = objective

    if normalized_events:
        if normalized_events[0]["event_type"] != "initial":
            reasons.append("first_event_not_initial")
        if normalized_events[-1]["event_type"] != "final":
            reasons.append("last_event_not_final")
        try:
            terminal_objective = float(stats["makespan"])
        except (KeyError, TypeError, ValueError):
            reasons.append("terminal_makespan_invalid")
        else:
            if (
                not math.isfinite(terminal_objective)
                or abs(
                    normalized_events[-1]["incumbent_objective"]
                    - terminal_objective
                )
                > 1e-6
            ):
                reasons.append("terminal_objective_mismatch")
        wall_time = stats.get("wall_time")
        if wall_time is not None:
            try:
                wall_time_ms = float(wall_time) * 1000.0
            except (TypeError, ValueError):
                reasons.append("wall_time_invalid")
            else:
                tolerance_ms = max(20.0, wall_time_ms * 0.05)
                if (
                    not math.isfinite(wall_time_ms)
                    or wall_time_ms < 0
                ):
                    reasons.append("wall_time_invalid")
                elif (
                    normalized_events[-1]["elapsed_ms"]
                    > wall_time_ms + tolerance_ms
                ):
                    reasons.append("trace_exceeds_solver_wall_time")

    reasons = sorted(set(reasons))
    return {
        "schema_version": (
            FJSP_SOLVER_PROGRESS_AUDIT_SCHEMA_VERSION
        ),
        "passed": not reasons,
        "reasons": reasons,
        "trace_schema_version": trace.get("schema_version"),
        "trace_hash": (
            payload_sha256(trace) if isinstance(trace, Mapping) else None
        ),
        "event_count": len(normalized_events),
        "improvement_count": improvement_count,
        "initial_objective": (
            None
            if not normalized_events
            else normalized_events[0]["incumbent_objective"]
        ),
        "terminal_objective": (
            None
            if not normalized_events
            else normalized_events[-1]["incumbent_objective"]
        ),
        "last_improvement_elapsed_ms": (
            last_improvement_elapsed_ms
        ),
        "terminal_elapsed_ms": (
            None
            if not normalized_events
            else normalized_events[-1]["elapsed_ms"]
        ),
    }


def audit_fjsp_schedule(
    problem: ResidualFJSPProblem,
    artifact: Mapping[str, Any],
) -> dict:
    """Validate a residual schedule independently of the producing solver."""
    actions = artifact.get("machine_actions")
    reasons = []
    if not isinstance(actions, list):
        actions = []
        reasons.append("machine_actions_not_list")

    expected = set(problem.reschedulable_operations)
    operation_specs = {}
    release_by_job = {}
    for job in problem.jobs:
        job_id = int(job["job_id"])
        release_by_job[job_id] = max(
            float(problem.current_time),
            float(job.get("release", problem.current_time)),
        )
        for operation in job["operations"]:
            key = str(operation["operation"])
            if key not in expected:
                continue
            operation_specs[key] = {
                "job_id": job_id,
                "op_id": int(operation["op_id"]),
                "alternatives": {
                    int(item["machine_id"]): int(
                        math.ceil(float(item["processing_time"]))
                    )
                    for item in operation["alternatives"]
                },
            }
    machine_available = {
        int(machine["machine_id"]): float(machine["available_at"])
        for machine in problem.machines
    }

    normalized = {}
    for action in actions:
        if not isinstance(action, Mapping):
            reasons.append("machine_action_not_mapping")
            continue
        try:
            job_id = int(action["job_id"])
            op_id = int(action["op_id"])
            machine_id = int(action["machine_id"])
            start = float(action["start_time"])
            end = float(action["expected_end"])
        except (KeyError, TypeError, ValueError):
            reasons.append("machine_action_invalid_fields")
            continue
        if not all(math.isfinite(value) for value in (start, end)):
            reasons.append(
                f"non_finite_time:{operation_key(job_id, op_id)}"
            )
            continue
        key = operation_key(job_id, op_id)
        if key in normalized:
            reasons.append(f"duplicate_operation:{key}")
            continue
        if key not in expected:
            reasons.append(f"unexpected_operation:{key}")
            continue
        spec = operation_specs.get(key)
        if spec is None:
            reasons.append(f"missing_operation_spec:{key}")
            continue
        duration = spec["alternatives"].get(machine_id)
        if duration is None:
            reasons.append(f"invalid_machine:{key}:{machine_id}")
            continue
        if end < start or abs((end - start) - duration) > 1e-6:
            reasons.append(f"duration_mismatch:{key}")
        if start + 1e-6 < release_by_job[job_id]:
            reasons.append(f"job_release_violation:{key}")
        if start + 1e-6 < machine_available.get(machine_id, 0.0):
            reasons.append(f"machine_availability_violation:{key}")
        normalized[key] = {
            "job_id": job_id,
            "op_id": op_id,
            "machine_id": machine_id,
            "start_time": start,
            "expected_end": end,
        }

    missing = sorted(expected - set(normalized))
    reasons.extend(f"missing_operation:{key}" for key in missing)

    by_job = {}
    by_machine = {}
    for key, action in normalized.items():
        by_job.setdefault(action["job_id"], []).append((key, action))
        by_machine.setdefault(action["machine_id"], []).append(
            (key, action)
        )
    for job_actions in by_job.values():
        job_actions.sort(key=lambda item: item[1]["op_id"])
        for (first_key, first), (second_key, second) in zip(
            job_actions,
            job_actions[1:],
        ):
            if second["start_time"] + 1e-6 < first["expected_end"]:
                reasons.append(
                    f"precedence_violation:{first_key}->{second_key}"
                )
    for machine_actions in by_machine.values():
        machine_actions.sort(
            key=lambda item: (
                item[1]["start_time"],
                item[1]["expected_end"],
                item[0],
            )
        )
        for (first_key, first), (second_key, second) in zip(
            machine_actions,
            machine_actions[1:],
        ):
            if second["start_time"] + 1e-6 < first["expected_end"]:
                reasons.append(
                    f"machine_overlap:{first_key}->{second_key}"
                )

    reasons = sorted(set(reasons))
    return {
        "schema_version": FJSP_SCHEDULE_AUDIT_SCHEMA_VERSION,
        "passed": not reasons,
        "reasons": reasons,
        "problem_hash": problem.input_hash,
        "expected_operation_count": len(expected),
        "observed_operation_count": len(normalized),
        "schedule_hash": payload_sha256(
            sorted(
                normalized.values(),
                key=lambda item: (item["job_id"], item["op_id"]),
            )
        ),
    }


class StatelessFJSPOrchestrationAdapter(SolverOrchestrationAdapter):
    """Run one bounded stateless solve and expose an audited incumbent.

    ``continue_run`` is deliberately single-shot. It executes the admitted
    stage budget once; it is not a claim of optimizer-state continuation.
    """

    def __init__(
        self,
        *,
        solver_id: str,
        solver_version: str,
        algorithm: str,
        gateway,
        supports_warm_start: bool = False,
        require_solver_progress_trace: bool = False,
        supports_live_observe: bool = False,
        supports_cooperative_stop: bool = False,
        safe_switch_boundary: str = "no_loaded_transport",
    ):
        self.solver_id = str(solver_id).strip()
        self.solver_version = str(solver_version).strip()
        self.algorithm = str(algorithm).strip()
        if not self.solver_id or not self.solver_version:
            raise ValueError("solver identity must not be empty")
        if not self.algorithm:
            raise ValueError("algorithm must not be empty")
        self.gateway = gateway
        self.supports_warm_start = bool(supports_warm_start)
        self.require_solver_progress_trace = bool(
            require_solver_progress_trace
        )
        self.supports_live_observe = bool(supports_live_observe)
        self.supports_cooperative_stop = bool(
            supports_cooperative_stop
        )
        if self.supports_cooperative_stop and not self.supports_live_observe:
            raise ValueError(
                "cooperative stop requires live observation support"
            )
        capabilities = {
            AdapterCapability.START,
            AdapterCapability.OBSERVE,
            AdapterCapability.EXPORT_INCUMBENT,
            AdapterCapability.CONTINUE_RUN,
            AdapterCapability.STOP,
            AdapterCapability.CLEANUP,
            AdapterCapability.AUDIT,
        }
        if self.supports_warm_start:
            capabilities.add(AdapterCapability.IMPORT_WARM_START)
        if self.supports_live_observe:
            capabilities.update(
                {
                    AdapterCapability.START_RUN,
                    AdapterCapability.AWAIT_RUN,
                    AdapterCapability.LIVE_OBSERVE,
                }
            )
        if self.supports_cooperative_stop:
            capabilities.add(AdapterCapability.REQUEST_STOP)
        config_hash = payload_sha256(
            {
                "solver_id": self.solver_id,
                "solver_version": self.solver_version,
                "algorithm": self.algorithm,
                "service_url": str(self.gateway.service_url),
                "config": deepcopy(dict(self.gateway.config)),
                "require_solver_progress_trace": (
                    self.require_solver_progress_trace
                ),
                "supports_live_observe": self.supports_live_observe,
                "supports_cooperative_stop": (
                    self.supports_cooperative_stop
                ),
            }
        )
        self._descriptor = SolverAdapterDescriptor(
            solver_id=self.solver_id,
            solver_version=self.solver_version,
            domain=SolverDomain.FJSP,
            config_hash=config_hash,
            capabilities=frozenset(capabilities),
            portable_bundle_schema_versions=(
                PORTABLE_INCUMBENT_SCHEMA_VERSION,
            ),
            safe_switch_boundaries=(safe_switch_boundary,),
            metadata={
                "execution_mode": "single_shot_stateless_stage",
                "algorithm": self.algorithm,
                "native_resume": False,
                "require_solver_progress_trace": (
                    self.require_solver_progress_trace
                ),
                "supports_live_observe": self.supports_live_observe,
                "supports_cooperative_stop": (
                    self.supports_cooperative_stop
                ),
            },
        )
        self._problem: ResidualFJSPProblem | None = None
        self._snapshot_hash: str | None = None
        self._scope_hash: str | None = None
        self._artifact: dict | None = None
        self._imported_bundle: PortableIncumbentBundle | None = None
        self._last_error: dict | None = None
        self._started = False
        self._completed = False
        self._live_request_id: str | None = None
        self._live_request_audit_offset = 0
        self._live_incumbent_seen = False

    @property
    def descriptor(self) -> SolverAdapterDescriptor:
        return self._descriptor

    def _audit(
        self,
        operation: AdapterCapability,
        started: int,
        *,
        status: OperationStatus = OperationStatus.COMPLETED,
        input_hash: str | None = None,
        output_hash: str | None = None,
        request_audits: list[dict] | None = None,
        request_ids: tuple[str, ...] = (),
        details: Mapping[str, Any] | None = None,
    ) -> AdapterOperationAudit:
        completed = perf_counter_ns()
        request_audits = list(request_audits or [])
        return AdapterOperationAudit(
            solver_id=self.solver_id,
            operation=operation,
            supported=True,
            status=status,
            started_at_monotonic_ns=started,
            completed_at_monotonic_ns=completed,
            service_time_ms=(completed - started) / 1_000_000.0,
            request_ids=tuple(
                dict.fromkeys(
                    (*request_ids, *_request_ids(request_audits))
                )
            ),
            input_hash=input_hash,
            output_hash=output_hash,
            deadline_audit={
                "requests": [
                    deepcopy(audit.get("deadline_audit"))
                    for audit in request_audits
                    if audit.get("deadline_audit") is not None
                ]
            },
            details=details or {},
        )

    def start(
        self,
        problem: Mapping[str, Any],
        budget_context: Mapping[str, Any],
    ) -> AdapterOperationAudit:
        started = perf_counter_ns()
        active_request_ids = self.gateway.active_request_ids()
        if active_request_ids:
            return self._audit(
                AdapterCapability.START,
                started,
                status=OperationStatus.REJECTED,
                request_ids=tuple(active_request_ids),
                details={
                    "reason": "gateway_has_active_requests",
                },
            )
        try:
            residual = ResidualFJSPProblem.from_dict(dict(problem))
            stage_budget_ms = int(budget_context["stage_budget_ms"])
            snapshot_hash = str(budget_context["snapshot_hash"])
            scope_hash = str(budget_context["scope_hash"])
            if stage_budget_ms <= 0:
                raise ValueError("stage_budget_ms must be positive")
            if len(snapshot_hash) != 64 or len(scope_hash) != 64:
                raise ValueError(
                    "snapshot_hash and scope_hash must be SHA256 digests"
                )
        except (KeyError, TypeError, ValueError) as exc:
            return self._audit(
                AdapterCapability.START,
                started,
                status=OperationStatus.REJECTED,
                details={
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
        self._problem = residual
        self._snapshot_hash = snapshot_hash
        self._scope_hash = scope_hash
        self.gateway.budget_ms = stage_budget_ms
        self._artifact = None
        self._imported_bundle = None
        self._last_error = None
        self._started = True
        self._completed = False
        self._live_request_id = None
        self._live_request_audit_offset = 0
        self._live_incumbent_seen = False
        return self._audit(
            AdapterCapability.START,
            started,
            input_hash=residual.input_hash,
            details={
                "stage_budget_ms": stage_budget_ms,
                "execution_mode": "single_shot_stateless_stage",
            },
        )

    def observe(self) -> tuple[Mapping[str, Any], AdapterOperationAudit]:
        started = perf_counter_ns()
        live_observation = None
        if self._live_request_id is not None:
            live_observation = self.gateway.observe_request(
                self._live_request_id
            )
            progress = live_observation.get("progress", {})
            latest_event = progress.get("latest_event")
            if isinstance(latest_event, Mapping):
                try:
                    live_objective = float(
                        latest_event["incumbent_objective"]
                    )
                except (KeyError, TypeError, ValueError):
                    live_objective = math.nan
                if math.isfinite(live_objective):
                    self._live_incumbent_seen = True
        observation = {
            "started": self._started,
            "completed": self._completed,
            "artifact_available": self._artifact is not None,
            "warm_start_imported": self._imported_bundle is not None,
            "active_request_ids": list(
                self.gateway.active_request_ids()
            ),
            "stats": (
                {}
                if self._artifact is None
                else deepcopy(self._artifact.get("stats", {}))
            ),
            "last_error": deepcopy(self._last_error),
            "live_request_id": self._live_request_id,
            "live_incumbent_seen": self._live_incumbent_seen,
            "live_observation": live_observation,
        }
        observation["solver_progress_trace_audit"] = (
            None
            if self._artifact is None
            else audit_solver_progress_trace(
                self._artifact.get("stats", {})
            )
        )
        audit = self._audit(
            AdapterCapability.OBSERVE,
            started,
            output_hash=payload_sha256(observation),
            request_ids=(
                ()
                if self._live_request_id is None
                else (self._live_request_id,)
            ),
        )
        return observation, audit

    def export_incumbent(
        self,
    ) -> tuple[PortableIncumbentBundle | None, AdapterOperationAudit]:
        started = perf_counter_ns()
        if self._problem is None or self._artifact is None:
            return None, self._audit(
                AdapterCapability.EXPORT_INCUMBENT,
                started,
                status=OperationStatus.REJECTED,
                details={"reason": "no_completed_artifact"},
            )
        schedule_audit = audit_fjsp_schedule(
            self._problem,
            self._artifact,
        )
        if not schedule_audit["passed"]:
            return None, self._audit(
                AdapterCapability.EXPORT_INCUMBENT,
                started,
                status=OperationStatus.REJECTED,
                details={
                    "reason": "schedule_audit_failed",
                    "schedule_audit": schedule_audit,
                },
            )
        actions = deepcopy(self._artifact["machine_actions"])
        machine_assignments = {
            operation_key(item["job_id"], item["op_id"]): int(
                item["machine_id"]
            )
            for item in actions
        }
        stats = self._artifact.get("stats", {})
        trace_audit = audit_solver_progress_trace(stats)
        objective = stats.get("makespan")
        if objective is None:
            objective = max(
                (
                    float(action["expected_end"])
                    for action in actions
                ),
                default=float(self._problem.current_time),
            ) - float(self._problem.current_time)
        bundle = PortableIncumbentBundle(
            domain=SolverDomain.FJSP,
            problem_hash=self._problem.input_hash,
            snapshot_hash=str(self._snapshot_hash),
            scope_hash=str(self._scope_hash),
            incumbent_id=payload_sha256(
                {
                    "solver": self.solver_id,
                    "problem": self._problem.input_hash,
                    "schedule": actions,
                }
            ),
            payload={
                "schedule": actions,
                "machine_assignments": machine_assignments,
                "transfer_requests": deepcopy(
                    self._artifact.get("transfer_requests", [])
                ),
            },
            objective_name="makespan",
            objective_value=float(objective),
            feasibility_status="certified",
            feasibility_certificate=schedule_audit,
            certificate_scope="residual_fjsp",
            certificate_hash=payload_sha256(schedule_audit),
            producer_solver=self.solver_id,
            producer_config_hash=self.descriptor.config_hash,
            created_at_monotonic_ns=perf_counter_ns(),
            metadata={
                "algorithm": self.algorithm,
                "execution_ready": self._artifact.get(
                    "execution_ready",
                    True,
                ),
                "solver_progress_trace_audit": trace_audit,
            },
        )
        return bundle, self._audit(
            AdapterCapability.EXPORT_INCUMBENT,
            started,
            output_hash=bundle.bundle_hash,
            details={"schedule_audit": schedule_audit},
        )

    def import_warm_start(
        self,
        bundle: PortableIncumbentBundle,
    ) -> AdapterOperationAudit:
        if not self.supports_warm_start:
            return _unsupported_audit(
                self.solver_id,
                AdapterCapability.IMPORT_WARM_START,
            )
        started = perf_counter_ns()
        reasons = []
        if self._problem is None or not self._started:
            reasons.append("adapter_not_started")
        if not isinstance(bundle, PortableIncumbentBundle):
            reasons.append("invalid_bundle_type")
        else:
            if bundle.domain != SolverDomain.FJSP.value:
                reasons.append("domain_mismatch")
            if (
                self._problem is not None
                and bundle.problem_hash != self._problem.input_hash
            ):
                reasons.append("problem_hash_mismatch")
            if bundle.snapshot_hash != self._snapshot_hash:
                reasons.append("snapshot_hash_mismatch")
            if bundle.scope_hash != self._scope_hash:
                reasons.append("scope_hash_mismatch")
            if bundle.feasibility_status != "certified":
                reasons.append("bundle_not_certified")
        if reasons:
            return self._audit(
                AdapterCapability.IMPORT_WARM_START,
                started,
                status=OperationStatus.REJECTED,
                details={"reasons": reasons},
            )
        self._imported_bundle = bundle
        return self._audit(
            AdapterCapability.IMPORT_WARM_START,
            started,
            input_hash=bundle.bundle_hash,
            details={
                "source_solver": bundle.producer_solver,
                "source_incumbent_id": bundle.incumbent_id,
            },
        )

    def native_checkpoint(
        self,
    ) -> tuple[NativeSolverCheckpoint | None, AdapterOperationAudit]:
        return None, _unsupported_audit(
            self.solver_id,
            AdapterCapability.NATIVE_CHECKPOINT,
        )

    def native_resume(
        self,
        checkpoint: NativeSolverCheckpoint,
    ) -> AdapterOperationAudit:
        return _unsupported_audit(
            self.solver_id,
            AdapterCapability.NATIVE_RESUME,
        )

    def continue_run(
        self,
        delta_budget_ms: int,
    ) -> AdapterOperationAudit:
        started = perf_counter_ns()
        if not self._started or self._problem is None:
            return self._audit(
                AdapterCapability.CONTINUE_RUN,
                started,
                status=OperationStatus.REJECTED,
                details={"reason": "adapter_not_started"},
            )
        if self._completed:
            return self._audit(
                AdapterCapability.CONTINUE_RUN,
                started,
                status=OperationStatus.REJECTED,
                details={"reason": "single_shot_stage_already_completed"},
            )
        if self._live_request_id is not None:
            return self._audit(
                AdapterCapability.CONTINUE_RUN,
                started,
                status=OperationStatus.REJECTED,
                request_ids=(self._live_request_id,),
                details={"reason": "live_run_already_active"},
            )
        try:
            budget_ms = int(delta_budget_ms)
        except (TypeError, ValueError):
            budget_ms = 0
        if budget_ms <= 0:
            return self._audit(
                AdapterCapability.CONTINUE_RUN,
                started,
                status=OperationStatus.REJECTED,
                details={"reason": "delta_budget_ms_must_be_positive"},
            )
        self.gateway.budget_ms = budget_ms
        request_audit_offset = len(self.gateway.request_audits)
        try:
            self._artifact = self.gateway.solve(
                self._problem,
                warm_start_bundle=(
                    None
                    if self._imported_bundle is None
                    else self._imported_bundle.to_dict()
                ),
            )
        except OnlineFJSPGatewayError as exc:
            self._last_error = {
                "failure_type": exc.failure_type,
                "message": str(exc),
            }
            request_audits = self.gateway.request_audits[
                request_audit_offset:
            ]
            return self._audit(
                AdapterCapability.CONTINUE_RUN,
                started,
                status=(
                    OperationStatus.HARD_DEADLINE
                    if exc.failure_type == "hard_deadline"
                    else OperationStatus.FAILED
                ),
                input_hash=self._problem.input_hash,
                request_audits=request_audits,
                details=deepcopy(self._last_error),
            )
        self._completed = True
        request_audits = self.gateway.request_audits[
            request_audit_offset:
        ]
        artifact_hash = payload_sha256(self._artifact)
        trace_audit = audit_solver_progress_trace(
            self._artifact.get("stats", {})
        )
        if (
            self.require_solver_progress_trace
            and not trace_audit["passed"]
        ):
            self._completed = False
            self._last_error = {
                "failure_type": "solver_progress_trace_invalid",
                "trace_audit": trace_audit,
            }
            return self._audit(
                AdapterCapability.CONTINUE_RUN,
                started,
                status=OperationStatus.FAILED,
                input_hash=self._problem.input_hash,
                output_hash=artifact_hash,
                request_audits=request_audits,
                details=deepcopy(self._last_error),
            )
        return self._audit(
            AdapterCapability.CONTINUE_RUN,
            started,
            input_hash=self._problem.input_hash,
            output_hash=artifact_hash,
            request_audits=request_audits,
            details={
                "stage_budget_ms": budget_ms,
                "warm_start_used": self._imported_bundle is not None,
                "artifact_hash": artifact_hash,
                "solver_progress_trace_audit": trace_audit,
            },
        )

    def start_run(
        self,
        delta_budget_ms: int,
    ) -> AdapterOperationAudit:
        if not self.supports_live_observe:
            return _unsupported_audit(
                self.solver_id,
                AdapterCapability.START_RUN,
            )
        started = perf_counter_ns()
        if not self._started or self._problem is None:
            return self._audit(
                AdapterCapability.START_RUN,
                started,
                status=OperationStatus.REJECTED,
                details={"reason": "adapter_not_started"},
            )
        if self._completed:
            return self._audit(
                AdapterCapability.START_RUN,
                started,
                status=OperationStatus.REJECTED,
                details={"reason": "single_shot_stage_already_completed"},
            )
        if self._live_request_id is not None:
            return self._audit(
                AdapterCapability.START_RUN,
                started,
                status=OperationStatus.REJECTED,
                request_ids=(self._live_request_id,),
                details={"reason": "live_run_already_active"},
            )
        try:
            budget_ms = int(delta_budget_ms)
        except (TypeError, ValueError):
            budget_ms = 0
        if budget_ms <= 0:
            return self._audit(
                AdapterCapability.START_RUN,
                started,
                status=OperationStatus.REJECTED,
                details={"reason": "delta_budget_ms_must_be_positive"},
            )
        self.gateway.budget_ms = budget_ms
        self._live_request_audit_offset = len(
            self.gateway.request_audits
        )
        try:
            request_id = self.gateway.begin_solve(
                self._problem,
                warm_start_bundle=(
                    None
                    if self._imported_bundle is None
                    else self._imported_bundle.to_dict()
                ),
            )
        except OnlineFJSPGatewayError as exc:
            self._last_error = {
                "failure_type": exc.failure_type,
                "message": str(exc),
            }
            return self._audit(
                AdapterCapability.START_RUN,
                started,
                status=OperationStatus.FAILED,
                input_hash=self._problem.input_hash,
                details=deepcopy(self._last_error),
            )
        self._live_request_id = request_id
        self._live_incumbent_seen = False
        return self._audit(
            AdapterCapability.START_RUN,
            started,
            status=OperationStatus.RUNNING,
            input_hash=self._problem.input_hash,
            request_ids=(request_id,),
            details={
                "stage_budget_ms": budget_ms,
                "warm_start_used": self._imported_bundle is not None,
            },
        )

    def await_run(
        self,
        timeout_ms: int | None = None,
    ) -> AdapterOperationAudit:
        if not self.supports_live_observe:
            return _unsupported_audit(
                self.solver_id,
                AdapterCapability.AWAIT_RUN,
            )
        started = perf_counter_ns()
        request_id = self._live_request_id
        if request_id is None:
            return self._audit(
                AdapterCapability.AWAIT_RUN,
                started,
                status=OperationStatus.REJECTED,
                details={"reason": "no_live_run"},
            )
        try:
            artifact = self.gateway.await_request(
                request_id,
                timeout_ms=timeout_ms,
            )
        except OnlineFJSPGatewayError as exc:
            self._last_error = {
                "failure_type": exc.failure_type,
                "message": str(exc),
            }
            request_audits = self.gateway.request_audits[
                self._live_request_audit_offset:
            ]
            try:
                self.gateway.forget_request(request_id)
            except RuntimeError:
                pass
            self._live_request_id = None
            return self._audit(
                AdapterCapability.AWAIT_RUN,
                started,
                status=(
                    OperationStatus.HARD_DEADLINE
                    if exc.failure_type == "hard_deadline"
                    else (
                        OperationStatus.CANCELLED
                        if exc.failure_type == "solver_cancelled"
                        else OperationStatus.FAILED
                    )
                ),
                input_hash=self._problem.input_hash,
                request_audits=request_audits,
                request_ids=(request_id,),
                details=deepcopy(self._last_error),
            )
        if artifact is None:
            return self._audit(
                AdapterCapability.AWAIT_RUN,
                started,
                status=OperationStatus.RUNNING,
                input_hash=self._problem.input_hash,
                request_ids=(request_id,),
                details={"timeout_ms": timeout_ms},
            )

        self._artifact = artifact
        artifact_hash = payload_sha256(artifact)
        trace_audit = audit_solver_progress_trace(
            artifact.get("stats", {})
        )
        request_audits = self.gateway.request_audits[
            self._live_request_audit_offset:
        ]
        self.gateway.forget_request(request_id)
        self._live_request_id = None
        if (
            self.require_solver_progress_trace
            and not trace_audit["passed"]
        ):
            self._last_error = {
                "failure_type": "solver_progress_trace_invalid",
                "trace_audit": trace_audit,
            }
            return self._audit(
                AdapterCapability.AWAIT_RUN,
                started,
                status=OperationStatus.FAILED,
                input_hash=self._problem.input_hash,
                output_hash=artifact_hash,
                request_audits=request_audits,
                request_ids=(request_id,),
                details=deepcopy(self._last_error),
            )
        self._completed = True
        return self._audit(
            AdapterCapability.AWAIT_RUN,
            started,
            input_hash=self._problem.input_hash,
            output_hash=artifact_hash,
            request_audits=request_audits,
            request_ids=(request_id,),
            details={
                "artifact_hash": artifact_hash,
                "solver_progress_trace_audit": trace_audit,
            },
        )

    def request_stop(self, reason: str) -> AdapterOperationAudit:
        if not self.supports_cooperative_stop:
            return _unsupported_audit(
                self.solver_id,
                AdapterCapability.REQUEST_STOP,
            )
        started = perf_counter_ns()
        request_id = self._live_request_id
        if request_id is None:
            return self._audit(
                AdapterCapability.REQUEST_STOP,
                started,
                status=OperationStatus.REJECTED,
                details={"reason": "no_live_run"},
            )
        if not self._live_incumbent_seen:
            return self._audit(
                AdapterCapability.REQUEST_STOP,
                started,
                status=OperationStatus.REJECTED,
                request_ids=(request_id,),
                details={"reason": "no_live_incumbent_observed"},
            )
        attempts = []
        try:
            for _ in range(6):
                result = self.gateway.request_stop(
                    request_id,
                    reason=reason,
                )
                attempts.append(result)
                if result.get("status") != "not_active_yet":
                    break
                sleep(0.01)
        except ValueError as exc:
            return self._audit(
                AdapterCapability.REQUEST_STOP,
                started,
                status=OperationStatus.REJECTED,
                request_ids=(request_id,),
                details={"error": str(exc)},
            )
        acknowledged = (
            bool(attempts)
            and attempts[-1].get("status") == "stop_requested"
        )
        return self._audit(
            AdapterCapability.REQUEST_STOP,
            started,
            status=(
                OperationStatus.COMPLETED
                if acknowledged
                else OperationStatus.FAILED
            ),
            request_ids=(request_id,),
            details={
                "reason": reason,
                "attempts": attempts,
                "artifact_pending": acknowledged,
            },
        )

    def _cancel_live_request(self, reason: str) -> list[dict]:
        request_id = self._live_request_id
        if request_id is None:
            return []
        attempts = []
        for _attempt in range(6):
            result = self.gateway.cancel_request(request_id, reason)
            attempts.append(
                {"request_id": request_id, "result": result}
            )
            if result.get("status") != "not_active_yet":
                break
            sleep(0.01)
        try:
            self.gateway.await_request(
                request_id,
                timeout_ms=(
                    self.gateway.cancel_ack_timeout_ms + 100
                ),
            )
        except OnlineFJSPGatewayError as exc:
            self._last_error = {
                "failure_type": exc.failure_type,
                "message": str(exc),
            }
        try:
            self.gateway.forget_request(request_id)
        except RuntimeError:
            return attempts
        self._live_request_id = None
        return attempts

    def stop(self, reason: str) -> AdapterOperationAudit:
        started = perf_counter_ns()
        try:
            cancellations = self._cancel_live_request(reason)
            cancellations.extend(
                self.gateway.cancel_active_requests(reason=reason)
            )
        except ValueError as exc:
            return self._audit(
                AdapterCapability.STOP,
                started,
                status=OperationStatus.REJECTED,
                details={"error": str(exc)},
            )
        active = list(self.gateway.active_request_ids())
        return self._audit(
            AdapterCapability.STOP,
            started,
            status=(
                OperationStatus.COMPLETED
                if not active
                else OperationStatus.FAILED
            ),
            details={
                "reason": str(reason),
                "cancellations": cancellations,
                "active_request_ids_after": active,
                "incumbent_recoverable_after_cancel": False,
            },
        )

    def cleanup(self) -> AdapterOperationAudit:
        started = perf_counter_ns()
        cancellations = self._cancel_live_request("client_cancel")
        cancellations.extend(
            self.gateway.cancel_active_requests(
                reason="client_cancel",
            )
        )
        active = list(self.gateway.active_request_ids())
        return self._audit(
            AdapterCapability.CLEANUP,
            started,
            status=(
                OperationStatus.COMPLETED
                if not active
                else OperationStatus.FAILED
            ),
            details={
                "cancellations": cancellations,
                "active_request_ids_after": active,
            },
        )

    def audit(self) -> AdapterOperationAudit:
        started = perf_counter_ns()
        active = list(self.gateway.active_request_ids())
        schedule_audit = (
            None
            if self._problem is None or self._artifact is None
            else audit_fjsp_schedule(self._problem, self._artifact)
        )
        trace_audit = (
            None
            if self._artifact is None
            else audit_solver_progress_trace(
                self._artifact.get("stats", {})
            )
        )
        passed = (
            not active
            and self._completed
            and schedule_audit is not None
            and schedule_audit["passed"]
            and (
                not self.require_solver_progress_trace
                or (
                    trace_audit is not None
                    and trace_audit["passed"]
                )
            )
        )
        return self._audit(
            AdapterCapability.AUDIT,
            started,
            status=(
                OperationStatus.COMPLETED
                if passed
                else OperationStatus.FAILED
            ),
            details={
                "passed": passed,
                "active_request_ids": active,
                "schedule_audit": schedule_audit,
                "solver_progress_trace_audit": trace_audit,
                "last_error": deepcopy(self._last_error),
            },
        )
