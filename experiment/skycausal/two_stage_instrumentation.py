"""Budgeted trajectory instrumentation for one- and two-stage solver options."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from time import perf_counter_ns, sleep
from typing import Any, Callable

from experiment.skycausal.solver_orchestration_contract import (
    AdapterOperationAudit,
    PortableIncumbentBundle,
    SolverOrchestrationAdapter,
)
from experiment.skycausal.solver_trajectory import (
    SolverTrajectoryEvent,
    SolverTrajectoryLog,
)


TWO_STAGE_INSTRUMENTATION_SCHEMA_VERSION = (
    "skycausal.two-stage-instrumentation.v1"
)


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class OrchestrationBudget:
    total_wall_ms: int
    commit_reserve_ms: int
    stage1_budget_ms: int

    def __post_init__(self) -> None:
        if int(self.total_wall_ms) <= 0:
            raise ValueError("total_wall_ms must be positive")
        if int(self.commit_reserve_ms) < 0:
            raise ValueError("commit_reserve_ms must not be negative")
        if int(self.stage1_budget_ms) <= 0:
            raise ValueError("stage1_budget_ms must be positive")
        if int(self.commit_reserve_ms) >= int(self.total_wall_ms):
            raise ValueError(
                "commit reserve must leave a positive selection budget"
            )
        if int(self.stage1_budget_ms) > self.selection_budget_ms:
            raise ValueError(
                "stage1 budget cannot exceed selection budget"
            )

    @property
    def selection_budget_ms(self) -> int:
        return int(self.total_wall_ms) - int(self.commit_reserve_ms)

    def to_dict(self) -> dict:
        return {
            "total_wall_ms": int(self.total_wall_ms),
            "commit_reserve_ms": int(self.commit_reserve_ms),
            "selection_budget_ms": self.selection_budget_ms,
            "stage1_budget_ms": int(self.stage1_budget_ms),
        }


@dataclass(frozen=True)
class LiveCutoffPolicy:
    cooperative_finalize_reserve_ms: int
    poll_interval_ms: int
    record_unchanged_polls: bool = False

    def __post_init__(self) -> None:
        if int(self.cooperative_finalize_reserve_ms) <= 0:
            raise ValueError(
                "cooperative finalize reserve must be positive"
            )
        if int(self.poll_interval_ms) <= 0:
            raise ValueError("poll interval must be positive")
        if int(self.poll_interval_ms) > int(
            self.cooperative_finalize_reserve_ms
        ):
            raise ValueError(
                "poll interval cannot exceed finalize reserve"
            )

    def to_dict(self) -> dict:
        return {
            "cooperative_finalize_reserve_ms": int(
                self.cooperative_finalize_reserve_ms
            ),
            "poll_interval_ms": int(self.poll_interval_ms),
            "record_unchanged_polls": bool(
                self.record_unchanged_polls
            ),
        }


@dataclass(frozen=True)
class InstrumentationResult:
    experiment_id: str
    cluster_id: str
    alternative_id: str
    transition_mode: str
    status: str
    commit_ready: bool
    final_bundle: PortableIncumbentBundle | None
    trajectory: SolverTrajectoryLog
    operation_audits: tuple[AdapterOperationAudit, ...]
    budget_audit: Mapping[str, Any]
    failure: Mapping[str, Any] | None = None

    def to_dict(self) -> dict:
        payload = {
            "schema_version": TWO_STAGE_INSTRUMENTATION_SCHEMA_VERSION,
            "experiment_id": self.experiment_id,
            "cluster_id": self.cluster_id,
            "alternative_id": self.alternative_id,
            "transition_mode": self.transition_mode,
            "status": self.status,
            "commit_ready": bool(self.commit_ready),
            "final_bundle": (
                None
                if self.final_bundle is None
                else self.final_bundle.to_dict()
            ),
            "trajectory": self.trajectory.to_dict(),
            "operation_audits": [
                audit.to_dict() for audit in self.operation_audits
            ],
            "budget_audit": deepcopy(dict(self.budget_audit)),
            "failure": (
                None
                if self.failure is None
                else deepcopy(dict(self.failure))
            ),
        }
        return {**payload, "result_hash": _canonical_hash(payload)}


class _TrajectoryRecorder:
    def __init__(
        self,
        *,
        experiment_id: str,
        cluster_id: str,
        alternative_id: str,
        started_at_ns: int,
        selection_deadline_ns: int,
        clock_ns: Callable[[], int],
    ):
        self.experiment_id = str(experiment_id)
        self.cluster_id = str(cluster_id)
        self.alternative_id = str(alternative_id)
        self.started_at_ns = int(started_at_ns)
        self.selection_deadline_ns = int(selection_deadline_ns)
        self.clock_ns = clock_ns
        self.log = SolverTrajectoryLog()
        self.live_stage_summaries: list[dict] = []

    def append(
        self,
        *,
        stage_id: str,
        adapter: SolverOrchestrationAdapter,
        event_type: str,
        audit: AdapterOperationAudit | None = None,
        bundle: PortableIncumbentBundle | None = None,
        progress: Mapping[str, Any] | None = None,
        transition: Mapping[str, Any] | None = None,
    ) -> None:
        now = int(self.clock_ns())
        incumbent = {}
        if bundle is not None:
            incumbent = {
                "incumbent_id": bundle.incumbent_id,
                "bundle_hash": bundle.bundle_hash,
                "objective_name": bundle.objective_name,
                "objective_value": bundle.objective_value,
                "feasibility_status": bundle.feasibility_status,
            }
        resources = {}
        audit_payload = {}
        if audit is not None:
            resources = {
                "operation_wall_ms": audit.wall_time_ms,
                "operation_service_ms": audit.service_time_ms,
            }
            audit_payload = audit.to_dict()
        self.log.append(
            SolverTrajectoryEvent(
                experiment_id=self.experiment_id,
                cluster_id=self.cluster_id,
                alternative_id=self.alternative_id,
                stage_id=stage_id,
                event_index=len(self.log.events),
                timestamp_monotonic_ns=now,
                elapsed_wall_ms=max(
                    0.0,
                    (now - self.started_at_ns) / 1_000_000.0,
                ),
                remaining_wall_ms=max(
                    0.0,
                    (
                        self.selection_deadline_ns - now
                    ) / 1_000_000.0,
                ),
                solver_id=adapter.descriptor.solver_id,
                solver_version=adapter.descriptor.solver_version,
                config_hash=adapter.descriptor.config_hash,
                event_type=event_type,
                incumbent=incumbent,
                progress=progress or {},
                transition=transition or {},
                resources=resources,
                audit=audit_payload,
            )
        )

    def append_live_summary(
        self,
        *,
        stage_id: str,
        adapter: SolverOrchestrationAdapter,
        summary: Mapping[str, Any],
    ) -> None:
        normalized = deepcopy(dict(summary))
        self.live_stage_summaries.append(normalized)
        self.append(
            stage_id=stage_id,
            adapter=adapter,
            event_type="live_poll_summary",
            progress=normalized,
        )


class TwoStageInstrumentationRunner:
    """Execute instrumented options without committing to the physical system."""

    def __init__(
        self,
        budget: OrchestrationBudget,
        *,
        clock_ns: Callable[[], int] = perf_counter_ns,
        sleeper: Callable[[float], None] = sleep,
        live_cutoff_policy: LiveCutoffPolicy | None = None,
    ):
        self.budget = budget
        self.clock_ns = clock_ns
        self.sleeper = sleeper
        self.live_cutoff_policy = live_cutoff_policy

    def _remaining_ms(self, deadline_ns: int) -> int:
        remaining_ns = int(deadline_ns) - int(self.clock_ns())
        return max(0, remaining_ns // 1_000_000)

    @staticmethod
    def _completed(audit: AdapterOperationAudit) -> bool:
        return audit.supported and audit.status == "completed"

    @staticmethod
    def _failure(
        stage_id: str,
        audit: AdapterOperationAudit | None,
        reason: str,
    ) -> dict:
        return {
            "stage_id": stage_id,
            "reason": reason,
            "operation": None if audit is None else audit.operation,
            "operation_status": None if audit is None else audit.status,
            "operation_supported": (
                None if audit is None else audit.supported
            ),
        }

    def _budget_context(
        self,
        base_context: Mapping[str, Any],
        stage_budget_ms: int,
    ) -> dict:
        return {
            **deepcopy(dict(base_context)),
            "stage_budget_ms": int(stage_budget_ms),
        }

    def _cleanup_after_failure(
        self,
        *,
        adapter: SolverOrchestrationAdapter,
        recorder: _TrajectoryRecorder,
        stage_id: str,
        audits: list[AdapterOperationAudit],
    ) -> None:
        cleanup = adapter.cleanup()
        audits.append(cleanup)
        recorder.append(
            stage_id=stage_id,
            adapter=adapter,
            event_type="failure_cleanup",
            audit=cleanup,
        )
        final_audit = adapter.audit()
        audits.append(final_audit)
        recorder.append(
            stage_id=stage_id,
            adapter=adapter,
            event_type="failure_audit",
            audit=final_audit,
        )

    @staticmethod
    def _live_signature(observation: Mapping[str, Any]) -> str:
        live = observation.get("live_observation")
        if not isinstance(live, Mapping):
            live = {}
        progress = live.get("progress")
        if not isinstance(progress, Mapping):
            progress = {}
        latest = progress.get("latest_event")
        if not isinstance(latest, Mapping):
            latest = {}
        return _canonical_hash(
            {
                "status": live.get("status"),
                "progress_status": progress.get("status"),
                "event_count": progress.get("event_count"),
                "latest_event_index": latest.get("event_index"),
                "latest_objective": latest.get(
                    "incumbent_objective"
                ),
            }
        )

    def _hard_stop_live_stage(
        self,
        *,
        adapter: SolverOrchestrationAdapter,
        recorder: _TrajectoryRecorder,
        stage_id: str,
        audits: list[AdapterOperationAudit],
    ) -> AdapterOperationAudit:
        stopped = adapter.stop("client_timeout")
        audits.append(stopped)
        recorder.append(
            stage_id=stage_id,
            adapter=adapter,
            event_type="hard_stop",
            audit=stopped,
            transition={
                "incumbent_recoverable": False,
                "reason": "client_timeout",
            },
        )
        return stopped

    def _run_live_stage(
        self,
        *,
        adapter: SolverOrchestrationAdapter,
        recorder: _TrajectoryRecorder,
        stage_id: str,
        stage_deadline_ns: int,
        stop_reason: str,
        audits: list[AdapterOperationAudit],
    ) -> dict:
        policy = self.live_cutoff_policy
        if policy is None:
            return {
                "completed": False,
                "status": "live_cutoff_policy_missing",
                "audit": None,
            }
        required = (
            "start_run",
            "await_run",
            "live_observe",
            "request_stop",
        )
        missing = adapter.descriptor.missing_capabilities(required)
        if missing:
            summary = {
                "stage_id": stage_id,
                "status": "live_capability_missing",
                "missing_capabilities": list(missing),
                "poll_count": 0,
                "recorded_poll_count": 0,
                "omitted_observe_audit_count": 0,
                "poll_service_ms_total": 0.0,
                "live_incumbent_seen": False,
                "cooperative_stop_requested": False,
                "hard_cancel_after_observed_incumbent": False,
            }
            recorder.append_live_summary(
                stage_id=stage_id,
                adapter=adapter,
                summary=summary,
            )
            return {
                "completed": False,
                "status": "live_capability_missing",
                "audit": None,
                "summary": summary,
            }

        run_budget_ms = self._remaining_ms(stage_deadline_ns)
        reserve_ms = int(policy.cooperative_finalize_reserve_ms)
        if run_budget_ms <= reserve_ms:
            summary = {
                "stage_id": stage_id,
                "status": "insufficient_live_stage_budget",
                "run_budget_ms": run_budget_ms,
                "poll_count": 0,
                "recorded_poll_count": 0,
                "omitted_observe_audit_count": 0,
                "poll_service_ms_total": 0.0,
                "live_incumbent_seen": False,
                "cooperative_stop_requested": False,
                "hard_cancel_after_observed_incumbent": False,
            }
            recorder.append_live_summary(
                stage_id=stage_id,
                adapter=adapter,
                summary=summary,
            )
            return {
                "completed": False,
                "status": "insufficient_live_stage_budget",
                "audit": None,
                "summary": summary,
            }

        started_run = adapter.start_run(run_budget_ms)
        audits.append(started_run)
        recorder.append(
            stage_id=stage_id,
            adapter=adapter,
            event_type="start_run",
            audit=started_run,
            transition={
                "stage_deadline_monotonic_ns": int(
                    stage_deadline_ns
                ),
                "cooperative_finalize_reserve_ms": reserve_ms,
            },
        )
        if (
            not started_run.supported
            or started_run.status != "running"
        ):
            summary = {
                "stage_id": stage_id,
                "status": "start_run_failed",
                "run_budget_ms": run_budget_ms,
                "poll_count": 0,
                "recorded_poll_count": 0,
                "omitted_observe_audit_count": 0,
                "poll_service_ms_total": 0.0,
                "live_incumbent_seen": False,
                "cooperative_stop_requested": False,
                "hard_cancel_after_observed_incumbent": False,
            }
            recorder.append_live_summary(
                stage_id=stage_id,
                adapter=adapter,
                summary=summary,
            )
            return {
                "completed": False,
                "status": "start_run_failed",
                "audit": started_run,
                "summary": summary,
            }

        stop_guard_ns = int(stage_deadline_ns) - (
            reserve_ms * 1_000_000
        )
        poll_count = 0
        recorded_poll_count = 0
        poll_service_ms_total = 0.0
        incumbent_seen = False
        first_incumbent_elapsed_ms = None
        previous_signature = None
        completion_mode = None
        stop_requested = False
        finalization_started_ns = None
        terminal_audit = None

        while True:
            observation, observed = adapter.observe()
            poll_count += 1
            poll_service_ms_total += observed.wall_time_ms
            now_ns = int(self.clock_ns())
            incumbent_seen = bool(
                incumbent_seen
                or observation.get("live_incumbent_seen")
            )
            if (
                incumbent_seen
                and first_incumbent_elapsed_ms is None
            ):
                first_incumbent_elapsed_ms = max(
                    0.0,
                    (
                        now_ns - recorder.started_at_ns
                    )
                    / 1_000_000.0,
                )
            signature = self._live_signature(observation)
            at_guard = now_ns >= stop_guard_ns
            should_record = (
                policy.record_unchanged_polls
                or poll_count == 1
                or signature != previous_signature
                or at_guard
            )
            if should_record:
                audits.append(observed)
                recorder.append(
                    stage_id=stage_id,
                    adapter=adapter,
                    event_type="live_observe",
                    audit=observed,
                    progress=observation,
                )
                recorded_poll_count += 1
            previous_signature = signature
            if not self._completed(observed):
                terminal_audit = observed
                completion_mode = "observe_failed"
                self._hard_stop_live_stage(
                    adapter=adapter,
                    recorder=recorder,
                    stage_id=stage_id,
                    audits=audits,
                )
                break

            live = observation.get("live_observation")
            live_status = (
                None
                if not isinstance(live, Mapping)
                else live.get("status")
            )
            if live_status in {"completed", "failed"}:
                awaited = adapter.await_run(timeout_ms=0)
                audits.append(awaited)
                recorder.append(
                    stage_id=stage_id,
                    adapter=adapter,
                    event_type="await_run",
                    audit=awaited,
                    transition={"trigger": "normal_completion"},
                )
                terminal_audit = awaited
                completion_mode = (
                    "normal_completion"
                    if self._completed(awaited)
                    else "run_failed"
                )
                break

            if at_guard:
                if not incumbent_seen:
                    probe = adapter.await_run(timeout_ms=0)
                    audits.append(probe)
                    recorder.append(
                        stage_id=stage_id,
                        adapter=adapter,
                        event_type="await_probe",
                        audit=probe,
                        transition={
                            "trigger": "no_incumbent_at_guard"
                        },
                    )
                    terminal_audit = probe
                    if self._completed(probe):
                        completion_mode = "normal_completion_race"
                    else:
                        completion_mode = "no_incumbent_at_guard"
                        self._hard_stop_live_stage(
                            adapter=adapter,
                            recorder=recorder,
                            stage_id=stage_id,
                            audits=audits,
                        )
                    break

                finalization_started_ns = int(self.clock_ns())
                stopped = adapter.request_stop(stop_reason)
                audits.append(stopped)
                recorder.append(
                    stage_id=stage_id,
                    adapter=adapter,
                    event_type="request_stop",
                    audit=stopped,
                    transition={
                        "reason": stop_reason,
                        "stop_guard_monotonic_ns": stop_guard_ns,
                    },
                )
                stop_requested = self._completed(stopped)
                if not stop_requested:
                    probe = adapter.await_run(timeout_ms=0)
                    audits.append(probe)
                    recorder.append(
                        stage_id=stage_id,
                        adapter=adapter,
                        event_type="await_probe",
                        audit=probe,
                        transition={
                            "trigger": "stop_ack_failure"
                        },
                    )
                    terminal_audit = probe
                    if self._completed(probe):
                        completion_mode = "normal_completion_race"
                    else:
                        completion_mode = "cooperative_stop_failed"
                        self._hard_stop_live_stage(
                            adapter=adapter,
                            recorder=recorder,
                            stage_id=stage_id,
                            audits=audits,
                        )
                    break

                awaited = adapter.await_run(
                    timeout_ms=self._remaining_ms(stage_deadline_ns)
                )
                audits.append(awaited)
                recorder.append(
                    stage_id=stage_id,
                    adapter=adapter,
                    event_type="await_run",
                    audit=awaited,
                    transition={
                        "trigger": "cooperative_stop",
                        "reason": stop_reason,
                    },
                )
                terminal_audit = awaited
                if self._completed(awaited):
                    completion_mode = "cooperative_stop"
                else:
                    completion_mode = (
                        "cooperative_finalization_timeout"
                        if awaited.status == "running"
                        else "cooperative_finalization_failed"
                    )
                    self._hard_stop_live_stage(
                        adapter=adapter,
                        recorder=recorder,
                        stage_id=stage_id,
                        audits=audits,
                    )
                break

            remaining_to_guard_ns = max(
                0,
                stop_guard_ns - int(self.clock_ns()),
            )
            sleep_seconds = min(
                int(policy.poll_interval_ms) / 1000.0,
                remaining_to_guard_ns / 1_000_000_000.0,
            )
            if sleep_seconds > 0:
                self.sleeper(sleep_seconds)

        completed = completion_mode in {
            "normal_completion",
            "normal_completion_race",
            "cooperative_stop",
        }
        completed_ns = int(self.clock_ns())
        summary = {
            "stage_id": stage_id,
            "status": completion_mode,
            "run_budget_ms": run_budget_ms,
            "stage_deadline_monotonic_ns": int(stage_deadline_ns),
            "stop_guard_monotonic_ns": stop_guard_ns,
            "poll_interval_ms": int(policy.poll_interval_ms),
            "poll_count": poll_count,
            "recorded_poll_count": recorded_poll_count,
            "omitted_observe_audit_count": (
                poll_count - recorded_poll_count
            ),
            "poll_service_ms_total": poll_service_ms_total,
            "live_incumbent_seen": incumbent_seen,
            "first_incumbent_elapsed_ms": (
                first_incumbent_elapsed_ms
            ),
            "cooperative_stop_requested": stop_requested,
            "cooperative_stop_reason": (
                stop_reason if stop_requested else None
            ),
            "finalization_wall_ms": (
                None
                if finalization_started_ns is None
                else max(
                    0.0,
                    (
                        completed_ns - finalization_started_ns
                    )
                    / 1_000_000.0,
                )
            ),
            "hard_cancel_after_observed_incumbent": bool(
                incumbent_seen and not completed
            ),
        }
        recorder.append_live_summary(
            stage_id=stage_id,
            adapter=adapter,
            summary=summary,
        )
        return {
            "completed": completed,
            "status": completion_mode,
            "audit": terminal_audit,
            "summary": summary,
        }

    def _certify_live_stage(
        self,
        *,
        adapter: SolverOrchestrationAdapter,
        recorder: _TrajectoryRecorder,
        stage_id: str,
        audits: list[AdapterOperationAudit],
    ) -> tuple[
        PortableIncumbentBundle | None,
        bool,
        AdapterOperationAudit,
    ]:
        observation, observed = adapter.observe()
        audits.append(observed)
        recorder.append(
            stage_id=stage_id,
            adapter=adapter,
            event_type="final_observe",
            audit=observed,
            progress=observation,
        )
        bundle, exported = adapter.export_incumbent()
        audits.append(exported)
        recorder.append(
            stage_id=stage_id,
            adapter=adapter,
            event_type="export",
            audit=exported,
            bundle=bundle,
        )
        cleaned = adapter.cleanup()
        audits.append(cleaned)
        recorder.append(
            stage_id=stage_id,
            adapter=adapter,
            event_type="cleanup",
            audit=cleaned,
        )
        audited = adapter.audit()
        audits.append(audited)
        recorder.append(
            stage_id=stage_id,
            adapter=adapter,
            event_type="audit",
            audit=audited,
            bundle=bundle,
        )
        certified = (
            bundle is not None
            and all(
                self._completed(item)
                for item in (
                    observed,
                    exported,
                    cleaned,
                    audited,
                )
            )
        )
        return bundle, certified, audited

    @staticmethod
    def _select_sequence_incumbent(
        *,
        source_bundle: PortableIncumbentBundle,
        target_bundle: PortableIncumbentBundle,
        target: SolverOrchestrationAdapter,
        recorder: _TrajectoryRecorder,
        transition_mode: str,
    ) -> PortableIncumbentBundle | None:
        compatible = (
            source_bundle.objective_name
            == target_bundle.objective_name
            and source_bundle.problem_hash
            == target_bundle.problem_hash
            and source_bundle.snapshot_hash
            == target_bundle.snapshot_hash
            and source_bundle.scope_hash
            == target_bundle.scope_hash
        )
        selected = None
        if compatible:
            selected = (
                target_bundle
                if target_bundle.objective_value
                <= source_bundle.objective_value
                else source_bundle
            )
        recorder.append(
            stage_id="stage_b",
            adapter=target,
            event_type="select_incumbent",
            bundle=selected,
            transition={
                "mode": transition_mode,
                "compatible": compatible,
                "objective_name": source_bundle.objective_name,
                "source_objective": source_bundle.objective_value,
                "target_objective": target_bundle.objective_value,
                "selected_producer": (
                    None
                    if selected is None
                    else selected.producer_solver
                ),
                "source_retained": selected is source_bundle,
            },
        )
        return selected

    def _result(
        self,
        *,
        recorder: _TrajectoryRecorder,
        transition_mode: str,
        status: str,
        final_bundle: PortableIncumbentBundle | None,
        audits: list[AdapterOperationAudit],
        started_at_ns: int,
        selection_deadline_ns: int,
        admitted_stage1_ms: int,
        admitted_stage2_ms: int | None,
        transition_started_ns: int | None,
        transition_completed_ns: int | None,
        failure: Mapping[str, Any] | None = None,
    ) -> InstrumentationResult:
        completed_at_ns = int(self.clock_ns())
        deadline_overrun = completed_at_ns > int(selection_deadline_ns)
        operation_wall_ms = sum(audit.wall_time_ms for audit in audits)
        budget_audit = {
            **self.budget.to_dict(),
            "started_at_monotonic_ns": int(started_at_ns),
            "selection_deadline_monotonic_ns": int(
                selection_deadline_ns
            ),
            "completed_at_monotonic_ns": completed_at_ns,
            "end_to_end_wall_ms": max(
                0.0,
                (completed_at_ns - int(started_at_ns)) / 1_000_000.0,
            ),
            "remaining_selection_ms": self._remaining_ms(
                selection_deadline_ns
            ),
            "deadline_overrun": deadline_overrun,
            "admitted_stage1_ms": int(admitted_stage1_ms),
            "admitted_stage2_ms": (
                None
                if admitted_stage2_ms is None
                else int(admitted_stage2_ms)
            ),
            "transition_wall_ms": (
                None
                if transition_started_ns is None
                or transition_completed_ns is None
                else max(
                    0.0,
                    (
                        int(transition_completed_ns)
                        - int(transition_started_ns)
                    )
                    / 1_000_000.0,
                )
            ),
            "operation_wall_ms_sum": operation_wall_ms,
            "trajectory_event_count": len(recorder.log.events),
            "live_cutoff_policy": (
                None
                if self.live_cutoff_policy is None
                else self.live_cutoff_policy.to_dict()
            ),
            "live_stage_summaries": deepcopy(
                recorder.live_stage_summaries
            ),
        }
        commit_ready = (
            status == "completed"
            and not deadline_overrun
            and final_bundle is not None
            and failure is None
        )
        if deadline_overrun and status == "completed":
            status = "selection_deadline_overrun"
            failure = {
                "stage_id": "root",
                "reason": "selection_deadline_overrun",
            }
            commit_ready = False
        return InstrumentationResult(
            experiment_id=recorder.experiment_id,
            cluster_id=recorder.cluster_id,
            alternative_id=recorder.alternative_id,
            transition_mode=transition_mode,
            status=status,
            commit_ready=commit_ready,
            final_bundle=final_bundle,
            trajectory=recorder.log,
            operation_audits=tuple(audits),
            budget_audit=budget_audit,
            failure=failure,
        )

    @staticmethod
    def _live_failure_payload(
        *,
        stage_id: str,
        outcome: Mapping[str, Any],
    ) -> dict:
        reason = str(outcome["status"])
        payload = {
            "stage_id": stage_id,
            "reason": reason,
            "operation": (
                None
                if outcome.get("audit") is None
                else outcome["audit"].operation
            ),
            "operation_status": (
                None
                if outcome.get("audit") is None
                else outcome["audit"].status
            ),
            "operation_supported": (
                None
                if outcome.get("audit") is None
                else outcome["audit"].supported
            ),
            "outcome_class": (
                "algorithmic_failure"
                if reason == "no_incumbent_at_guard"
                else "infrastructure_or_safety_failure"
            ),
        }
        return payload

    def run_live_single(
        self,
        *,
        adapter: SolverOrchestrationAdapter,
        problem: Mapping[str, Any],
        budget_context: Mapping[str, Any],
        experiment_id: str,
        cluster_id: str,
        alternative_id: str,
    ) -> InstrumentationResult:
        started_at_ns = int(self.clock_ns())
        selection_deadline_ns = (
            started_at_ns + self.budget.selection_budget_ms * 1_000_000
        )
        recorder = _TrajectoryRecorder(
            experiment_id=experiment_id,
            cluster_id=cluster_id,
            alternative_id=alternative_id,
            started_at_ns=started_at_ns,
            selection_deadline_ns=selection_deadline_ns,
            clock_ns=self.clock_ns,
        )
        audits: list[AdapterOperationAudit] = []
        admitted = self._remaining_ms(selection_deadline_ns)
        policy = self.live_cutoff_policy
        if (
            policy is None
            or admitted
            <= int(policy.cooperative_finalize_reserve_ms)
        ):
            return self._result(
                recorder=recorder,
                transition_mode="uninterrupted",
                status="live_admission_rejected",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=0,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure={
                    "stage_id": "single",
                    "reason": (
                        "live_cutoff_policy_missing"
                        if policy is None
                        else "insufficient_live_stage_budget"
                    ),
                },
            )

        started = adapter.start(
            problem,
            self._budget_context(budget_context, admitted),
        )
        audits.append(started)
        recorder.append(
            stage_id="single",
            adapter=adapter,
            event_type="start",
            audit=started,
        )
        if not self._completed(started):
            self._cleanup_after_failure(
                adapter=adapter,
                recorder=recorder,
                stage_id="single",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode="uninterrupted",
                status="start_failed",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=admitted,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure=self._failure(
                    "single",
                    started,
                    "start_failed",
                ),
            )

        outcome = self._run_live_stage(
            adapter=adapter,
            recorder=recorder,
            stage_id="single",
            stage_deadline_ns=selection_deadline_ns,
            stop_reason="budget_reallocation",
            audits=audits,
        )
        run_budget = int(
            outcome.get("summary", {}).get(
                "run_budget_ms",
                admitted,
            )
        )
        if not outcome["completed"]:
            self._cleanup_after_failure(
                adapter=adapter,
                recorder=recorder,
                stage_id="single",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode="uninterrupted",
                status=f"single_{outcome['status']}",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=run_budget,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure=self._live_failure_payload(
                    stage_id="single",
                    outcome=outcome,
                ),
            )

        bundle, certified, final_audit = self._certify_live_stage(
            adapter=adapter,
            recorder=recorder,
            stage_id="single",
            audits=audits,
        )
        return self._result(
            recorder=recorder,
            transition_mode="uninterrupted",
            status="completed" if certified else "certification_failed",
            final_bundle=bundle if certified else None,
            audits=audits,
            started_at_ns=started_at_ns,
            selection_deadline_ns=selection_deadline_ns,
            admitted_stage1_ms=run_budget,
            admitted_stage2_ms=None,
            transition_started_ns=None,
            transition_completed_ns=None,
            failure=(
                None
                if certified
                else self._failure(
                    "single",
                    final_audit,
                    "certification_failed",
                )
            ),
        )

    def run_live_switch(
        self,
        *,
        source: SolverOrchestrationAdapter,
        target: SolverOrchestrationAdapter,
        warm: bool,
        problem: Mapping[str, Any],
        budget_context: Mapping[str, Any],
        experiment_id: str,
        cluster_id: str,
        alternative_id: str,
    ) -> InstrumentationResult:
        transition_mode = "warm_switch" if warm else "cold_switch"
        started_at_ns = int(self.clock_ns())
        selection_deadline_ns = (
            started_at_ns + self.budget.selection_budget_ms * 1_000_000
        )
        stage1_deadline_ns = (
            started_at_ns + self.budget.stage1_budget_ms * 1_000_000
        )
        recorder = _TrajectoryRecorder(
            experiment_id=experiment_id,
            cluster_id=cluster_id,
            alternative_id=alternative_id,
            started_at_ns=started_at_ns,
            selection_deadline_ns=selection_deadline_ns,
            clock_ns=self.clock_ns,
        )
        audits: list[AdapterOperationAudit] = []
        policy = self.live_cutoff_policy
        reserve_ms = (
            0
            if policy is None
            else int(policy.cooperative_finalize_reserve_ms)
        )
        nominal_stage2_ms = (
            self.budget.selection_budget_ms
            - self.budget.stage1_budget_ms
        )
        if (
            policy is None
            or self.budget.stage1_budget_ms <= reserve_ms
            or nominal_stage2_ms <= reserve_ms
        ):
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="live_admission_rejected",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=0,
                admitted_stage2_ms=0,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure={
                    "stage_id": "root",
                    "reason": (
                        "live_cutoff_policy_missing"
                        if policy is None
                        else "nominal_stage_budget_does_not_leave_finalize_reserve"
                    ),
                },
            )

        stage1_context_budget = self._remaining_ms(
            stage1_deadline_ns
        )
        started_a = source.start(
            problem,
            self._budget_context(
                budget_context,
                stage1_context_budget,
            ),
        )
        audits.append(started_a)
        recorder.append(
            stage_id="stage_a",
            adapter=source,
            event_type="start",
            audit=started_a,
        )
        if not self._completed(started_a):
            self._cleanup_after_failure(
                adapter=source,
                recorder=recorder,
                stage_id="stage_a",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="stage_a_start_failed",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=stage1_context_budget,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure=self._failure(
                    "stage_a",
                    started_a,
                    "stage_a_start_failed",
                ),
            )

        outcome_a = self._run_live_stage(
            adapter=source,
            recorder=recorder,
            stage_id="stage_a",
            stage_deadline_ns=stage1_deadline_ns,
            stop_reason="solver_switch",
            audits=audits,
        )
        admitted_a = int(
            outcome_a.get("summary", {}).get(
                "run_budget_ms",
                stage1_context_budget,
            )
        )
        if not outcome_a["completed"]:
            self._cleanup_after_failure(
                adapter=source,
                recorder=recorder,
                stage_id="stage_a",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status=f"stage_a_{outcome_a['status']}",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=admitted_a,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure=self._live_failure_payload(
                    stage_id="stage_a",
                    outcome=outcome_a,
                ),
            )

        transition_started_ns = int(self.clock_ns())
        source_bundle, source_certified, source_audit = (
            self._certify_live_stage(
                adapter=source,
                recorder=recorder,
                stage_id="stage_a",
                audits=audits,
            )
        )
        if not source_certified:
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="stage_a_certification_failed",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=admitted_a,
                admitted_stage2_ms=None,
                transition_started_ns=transition_started_ns,
                transition_completed_ns=int(self.clock_ns()),
                failure=self._failure(
                    "stage_a",
                    source_audit,
                    "stage_a_certification_failed",
                ),
            )

        stage2_context_budget = self._remaining_ms(
            selection_deadline_ns
        )
        if stage2_context_budget <= reserve_ms:
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="stage_b_admission_rejected",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=admitted_a,
                admitted_stage2_ms=0,
                transition_started_ns=transition_started_ns,
                transition_completed_ns=int(self.clock_ns()),
                failure={
                    "stage_id": "stage_b",
                    "reason": "stage_b_does_not_leave_finalize_reserve",
                },
            )

        started_b = target.start(
            problem,
            self._budget_context(
                budget_context,
                stage2_context_budget,
            ),
        )
        audits.append(started_b)
        recorder.append(
            stage_id="stage_b",
            adapter=target,
            event_type="start",
            audit=started_b,
            transition={
                "mode": transition_mode,
                "source_solver": source.descriptor.solver_id,
                "target_solver": target.descriptor.solver_id,
            },
        )
        if not self._completed(started_b):
            self._cleanup_after_failure(
                adapter=target,
                recorder=recorder,
                stage_id="stage_b",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="stage_b_start_failed",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=admitted_a,
                admitted_stage2_ms=stage2_context_budget,
                transition_started_ns=transition_started_ns,
                transition_completed_ns=int(self.clock_ns()),
                failure=self._failure(
                    "stage_b",
                    started_b,
                    "stage_b_start_failed",
                ),
            )

        if warm:
            imported = target.import_warm_start(source_bundle)
            audits.append(imported)
            recorder.append(
                stage_id="stage_b",
                adapter=target,
                event_type="import",
                audit=imported,
                bundle=source_bundle,
                transition={
                    "mode": transition_mode,
                    "source_solver": source.descriptor.solver_id,
                    "target_solver": target.descriptor.solver_id,
                },
            )
            if not self._completed(imported):
                self._cleanup_after_failure(
                    adapter=target,
                    recorder=recorder,
                    stage_id="stage_b",
                    audits=audits,
                )
                return self._result(
                    recorder=recorder,
                    transition_mode=transition_mode,
                    status="warm_import_failed",
                    final_bundle=None,
                    audits=audits,
                    started_at_ns=started_at_ns,
                    selection_deadline_ns=selection_deadline_ns,
                    admitted_stage1_ms=admitted_a,
                    admitted_stage2_ms=stage2_context_budget,
                    transition_started_ns=transition_started_ns,
                    transition_completed_ns=int(self.clock_ns()),
                    failure=self._failure(
                        "stage_b",
                        imported,
                        "warm_import_failed",
                    ),
                )

        transition_completed_ns = int(self.clock_ns())
        outcome_b = self._run_live_stage(
            adapter=target,
            recorder=recorder,
            stage_id="stage_b",
            stage_deadline_ns=selection_deadline_ns,
            stop_reason="budget_reallocation",
            audits=audits,
        )
        admitted_b = int(
            outcome_b.get("summary", {}).get(
                "run_budget_ms",
                stage2_context_budget,
            )
        )
        if not outcome_b["completed"]:
            self._cleanup_after_failure(
                adapter=target,
                recorder=recorder,
                stage_id="stage_b",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status=f"stage_b_{outcome_b['status']}",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=admitted_a,
                admitted_stage2_ms=admitted_b,
                transition_started_ns=transition_started_ns,
                transition_completed_ns=transition_completed_ns,
                failure=self._live_failure_payload(
                    stage_id="stage_b",
                    outcome=outcome_b,
                ),
            )

        final_bundle, target_certified, target_audit = (
            self._certify_live_stage(
                adapter=target,
                recorder=recorder,
                stage_id="stage_b",
                audits=audits,
            )
        )
        selected_bundle = None
        if target_certified:
            selected_bundle = self._select_sequence_incumbent(
                source_bundle=source_bundle,
                target_bundle=final_bundle,
                target=target,
                recorder=recorder,
                transition_mode=transition_mode,
            )
        sequence_certified = (
            target_certified and selected_bundle is not None
        )
        return self._result(
            recorder=recorder,
            transition_mode=transition_mode,
            status=(
                "completed"
                if sequence_certified
                else (
                    "sequence_bundle_incompatible"
                    if target_certified
                    else "stage_b_certification_failed"
                )
            ),
            final_bundle=(
                selected_bundle if sequence_certified else None
            ),
            audits=audits,
            started_at_ns=started_at_ns,
            selection_deadline_ns=selection_deadline_ns,
            admitted_stage1_ms=admitted_a,
            admitted_stage2_ms=admitted_b,
            transition_started_ns=transition_started_ns,
            transition_completed_ns=transition_completed_ns,
            failure=(
                None
                if sequence_certified
                else (
                    {
                        "stage_id": "stage_b",
                        "reason": "sequence_bundle_incompatible",
                    }
                    if target_certified
                    else self._failure(
                        "stage_b",
                        target_audit,
                        "stage_b_certification_failed",
                    )
                )
            ),
        )

    def run_single(
        self,
        *,
        adapter: SolverOrchestrationAdapter,
        problem: Mapping[str, Any],
        budget_context: Mapping[str, Any],
        experiment_id: str,
        cluster_id: str,
        alternative_id: str,
    ) -> InstrumentationResult:
        started_at_ns = int(self.clock_ns())
        selection_deadline_ns = (
            started_at_ns + self.budget.selection_budget_ms * 1_000_000
        )
        recorder = _TrajectoryRecorder(
            experiment_id=experiment_id,
            cluster_id=cluster_id,
            alternative_id=alternative_id,
            started_at_ns=started_at_ns,
            selection_deadline_ns=selection_deadline_ns,
            clock_ns=self.clock_ns,
        )
        audits = []
        admitted = self._remaining_ms(selection_deadline_ns)
        if admitted <= 0:
            return self._result(
                recorder=recorder,
                transition_mode="uninterrupted",
                status="admission_rejected",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=0,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure=self._failure(
                    "single",
                    None,
                    "no_selection_budget",
                ),
            )

        start_audit = adapter.start(
            problem,
            self._budget_context(budget_context, admitted),
        )
        audits.append(start_audit)
        recorder.append(
            stage_id="single",
            adapter=adapter,
            event_type="start",
            audit=start_audit,
        )
        if not self._completed(start_audit):
            self._cleanup_after_failure(
                adapter=adapter,
                recorder=recorder,
                stage_id="single",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode="uninterrupted",
                status="start_failed",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=admitted,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure=self._failure(
                    "single",
                    start_audit,
                    "start_failed",
                ),
            )

        run_budget = self._remaining_ms(selection_deadline_ns)
        if run_budget <= 0:
            self._cleanup_after_failure(
                adapter=adapter,
                recorder=recorder,
                stage_id="single",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode="uninterrupted",
                status="admission_rejected",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=0,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure=self._failure(
                    "single",
                    None,
                    "budget_exhausted_before_run",
                ),
            )
        run_audit = adapter.continue_run(run_budget)
        audits.append(run_audit)
        recorder.append(
            stage_id="single",
            adapter=adapter,
            event_type="run",
            audit=run_audit,
        )
        if not self._completed(run_audit):
            self._cleanup_after_failure(
                adapter=adapter,
                recorder=recorder,
                stage_id="single",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode="uninterrupted",
                status="run_failed",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=run_budget,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure=self._failure(
                    "single",
                    run_audit,
                    "run_failed",
                ),
            )

        observation, observe_audit = adapter.observe()
        audits.append(observe_audit)
        recorder.append(
            stage_id="single",
            adapter=adapter,
            event_type="observe",
            audit=observe_audit,
            progress=observation,
        )
        bundle, export_audit = adapter.export_incumbent()
        audits.append(export_audit)
        recorder.append(
            stage_id="single",
            adapter=adapter,
            event_type="export",
            audit=export_audit,
            bundle=bundle,
        )
        cleanup_audit = adapter.cleanup()
        audits.append(cleanup_audit)
        recorder.append(
            stage_id="single",
            adapter=adapter,
            event_type="cleanup",
            audit=cleanup_audit,
        )
        final_audit = adapter.audit()
        audits.append(final_audit)
        recorder.append(
            stage_id="single",
            adapter=adapter,
            event_type="audit",
            audit=final_audit,
            bundle=bundle,
        )
        final_ok = all(
            self._completed(audit)
            for audit in (
                observe_audit,
                export_audit,
                cleanup_audit,
                final_audit,
            )
        )
        return self._result(
            recorder=recorder,
            transition_mode="uninterrupted",
            status="completed" if final_ok else "certification_failed",
            final_bundle=bundle if final_ok else None,
            audits=audits,
            started_at_ns=started_at_ns,
            selection_deadline_ns=selection_deadline_ns,
            admitted_stage1_ms=run_budget,
            admitted_stage2_ms=None,
            transition_started_ns=None,
            transition_completed_ns=None,
            failure=(
                None
                if final_ok
                else self._failure(
                    "single",
                    final_audit,
                    "certification_failed",
                )
            ),
        )

    def run_switch(
        self,
        *,
        source: SolverOrchestrationAdapter,
        target: SolverOrchestrationAdapter,
        warm: bool,
        problem: Mapping[str, Any],
        budget_context: Mapping[str, Any],
        experiment_id: str,
        cluster_id: str,
        alternative_id: str,
    ) -> InstrumentationResult:
        transition_mode = "warm_switch" if warm else "cold_switch"
        started_at_ns = int(self.clock_ns())
        selection_deadline_ns = (
            started_at_ns + self.budget.selection_budget_ms * 1_000_000
        )
        recorder = _TrajectoryRecorder(
            experiment_id=experiment_id,
            cluster_id=cluster_id,
            alternative_id=alternative_id,
            started_at_ns=started_at_ns,
            selection_deadline_ns=selection_deadline_ns,
            clock_ns=self.clock_ns,
        )
        audits = []
        transition_started_ns = None
        transition_completed_ns = None

        stage1_admitted = min(
            self.budget.stage1_budget_ms,
            self._remaining_ms(selection_deadline_ns),
        )
        if stage1_admitted <= 0:
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="stage_a_admission_rejected",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=0,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure=self._failure(
                    "stage_a",
                    None,
                    "no_stage_a_budget",
                ),
            )

        start_a = source.start(
            problem,
            self._budget_context(
                budget_context,
                stage1_admitted,
            ),
        )
        audits.append(start_a)
        recorder.append(
            stage_id="stage_a",
            adapter=source,
            event_type="start",
            audit=start_a,
        )
        if not self._completed(start_a):
            self._cleanup_after_failure(
                adapter=source,
                recorder=recorder,
                stage_id="stage_a",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="stage_a_start_failed",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=stage1_admitted,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure=self._failure(
                    "stage_a",
                    start_a,
                    "stage_a_start_failed",
                ),
            )

        stage1_run_budget = min(
            stage1_admitted,
            self._remaining_ms(selection_deadline_ns),
        )
        if stage1_run_budget <= 0:
            self._cleanup_after_failure(
                adapter=source,
                recorder=recorder,
                stage_id="stage_a",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="stage_a_admission_rejected",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=0,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure=self._failure(
                    "stage_a",
                    None,
                    "budget_exhausted_before_stage_a_run",
                ),
            )
        stage1_admitted = stage1_run_budget
        run_a = source.continue_run(stage1_admitted)
        audits.append(run_a)
        recorder.append(
            stage_id="stage_a",
            adapter=source,
            event_type="run",
            audit=run_a,
        )
        if not self._completed(run_a):
            self._cleanup_after_failure(
                adapter=source,
                recorder=recorder,
                stage_id="stage_a",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="stage_a_run_failed",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=stage1_admitted,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure=self._failure(
                    "stage_a",
                    run_a,
                    "stage_a_run_failed",
                ),
            )

        observation_a, observe_a = source.observe()
        audits.append(observe_a)
        recorder.append(
            stage_id="stage_a",
            adapter=source,
            event_type="observe",
            audit=observe_a,
            progress=observation_a,
        )
        source_bundle, export_a = source.export_incumbent()
        audits.append(export_a)
        recorder.append(
            stage_id="stage_a",
            adapter=source,
            event_type="export",
            audit=export_a,
            bundle=source_bundle,
        )
        cleanup_a = source.cleanup()
        audits.append(cleanup_a)
        recorder.append(
            stage_id="stage_a",
            adapter=source,
            event_type="cleanup",
            audit=cleanup_a,
        )
        audit_a = source.audit()
        audits.append(audit_a)
        recorder.append(
            stage_id="stage_a",
            adapter=source,
            event_type="audit",
            audit=audit_a,
            bundle=source_bundle,
        )
        stage_a_certified = (
            source_bundle is not None
            and all(
                self._completed(audit)
                for audit in (
                    observe_a,
                    export_a,
                    cleanup_a,
                    audit_a,
                )
            )
        )
        if not stage_a_certified:
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="stage_a_certification_failed",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=stage1_admitted,
                admitted_stage2_ms=None,
                transition_started_ns=None,
                transition_completed_ns=None,
                failure=self._failure(
                    "stage_a",
                    audit_a,
                    "stage_a_certification_failed",
                ),
            )

        transition_started_ns = int(self.clock_ns())
        stage2_context_budget = self._remaining_ms(
            selection_deadline_ns
        )
        if stage2_context_budget <= 0:
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="stage_b_admission_rejected",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=stage1_admitted,
                admitted_stage2_ms=0,
                transition_started_ns=transition_started_ns,
                transition_completed_ns=int(self.clock_ns()),
                failure=self._failure(
                    "stage_b",
                    None,
                    "no_stage_b_budget",
                ),
            )
        start_b = target.start(
            problem,
            self._budget_context(
                budget_context,
                stage2_context_budget,
            ),
        )
        audits.append(start_b)
        recorder.append(
            stage_id="stage_b",
            adapter=target,
            event_type="start",
            audit=start_b,
            transition={
                "mode": transition_mode,
                "source_solver": source.descriptor.solver_id,
                "target_solver": target.descriptor.solver_id,
            },
        )
        if not self._completed(start_b):
            self._cleanup_after_failure(
                adapter=target,
                recorder=recorder,
                stage_id="stage_b",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="stage_b_start_failed",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=stage1_admitted,
                admitted_stage2_ms=stage2_context_budget,
                transition_started_ns=transition_started_ns,
                transition_completed_ns=int(self.clock_ns()),
                failure=self._failure(
                    "stage_b",
                    start_b,
                    "stage_b_start_failed",
                ),
            )

        if warm:
            import_b = target.import_warm_start(source_bundle)
            audits.append(import_b)
            recorder.append(
                stage_id="stage_b",
                adapter=target,
                event_type="import",
                audit=import_b,
                bundle=source_bundle,
                transition={
                    "mode": transition_mode,
                    "source_solver": source.descriptor.solver_id,
                    "target_solver": target.descriptor.solver_id,
                },
            )
            if not self._completed(import_b):
                self._cleanup_after_failure(
                    adapter=target,
                    recorder=recorder,
                    stage_id="stage_b",
                    audits=audits,
                )
                return self._result(
                    recorder=recorder,
                    transition_mode=transition_mode,
                    status="warm_import_failed",
                    final_bundle=None,
                    audits=audits,
                    started_at_ns=started_at_ns,
                    selection_deadline_ns=selection_deadline_ns,
                    admitted_stage1_ms=stage1_admitted,
                    admitted_stage2_ms=stage2_context_budget,
                    transition_started_ns=transition_started_ns,
                    transition_completed_ns=int(self.clock_ns()),
                    failure=self._failure(
                        "stage_b",
                        import_b,
                        "warm_import_failed",
                    ),
                )

        stage2_admitted = self._remaining_ms(selection_deadline_ns)
        transition_completed_ns = int(self.clock_ns())
        if stage2_admitted <= 0:
            self._cleanup_after_failure(
                adapter=target,
                recorder=recorder,
                stage_id="stage_b",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="stage_b_admission_rejected",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=stage1_admitted,
                admitted_stage2_ms=0,
                transition_started_ns=transition_started_ns,
                transition_completed_ns=transition_completed_ns,
                failure=self._failure(
                    "stage_b",
                    None,
                    "budget_exhausted_before_stage_b_run",
                ),
            )

        run_b = target.continue_run(stage2_admitted)
        audits.append(run_b)
        recorder.append(
            stage_id="stage_b",
            adapter=target,
            event_type="run",
            audit=run_b,
            transition={
                "mode": transition_mode,
                "source_bundle_hash": (
                    source_bundle.bundle_hash if warm else None
                ),
            },
        )
        if not self._completed(run_b):
            self._cleanup_after_failure(
                adapter=target,
                recorder=recorder,
                stage_id="stage_b",
                audits=audits,
            )
            return self._result(
                recorder=recorder,
                transition_mode=transition_mode,
                status="stage_b_run_failed",
                final_bundle=None,
                audits=audits,
                started_at_ns=started_at_ns,
                selection_deadline_ns=selection_deadline_ns,
                admitted_stage1_ms=stage1_admitted,
                admitted_stage2_ms=stage2_admitted,
                transition_started_ns=transition_started_ns,
                transition_completed_ns=transition_completed_ns,
                failure=self._failure(
                    "stage_b",
                    run_b,
                    "stage_b_run_failed",
                ),
            )

        observation_b, observe_b = target.observe()
        audits.append(observe_b)
        recorder.append(
            stage_id="stage_b",
            adapter=target,
            event_type="observe",
            audit=observe_b,
            progress=observation_b,
        )
        final_bundle, export_b = target.export_incumbent()
        audits.append(export_b)
        recorder.append(
            stage_id="stage_b",
            adapter=target,
            event_type="export",
            audit=export_b,
            bundle=final_bundle,
        )
        cleanup_b = target.cleanup()
        audits.append(cleanup_b)
        recorder.append(
            stage_id="stage_b",
            adapter=target,
            event_type="cleanup",
            audit=cleanup_b,
        )
        audit_b = target.audit()
        audits.append(audit_b)
        recorder.append(
            stage_id="stage_b",
            adapter=target,
            event_type="audit",
            audit=audit_b,
            bundle=final_bundle,
        )
        stage_b_certified = (
            final_bundle is not None
            and all(
                self._completed(audit)
                for audit in (
                    observe_b,
                    export_b,
                    cleanup_b,
                    audit_b,
                )
            )
        )
        selected_bundle = None
        if stage_b_certified:
            selected_bundle = self._select_sequence_incumbent(
                source_bundle=source_bundle,
                target_bundle=final_bundle,
                target=target,
                recorder=recorder,
                transition_mode=transition_mode,
            )
        sequence_certified = (
            stage_b_certified and selected_bundle is not None
        )
        return self._result(
            recorder=recorder,
            transition_mode=transition_mode,
            status=(
                "completed"
                if sequence_certified
                else (
                    "sequence_bundle_incompatible"
                    if stage_b_certified
                    else "stage_b_certification_failed"
                )
            ),
            final_bundle=(
                selected_bundle if sequence_certified else None
            ),
            audits=audits,
            started_at_ns=started_at_ns,
            selection_deadline_ns=selection_deadline_ns,
            admitted_stage1_ms=stage1_admitted,
            admitted_stage2_ms=stage2_admitted,
            transition_started_ns=transition_started_ns,
            transition_completed_ns=transition_completed_ns,
            failure=(
                None
                if sequence_certified
                else (
                    {
                        "stage_id": "stage_b",
                        "reason": "sequence_bundle_incompatible",
                    }
                    if stage_b_certified
                    else self._failure(
                        "stage_b",
                        audit_b,
                        "stage_b_certification_failed",
                    )
                )
            ),
        )
