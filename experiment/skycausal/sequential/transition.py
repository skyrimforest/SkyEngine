"""Deterministic KEEP/SWITCH transitions over immutable node artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from time import perf_counter
from typing import Any

import numpy as np

from experiment.skycausal.counterfactual_evaluation import (
    RecipeRuntime,
    _action_signature,
    _collect_metrics,
    _progress_signature,
    preserve_process_rng,
    terminal_makespan,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
    TransitionType,
)
from experiment.skycausal.sequential.search_state import (
    SearchNodeState,
    semantic_snapshot_hash,
)
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.Component.solver_protocol import (
    SolverStatus,
)
from sky_executor.grid_factory.factory.snapshot import (
    ExogenousTape,
    normalize_exogenous_tape,
    snapshot_hash,
)


class TransitionStatus(str, Enum):
    SUCCESS = "SUCCESS"
    TERMINAL = "TERMINAL"
    INFEASIBLE = "INFEASIBLE"
    NO_PATH = "NO_PATH"
    NO_ASSIGNMENT = "NO_ASSIGNMENT"
    TIMEOUT = "TIMEOUT"
    UNSUPPORTED = "UNSUPPORTED"
    ERROR = "ERROR"
    STALE_STATE = "STALE_STATE"


_SOLVER_STATUS = {
    SolverStatus.INFEASIBLE: TransitionStatus.INFEASIBLE,
    SolverStatus.NO_PATH: TransitionStatus.NO_PATH,
    SolverStatus.NO_ASSIGNMENT: TransitionStatus.NO_ASSIGNMENT,
    SolverStatus.TIMEOUT: TransitionStatus.TIMEOUT,
    SolverStatus.UNSUPPORTED: TransitionStatus.UNSUPPORTED,
    SolverStatus.INVALID_INPUT: TransitionStatus.ERROR,
    SolverStatus.ERROR: TransitionStatus.ERROR,
}


def slice_exogenous_tape(
    tape: ExogenousTape | Mapping[str, Any],
    offset: int,
) -> ExogenousTape:
    """Return the unconsumed root-relative future at a child node."""
    normalized = normalize_exogenous_tape(tape)
    consumed = int(offset)
    if consumed < 0:
        raise ValueError("tape offset must not be negative")
    events = []
    for event in normalized.exception_events:
        original_offset = int(event["step_offset"])
        if original_offset <= consumed:
            continue
        shifted = deepcopy(event)
        shifted["step_offset"] = original_offset - consumed
        events.append(shifted)
    return ExogenousTape(
        exception_events=tuple(events),
        processing_times=normalized.processing_times,
        strict_processing_times=normalized.strict_processing_times,
    )


@dataclass
class TransitionResult:
    status: TransitionStatus
    action: OrchestrationAction
    child_state: SearchNodeState | None
    metrics: dict[str, Any]
    runtime_ms: float
    solver_runtime_ms: float
    switch_runtime_ms: float
    executed_steps: int
    fallback_used: bool
    failure_reason: str | None
    diagnostics: dict[str, Any]

    def deterministic_signature(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "action": self.action.to_dict(),
            "child_state_hash": (
                self.child_state.search_state_hash
                if self.child_state is not None
                else None
            ),
            "metrics": deepcopy(self.metrics),
            "executed_steps": self.executed_steps,
            "fallback_used": self.fallback_used,
            "failure_reason": self.failure_reason,
            "trajectory_hash": self.diagnostics.get("trajectory_hash"),
        }


class TransitionEngine:
    """Restore one node, apply one action, execute H, capture its child."""

    def __init__(
        self,
        *,
        env_template,
        catalog,
        runtime_factory=RecipeRuntime,
    ):
        self.env_template = env_template
        self.catalog = catalog
        self.runtime_factory = runtime_factory

    def transition(
        self,
        node_state: SearchNodeState,
        action: OrchestrationAction,
        *,
        execution_steps: int,
        exogenous_tape: ExogenousTape | Mapping[str, Any],
    ) -> TransitionResult:
        if int(execution_steps) <= 0:
            raise ValueError("execution_steps must be positive")
        tape = normalize_exogenous_tape(exogenous_tape)
        canonical_action = action.canonicalize(node_state.active_recipe)
        if tape.digest != node_state.tape_hash:
            return self._failure(
                canonical_action,
                TransitionStatus.STALE_STATE,
                "node tape hash does not match supplied ExogenousTape",
            )

        with preserve_process_rng():
            branch = self.env_template.clone_from_snapshot(
                node_state.env_snapshot
            )
            if int(branch.env_timeline) != node_state.physical_step:
                return self._failure(
                    canonical_action,
                    TransitionStatus.STALE_STATE,
                    "node physical_step does not match restored environment",
                )
            if node_state.tape_offset == 0:
                branch.apply_exogenous_tape(tape)
            switch_started = perf_counter()
            try:
                runtime, active_recipe = self._runtime_for_action(
                    node_state,
                    canonical_action,
                )
                if canonical_action.action_type in {
                    TransitionType.SWITCH,
                    TransitionType.RESTART,
                    TransitionType.INITIALIZE,
                }:
                    runtime.set_request_namespace(
                        "phase4-"
                        + canonical_hash(
                            {
                                "node": node_state.search_state_hash,
                                "action": canonical_action.digest,
                            }
                        )[:20]
                    )
            except (TypeError, ValueError, ImportError) as exc:
                return self._failure(
                    canonical_action,
                    TransitionStatus.ERROR,
                    f"runtime initialization failed: {type(exc).__name__}: {exc}",
                )
            switch_runtime_ms = (
                (perf_counter() - switch_started) * 1000.0
                if canonical_action.action_type
                in {
                    TransitionType.SWITCH,
                    TransitionType.RESTART,
                    TransitionType.INITIALIZE,
                }
                else 0.0
            )

            observation = branch.observe()
            trace = []
            snapshot_artifact_hashes = []
            solver_runtime_ms = 0.0
            fallback_used = False
            status = TransitionStatus.SUCCESS
            failure_reason = None
            executed_steps = 0
            previous_progress = _progress_signature(branch)
            transition_started = perf_counter()

            for local_step in range(1, int(execution_steps) + 1):
                decision = runtime.decide(observation)
                solver_runtime_ms += decision.solver_runtime_ms
                fallback_used = fallback_used or decision.fallback_used
                if decision.failure is not None:
                    status = _SOLVER_STATUS.get(
                        decision.failure.status,
                        TransitionStatus.ERROR,
                    )
                    failure_reason = str(
                        decision.failure.diagnostics.get(
                            "reason",
                            decision.failure.diagnostics.get(
                                "error",
                                decision.failure.status.value,
                            ),
                        )
                    )
                    break
                if decision.actions is None:
                    status = TransitionStatus.ERROR
                    failure_reason = "successful solver results lack actions"
                    break

                observation, _rewards, terminations, truncations, info = (
                    branch.step(decision.actions)
                )
                executed_steps += 1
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
                    status = _SOLVER_STATUS.get(
                        expected.status,
                        TransitionStatus.ERROR,
                    )
                    failure_reason = str(
                        expected.diagnostics.get("error", expected.status.value)
                    )
                    event_responses = []

                trace_snapshot = branch.export_snapshot()
                semantic_env_hash = semantic_snapshot_hash(trace_snapshot)
                snapshot_artifact_hashes.append(
                    snapshot_hash(trace_snapshot)
                )
                trace.append(
                    {
                        "local_step": local_step,
                        "physical_step": int(branch.env_timeline),
                        "actions": _action_signature(decision.actions),
                        "events": events,
                        "event_responses": event_responses,
                        "snapshot_hash": semantic_env_hash,
                        "runtime_snapshot_hash": runtime.export_snapshot().digest,
                    }
                )
                if status is not TransitionStatus.SUCCESS:
                    break
                if bool(terminations.get("job_done", False)):
                    status = TransitionStatus.TERMINAL
                    break
                if any(
                    bool(value)
                    for value in truncations.values()
                    if isinstance(value, (bool, np.bool_))
                ):
                    status = TransitionStatus.ERROR
                    failure_reason = "environment reported truncation"
                    break
                progress = _progress_signature(branch)
                previous_progress = progress

            runtime_ms = (perf_counter() - transition_started) * 1000.0
            metrics = _collect_metrics(branch)
            if status is TransitionStatus.TERMINAL:
                summary = branch.metrics_hub.get_episode_summary()
                metrics["completed_makespan"] = terminal_makespan(
                    summary,
                    timeline=branch.env_timeline,
                )
            child = None
            if status in {
                TransitionStatus.SUCCESS,
                TransitionStatus.TERMINAL,
            }:
                child = SearchNodeState(
                    env_snapshot=branch.export_snapshot(),
                    active_recipe=active_recipe,
                    runtime_snapshot=runtime.export_snapshot(),
                    tape_hash=tape.digest,
                    tape_offset=node_state.tape_offset + executed_steps,
                    physical_step=int(branch.env_timeline),
                    search_depth=node_state.search_depth + 1,
                )
            return TransitionResult(
                status=status,
                action=canonical_action,
                child_state=child,
                metrics=metrics,
                runtime_ms=runtime_ms,
                solver_runtime_ms=solver_runtime_ms,
                switch_runtime_ms=switch_runtime_ms,
                executed_steps=executed_steps,
                fallback_used=fallback_used,
                failure_reason=failure_reason,
                diagnostics={
                    "parent_state_hash": node_state.search_state_hash,
                    "tape_hash": tape.digest,
                    "tape_offset_before": node_state.tape_offset,
                    "tape_offset_after": (
                        node_state.tape_offset + executed_steps
                    ),
                    "trajectory": trace,
                    "trajectory_hash": canonical_hash(trace),
                    "snapshot_artifact_hashes": snapshot_artifact_hashes,
                    "runtime_continuity": (
                        canonical_action.action_type is TransitionType.KEEP
                    ),
                    "cold_initialization": (
                        canonical_action.action_type
                        in {
                            TransitionType.SWITCH,
                            TransitionType.RESTART,
                            TransitionType.INITIALIZE,
                        }
                    ),
                },
            )

    def _runtime_for_action(
        self,
        node_state: SearchNodeState,
        action: OrchestrationAction,
    ) -> tuple[RecipeRuntime, Any]:
        if action.action_type is TransitionType.KEEP:
            if (
                node_state.active_recipe is None
                or node_state.runtime_snapshot is None
            ):
                raise ValueError(
                    "KEEP requires active recipe and runtime snapshot"
                )
            runtime = self.runtime_factory(
                node_state.active_recipe,
                catalog=self.catalog,
            )
            runtime.import_snapshot(node_state.runtime_snapshot)
            return runtime, node_state.active_recipe
        if action.action_type is TransitionType.RESTART:
            if (
                node_state.active_recipe is None
                or action.target_recipe is None
                or action.target_recipe.recipe_hash
                != node_state.active_recipe.recipe_hash
            ):
                raise ValueError(
                    "RESTART requires the currently active recipe"
                )
            runtime = self.runtime_factory(
                action.target_recipe,
                catalog=self.catalog,
            )
            return runtime, action.target_recipe
        if action.action_type is TransitionType.INITIALIZE:
            if node_state.active_recipe is not None:
                raise ValueError(
                    "INITIALIZE is only valid for a root without active recipe"
                )
        elif node_state.active_recipe is None:
            raise ValueError("SWITCH requires an active recipe")
        assert action.target_recipe is not None
        runtime = self.runtime_factory(
            action.target_recipe,
            catalog=self.catalog,
        )
        return runtime, action.target_recipe

    @staticmethod
    def _failure(
        action: OrchestrationAction,
        status: TransitionStatus,
        reason: str,
    ) -> TransitionResult:
        return TransitionResult(
            status=status,
            action=action,
            child_state=None,
            metrics={},
            runtime_ms=0.0,
            solver_runtime_ms=0.0,
            switch_runtime_ms=0.0,
            executed_steps=0,
            fallback_used=False,
            failure_reason=reason,
            diagnostics={"trajectory_hash": canonical_hash([])},
        )
