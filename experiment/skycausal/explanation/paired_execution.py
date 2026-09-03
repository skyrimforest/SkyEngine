"""Paired branch execution with explicit low-level interventions."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from time import perf_counter
from typing import Any

import numpy as np

from experiment.skycausal.counterfactual_evaluation import (
    RecipeRuntime,
    _action_signature,
    _collect_metrics,
    preserve_process_rng,
    terminal_makespan,
)
from experiment.skycausal.explanation.intervention import (
    AssignmentIntervention,
    RouteIntervention,
)
from experiment.skycausal.explanation.mechanism_trace import BranchOutcome
from experiment.skycausal.monitoring.feature_extractor import (
    StateFeatureExtractor,
)
from experiment.skycausal.monitoring.state_monitor import OnlineStateMonitor
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
    TransitionType,
)
from experiment.skycausal.sequential.search_state import (
    SearchNodeState,
    semantic_snapshot_hash,
)
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.snapshot import (
    ExogenousTape,
    normalize_exogenous_tape,
)


def _task_id(task: Any) -> int | None:
    return (
        None
        if task is None
        else int(getattr(task, "task_id"))
    )


def _branch_actions(actions: Mapping[str, Any]) -> dict[str, Any]:
    """Copy action containers while preserving branch-local task objects."""
    assign_actions = actions.get("assign_actions") or {}
    return {
        "job_actions": dict(actions.get("job_actions") or {}),
        "assign_actions": {
            **dict(assign_actions),
            "assignments": dict(
                assign_actions.get("assignments") or {}
            ),
            "pending_transfers": list(
                assign_actions.get("pending_transfers") or ()
            ),
        },
        "agent_actions": list(actions.get("agent_actions") or ()),
    }


def _numeric_feature_values(feature) -> dict[str, float]:
    values: dict[str, float] = {}
    for family in (
        "production",
        "transport",
        "traffic",
        "solver",
        "progress",
    ):
        for key, value in getattr(feature, family).items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                values[f"{family}.{key}"] = float(value)
    return values


class PairedBranchExecutor:
    """Execute actual and explicit alternatives from one immutable node."""

    def __init__(
        self,
        *,
        env_template,
        catalog,
        mechanism_interval_steps: int = 10,
        terminal_max_steps: int = 256,
    ):
        if int(mechanism_interval_steps) <= 0:
            raise ValueError("mechanism interval must be positive")
        if int(terminal_max_steps) <= 0:
            raise ValueError("terminal max steps must be positive")
        self.env_template = env_template
        self.catalog = catalog
        self.mechanism_interval_steps = int(
            mechanism_interval_steps
        )
        self.terminal_max_steps = int(terminal_max_steps)

    def probe_actions(
        self,
        node_state: SearchNodeState,
    ) -> dict[str, Any]:
        if (
            node_state.active_recipe is None
            or node_state.runtime_snapshot is None
        ):
            raise ValueError("action probe requires an active runtime")
        with preserve_process_rng():
            branch = self.env_template.clone_from_snapshot(
                node_state.env_snapshot
            )
            runtime = RecipeRuntime(
                node_state.active_recipe,
                catalog=self.catalog,
            )
            runtime.import_snapshot(node_state.runtime_snapshot)
            decision = runtime.decide(branch.observe())
            if decision.failure is not None or decision.actions is None:
                raise RuntimeError(
                    "active runtime cannot produce a legal action probe"
                )
            return _branch_actions(decision.actions)

    def execute(
        self,
        node_state: SearchNodeState,
        *,
        action: OrchestrationAction,
        exogenous_tape: ExogenousTape | Mapping[str, Any],
        intervention: AssignmentIntervention
        | RouteIntervention
        | None = None,
        max_steps: int | None = None,
    ) -> BranchOutcome:
        tape = normalize_exogenous_tape(exogenous_tape)
        if tape.digest != node_state.tape_hash:
            raise ValueError("node and explanation Tape hashes differ")
        step_limit = (
            self.terminal_max_steps
            if max_steps is None
            else int(max_steps)
        )
        if step_limit <= 0:
            raise ValueError("max_steps must be positive")
        canonical_action = action.canonicalize(
            node_state.active_recipe
        )
        root_hash = self.env_template.snapshot_hash()
        started = perf_counter()

        with preserve_process_rng():
            branch = self.env_template.clone_from_snapshot(
                node_state.env_snapshot
            )
            if node_state.tape_offset == 0:
                branch.apply_exogenous_tape(tape)
            runtime = self._runtime_for_action(
                node_state,
                canonical_action,
            )
            if canonical_action.action_type in {
                TransitionType.SWITCH,
                TransitionType.INITIALIZE,
            }:
                runtime.set_request_namespace(
                    "explain-"
                    + canonical_hash(
                        {
                            "node": node_state.search_state_hash,
                            "action": canonical_action.digest,
                        }
                    )[:20]
                )
            self._validate_intervention(branch, intervention)

            observation = branch.observe()
            monitor = OnlineStateMonitor(
                self.mechanism_interval_steps
            )
            extractor = StateFeatureExtractor(directed_edges=True)
            monitor.observe(branch, runtime)
            trajectory: list[dict[str, Any]] = []
            checkpoints: list[dict[str, Any]] = []
            solver_runtime_ms = 0.0
            fallback_count = 0
            status = "MAX_STEPS"
            failure_reason = None
            executed_steps = 0

            for relative_step in range(1, step_limit + 1):
                decision = runtime.decide(observation)
                solver_runtime_ms += decision.solver_runtime_ms
                fallback_count += int(decision.fallback_used)
                if decision.failure is not None:
                    status = decision.failure.status.value
                    failure_reason = str(
                        decision.failure.diagnostics.get(
                            "reason",
                            decision.failure.status.value,
                        )
                    )
                    break
                if decision.actions is None:
                    status = "ERROR"
                    failure_reason = "solver returned no actions"
                    break
                actions = _branch_actions(decision.actions)
                changes = self._apply_intervention(
                    branch,
                    actions,
                    intervention,
                    relative_step=relative_step,
                )
                observation, _, terminations, truncations, info = (
                    branch.step(actions)
                )
                executed_steps += 1
                events = deepcopy(info.get("events", []))
                event_responses = runtime.handle_events(
                    events,
                    observation=observation,
                    execution_env=branch.pogema_env,
                )
                sample = monitor.observe(
                    branch,
                    runtime,
                    decision=decision,
                    actions=actions,
                    events=events,
                )
                snapshot = branch.export_snapshot()
                trajectory.append(
                    {
                        "relative_step": relative_step,
                        "physical_step": int(branch.env_timeline),
                        "actions": _action_signature(actions),
                        "intervention_changes": changes,
                        "positions": [
                            list(agent["position"])
                            for agent in sample.agents
                        ],
                        "active_tasks": [
                            agent.get("task_id")
                            for agent in sample.agents
                        ],
                        "events": events,
                        "event_responses": event_responses,
                        "snapshot_hash": semantic_snapshot_hash(snapshot),
                        "runtime_hash": runtime.export_snapshot().digest,
                    }
                )
                terminal = bool(terminations.get("job_done", False))
                truncated = any(
                    bool(value)
                    for value in truncations.values()
                    if isinstance(value, (bool, np.bool_))
                )
                checkpoint_due = (
                    relative_step % self.mechanism_interval_steps == 0
                    or terminal
                    or truncated
                )
                if checkpoint_due and len(monitor.samples) >= 2:
                    feature = extractor.extract(
                        monitor.current_window()
                    )
                    checkpoints.append(
                        {
                            "relative_step": relative_step,
                            "physical_step": int(branch.env_timeline),
                            "feature_hash": feature.digest,
                            "values": _numeric_feature_values(feature),
                            "feature_vector": feature.to_dict(),
                            "heatmap": (
                                extractor.last_heatmap.to_dict()
                                if extractor.last_heatmap is not None
                                else None
                            ),
                        }
                    )
                if terminal:
                    status = "TERMINAL"
                    break
                if truncated:
                    status = "TRUNCATED"
                    failure_reason = "environment reported truncation"
                    break

            if (
                len(monitor.samples) >= 2
                and (
                    not checkpoints
                    or checkpoints[-1]["relative_step"]
                    != executed_steps
                )
            ):
                feature = extractor.extract(monitor.current_window())
                checkpoints.append(
                    {
                        "relative_step": executed_steps,
                        "physical_step": int(branch.env_timeline),
                        "feature_hash": feature.digest,
                        "values": _numeric_feature_values(feature),
                        "feature_vector": feature.to_dict(),
                        "heatmap": (
                            extractor.last_heatmap.to_dict()
                            if extractor.last_heatmap is not None
                            else None
                        ),
                    }
                )
            terminal_metrics = _collect_metrics(branch)
            terminal_outcome = None
            if status == "TERMINAL":
                summary = branch.metrics_hub.get_episode_summary()
                terminal_outcome = terminal_makespan(
                    summary,
                    timeline=branch.env_timeline,
                )
                terminal_metrics["completed_makespan"] = (
                    terminal_outcome
                )

        root_unchanged = self.env_template.snapshot_hash() == root_hash
        if not root_unchanged:
            raise RuntimeError("explanation execution mutated root")
        runtime_ms = (perf_counter() - started) * 1000.0
        action_id = canonical_action.action_id
        if intervention is not None:
            action_id += "+" + intervention.intervention_id
        return BranchOutcome(
            action_id=action_id,
            status=status,
            terminal_outcome=terminal_outcome,
            terminal_metrics=terminal_metrics,
            trajectory=tuple(trajectory),
            mechanism_checkpoints=tuple(checkpoints),
            cost={
                "runtime_ms": runtime_ms,
                "solver_runtime_ms": solver_runtime_ms,
                "rollout_count": 1.0,
                "transition_count": 1.0,
                "simulated_physical_steps": float(executed_steps),
                "fallback_count": float(fallback_count),
            },
            root_unchanged=root_unchanged,
            failure_reason=failure_reason,
        )

    def _runtime_for_action(
        self,
        node_state: SearchNodeState,
        action: OrchestrationAction,
    ) -> RecipeRuntime:
        if action.action_type is TransitionType.KEEP:
            if (
                node_state.active_recipe is None
                or node_state.runtime_snapshot is None
            ):
                raise ValueError("KEEP requires active runtime")
            runtime = RecipeRuntime(
                node_state.active_recipe,
                catalog=self.catalog,
            )
            runtime.import_snapshot(node_state.runtime_snapshot)
            return runtime
        if (
            action.action_type is TransitionType.INITIALIZE
            and node_state.active_recipe is not None
        ):
            raise ValueError("INITIALIZE requires empty active runtime")
        if (
            action.action_type is TransitionType.SWITCH
            and node_state.active_recipe is None
        ):
            raise ValueError("SWITCH requires active runtime")
        assert action.target_recipe is not None
        return RecipeRuntime(action.target_recipe, catalog=self.catalog)

    @staticmethod
    def _validate_intervention(branch, intervention) -> None:
        if intervention is None:
            return
        penv = branch.pogema_env
        if isinstance(intervention, AssignmentIntervention):
            if intervention.alternative_agv_id >= len(
                penv.agv_current_task
            ):
                raise ValueError("assignment alternative AGV is unknown")
            if (
                str(penv.agv_status[intervention.alternative_agv_id])
                != "OK"
            ):
                raise ValueError("assignment alternative AGV is unavailable")
            if (
                penv.agv_current_task[
                    intervention.alternative_agv_id
                ]
                is not None
            ):
                raise ValueError("assignment alternative AGV is not idle")
            return
        if isinstance(intervention, RouteIntervention):
            if intervention.agent_id >= len(penv.agv_current_task):
                raise ValueError("route intervention AGV is unknown")
            task = penv.agv_current_task[intervention.agent_id]
            if task is None or int(task.task_id) != intervention.task_id:
                raise ValueError("route intervention task is not active")
            if str(penv.agv_status[intervention.agent_id]) != "OK":
                raise ValueError("route intervention AGV is unavailable")
            start = tuple(penv.grid.positions_xy[intervention.agent_id])
            goal = tuple(task.current_goal)
            if intervention.path[0] != start:
                raise ValueError("route path does not start at AGV position")
            if intervention.path[-1] != goal:
                raise ValueError("route path does not end at task goal")
            obstacles = penv.grid.obstacles
            for cell in intervention.path:
                if (
                    not 0 <= cell[0] < obstacles.shape[0]
                    or not 0 <= cell[1] < obstacles.shape[1]
                    or int(obstacles[cell]) != 0
                ):
                    raise ValueError("route path crosses blocked cell")
            return
        raise TypeError("unsupported explanation intervention")

    def _apply_intervention(
        self,
        branch,
        actions: dict[str, Any],
        intervention,
        *,
        relative_step: int,
    ) -> list[dict[str, Any]]:
        if intervention is None:
            return []
        if isinstance(intervention, AssignmentIntervention):
            if relative_step != 1:
                return []
            assignments = actions["assign_actions"]["assignments"]
            actual_task = assignments.get(
                intervention.actual_agv_id
            )
            if _task_id(actual_task) != intervention.task_id:
                raise ValueError(
                    "actual assignment does not match intervention"
                )
            if assignments.get(intervention.alternative_agv_id) is not None:
                raise ValueError(
                    "alternative AGV received another base assignment"
                )
            assignments[intervention.actual_agv_id] = None
            assignments[intervention.alternative_agv_id] = actual_task
            return [
                {
                    "type": "assignment_override",
                    **intervention.to_dict(),
                }
            ]
        if isinstance(intervention, RouteIntervention):
            if relative_step > intervention.max_override_steps:
                return []
            penv = branch.pogema_env
            task = penv.agv_current_task[intervention.agent_id]
            if task is None or int(task.task_id) != intervention.task_id:
                return []
            current = tuple(penv.grid.positions_xy[intervention.agent_id])
            if current == intervention.path[-1]:
                return []
            try:
                index = intervention.path.index(current)
            except ValueError as exc:
                raise ValueError(
                    "AGV deviated from explicit route intervention"
                ) from exc
            if index >= len(intervention.path) - 1:
                return []
            destination = intervention.path[index + 1]
            delta = (
                destination[0] - current[0],
                destination[1] - current[1],
            )
            moves = [
                tuple(int(value) for value in move)
                for move in penv.grid_config.MOVES
            ]
            try:
                route_action = moves.index(delta)
            except ValueError as exc:
                raise ValueError(
                    "route delta is outside environment action space"
                ) from exc
            actions["agent_actions"][intervention.agent_id] = route_action
            return [
                {
                    "type": "route_override",
                    "agent_id": intervention.agent_id,
                    "task_id": intervention.task_id,
                    "origin": list(current),
                    "destination": list(destination),
                    "action": route_action,
                }
            ]
        raise TypeError("unsupported explanation intervention")
