"""Paired online policy runner for Phase 4E search-trigger experiments."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from time import perf_counter
from types import SimpleNamespace
from typing import Any

from experiment.skycausal.counterfactual_evaluation import (
    RecipeRuntime,
    preserve_process_rng,
)
from experiment.skycausal.monitoring.feature_extractor import (
    StateFeatureExtractor,
)
from experiment.skycausal.monitoring.search_invocation import (
    SearchBudget,
    SequentialDepth1Result,
    SequentialDepth1Search,
)
from experiment.skycausal.monitoring.search_opportunity import (
    SearchTriggerDecision,
    TriggerContext,
    TriggerKind,
)
from experiment.skycausal.monitoring.state_monitor import OnlineStateMonitor
from experiment.skycausal.monitoring.trigger_dataset import (
    SearchTriggerRecord,
)
from experiment.skycausal.monitoring.trigger_policy import TriggerPolicy
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.sequential.transition import (
    TransitionEngine,
    TransitionStatus,
)
from experiment.skycausal.solver_recipe import SolverRecipe
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


class TriggerMethod(str, Enum):
    NEVER_SEARCH = "never_search"
    PERIODIC_SEARCH = "periodic_search"
    ALWAYS_SEARCH = "always_search"
    STATE_TRIGGERED = "state_triggered"


@dataclass
class PolicyRunResult:
    method: TriggerMethod
    context_id: str
    tape_id: str
    state_category: str
    terminal_status: str
    terminal_makespan: float | None
    final_step: int
    search_invocations: int
    search_runtime_ms: float
    solver_runtime_ms: float
    rollout_count: int
    transition_count: int
    simulated_physical_steps: int
    monitor_runtime_ms: float
    feature_runtime_ms: float
    trigger_runtime_ms: float
    execution_runtime_ms: float
    label_runtime_ms: float
    label_rollout_count: int
    switch_count: int
    fallback_count: int
    decision_trace: list[dict[str, Any]]
    label_records: list[SearchTriggerRecord]
    root_unchanged: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method.value,
            "context_id": self.context_id,
            "tape_id": self.tape_id,
            "state_category": self.state_category,
            "terminal_status": self.terminal_status,
            "terminal_makespan": self.terminal_makespan,
            "final_step": self.final_step,
            "search_invocations": self.search_invocations,
            "search_runtime_ms": self.search_runtime_ms,
            "solver_runtime_ms": self.solver_runtime_ms,
            "rollout_count": self.rollout_count,
            "transition_count": self.transition_count,
            "simulated_physical_steps": self.simulated_physical_steps,
            "monitor_runtime_ms": self.monitor_runtime_ms,
            "feature_runtime_ms": self.feature_runtime_ms,
            "trigger_runtime_ms": self.trigger_runtime_ms,
            "execution_runtime_ms": self.execution_runtime_ms,
            "label_runtime_ms": self.label_runtime_ms,
            "label_rollout_count": self.label_rollout_count,
            "switch_count": self.switch_count,
            "fallback_count": self.fallback_count,
            "decision_trace": deepcopy(self.decision_trace),
            "label_record_ids": [
                record.record_id for record in self.label_records
            ],
            "root_unchanged": self.root_unchanged,
        }


class OnlineTriggerBenchmark:
    """Run one policy while preserving sequential runtime and Tape continuity."""

    def __init__(
        self,
        *,
        env_template,
        catalog,
        candidate_recipes: tuple[SolverRecipe, ...],
        external_gates: dict[str, Any] | None = None,
        monitoring_window_steps: int,
        decision_interval_steps: int,
        periodic_steps: int,
        terminal_max_steps: int = 256,
    ):
        if int(monitoring_window_steps) <= 0:
            raise ValueError("monitoring_window_steps must be positive")
        if int(decision_interval_steps) <= 0:
            raise ValueError("decision_interval_steps must be positive")
        if int(periodic_steps) <= 0:
            raise ValueError("periodic_steps must be positive")
        self.env_template = env_template
        self.catalog = catalog
        self.candidate_recipes = tuple(candidate_recipes)
        self.monitoring_window_steps = int(monitoring_window_steps)
        self.decision_interval_steps = int(decision_interval_steps)
        self.periodic_steps = int(periodic_steps)
        self.terminal_max_steps = int(terminal_max_steps)
        self.transition_engine = TransitionEngine(
            env_template=env_template,
            catalog=catalog,
        )
        self.admission_policy = SequentialAdmissionPolicy(
            catalog=catalog,
            env_template=env_template,
            external_gates=external_gates,
        )
        self.depth1 = SequentialDepth1Search(
            env_template=env_template,
            catalog=catalog,
            admission_policy=self.admission_policy,
            transition_engine=self.transition_engine,
            terminal_max_steps=self.terminal_max_steps,
        )

    def _restore(self, node_state: SearchNodeState):
        assert node_state.active_recipe is not None
        assert node_state.runtime_snapshot is not None
        with preserve_process_rng():
            env = self.env_template.clone_from_snapshot(
                node_state.env_snapshot
            )
            runtime = RecipeRuntime(
                node_state.active_recipe,
                catalog=self.catalog,
            )
            runtime.import_snapshot(node_state.runtime_snapshot)
        return env, runtime

    def _observe_node(
        self,
        monitor: OnlineStateMonitor,
        node_state: SearchNodeState,
        *,
        transition=None,
    ) -> float:
        env, runtime = self._restore(node_state)
        actions = None
        events = None
        decision = None
        if transition is not None:
            trajectory = transition.diagnostics.get("trajectory") or ()
            row = trajectory[-1] if trajectory else {}
            actions = {
                "agent_actions": (
                    row.get("actions", {}).get("agent_actions", [])
                )
            }
            events = row.get("events", [])
            decision = SimpleNamespace(
                solver_runtime_ms=transition.solver_runtime_ms,
                fallback_used=transition.fallback_used,
                failure=None,
            )
        started = perf_counter()
        monitor.observe(
            env,
            runtime,
            step=node_state.physical_step,
            decision=decision,
            actions=actions,
            events=events,
        )
        return (perf_counter() - started) * 1000.0

    def _safety_context(
        self,
        node_state: SearchNodeState,
    ) -> TriggerContext:
        assert node_state.active_recipe is not None
        with preserve_process_rng():
            env = self.env_template.clone_from_snapshot(
                node_state.env_snapshot
            )
        active_machine_failure = any(
            str(machine.status) != "OK"
            for machine in env.pogema_env.machines
        )
        capability = self.catalog.capability(
            node_state.active_recipe.fjsp_solver_id
        )
        unsafe_dynamic_state = (
            active_machine_failure
            and not capability.supports_dynamic_failure
        )
        return TriggerContext(
            active_recipe_id=node_state.active_recipe.recipe_id,
            keep_admitted=not unsafe_dynamic_state,
            runtime_valid=node_state.runtime_snapshot is not None,
            hard_safety_event=unsafe_dynamic_state,
            safety_reasons=(
                ("active_machine_failure_not_supported",)
                if unsafe_dynamic_state
                else ()
            ),
        )

    @staticmethod
    def _label_record(
        *,
        context_id: str,
        tape_id: str,
        state_category: str,
        node_state: SearchNodeState,
        features,
        search: SequentialDepth1Result,
    ) -> SearchTriggerRecord:
        assert node_state.active_recipe is not None
        assert node_state.runtime_snapshot is not None
        keep = search.keep
        winner = search.winner
        costs = {
            key: float(search.diagnostics[key])
            for key in (
                "search_runtime_ms",
                "solver_runtime_ms",
                "rollout_count",
                "transition_count",
                "simulated_physical_steps",
                "fallback_count",
            )
        }
        return SearchTriggerRecord(
            context_id=context_id,
            snapshot_id=f"{context_id}@{node_state.physical_step}",
            snapshot_hash=node_state.env_snapshot_hash,
            tape_id=tape_id,
            tape_hash=node_state.tape_hash,
            step=node_state.physical_step,
            state_category=state_category,
            active_recipe_id=node_state.active_recipe.recipe_id,
            active_recipe_hash=node_state.active_recipe.recipe_hash,
            active_runtime_hash=node_state.runtime_snapshot.digest,
            window_size=features.window_size,
            feature_vector=features,
            keep_terminal_outcome=(
                keep.terminal_score if keep is not None else None
            ),
            keep_status=(
                keep.terminal_status if keep is not None else "UNAVAILABLE"
            ),
            oracle_best_outcome=(
                winner.terminal_score if winner is not None else None
            ),
            oracle_status=(
                winner.terminal_status
                if winner is not None
                else "UNAVAILABLE"
            ),
            oracle_best_action=search.best_action_id,
            oracle_gain=search.oracle_gain,
            search_cost=costs,
            oracle_switch_count=(
                winner.switch_count if winner is not None else 0
            ),
            fallback_used=any(
                item.transition.fallback_used
                for item in search.evaluations
            ),
            failure_reason=(
                None
                if winner is not None and keep is not None
                else "KEEP or oracle terminal outcome unavailable"
            ),
        )

    def run(
        self,
        *,
        method: TriggerMethod,
        context_id: str,
        tape_id: str,
        state_category: str,
        root_state: SearchNodeState,
        exogenous_tape: ExogenousTape,
        trigger_policy: TriggerPolicy | None = None,
        collect_oracle_labels: bool = False,
        max_execution_steps: int = 256,
        search_budget: SearchBudget | None = None,
    ) -> PolicyRunResult:
        if root_state.active_recipe is None:
            raise ValueError("online trigger benchmark requires active recipe")
        method = TriggerMethod(method)
        if (
            method is TriggerMethod.STATE_TRIGGERED
            and trigger_policy is None
        ):
            raise ValueError("state-triggered run requires TriggerPolicy")
        if trigger_policy is not None:
            trigger_policy.reset()

        root_hash = self.env_template.snapshot_hash()
        node = root_state
        monitor = OnlineStateMonitor(self.monitoring_window_steps)
        extractor = StateFeatureExtractor(directed_edges=True)
        monitor_runtime_ms = self._observe_node(monitor, node)
        feature_runtime_ms = 0.0
        trigger_runtime_ms = 0.0
        label_runtime_ms = 0.0
        label_rollout_count = 0
        search_runtime_ms = 0.0
        solver_runtime_ms = 0.0
        execution_runtime_ms = 0.0
        rollout_count = 0
        transition_count = 0
        simulated_physical_steps = 0
        search_invocations = 0
        switch_count = 0
        fallback_count = 0
        decision_trace: list[dict[str, Any]] = []
        label_records: list[SearchTriggerRecord] = []
        status = "MAX_STEPS"
        makespan = None
        next_action = OrchestrationAction.keep()
        root_step = root_state.physical_step

        for _ in range(int(max_execution_steps)):
            step = node.physical_step
            elapsed_from_root = step - root_step
            ready = (
                elapsed_from_root >= 2 * self.monitoring_window_steps
                and elapsed_from_root % self.decision_interval_steps == 0
            )
            if ready:
                window = monitor.current_window()
                features = extractor.extract(window)
                feature_runtime_ms += extractor.last_runtime_ms
                decision: SearchTriggerDecision | None = None
                invoke = False
                if method is TriggerMethod.ALWAYS_SEARCH:
                    invoke = True
                elif method is TriggerMethod.PERIODIC_SEARCH:
                    invoke = elapsed_from_root % self.periodic_steps == 0
                elif method is TriggerMethod.STATE_TRIGGERED:
                    assert trigger_policy is not None
                    decision = trigger_policy.evaluate(
                        features,
                        context=self._safety_context(node),
                    )
                    trigger_runtime_ms += decision.runtime_ms
                    invoke = decision.trigger

                oracle = None
                if invoke or collect_oracle_labels:
                    oracle = self.depth1.search(
                        node,
                        candidate_recipes=self.candidate_recipes,
                        exogenous_tape=exogenous_tape,
                        budget=search_budget,
                    )
                    if collect_oracle_labels:
                        label_runtime_ms += float(
                            oracle.diagnostics["search_runtime_ms"]
                        )
                        label_rollout_count += int(
                            oracle.diagnostics["rollout_count"]
                        )
                        label_records.append(
                            self._label_record(
                                context_id=context_id,
                                tape_id=tape_id,
                                state_category=state_category,
                                node_state=node,
                                features=features,
                                search=oracle,
                            )
                        )
                if invoke and oracle is not None:
                    search_invocations += 1
                    search_runtime_ms += float(
                        oracle.diagnostics["search_runtime_ms"]
                    )
                    solver_runtime_ms += float(
                        oracle.diagnostics["solver_runtime_ms"]
                    )
                    rollout_count += int(
                        oracle.diagnostics["rollout_count"]
                    )
                    transition_count += int(
                        oracle.diagnostics["transition_count"]
                    )
                    simulated_physical_steps += int(
                        oracle.diagnostics["simulated_physical_steps"]
                    )
                    fallback_count += int(
                        oracle.diagnostics["fallback_count"]
                    )
                    if oracle.winner is not None:
                        next_action = oracle.winner.action
                decision_trace.append(
                    {
                        "step": step,
                        "feature_hash": features.digest,
                        "features": features.to_dict(),
                        "heatmap": (
                            extractor.last_heatmap.to_dict()
                            if extractor.last_heatmap is not None
                            else None
                        ),
                        "trigger": (
                            decision.to_dict()
                            if decision is not None
                            else {
                                "trigger": invoke,
                                "trigger_kind": (
                                    TriggerKind.OPTIMIZATION.value
                                    if invoke
                                    else TriggerKind.NONE.value
                                ),
                                "reasons": [method.value],
                            }
                        ),
                        "search_invoked": invoke,
                        "search_best_action": (
                            oracle.best_action_id
                            if oracle is not None
                            else None
                        ),
                        "oracle_gain": (
                            oracle.oracle_gain
                            if oracle is not None
                            else None
                        ),
                    }
                )

            execution_started = perf_counter()
            transition = self.transition_engine.transition(
                node,
                next_action,
                execution_steps=1,
                exogenous_tape=exogenous_tape,
            )
            execution_runtime_ms += (
                perf_counter() - execution_started
            ) * 1000.0
            solver_runtime_ms += transition.solver_runtime_ms
            fallback_count += int(transition.fallback_used)
            switch_count += int(
                next_action.action_type.value == "SWITCH"
            )
            next_action = OrchestrationAction.keep()
            if transition.child_state is None:
                status = transition.status.value
                break
            node = transition.child_state
            monitor_runtime_ms += self._observe_node(
                monitor,
                node,
                transition=transition,
            )
            if transition.status is TransitionStatus.TERMINAL:
                status = TransitionStatus.TERMINAL.value
                makespan = float(
                    transition.metrics.get(
                        "completed_makespan",
                        transition.metrics.get("timeline"),
                    )
                )
                break

        root_unchanged = self.env_template.snapshot_hash() == root_hash
        if not root_unchanged:
            raise RuntimeError("trigger benchmark mutated root environment")
        return PolicyRunResult(
            method=method,
            context_id=context_id,
            tape_id=tape_id,
            state_category=state_category,
            terminal_status=status,
            terminal_makespan=makespan,
            final_step=node.physical_step,
            search_invocations=search_invocations,
            search_runtime_ms=search_runtime_ms,
            solver_runtime_ms=solver_runtime_ms,
            rollout_count=rollout_count,
            transition_count=transition_count,
            simulated_physical_steps=simulated_physical_steps,
            monitor_runtime_ms=monitor_runtime_ms,
            feature_runtime_ms=feature_runtime_ms,
            trigger_runtime_ms=trigger_runtime_ms,
            execution_runtime_ms=execution_runtime_ms,
            label_runtime_ms=label_runtime_ms,
            label_rollout_count=label_rollout_count,
            switch_count=switch_count,
            fallback_count=fallback_count,
            decision_trace=decision_trace,
            label_records=label_records,
            root_unchanged=root_unchanged,
        )
