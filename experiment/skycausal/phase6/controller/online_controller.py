"""Receding-horizon online counterfactual orchestration controller."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from experiment.skycausal.budgeted_search.budget import SearchBudget
from experiment.skycausal.counterfactual_evaluation import (
    RecipeRuntime,
    preserve_process_rng,
)
from experiment.skycausal.monitoring.feature_extractor import (
    StateFeatureExtractor,
)
from experiment.skycausal.monitoring.feature_schema import (
    MonitoringWindow,
    StateFeatureVector,
    StateObservation,
)
from experiment.skycausal.monitoring.state_monitor import OnlineStateMonitor
from experiment.skycausal.phase6.controller.invocation_policy import (
    InvocationKind,
    OptimizationInvocationPolicy,
)
from experiment.skycausal.phase6.controller.safety_controller import (
    SafetyController,
)
from experiment.skycausal.phase6.search.live_budgeted_backend import (
    LiveExactSearch,
    LiveMCTSSearch,
    LiveSearchOutcome,
    LiveUniformSearch,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
    TransitionType,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.sequential.transition import (
    TransitionEngine,
    TransitionStatus,
)
from experiment.skycausal.solver_recipe import (
    SolverRecipe,
    canonical_hash,
)
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


def _semantic(value):
    if isinstance(value, Mapping):
        return {
            key: _semantic(item)
            for key, item in value.items()
            if (
                key not in {"runtime_ms", "wall_clock_ms"}
                and not str(key).endswith("_runtime_ms")
                and not str(key).endswith("_latency_ms")
            )
        }
    if isinstance(value, (list, tuple)):
        return [_semantic(item) for item in value]
    return deepcopy(value)


@dataclass(frozen=True)
class OnlinePolicyConfig:
    policy_id: str
    invocation: InvocationKind
    search_method: str | None
    rollout_budget: int | None
    periodic_steps: int = 20
    search_seed: int = 42

    def __post_init__(self):
        object.__setattr__(self, "policy_id", str(self.policy_id))
        object.__setattr__(self, "invocation", InvocationKind(self.invocation))
        method = (
            None
            if self.search_method is None
            else str(self.search_method).lower()
        )
        if method not in {None, "uniform", "mcts", "exact"}:
            raise ValueError("unsupported live search method")
        budget = self.rollout_budget
        if self.invocation is InvocationKind.NEVER:
            if method is not None or budget is not None:
                raise ValueError("Never policy must not configure search")
        else:
            if method is None:
                raise ValueError("searching policy requires a search method")
            if method != "exact":
                if budget is None or int(budget) <= 0:
                    raise ValueError(
                        "budgeted policy requires a positive budget"
                    )
                budget = int(budget)
            elif budget is not None:
                budget = int(budget)
        object.__setattr__(self, "search_method", method)
        object.__setattr__(self, "rollout_budget", budget)
        if int(self.periodic_steps) <= 0:
            raise ValueError("periodic_steps must be positive")
        object.__setattr__(self, "periodic_steps", int(self.periodic_steps))
        object.__setattr__(self, "search_seed", int(self.search_seed))

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self):
        return {
            "policy_id": self.policy_id,
            "invocation": self.invocation.value,
            "search_method": self.search_method,
            "rollout_budget": self.rollout_budget,
            "periodic_steps": self.periodic_steps,
            "search_seed": self.search_seed,
        }


@dataclass(frozen=True)
class OnlineEpisodeResult:
    episode_id: str
    policy: OnlinePolicyConfig
    state_category: str
    failure_class: str
    terminal_status: str
    terminal_makespan: float | None
    evaluation_makespan: float
    final_step: int
    optimization_search_count: int
    safety_intervention_count: int
    rollout_count: int
    transition_count: int
    simulated_steps: int
    solver_calls: int
    visited_nodes: int
    expanded_nodes: int
    switch_count: int
    restart_count: int
    fallback_count: int
    monitor_runtime_ms: float
    trigger_runtime_ms: float
    search_runtime_ms: float
    execution_solver_runtime_ms: float
    execution_runtime_ms: float
    decision_latencies_ms: tuple[float, ...]
    decision_log: tuple[Mapping[str, Any], ...]
    trajectory: tuple[Mapping[str, Any], ...]
    initial_state_hash: str
    final_state_hash: str
    tape_hash: str
    root_unchanged: bool

    def deterministic_signature(self):
        return {
            "episode_id": self.episode_id,
            "policy": self.policy.to_dict(),
            "state_category": self.state_category,
            "failure_class": self.failure_class,
            "terminal_status": self.terminal_status,
            "terminal_makespan": self.terminal_makespan,
            "evaluation_makespan": self.evaluation_makespan,
            "final_step": self.final_step,
            "optimization_search_count": self.optimization_search_count,
            "safety_intervention_count": self.safety_intervention_count,
            "rollout_count": self.rollout_count,
            "transition_count": self.transition_count,
            "simulated_steps": self.simulated_steps,
            "solver_calls": self.solver_calls,
            "visited_nodes": self.visited_nodes,
            "expanded_nodes": self.expanded_nodes,
            "switch_count": self.switch_count,
            "restart_count": self.restart_count,
            "fallback_count": self.fallback_count,
            "decision_log": [
                _semantic(row)
                for row in self.decision_log
            ],
            "trajectory": deepcopy(list(self.trajectory)),
            "initial_state_hash": self.initial_state_hash,
            "final_state_hash": self.final_state_hash,
            "tape_hash": self.tape_hash,
            "root_unchanged": self.root_unchanged,
        }

    @property
    def digest(self):
        return canonical_hash(self.deterministic_signature())

    def to_dict(self):
        return {
            **self.deterministic_signature(),
            "result_digest": self.digest,
            "monitor_runtime_ms": self.monitor_runtime_ms,
            "trigger_runtime_ms": self.trigger_runtime_ms,
            "search_runtime_ms": self.search_runtime_ms,
            "execution_solver_runtime_ms": self.execution_solver_runtime_ms,
            "execution_runtime_ms": self.execution_runtime_ms,
            "decision_latencies_ms": list(self.decision_latencies_ms),
        }


@dataclass(frozen=True)
class OnlineEpisodeRun:
    result: OnlineEpisodeResult
    search_calls: tuple[Mapping[str, Any], ...]
    decision_snapshots: tuple[Mapping[str, Any], ...] = ()


class OnlineOrchestrationController:
    """Monitor, invoke live search, commit one action, and reobserve."""

    def __init__(
        self,
        *,
        env_template,
        catalog,
        optimization_recipes: Sequence[SolverRecipe],
        safety_recipes: Sequence[SolverRecipe],
        external_gates: Mapping[str, Any] | None = None,
        monitor_window_steps: int = 10,
        decision_interval_steps: int = 10,
        search_horizon_steps: int = 50,
        terminal_max_steps: int = 256,
    ):
        self.env_template = env_template
        self.catalog = catalog
        self.optimization_recipes = tuple(optimization_recipes)
        self.safety_recipes = tuple(safety_recipes)
        self.monitor_window_steps = int(monitor_window_steps)
        self.decision_interval_steps = int(decision_interval_steps)
        self.search_horizon_steps = int(search_horizon_steps)
        self.terminal_max_steps = int(terminal_max_steps)
        if min(
            self.monitor_window_steps,
            self.decision_interval_steps,
            self.search_horizon_steps,
            self.terminal_max_steps,
        ) <= 0:
            raise ValueError("controller horizons must be positive")
        self.transition_engine = TransitionEngine(
            env_template=env_template,
            catalog=catalog,
        )
        self.admission_policy = SequentialAdmissionPolicy(
            catalog=catalog,
            env_template=env_template,
            external_gates=dict(external_gates or {}),
        )
        self.safety_controller = SafetyController(
            admission_policy=self.admission_policy,
            safety_recipes=self.safety_recipes,
        )

    def _restore(self, node_state: SearchNodeState):
        if (
            node_state.active_recipe is None
            or node_state.runtime_snapshot is None
        ):
            raise ValueError("online controller requires active runtime")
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

    def _observe(
        self,
        monitor: OnlineStateMonitor,
        node_state: SearchNodeState,
        *,
        transition=None,
    ):
        env, runtime = self._restore(node_state)
        actions = None
        events = None
        decision = None
        if transition is not None:
            trace = transition.diagnostics.get("trajectory") or ()
            last = trace[-1] if trace else {}
            actions = {
                "agent_actions": (
                    last.get("actions", {}).get("agent_actions", [])
                )
            }
            events = last.get("events", [])
            decision = SimpleNamespace(
                solver_runtime_ms=transition.solver_runtime_ms,
                fallback_used=transition.fallback_used,
                failure=None,
            )
        started = perf_counter()
        sample = monitor.observe(
            env,
            runtime,
            step=node_state.physical_step,
            decision=decision,
            actions=actions,
            events=events,
        )
        return sample, (perf_counter() - started) * 1000.0

    @staticmethod
    def _initial_features(
        extractor: StateFeatureExtractor,
        sample: StateObservation,
    ) -> StateFeatureVector:
        synthetic_payload = sample.to_dict()
        synthetic_payload["step"] = sample.step + 1
        synthetic_payload["events"] = []
        synthetic = StateObservation.from_dict(synthetic_payload)
        extracted = extractor.extract(
            MonitoringWindow(
                start_step=sample.step,
                end_step=sample.step + 1,
                samples=(sample, synthetic),
            )
        )
        return StateFeatureVector(
            step=sample.step,
            window_size=1,
            production=extracted.production,
            transport=extracted.transport,
            traffic=extracted.traffic,
            solver=extracted.solver,
            progress=extracted.progress,
            availability=extracted.availability,
        )

    @staticmethod
    def _search_seed(
        config: OnlinePolicyConfig,
        *,
        episode_id: str,
        step: int,
        invocation_index: int,
    ) -> int:
        return int(
            canonical_hash(
                {
                    "base_seed": config.search_seed,
                    "episode_id": episode_id,
                    "step": int(step),
                    "invocation_index": int(invocation_index),
                }
            )[:16],
            16,
        )

    @staticmethod
    def _searcher(method: str):
        if method == "uniform":
            return LiveUniformSearch()
        if method == "mcts":
            return LiveMCTSSearch(
                exploration_constant=4.0,
                root_selection_policy="mean_value",
            )
        if method == "exact":
            return LiveExactSearch()
        raise ValueError(f"unsupported search method: {method}")

    def _run_search(
        self,
        config: OnlinePolicyConfig,
        node: SearchNodeState,
        tape: ExogenousTape,
        *,
        episode_id: str,
        step: int,
        invocation_index: int,
    ) -> LiveSearchOutcome:
        assert config.search_method is not None
        budget = (
            None
            if config.search_method == "exact"
            else SearchBudget(max_rollouts=config.rollout_budget)
        )
        return self._searcher(config.search_method).search(
            node,
            transition_engine=self.transition_engine,
            candidate_policy=self.admission_policy,
            candidate_recipes=self.optimization_recipes,
            exogenous_tape=tape,
            budget=budget,
            seed=self._search_seed(
                config,
                episode_id=episode_id,
                step=step,
                invocation_index=invocation_index,
            ),
            decision_interval_steps=self.search_horizon_steps,
            terminal_max_steps=self.terminal_max_steps,
        )

    @staticmethod
    def _make_invocation_policy(
        policy: OnlinePolicyConfig,
    ) -> OptimizationInvocationPolicy:
        return OptimizationInvocationPolicy(
            policy.invocation,
            periodic_steps=policy.periodic_steps,
        )

    def run(
        self,
        *,
        episode_id: str,
        state_category: str,
        failure_class: str,
        root_state: SearchNodeState,
        exogenous_tape: ExogenousTape,
        policy: OnlinePolicyConfig,
        max_execution_steps: int,
    ) -> OnlineEpisodeRun:
        if root_state.active_recipe is None:
            raise ValueError("online episode requires an active recipe")
        root_template_hash = self.env_template.snapshot_hash()
        initial_state_hash = root_state.search_state_hash
        invocation_policy = self._make_invocation_policy(policy)
        invocation_policy.reset()
        monitor = OnlineStateMonitor(self.monitor_window_steps)
        extractor = StateFeatureExtractor(directed_edges=True)
        node = root_state
        initial_step = node.physical_step
        sample, monitor_runtime_ms = self._observe(monitor, node)
        trajectory = [sample.deterministic_payload()]
        trigger_runtime_ms = 0.0
        search_runtime_ms = 0.0
        execution_solver_runtime_ms = 0.0
        execution_runtime_ms = 0.0
        optimization_search_count = 0
        safety_intervention_count = 0
        rollout_count = 0
        transition_count = 0
        simulated_steps = 0
        solver_calls = 0
        visited_nodes = 0
        expanded_nodes = 0
        switch_count = 0
        restart_count = 0
        fallback_count = 0
        decision_latencies = []
        decision_log = []
        decision_snapshots = []
        search_calls = []
        status = "MAX_STEPS"
        makespan = None
        next_action = OrchestrationAction.keep()

        for _ in range(int(max_execution_steps)):
            step = node.physical_step
            elapsed = step - initial_step
            ready = (
                (
                    policy.invocation is InvocationKind.ONCE
                    and elapsed == 0
                )
                or (
                    elapsed >= 2 * self.monitor_window_steps
                    and elapsed % self.decision_interval_steps == 0
                )
            )
            if ready:
                decision_started = perf_counter()
                monitor_started = perf_counter()
                initial_feature_bootstrap = (
                    policy.invocation is InvocationKind.ONCE
                    and elapsed == 0
                )
                features = (
                    self._initial_features(extractor, sample)
                    if initial_feature_bootstrap
                    else extractor.extract(monitor.current_window())
                )
                feature_runtime = (
                    perf_counter() - monitor_started
                ) * 1000.0
                monitor_runtime_ms += feature_runtime
                safety, safe_context = self.safety_controller.evaluate(
                    node,
                    features,
                )
                selected_action = OrchestrationAction.keep()
                invocation = None
                search_outcome = None
                search_error = None
                if safety.intervene:
                    safety_intervention_count += 1
                    if safety.action is None:
                        status = "SAFETY_NO_ADMITTED_ACTION"
                        break
                    selected_action = safety.action
                else:
                    trigger_started = perf_counter()
                    invocation = invocation_policy.decide(
                        elapsed_steps=elapsed,
                        features=features,
                        safe_context=safe_context,
                    )
                    trigger_runtime = (
                        perf_counter() - trigger_started
                    ) * 1000.0
                    trigger_runtime_ms += trigger_runtime
                    if invocation.invoke:
                        optimization_search_count += 1
                        try:
                            search_outcome = self._run_search(
                                policy,
                                node,
                                exogenous_tape,
                                episode_id=episode_id,
                                step=step,
                                invocation_index=(
                                    optimization_search_count
                                ),
                            )
                            selected_action = (
                                search_outcome.result.selected_action
                            )
                            search_runtime_ms += (
                                search_outcome.result.runtime_ms
                            )
                            rollout_count += (
                                search_outcome.result.rollout_count
                            )
                            transition_count += (
                                search_outcome.result.transition_count
                            )
                            simulated_steps += (
                                search_outcome.result.simulated_steps
                            )
                            solver_calls += (
                                search_outcome.result.solver_calls
                            )
                            visited_nodes += (
                                search_outcome.result.visited_nodes
                            )
                            expanded_nodes += (
                                search_outcome.result.expanded_nodes
                            )
                            fallback_count += int(
                                search_outcome.result.diagnostics.get(
                                    "fallback_count",
                                    0,
                                )
                            )
                            search_calls.append(
                                {
                                    "step": step,
                                    "root_state_hash": (
                                        node.search_state_hash
                                    ),
                                    "root_snapshot": node.to_artifact(),
                                    "result": (
                                        search_outcome.result.to_dict()
                                    ),
                                    "tree": (
                                        search_outcome.tree.to_dict()
                                    ),
                                    "telemetry": deepcopy(
                                        search_outcome.telemetry
                                    ),
                                }
                            )
                        except Exception as exc:
                            search_error = (
                                f"{type(exc).__name__}: {exc}"
                            )
                            selected_action = OrchestrationAction.keep()

                if (
                    search_outcome is not None
                    and selected_action.action_id
                    != search_outcome.result.selected_path[0].action_id
                ):
                    raise RuntimeError(
                        "controller did not commit selected first action"
                    )
                next_action = selected_action
                latency = (perf_counter() - decision_started) * 1000.0
                decision_latencies.append(latency)
                decision_log.append(
                    {
                        "physical_step": step,
                        "active_recipe": (
                            node.active_recipe.recipe_id
                            if node.active_recipe is not None
                            else None
                        ),
                        "state_hash": node.search_state_hash,
                        "runtime_hash": (
                            node.runtime_snapshot.digest
                            if node.runtime_snapshot is not None
                            else None
                        ),
                        "feature_hash": features.digest,
                        "features": features.to_dict(),
                        "initial_feature_bootstrap": (
                            initial_feature_bootstrap
                        ),
                        "safety_decision": safety.to_dict(),
                        "optimization_invocation_decision": (
                            invocation.to_dict()
                            if invocation is not None
                            else None
                        ),
                        "search_method": policy.search_method,
                        "budget": policy.rollout_budget,
                        "selected_first_action": (
                            selected_action.to_dict()
                        ),
                        "search_tree_digest": (
                            search_outcome.tree.digest
                            if search_outcome is not None
                            else None
                        ),
                        "search_selected_path": (
                            search_outcome.result.selected_path_id
                            if search_outcome is not None
                            else None
                        ),
                        "search_error": search_error,
                        "commit_result": "pending_execution",
                        "monitor_runtime_ms": feature_runtime,
                        "trigger_runtime_ms": (
                            invocation.trigger.runtime_ms
                            if invocation is not None
                            and invocation.trigger is not None
                            else 0.0
                        ),
                        "search_runtime_ms": (
                            search_outcome.result.runtime_ms
                            if search_outcome is not None
                            else 0.0
                        ),
                        "decision_latency_ms": latency,
                    }
                )
                decision_snapshots.append(node.to_artifact())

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
            execution_solver_runtime_ms += transition.solver_runtime_ms
            fallback_count += int(transition.fallback_used)
            switch_count += int(
                next_action.action_type is TransitionType.SWITCH
            )
            restart_count += int(
                next_action.action_type is TransitionType.RESTART
            )
            if ready and decision_log:
                decision_log[-1]["commit_result"] = {
                    "status": transition.status.value,
                    "executed_steps": transition.executed_steps,
                    "committed_action_id": next_action.action_id,
                }
            next_action = OrchestrationAction.keep()
            if transition.child_state is None:
                status = transition.status.value
                break
            node = transition.child_state
            sample, observed_runtime = self._observe(
                monitor,
                node,
                transition=transition,
            )
            monitor_runtime_ms += observed_runtime
            trajectory.append(sample.deterministic_payload())
            if transition.status is TransitionStatus.TERMINAL:
                status = TransitionStatus.TERMINAL.value
                makespan = float(
                    transition.metrics.get(
                        "completed_makespan",
                        transition.metrics.get("timeline"),
                    )
                )
                break

        root_unchanged = (
            self.env_template.snapshot_hash() == root_template_hash
        )
        if not root_unchanged:
            raise RuntimeError("online controller mutated env_template")
        result = OnlineEpisodeResult(
            episode_id=episode_id,
            policy=policy,
            state_category=state_category,
            failure_class=failure_class,
            terminal_status=status,
            terminal_makespan=makespan,
            evaluation_makespan=(
                makespan
                if makespan is not None
                else float(initial_step + int(max_execution_steps) + 1000)
            ),
            final_step=node.physical_step,
            optimization_search_count=optimization_search_count,
            safety_intervention_count=safety_intervention_count,
            rollout_count=rollout_count,
            transition_count=transition_count,
            simulated_steps=simulated_steps,
            solver_calls=solver_calls,
            visited_nodes=visited_nodes,
            expanded_nodes=expanded_nodes,
            switch_count=switch_count,
            restart_count=restart_count,
            fallback_count=fallback_count,
            monitor_runtime_ms=monitor_runtime_ms,
            trigger_runtime_ms=trigger_runtime_ms,
            search_runtime_ms=search_runtime_ms,
            execution_solver_runtime_ms=execution_solver_runtime_ms,
            execution_runtime_ms=execution_runtime_ms,
            decision_latencies_ms=tuple(decision_latencies),
            decision_log=tuple(decision_log),
            trajectory=tuple(trajectory),
            initial_state_hash=initial_state_hash,
            final_state_hash=node.search_state_hash,
            tape_hash=exogenous_tape.digest,
            root_unchanged=root_unchanged,
        )
        return OnlineEpisodeRun(
            result=result,
            search_calls=tuple(search_calls),
            decision_snapshots=tuple(decision_snapshots),
        )
