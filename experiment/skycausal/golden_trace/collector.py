"""Uniform-random closed-loop trace controller for golden-trace collection.

Reuses the frozen Phase-7 closed-loop loop verbatim (monitoring, safety,
transitions, decision logging) and replaces only the decision-point search
with a uniform sample over the admitted action set. No lookahead rollouts
are performed; ``rollout_count`` therefore counts sampler invocations (the
``BudgetedSearchResult`` schema requires at least one evaluated path, and
``diagnostics.lookahead_rollouts`` records the true zero).
"""

from __future__ import annotations

from enum import Enum
import random
from time import perf_counter
from typing import Any, Mapping
from copy import deepcopy

from experiment.skycausal.budgeted_search.result import (
    BudgetedSearchResult,
)
from experiment.skycausal.budgeted_search.search_tree_artifact import (
    SearchTreeArtifact,
    SearchTreeNodeArtifact,
    node_id,
)
from experiment.skycausal.counterfactual_evaluation import (
    RolloutConfig,
    preserve_process_rng,
)
from experiment.skycausal.phase6.search.live_budgeted_backend import (
    LiveSearchOutcome,
)
from experiment.skycausal.phase7.controller import (
    Phase7OnlineOrchestrationController,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
    TransitionType,
)
from experiment.skycausal.sequential.transition import TransitionStatus
from experiment.skycausal.solver_profile_activation import (
    _loaded_transports,
)
from experiment.skycausal.solver_recipe import canonical_hash

SAMPLER_METHOD = "uniform_admitted_sample"
_SAFE_SWITCH_BOUNDARY_RECIPES = frozenset({"fjsp.online_fjsp"})
_SWITCH_FALLBACK_STATUSES = frozenset(
    status.value
    for status in (
        TransitionStatus.INFEASIBLE,
        TransitionStatus.NO_PATH,
        TransitionStatus.NO_ASSIGNMENT,
        TransitionStatus.TIMEOUT,
        TransitionStatus.UNSUPPORTED,
        TransitionStatus.ERROR,
    )
)


class SwitchFallbackTransitionEngine:
    """Delegating transition engine with switch-failure fallback.

    A committed SWITCH/RESTART whose transition fails (e.g. the online
    CP-SAT plan revision reports unresolved commitments) must not kill
    the whole episode: re-execute the same decision interval with KEEP
    from the unchanged parent node and record the failed attempt. KEEP
    failures remain fatal. Injected by reassigning
    ``controller.transition_engine`` so the frozen Phase-7 loop is not
    modified.
    """

    def __init__(self, inner) -> None:
        self.inner = inner
        self.last_fallback: dict[str, Any] | None = None
        self.fallbacks: list[dict[str, Any]] = []
        self.fallback_count = 0

    def transition(self, node, action, *, execution_steps, exogenous_tape):
        result = self.inner.transition(
            node,
            action,
            execution_steps=execution_steps,
            exogenous_tape=exogenous_tape,
        )
        if (
            action.action_type
            in {TransitionType.SWITCH, TransitionType.RESTART}
            and result.child_state is None
            and result.status.value in _SWITCH_FALLBACK_STATUSES
        ):
            retry = self.inner.transition(
                node,
                OrchestrationAction.keep(),
                execution_steps=execution_steps,
                exogenous_tape=exogenous_tape,
            )
            self.last_fallback = {
                "step": int(node.physical_step),
                "attempted_action_id": action.action_id,
                "attempted_status": result.status.value,
                "attempted_failure_reason": (
                    result.failure_reason or ""
                ),
                "executed_action": "KEEP",
            }
            self.fallbacks.append(deepcopy(self.last_fallback))
            self.fallback_count += 1
            return retry
        return result

    def __getattr__(self, name):
        return getattr(self.inner, name)


class SamplerMode(str, Enum):
    UNIFORM = "uniform"
    KEEP_ONLY = "keep_only"


class GoldenTraceController(Phase7OnlineOrchestrationController):
    """Phase-7 closed loop with a zero-lookahead uniform action sampler."""

    def __init__(
        self,
        *,
        sampler_mode: SamplerMode = SamplerMode.UNIFORM,
        sampler_namespace: Mapping[str, Any] | None = None,
        keep_probability: float = 0.5,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.sampler_mode = SamplerMode(sampler_mode)
        self.sampler_namespace = dict(sampler_namespace or {})
        self.keep_probability = float(keep_probability)
        if not 0.0 < self.keep_probability < 1.0:
            raise ValueError("keep_probability must be in (0, 1)")
        self.last_admitted_action_ids: tuple[str, ...] = ()
        self.last_admission_rejections: dict[str, list[str]] = {}

    def _sampler_seed(
        self,
        *,
        step: int,
        invocation_index: int,
    ) -> int:
        payload = {
            **self.sampler_namespace,
            "step": int(step),
            "invocation_index": int(invocation_index),
        }
        return int(canonical_hash(payload)[:16], 16)

    def _boundary_masked(
        self,
        node,
        action: OrchestrationAction,
    ) -> str | None:
        """State-dependent legality mask for safe-switch boundaries.

        The frozen CP-SAT manifest requires ``no_loaded_transport`` at
        switch-in; the frozen sequential admission policy does not enforce
        it, so a cold switch mid-transport fails the whole episode with
        INFEASIBLE ("plan revision has unresolved commitments"). Enforce
        the boundary here and report it as an admission rejection.
        """

        if action.action_type not in {
            TransitionType.SWITCH,
            TransitionType.RESTART,
            TransitionType.INITIALIZE,
        }:
            return None
        target = action.target_recipe
        if target is None or (
            target.fjsp_solver_id not in _SAFE_SWITCH_BOUNDARY_RECIPES
        ):
            return None
        with preserve_process_rng():
            branch = self.env_template.clone_from_snapshot(
                node.env_snapshot
            )
            loaded = _loaded_transports(branch)
        if loaded:
            return (
                "safe_switch_boundary no_loaded_transport violated: "
                f"{len(loaded)} loaded transport(s) in flight"
            )
        return None

    def _outcome_for_action(
        self,
        node,
        action: OrchestrationAction,
        *,
        step: int,
        invocation_index: int,
        runtime_ms: float,
        diagnostics: dict[str, Any],
    ) -> LiveSearchOutcome:
        root_hash = node.search_state_hash
        root_id = node_id(
            root_state_hash=root_hash,
            parent_id=None,
            action_id=None,
        )
        child_id = node_id(
            root_state_hash=root_hash,
            parent_id=root_id,
            action_id=action.action_id,
        )
        path_id = f"SAMPLE:{action.action_id}"
        artifact = SearchTreeArtifact(
            method=SAMPLER_METHOD,
            root_state_hash=root_hash,
            seed=self._sampler_seed(
                step=step,
                invocation_index=invocation_index,
            ),
            exploration_constant=None,
            nodes=(
                SearchTreeNodeArtifact(
                    node_id=root_id,
                    state_hash=root_hash,
                    parent_id=None,
                    incoming_action_id=None,
                    depth=0,
                    visit_count=1,
                    value_sum=0.0,
                    mean_value=0.0,
                ),
                SearchTreeNodeArtifact(
                    node_id=child_id,
                    state_hash=root_hash,
                    parent_id=root_id,
                    incoming_action_id=action.action_id,
                    depth=1,
                    visit_count=1,
                    value_sum=0.0,
                    mean_value=0.0,
                ),
            ),
            evaluated_path_ids=(path_id,),
        )
        result = BudgetedSearchResult(
            method=SAMPLER_METHOD,
            selected_action=action,
            selected_path=(action,),
            selected_path_id=path_id,
            predicted_terminal_cost=0.0,
            selected_terminal_cost=0.0,
            rollout_count=1,
            transition_count=0,
            simulated_steps=0,
            solver_calls=0,
            visited_nodes=2,
            expanded_nodes=1,
            search_tree_digest=artifact.digest,
            runtime_ms=float(runtime_ms),
            diagnostics={
                "lookahead_rollouts": 0,
                "rollout_count_semantics": "sampler_invocation",
                "cost_estimate": "none_sampler",
                **diagnostics,
            },
        )
        return LiveSearchOutcome(
            result=result,
            tree=artifact,
            evaluations=(),
            telemetry={},
        )

    def _run_search(
        self,
        config,
        node,
        tape,
        *,
        episode_id: str,
        step: int,
        invocation_index: int,
    ) -> LiveSearchOutcome:
        started = perf_counter()
        actions = self.admission_policy.actions(
            node,
            self.optimization_recipes,
            rollout_config=RolloutConfig.truncated(
                self.search_horizon_steps
            ),
        )
        rejections = {
            result.action.action_id: list(result.reasons)
            for result in self.admission_policy.last_results
            if not result.admitted
        }
        masked_actions = []
        for action in actions:
            boundary_reason = self._boundary_masked(node, action)
            if boundary_reason is None:
                masked_actions.append(action)
            else:
                rejections[action.action_id] = [boundary_reason]
        actions = masked_actions
        self.last_admitted_action_ids = tuple(
            sorted(action.action_id for action in actions)
        )
        self.last_admission_rejections = rejections
        if not actions:
            raise RuntimeError(
                "golden-trace sampler found no admitted actions"
            )
        ordered = sorted(actions, key=lambda action: action.action_id)
        if self.sampler_mode is SamplerMode.KEEP_ONLY:
            keeps = [
                action
                for action in ordered
                if action.action_type is TransitionType.KEEP
            ]
            action = keeps[0] if keeps else OrchestrationAction.keep()
        else:
            rng = random.Random(
                self._sampler_seed(
                    step=step,
                    invocation_index=invocation_index,
                )
            )
            switches = [
                action
                for action in ordered
                if action.action_type
                in {TransitionType.SWITCH, TransitionType.RESTART}
            ]
            keeps = [
                action
                for action in ordered
                if action.action_type is TransitionType.KEEP
            ]
            if keeps and (
                not switches
                or rng.random() < self.keep_probability
            ):
                action = keeps[0]
            else:
                action = switches[
                    rng.randrange(len(switches))
                ]

        outcome = self._outcome_for_action(
            node,
            action,
            step=step,
            invocation_index=invocation_index,
            runtime_ms=(perf_counter() - started) * 1000.0,
            diagnostics={
                "sampler": SAMPLER_METHOD,
                "sampler_mode": self.sampler_mode.value,
                "keep_probability": self.keep_probability,
                "admitted_action_ids": list(
                    self.last_admitted_action_ids
                ),
                "admission_rejections": {
                    action_id: reasons
                    for action_id, reasons in sorted(
                        self.last_admission_rejections.items()
                    )
                },
            },
        )
        return LiveSearchOutcome(
            result=outcome.result,
            tree=outcome.tree,
            evaluations=(),
            telemetry={
                "admitted_action_count": float(len(actions)),
                "rejected_action_count": float(len(rejections)),
            },
        )
