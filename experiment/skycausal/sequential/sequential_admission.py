"""State-aware action admission for sequential orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from experiment.skycausal.candidate_admission import (
    AdmissionResult,
    CandidateAdmissionPolicy,
    CandidateStateContext,
    ExternalSolverGate,
)
from experiment.skycausal.counterfactual_evaluation import (
    RecipeRuntime,
    preserve_process_rng,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_recipe import SolverRecipe


@dataclass
class SequentialAdmissionResult:
    action: OrchestrationAction
    admitted: bool
    reasons: list[str]
    recipe_admission: AdmissionResult | None
    diagnostics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.to_dict(),
            "admitted": self.admitted,
            "reasons": list(self.reasons),
            "recipe_admission": (
                self.recipe_admission.to_dict()
                if self.recipe_admission is not None
                else None
            ),
            "diagnostics": dict(self.diagnostics),
        }


class SequentialAdmissionPolicy:
    """Admit KEEP/INITIALIZE/SWITCH without bypassing Phase 3 gates."""

    def __init__(
        self,
        *,
        catalog,
        env_template,
        candidate_policy: CandidateAdmissionPolicy | None = None,
        external_gates: dict[str, ExternalSolverGate] | None = None,
        runtime_factory=RecipeRuntime,
    ):
        self.catalog = catalog
        self.env_template = env_template
        self.candidate_policy = candidate_policy or CandidateAdmissionPolicy(
            allowed_experiment_modes=(
                "counterfactual_root",
                "sequential_transition",
            )
        )
        self.external_gates = dict(external_gates or {})
        self.runtime_factory = runtime_factory
        self.last_results: tuple[SequentialAdmissionResult, ...] = ()

    def _state_context(
        self,
        node_state: SearchNodeState,
    ) -> CandidateStateContext:
        with preserve_process_rng():
            branch = self.env_template.clone_from_snapshot(
                node_state.env_snapshot
            )
            physical = CandidateStateContext.from_env(branch)
        return CandidateStateContext(
            root_step=physical.root_step,
            active_dynamic_domains=physical.active_dynamic_domains,
            external_gates=self.external_gates,
            experiment_mode="sequential_transition",
        )

    def _check_recipe(
        self,
        recipe: SolverRecipe,
        *,
        node_state: SearchNodeState,
        rollout_config: Any,
    ) -> AdmissionResult:
        return self.candidate_policy.check(
            recipe,
            state_context=self._state_context(node_state),
            rollout_config=rollout_config,
            catalog=self.catalog,
        )

    def _keep_result(
        self,
        node_state: SearchNodeState,
        rollout_config: Any,
    ) -> SequentialAdmissionResult:
        action = OrchestrationAction.keep()
        if (
            node_state.active_recipe is None
            or node_state.runtime_snapshot is None
        ):
            return SequentialAdmissionResult(
                action=action,
                admitted=False,
                reasons=["KEEP requires an active recipe and runtime state"],
                recipe_admission=None,
                diagnostics={},
            )
        admission = self._check_recipe(
            node_state.active_recipe,
            node_state=node_state,
            rollout_config=rollout_config,
        )
        reasons = list(admission.reasons)
        try:
            runtime = self.runtime_factory(
                node_state.active_recipe,
                catalog=self.catalog,
            )
            runtime.import_snapshot(node_state.runtime_snapshot)
            runtime.verify_state_roundtrip()
        except Exception as exc:
            reasons.append(
                "active runtime cannot continue: "
                f"{type(exc).__name__}: {exc}"
            )
        return SequentialAdmissionResult(
            action=action,
            admitted=not reasons,
            reasons=reasons,
            recipe_admission=admission,
            diagnostics={
                "runtime_snapshot_hash": (
                    node_state.runtime_snapshot.digest
                )
            },
        )

    def actions(
        self,
        node_state: SearchNodeState,
        candidate_recipes: Sequence[SolverRecipe],
        *,
        rollout_config: Any,
    ) -> list[OrchestrationAction]:
        results: list[SequentialAdmissionResult] = []
        if node_state.active_recipe is not None:
            results.append(self._keep_result(node_state, rollout_config))

        seen = set()
        for recipe in candidate_recipes:
            if recipe.recipe_hash in seen:
                continue
            seen.add(recipe.recipe_hash)
            if (
                node_state.active_recipe is not None
                and recipe.recipe_hash
                == node_state.active_recipe.recipe_hash
            ):
                continue
            action = (
                OrchestrationAction.initialize(recipe)
                if node_state.active_recipe is None
                else OrchestrationAction.switch(recipe)
            )
            admission = self._check_recipe(
                recipe,
                node_state=node_state,
                rollout_config=rollout_config,
            )
            results.append(
                SequentialAdmissionResult(
                    action=action,
                    admitted=admission.admitted,
                    reasons=list(admission.reasons),
                    recipe_admission=admission,
                    diagnostics={"cold_initialization": True},
                )
            )
        self.last_results = tuple(results)
        return [
            result.action
            for result in results
            if result.admitted
        ]
