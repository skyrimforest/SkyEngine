"""Hero V0: decision-point-triggered, budget-limited combination search.

Implements the T2-V0 milestone of the simplified master design: adaptive
selection inside the frozen 12-recipe pool. The frozen Phase-7 loop is
reused verbatim (monitoring, safety, warm/cold runtime semantics); this
module replaces only the decision layer:

  1. invocation stays the frozen RULE_TRIGGER_V1 (event/state driven,
     with hysteresis and cooldown) — no periodic re-search;
  2. the evaluation kernel is the frozen LiveUniformSearch: budgeted
     anytime Depth-2 rollouts whose costs are REAL terminal makespans
     on the recorded tape;
  3. path costs are aggregated per first action; the switching rule is
     G = Delta - lambda*C_switch with switch iff LCB(G) > tau.

Anti-Phase-7 constraints satisfied: trigger-gated (not periodic),
budget-bounded anytime evaluation, warm-KEEP cold-SWITCH semantics,
uniform evaluation allocation, incumbent warm continuation by default.
"""

from __future__ import annotations

import math
from statistics import fmean, pstdev
from typing import Any, Mapping

from experiment.skycausal.golden_trace.collector import (
    GoldenTraceController,
)
from experiment.skycausal.operator_contract import SwitchingCostTable
from experiment.skycausal.phase6.search.live_budgeted_backend import (
    LiveSearchOutcome,
    LiveUniformSearch,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
    TransitionType,
)

HERO_METHOD = "hero_v0_lcb_switch"


class HeroV0Controller(GoldenTraceController):
    """Cost-aware LCB switching over the frozen recipe pool."""

    def __init__(
        self,
        *,
        cost_table: SwitchingCostTable | None = None,
        lcb_z: float = 1.0,
        tau_steps: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.cost_table = cost_table or SwitchingCostTable()
        self.lcb_z = float(lcb_z)
        self.tau_steps = float(tau_steps)
        if self.lcb_z < 0 or self.tau_steps < 0:
            raise ValueError("lcb_z/tau_steps must be non-negative")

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
        searcher = LiveUniformSearch()
        outcome = searcher.search(
            node,
            transition_engine=self.transition_engine,
            candidate_policy=self.admission_policy,
            candidate_recipes=self.optimization_recipes,
            exogenous_tape=tape,
            budget=None
            if config.rollout_budget is None
            else _rollout_budget(config),
            seed=self._sampler_seed(
                step=step,
                invocation_index=invocation_index,
            ),
            decision_interval_steps=self.search_horizon_steps,
            terminal_max_steps=self.terminal_max_steps,
        )
        by_first: dict[str, list[float]] = {}
        for path in outcome.evaluations:
            by_first.setdefault(path.first_action_id, []).append(
                path.evaluation_cost
            )
        stats = {
            action_id: (fmean(values), pstdev(values), len(values))
            for action_id, values in sorted(by_first.items())
        }
        keep_ids = [
            action_id
            for action_id in stats
            if _is_keep_id(action_id)
        ]
        decision_diag: dict[str, Any] = {
            "sampler": HERO_METHOD,
            "rollout_count_semantics": "depth2_terminal_rollouts",
            "per_first_action": {
                action_id: {
                    "mean": round(mean, 3),
                    "std": round(std, 3),
                    "n": n,
                }
                for action_id, (mean, std, n) in stats.items()
            },
        }
        action = OrchestrationAction.keep()
        if keep_ids and keep_ids[0] in stats:
            keep_mean, keep_std, keep_n = stats[keep_ids[0]]
            switch_stats = {
                action_id: stat
                for action_id, stat in stats.items()
                if action_id not in keep_ids
            }
            if switch_stats:
                best_id = min(
                    switch_stats,
                    key=lambda item: switch_stats[item][0],
                )
                best_mean, best_std, best_n = switch_stats[best_id]
                target = _recipe_id_from_action_id(best_id)
                c_switch = self.cost_table.switch_cost(
                    target_recipe_id=target,
                )
                delta = keep_mean - best_mean
                gain = delta - c_switch
                se = math.sqrt(
                    (keep_std ** 2 / max(keep_n, 1))
                    + (best_std ** 2 / max(best_n, 1))
                )
                lcb = gain - self.lcb_z * se
                decision_diag.update(
                    {
                        "keep_mean": round(keep_mean, 3),
                        "best_switch": {
                            "action_id": best_id,
                            "mean": round(best_mean, 3),
                            "n": best_n,
                        },
                        "delta": round(delta, 3),
                        "c_switch": round(c_switch, 3),
                        "G": round(gain, 3),
                        "lcb_se": round(se, 3),
                        "LCB": round(lcb, 3),
                        "tau": self.tau_steps,
                        "switch_committed": bool(lcb > self.tau_steps),
                    }
                )
                if lcb > self.tau_steps:
                    resolved = next(
                        (
                            path.first_action
                            for path in outcome.evaluations
                            if path.first_action_id == best_id
                        ),
                        None,
                    )
                    if resolved is not None:
                        action = resolved
        new_outcome = _force_selected_action(outcome, action)
        new_outcome.result.diagnostics.update(decision_diag)
        return new_outcome


def _rollout_budget(config) -> Any:
    from experiment.skycausal.budgeted_search.budget import (
        SearchBudget,
    )

    return SearchBudget(max_rollouts=config.rollout_budget)


def _is_keep_id(action_id: str) -> bool:
    return action_id.upper().startswith("KEEP")


def _recipe_id_from_action_id(action_id: str) -> str | None:
    parts = action_id.split(":")
    return parts[1] if len(parts) >= 2 else None


def _force_selected_action(
    outcome: LiveSearchOutcome,
    action: OrchestrationAction,
) -> LiveSearchOutcome:
    """Return a new outcome carrying the LCB-chosen action.

    BudgetedSearchResult/LiveSearchOutcome are frozen; rebuild the
    result with the hero decision while preserving the searcher's
    honest counters and tree.
    """

    from experiment.skycausal.budgeted_search.result import (
        BudgetedSearchResult,
    )
    from experiment.skycausal.phase6.search.live_budgeted_backend import (
        LiveSearchOutcome as _Outcome,
    )

    base = outcome.result
    result = BudgetedSearchResult(
        method=HERO_METHOD,
        selected_action=action,
        selected_path=(action,),
        selected_path_id=f"HERO:{action.action_id}",
        predicted_terminal_cost=base.predicted_terminal_cost,
        selected_terminal_cost=base.selected_terminal_cost,
        rollout_count=base.rollout_count,
        transition_count=base.transition_count,
        simulated_steps=base.simulated_steps,
        solver_calls=base.solver_calls,
        visited_nodes=base.visited_nodes,
        expanded_nodes=base.expanded_nodes,
        search_tree_digest=base.search_tree_digest,
        runtime_ms=base.runtime_ms,
        diagnostics=base.diagnostics,
    )
    return _Outcome(
        result=result,
        tree=outcome.tree,
        evaluations=outcome.evaluations,
        telemetry=dict(outcome.telemetry),
    )


class OnceThenRuleInvocationPolicy:
    """Invoke at the root once, then hand over to the rule trigger.

    The frozen loop's ready gate runs the ONCE branch at elapsed == 0
    and the interval branch afterwards regardless of kind, so pairing
    config.invocation == ONCE with this policy yields: one full-width
    search at t == 0 (the only commitment-free switch window, per E2a)
    plus rule-triggered mid-course corrections.
    """

    def __init__(self) -> None:
        from experiment.skycausal.phase6.controller.invocation_policy import (
            InvocationDecision,
            InvocationKind,
            OptimizationInvocationPolicy,
        )

        self._rule = OptimizationInvocationPolicy(
            InvocationKind.RULE_TRIGGER_V1
        )
        self._once_done = False
        self._kind = InvocationKind.ONCE

    def reset(self) -> None:
        self._rule.reset()
        self._once_done = False

    def decide(self, *, elapsed_steps: int, features, safe_context):
        from experiment.skycausal.phase6.controller.invocation_policy import (
            InvocationDecision,
        )

        if not self._once_done:
            self._once_done = True
            return InvocationDecision(
                True, self._kind, ("root_once_then_rule",)
            )
        return self._rule.decide(
            elapsed_steps=elapsed_steps,
            features=features,
            safe_context=safe_context,
        )


class HeroV0bController(HeroV0Controller):
    """hero V0b: root search + rule-triggered LCB corrections."""

    @staticmethod
    def _make_invocation_policy(policy):
        return OnceThenRuleInvocationPolicy()
