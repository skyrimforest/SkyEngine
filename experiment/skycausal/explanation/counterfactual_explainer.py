"""Contrastive explanation assembly over controlled paired branches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from experiment.skycausal.explanation.intervention import (
    AssignmentIntervention,
    RouteIntervention,
)
from experiment.skycausal.explanation.mechanism_trace import (
    BranchOutcome,
    CounterfactualExplanationResult,
    MechanismTrace,
    TemporalDifference,
    first_trajectory_divergence,
)
from experiment.skycausal.explanation.paired_execution import (
    PairedBranchExecutor,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


_MECHANISM_KEYS = (
    "production.machine_starvation_ratio",
    "production.machine_blocked_ratio",
    "production.machine_queue_cv",
    "production.remaining_work",
    "production.critical_machine_load",
    "production.completed_operations_per_step",
    "transport.agv_wait_ratio",
    "transport.transfer_backlog_growth",
    "transport.p95_transfer_latency",
    "transport.recent_transport_completion_rate",
    "traffic.edge_hhi",
    "traffic.maximum_edge_share",
    "traffic.conflict_events",
    "traffic.blocking_events",
    "solver.fallback_rate",
    "solver.replan_rate",
    "solver.planning_failure_count",
    "progress.operation_progress_drop",
    "progress.transport_progress_drop",
)


def _alternative_id(alternative: Any) -> str:
    if isinstance(alternative, OrchestrationAction):
        return alternative.action_id
    return alternative.intervention_id


def _alternative_dict(alternative: Any) -> dict[str, Any]:
    if isinstance(alternative, OrchestrationAction):
        return alternative.to_dict()
    return alternative.to_dict()


def _checkpoint_values(
    outcome: BranchOutcome,
) -> dict[int, Mapping[str, float]]:
    return {
        int(item["relative_step"]): item.get("values", {})
        for item in outcome.mechanism_checkpoints
    }


def _first_metric_divergence(
    actual: Mapping[int, Mapping[str, float]],
    counterfactual: Mapping[int, Mapping[str, float]],
    metric: str,
) -> int | None:
    for step in sorted(set(actual) & set(counterfactual)):
        actual_value = actual[step].get(metric)
        counterfactual_value = counterfactual[step].get(metric)
        if (
            actual_value is not None
            and counterfactual_value is not None
            and abs(float(actual_value) - float(counterfactual_value))
            > 1e-12
        ):
            return step
    return None


class CounterfactualExplainer:
    """Explain actual actions against bounded explicit alternatives."""

    def __init__(self, *, executor: PairedBranchExecutor):
        self.executor = executor

    def explain_solver(
        self,
        *,
        context_id: str,
        node_state: SearchNodeState,
        exogenous_tape: ExogenousTape,
        actual_action: OrchestrationAction,
        alternatives: Sequence[OrchestrationAction],
        max_steps: int | None = None,
    ) -> CounterfactualExplanationResult:
        return self._explain(
            explanation_type="solver",
            context_id=context_id,
            node_state=node_state,
            exogenous_tape=exogenous_tape,
            actual_action=actual_action.to_dict(),
            actual_orchestration=actual_action,
            alternatives=tuple(alternatives),
            max_steps=max_steps,
        )

    def explain_assignment(
        self,
        *,
        context_id: str,
        node_state: SearchNodeState,
        exogenous_tape: ExogenousTape,
        alternatives: Sequence[AssignmentIntervention],
        max_steps: int | None = None,
    ) -> CounterfactualExplanationResult:
        ordered = tuple(
            sorted(alternatives, key=_alternative_id)
        )
        if not ordered:
            raise ValueError("assignment explanation needs alternatives")
        first = ordered[0]
        actual_action = {
            "action_type": "assignment",
            "task_id": first.task_id,
            "actual_agv_id": first.actual_agv_id,
        }
        return self._explain(
            explanation_type="assignment",
            context_id=context_id,
            node_state=node_state,
            exogenous_tape=exogenous_tape,
            actual_action=actual_action,
            actual_orchestration=OrchestrationAction.keep(),
            alternatives=ordered,
            max_steps=max_steps,
        )

    def explain_routing(
        self,
        *,
        context_id: str,
        node_state: SearchNodeState,
        exogenous_tape: ExogenousTape,
        alternatives: Sequence[RouteIntervention],
        max_steps: int | None = None,
    ) -> CounterfactualExplanationResult:
        ordered = tuple(
            sorted(alternatives, key=_alternative_id)
        )
        if not ordered:
            raise ValueError("routing explanation needs alternatives")
        first = ordered[0]
        actual_action = {
            "action_type": "routing_policy",
            "agent_id": first.agent_id,
            "task_id": first.task_id,
            "policy": "active_recipe",
        }
        return self._explain(
            explanation_type="routing",
            context_id=context_id,
            node_state=node_state,
            exogenous_tape=exogenous_tape,
            actual_action=actual_action,
            actual_orchestration=OrchestrationAction.keep(),
            alternatives=ordered,
            max_steps=max_steps,
        )

    def _explain(
        self,
        *,
        explanation_type: str,
        context_id: str,
        node_state: SearchNodeState,
        exogenous_tape: ExogenousTape,
        actual_action: Mapping[str, Any],
        actual_orchestration: OrchestrationAction,
        alternatives: Sequence[Any],
        max_steps: int | None,
    ) -> CounterfactualExplanationResult:
        ordered = tuple(sorted(alternatives, key=_alternative_id))
        actual_branch = self.executor.execute(
            node_state,
            action=actual_orchestration,
            exogenous_tape=exogenous_tape,
            max_steps=max_steps,
        )
        alternative_branches: dict[str, BranchOutcome] = {}
        for alternative in ordered:
            identifier = _alternative_id(alternative)
            alternative_branches[identifier] = self.executor.execute(
                node_state,
                action=(
                    alternative
                    if isinstance(alternative, OrchestrationAction)
                    else actual_orchestration
                ),
                exogenous_tape=exogenous_tape,
                intervention=(
                    None
                    if isinstance(alternative, OrchestrationAction)
                    else alternative
                ),
                max_steps=max_steps,
            )
        alternative_outcomes = {
            key: branch.terminal_outcome
            for key, branch in alternative_branches.items()
        }
        valid = [
            (float(value), key)
            for key, value in alternative_outcomes.items()
            if value is not None
        ]
        best_alternative_id = (
            min(valid)[1] if valid else None
        )
        actual_outcome = actual_branch.terminal_outcome
        actual_advantage = None
        decision_regret = None
        best_branch = None
        if best_alternative_id is not None:
            best_branch = alternative_branches[best_alternative_id]
            if (
                actual_outcome is not None
                and best_branch.terminal_outcome is not None
            ):
                actual_advantage = (
                    best_branch.terminal_outcome - actual_outcome
                )
                decision_regret = max(0.0, -actual_advantage)
        mechanism_traces, temporal = self._mechanism_evidence(
            actual_branch,
            best_branch,
        )
        divergence = (
            first_trajectory_divergence(
                actual_branch.trajectory,
                best_branch.trajectory,
            )
            if best_branch is not None
            else None
        )
        alternative_payloads = tuple(
            _alternative_dict(item) for item in ordered
        )
        explanation_identity = {
            "type": explanation_type,
            "context_id": context_id,
            "snapshot_hash": node_state.env_snapshot_hash,
            "runtime_hash": (
                node_state.runtime_snapshot.digest
                if node_state.runtime_snapshot is not None
                else None
            ),
            "tape_hash": exogenous_tape.digest,
            "actual_action": dict(actual_action),
            "alternatives": alternative_payloads,
        }
        return CounterfactualExplanationResult(
            explanation_id=canonical_hash(explanation_identity),
            explanation_type=explanation_type,
            context_id=context_id,
            snapshot_hash=node_state.env_snapshot_hash,
            tape_hash=exogenous_tape.digest,
            actual_action=dict(actual_action),
            alternatives=alternative_payloads,
            actual_outcome=actual_outcome,
            alternative_outcomes=alternative_outcomes,
            best_alternative_id=best_alternative_id,
            actual_advantage=actual_advantage,
            decision_regret=decision_regret,
            mechanism_traces=mechanism_traces,
            temporal_differences=temporal,
            first_divergence_step=divergence,
            actual_branch=actual_branch,
            alternative_branches=alternative_branches,
            provenance={
                "root_search_state_hash": (
                    node_state.search_state_hash
                ),
                "active_recipe_id": (
                    node_state.active_recipe.recipe_id
                    if node_state.active_recipe is not None
                    else None
                ),
                "same_snapshot": True,
                "same_runtime_context": True,
                "same_exogenous_tape": True,
                "root_unchanged": (
                    actual_branch.root_unchanged
                    and all(
                        branch.root_unchanged
                        for branch in alternative_branches.values()
                    )
                ),
                "alternative_count": len(alternative_branches),
                "rollout_count": 1 + len(alternative_branches),
                "simulated_physical_steps": sum(
                    int(branch.cost["simulated_physical_steps"])
                    for branch in (
                        actual_branch,
                        *alternative_branches.values(),
                    )
                ),
                "explanation_runtime_ms": sum(
                    float(branch.cost["runtime_ms"])
                    for branch in (
                        actual_branch,
                        *alternative_branches.values(),
                    )
                ),
            },
        )

    @staticmethod
    def _mechanism_evidence(
        actual: BranchOutcome,
        counterfactual: BranchOutcome | None,
    ) -> tuple[tuple[MechanismTrace, ...], tuple[TemporalDifference, ...]]:
        if counterfactual is None:
            return (), ()
        actual_rows = _checkpoint_values(actual)
        counterfactual_rows = _checkpoint_values(counterfactual)
        common_steps = sorted(
            set(actual_rows) & set(counterfactual_rows)
        )
        temporal = []
        for step in common_steps:
            keys = set(actual_rows[step]) & set(
                counterfactual_rows[step]
            )
            temporal.append(
                TemporalDifference(
                    relative_step=step,
                    values={
                        key: (
                            float(counterfactual_rows[step][key])
                            - float(actual_rows[step][key])
                        )
                        for key in sorted(keys)
                    },
                )
            )
        if not actual_rows or not counterfactual_rows or not common_steps:
            return (), tuple(temporal)
        traces = []
        for metric in _MECHANISM_KEYS:
            comparable = [
                step
                for step in common_steps
                if (
                    metric in actual_rows[step]
                    and metric in counterfactual_rows[step]
                )
            ]
            if not comparable:
                continue
            comparison_step = min(
                comparable,
                key=lambda step: (
                    -abs(
                        float(counterfactual_rows[step][metric])
                        - float(actual_rows[step][metric])
                    ),
                    step,
                ),
            )
            actual_value = float(
                actual_rows[comparison_step][metric]
            )
            counterfactual_value = float(
                counterfactual_rows[comparison_step][metric]
            )
            traces.append(
                MechanismTrace(
                    metric_name=metric,
                    actual_value=actual_value,
                    counterfactual_value=counterfactual_value,
                    delta=counterfactual_value - actual_value,
                    first_divergence_step=_first_metric_divergence(
                        actual_rows,
                        counterfactual_rows,
                        metric,
                    ),
                    comparison_step=comparison_step,
                )
            )
        return tuple(traces), tuple(temporal)
