"""Strict adapter from event decision audits to training transitions."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .contracts import (
    DecisionTransition,
    _json_copy,
    _mapping,
    _nonempty,
    _string_tuple,
    canonical_sha256,
)


_TERMINAL_METRICS = {
    "makespan",
    "twt",
    "otd",
    "nervousness",
}


def decision_transition_from_audit(
    audit: Mapping[str, Any],
    *,
    decision_id: str,
    counterfactual_group_id: str,
    cluster_id: str,
    snapshot_hash: str,
    feature_schema_hash: str,
    action_vocabulary: Sequence[str],
    behavior_propensity: float | None,
    duration_steps: int,
    cumulative_cost: Mapping[str, float],
    next_decision_state: Mapping[str, Any] | None,
    terminal: bool,
    terminal_metrics: Mapping[str, float | None],
    physical_invariants: Mapping[str, bool],
    planning_seed: int,
    execution_seed: int,
    code_commit: str,
    container_digest: str,
    input_artifact_hash: str,
    metadata: Mapping[str, Any] | None = None,
) -> DecisionTransition:
    """Create one complete transition without inventing rollout provenance."""

    normalized_audit = _mapping(audit, "decision audit")
    if normalized_audit.get("status") != "applied":
        raise ValueError(
            "only applied decision audits can become transitions"
        )
    decision = normalized_audit.get("decision")
    decision_state = normalized_audit.get("decision_state")
    legal_actions = normalized_audit.get("legal_actions")
    if not isinstance(decision, Mapping):
        raise ValueError("decision audit is missing decision")
    if not isinstance(decision_state, Mapping):
        raise ValueError("decision audit is missing decision_state")
    if not isinstance(legal_actions, list) or not legal_actions:
        raise ValueError("decision audit is missing legal_actions")

    event_type = _nonempty(
        decision_state.get("event_type"),
        "decision_state.event_type",
    )
    if event_type != normalized_audit.get("event_type"):
        raise ValueError(
            "decision state event type does not match audit event type"
        )
    vocabulary = _string_tuple(
        tuple(action_vocabulary),
        "action_vocabulary",
    )

    legal_ids = []
    for index, action in enumerate(legal_actions):
        if not isinstance(action, Mapping):
            raise ValueError(
                f"legal_actions[{index}] must be a mapping"
            )
        legal_ids.append(
            _nonempty(
                action.get("action_id"),
                f"legal_actions[{index}].action_id",
            )
        )
    if len(legal_ids) != len(set(legal_ids)):
        raise ValueError("decision audit contains duplicate legal actions")
    unknown_actions = sorted(set(legal_ids) - set(vocabulary))
    if unknown_actions:
        raise ValueError(
            "decision audit contains actions outside vocabulary: "
            + ", ".join(unknown_actions)
        )
    legal_id_set = set(legal_ids)
    ordered_legal_ids = tuple(
        action_id
        for action_id in vocabulary
        if action_id in legal_id_set
    )
    legal_mask = tuple(
        action_id in legal_id_set for action_id in vocabulary
    )

    selected_action = decision.get("selected_action")
    if not isinstance(selected_action, Mapping):
        raise ValueError("decision audit is missing selected_action")
    selected_action_id = _nonempty(
        selected_action.get("action_id"),
        "selected_action.action_id",
    )
    if selected_action_id not in legal_id_set:
        raise ValueError("selected action is not in audit legal_actions")

    backend_type = _nonempty(
        decision.get("backend_type"),
        "decision.backend_type",
    )
    backend_config = decision.get("backend_config")
    if not isinstance(backend_config, Mapping):
        raise ValueError("decision audit is missing backend_config")

    metrics = _mapping(terminal_metrics, "terminal_metrics")
    unknown_metrics = sorted(set(metrics) - _TERMINAL_METRICS)
    if unknown_metrics:
        raise ValueError(
            "unknown terminal metrics: " + ", ".join(unknown_metrics)
        )
    collector_metadata = _mapping(metadata or {}, "metadata")
    transition_metadata = {
        "decision_audit_hash": canonical_sha256(normalized_audit),
        "decision_budget": _json_copy(
            normalized_audit.get("decision_budget"),
            "decision_budget",
        ),
        "decision_reason": decision.get("reason"),
        "decision_score": decision.get("score"),
        "behavior_backend_config": _json_copy(
            backend_config,
            "backend_config",
        ),
        "profile_activation": _json_copy(
            normalized_audit.get("profile_activation"),
            "profile_activation",
        ),
        "collector_metadata": collector_metadata,
    }

    return DecisionTransition(
        decision_id=decision_id,
        counterfactual_group_id=counterfactual_group_id,
        cluster_id=cluster_id,
        snapshot_hash=snapshot_hash,
        event_type=event_type,
        event_intensity=normalized_audit.get("event_intensity"),
        decision_state=decision_state,
        feature_schema_hash=feature_schema_hash,
        action_vocabulary=vocabulary,
        legal_action_ids=ordered_legal_ids,
        legal_action_mask=legal_mask,
        selected_action_id=selected_action_id,
        selected_solver_profile=selected_action.get("solver_profile"),
        behavior_backend=backend_type,
        behavior_config_hash=canonical_sha256(backend_config),
        behavior_propensity=behavior_propensity,
        duration_steps=duration_steps,
        cumulative_cost=cumulative_cost,
        next_decision_state=next_decision_state,
        terminal=terminal,
        terminal_makespan=metrics.get("makespan"),
        terminal_twt=metrics.get("twt"),
        terminal_otd=metrics.get("otd"),
        terminal_nervousness=metrics.get("nervousness"),
        physical_invariants=physical_invariants,
        planning_seed=planning_seed,
        execution_seed=execution_seed,
        code_commit=code_commit,
        container_digest=container_digest,
        input_artifact_hash=input_artifact_hash,
        metadata=transition_metadata,
    )
