"""Transparent policy configurations for machine-breakdown decisions."""

from __future__ import annotations

from copy import deepcopy

from experiment.skycausal.decision_backend import (
    DecisionBackend,
    build_decision_backend,
)
from experiment.skycausal.machine_response import (
    GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT,
    PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
    SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
    _penv,
)


_POSITIVE_ADVANTAGE_PATH = (
    "metadata.eligibility.details.selected."
    "estimated_reassignment_advantage"
)


MACHINE_DECISION_POLICY_CONFIGS = {
    "wait_only": {
        "type": "fixed",
        "preferred_action_id": WAIT_FOR_REPAIR,
    },
    "v1_positive_advantage": {
        "type": "priority",
        "rules": [
            {
                "name": "v1_reassignment_advantage_positive",
                "priority": 100.0,
                "recovery_operator": SINGLE_OPERATION_REASSIGNMENT,
                "conditions": [
                    {
                        "source": "action",
                        "path": _POSITIVE_ADVANTAGE_PATH,
                        "operator": "gt",
                        "value": 0.0,
                    }
                ],
            }
        ],
        "default_order": [WAIT_FOR_REPAIR],
    },
    "v3_physical_positive_advantage": {
        "type": "priority",
        "rules": [
            {
                "name": "v3_physical_advantage_positive",
                "priority": 100.0,
                "recovery_operator": (
                    PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT
                ),
                "conditions": [
                    {
                        "source": "action",
                        "path": _POSITIVE_ADVANTAGE_PATH,
                        "operator": "gt",
                        "value": 0.0,
                    }
                ],
            }
        ],
        "default_order": [WAIT_FOR_REPAIR],
    },
    "global_projection_positive_advantage": {
        "type": "priority",
        "rules": [
            {
                "name": "global_projection_advantage_positive",
                "priority": 100.0,
                "recovery_operator": (
                    GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT
                ),
                "conditions": [
                    {
                        "source": "action",
                        "path": _POSITIVE_ADVANTAGE_PATH,
                        "operator": "gt",
                        "value": 0.0,
                    }
                ],
            }
        ],
        "default_order": [WAIT_FOR_REPAIR],
    },
}


def build_machine_decision_backend(name: str) -> DecisionBackend:
    try:
        config = MACHINE_DECISION_POLICY_CONFIGS[str(name)]
    except KeyError as exc:
        raise ValueError(f"unknown machine decision policy: {name!r}") from exc
    return build_decision_backend(deepcopy(config))


def machine_decision_state(
    env,
    _coordinator,
    event: dict,
    eligibility_by_action,
) -> dict:
    """Expose branch-point-only features shared by transparent policies."""

    del _coordinator
    penv = _penv(env)
    features = deepcopy(event.get("intensity", {}))
    features.update(
        {
            "duration_steps": float(event.get("duration_steps", 0.0)),
            "branch_step": float(getattr(penv, "env_timeline", 0.0)),
            "machine_id": int(event["machine_id"]),
            "eligible_actions": sorted(
                action
                for action, eligibility in eligibility_by_action.items()
                if eligibility.eligible
            ),
        }
    )
    return features
