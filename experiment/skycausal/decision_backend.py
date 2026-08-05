"""Typed, auditable decision backends for event-driven SkyCausal policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any


DECISION_SCHEMA_VERSION = "skycausal.decision.v1"
_MISSING = object()


@dataclass(frozen=True)
class DecisionBudget:
    wall_time_ms: int
    simulation_limit: int | None = None
    commit_reserve_ms: int = 0
    cancellation_grace_ms: int = 0
    per_simulation_cap_ms: int | None = None

    def __post_init__(self) -> None:
        if self.wall_time_ms <= 0:
            raise ValueError("wall_time_ms must be positive")
        if self.simulation_limit is not None and self.simulation_limit <= 0:
            raise ValueError("simulation_limit must be positive when set")
        if self.commit_reserve_ms < 0:
            raise ValueError("commit_reserve_ms must not be negative")
        if self.cancellation_grace_ms < 0:
            raise ValueError(
                "cancellation_grace_ms must not be negative"
            )
        if (
            self.commit_reserve_ms + self.cancellation_grace_ms
            >= self.wall_time_ms
        ):
            raise ValueError(
                "commit and cancellation reserves must leave search time"
            )
        if (
            self.per_simulation_cap_ms is not None
            and self.per_simulation_cap_ms <= 0
        ):
            raise ValueError(
                "per_simulation_cap_ms must be positive when set"
            )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DecisionState:
    event_type: str
    features: Mapping[str, Any] = field(default_factory=dict)
    context: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.event_type).strip():
            raise ValueError("event_type must not be empty")

    def to_dict(self) -> dict:
        return {
            "event_type": str(self.event_type),
            "features": deepcopy(dict(self.features)),
            "context": deepcopy(dict(self.context)),
        }


@dataclass(frozen=True)
class SolverProfile:
    name: str
    fjsp_profile: str | None = None
    mapf_profile: str | None = None
    minimum_budget_ms: int = 0
    maximum_budget_ms: int | None = None
    supported_event_types: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("solver profile name must not be empty")
        if self.minimum_budget_ms < 0:
            raise ValueError("minimum_budget_ms must not be negative")
        if (
            self.maximum_budget_ms is not None
            and self.maximum_budget_ms < self.minimum_budget_ms
        ):
            raise ValueError(
                "maximum_budget_ms must be at least minimum_budget_ms"
            )

    def supports(
        self,
        event_type: str,
        budget: DecisionBudget,
    ) -> bool:
        if (
            self.supported_event_types
            and event_type not in self.supported_event_types
        ):
            return False
        if budget.wall_time_ms < self.minimum_budget_ms:
            return False
        if (
            self.maximum_budget_ms is not None
            and budget.wall_time_ms > self.maximum_budget_ms
        ):
            return False
        return True

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "fjsp_profile": self.fjsp_profile,
            "mapf_profile": self.mapf_profile,
            "minimum_budget_ms": self.minimum_budget_ms,
            "maximum_budget_ms": self.maximum_budget_ms,
            "supported_event_types": list(self.supported_event_types),
            "metadata": deepcopy(dict(self.metadata)),
        }


class SolverPortfolio:
    def __init__(self, profiles: Sequence[SolverProfile] = ()):
        normalized = tuple(profiles)
        names = [profile.name for profile in normalized]
        if len(names) != len(set(names)):
            raise ValueError("solver portfolio contains duplicate names")
        self._profiles = normalized
        self._by_name = {
            profile.name: profile for profile in self._profiles
        }

    @property
    def profiles(self) -> tuple[SolverProfile, ...]:
        return self._profiles

    def get(self, name: str) -> SolverProfile:
        try:
            return self._by_name[str(name)]
        except KeyError as exc:
            raise ValueError(f"unknown solver profile: {name!r}") from exc

    def available(
        self,
        event_type: str,
        budget: DecisionBudget,
    ) -> tuple[SolverProfile, ...]:
        return tuple(
            profile
            for profile in self._profiles
            if profile.supports(event_type, budget)
        )

    def to_dict(self) -> dict:
        return {
            "profiles": [profile.to_dict() for profile in self._profiles]
        }


@dataclass(frozen=True)
class DecisionAction:
    action_id: str
    recovery_operator: str
    operator_parameters: Mapping[str, Any] = field(default_factory=dict)
    solver_profile: str | None = None
    compute_budget_ms: int | None = None
    rank: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.action_id).strip():
            raise ValueError("action_id must not be empty")
        if not str(self.recovery_operator).strip():
            raise ValueError("recovery_operator must not be empty")
        if self.compute_budget_ms is not None and self.compute_budget_ms <= 0:
            raise ValueError("compute_budget_ms must be positive when set")

    def to_dict(self) -> dict:
        return {
            "action_id": self.action_id,
            "recovery_operator": self.recovery_operator,
            "operator_parameters": deepcopy(dict(self.operator_parameters)),
            "solver_profile": self.solver_profile,
            "compute_budget_ms": self.compute_budget_ms,
            "rank": self.rank,
            "metadata": deepcopy(dict(self.metadata)),
        }


@dataclass(frozen=True)
class Decision:
    backend_type: str
    selected_action: DecisionAction
    score: float
    reason: str
    backend_config: Mapping[str, Any]
    evaluations: tuple[Mapping[str, Any], ...] = ()

    def to_dict(self) -> dict:
        return {
            "schema_version": DECISION_SCHEMA_VERSION,
            "backend_type": self.backend_type,
            "selected_action": self.selected_action.to_dict(),
            "score": float(self.score),
            "reason": self.reason,
            "backend_config": deepcopy(dict(self.backend_config)),
            "evaluations": [
                deepcopy(dict(evaluation))
                for evaluation in self.evaluations
            ],
        }


class DecisionBackend(ABC):
    backend_type = "abstract"

    @abstractmethod
    def decide(
        self,
        decision_state: DecisionState,
        legal_actions: Sequence[DecisionAction],
        solver_portfolio: SolverPortfolio,
        budget: DecisionBudget,
    ) -> Decision:
        """Select exactly one legal action."""

    @abstractmethod
    def to_config(self) -> dict:
        """Return the exact serializable configuration used by the backend."""

    @staticmethod
    def _validate_actions(
        decision_state: DecisionState,
        legal_actions: Sequence[DecisionAction],
        solver_portfolio: SolverPortfolio,
        budget: DecisionBudget,
    ) -> tuple[DecisionAction, ...]:
        actions = tuple(legal_actions)
        if not actions:
            raise ValueError("DecisionBackend requires at least one legal action")
        action_ids = [action.action_id for action in actions]
        if len(action_ids) != len(set(action_ids)):
            raise ValueError("legal actions contain duplicate action_id values")
        available_profiles = {
            profile.name
            for profile in solver_portfolio.available(
                decision_state.event_type,
                budget,
            )
        }
        for action in actions:
            if (
                action.compute_budget_ms is not None
                and action.compute_budget_ms > budget.wall_time_ms
            ):
                raise ValueError(
                    f"action {action.action_id!r} exceeds decision budget"
                )
            if (
                action.solver_profile is not None
                and action.solver_profile not in available_profiles
            ):
                raise ValueError(
                    f"action {action.action_id!r} references unavailable "
                    f"profile {action.solver_profile!r}"
                )
        return actions


def _action_matches(action: DecisionAction, selector: str) -> bool:
    return selector in {action.action_id, action.recovery_operator}


class FixedDecisionBackend(DecisionBackend):
    backend_type = "fixed"

    def __init__(
        self,
        preferred_action_id: str,
        preferred_profile: str | None = None,
        fallback_order: Sequence[str] = (),
    ):
        if not str(preferred_action_id).strip():
            raise ValueError("preferred_action_id must not be empty")
        self.preferred_action_id = str(preferred_action_id)
        self.preferred_profile = (
            str(preferred_profile) if preferred_profile is not None else None
        )
        self.fallback_order = tuple(str(item) for item in fallback_order)

    def to_config(self) -> dict:
        return {
            "type": self.backend_type,
            "preferred_action_id": self.preferred_action_id,
            "preferred_profile": self.preferred_profile,
            "fallback_order": list(self.fallback_order),
        }

    def decide(
        self,
        decision_state: DecisionState,
        legal_actions: Sequence[DecisionAction],
        solver_portfolio: SolverPortfolio,
        budget: DecisionBudget,
    ) -> Decision:
        actions = self._validate_actions(
            decision_state,
            legal_actions,
            solver_portfolio,
            budget,
        )
        selectors = (self.preferred_action_id,) + self.fallback_order
        selected = None
        selected_by = None
        for selector in selectors:
            matches = [
                action
                for action in actions
                if _action_matches(action, selector)
                and (
                    self.preferred_profile is None
                    or action.solver_profile == self.preferred_profile
                    or selector != self.preferred_action_id
                )
            ]
            if matches:
                selected = min(
                    matches,
                    key=lambda action: (action.rank, action.action_id),
                )
                selected_by = selector
                break
        if selected is None:
            selected = min(
                actions,
                key=lambda action: (action.rank, action.action_id),
            )
            selected_by = "lowest_rank_legal_fallback"
        evaluations = tuple(
            {
                "action_id": action.action_id,
                "selected": action.action_id == selected.action_id,
            }
            for action in actions
        )
        return Decision(
            backend_type=self.backend_type,
            selected_action=selected,
            score=1.0,
            reason=f"selected_by={selected_by}",
            backend_config=self.to_config(),
            evaluations=evaluations,
        )


@dataclass(frozen=True)
class RuleCondition:
    source: str
    path: str
    operator: str
    value: Any = None

    def __post_init__(self) -> None:
        if self.source not in {"state", "action", "profile"}:
            raise ValueError(f"unsupported condition source: {self.source}")
        if not self.path:
            raise ValueError("condition path must not be empty")
        if self.operator not in {
            "exists",
            "truthy",
            "falsy",
            "eq",
            "ne",
            "gt",
            "ge",
            "lt",
            "le",
            "in",
            "not_in",
        }:
            raise ValueError(
                f"unsupported condition operator: {self.operator}"
            )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PriorityRule:
    name: str
    priority: float
    action_id: str | None = None
    recovery_operator: str | None = None
    solver_profile: str | None = None
    conditions: tuple[RuleCondition, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("priority rule name must not be empty")
        if self.action_id is None and self.recovery_operator is None:
            raise ValueError(
                "priority rule must target action_id or recovery_operator"
            )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "priority": float(self.priority),
            "action_id": self.action_id,
            "recovery_operator": self.recovery_operator,
            "solver_profile": self.solver_profile,
            "conditions": [
                condition.to_dict() for condition in self.conditions
            ],
        }


def _read_path(root: Any, path: str) -> Any:
    current = root
    for part in path.split("."):
        if isinstance(current, Mapping):
            current = current.get(part, _MISSING)
        else:
            current = getattr(current, part, _MISSING)
        if current is _MISSING:
            break
    return current


def _condition_matches(actual: Any, condition: RuleCondition) -> bool:
    operator = condition.operator
    if operator == "exists":
        return actual is not _MISSING
    if actual is _MISSING:
        return False
    if operator == "truthy":
        return bool(actual)
    if operator == "falsy":
        return not bool(actual)
    if operator == "eq":
        return actual == condition.value
    if operator == "ne":
        return actual != condition.value
    if operator == "gt":
        return actual > condition.value
    if operator == "ge":
        return actual >= condition.value
    if operator == "lt":
        return actual < condition.value
    if operator == "le":
        return actual <= condition.value
    if operator == "in":
        return actual in condition.value
    if operator == "not_in":
        return actual not in condition.value
    raise AssertionError(f"unhandled condition operator: {operator}")


class PriorityDecisionBackend(DecisionBackend):
    backend_type = "priority"

    def __init__(
        self,
        rules: Sequence[PriorityRule],
        default_order: Sequence[str] = (),
    ):
        self.rules = tuple(rules)
        names = [rule.name for rule in self.rules]
        if len(names) != len(set(names)):
            raise ValueError("priority backend contains duplicate rule names")
        self.default_order = tuple(str(item) for item in default_order)

    def to_config(self) -> dict:
        return {
            "type": self.backend_type,
            "rules": [rule.to_dict() for rule in self.rules],
            "default_order": list(self.default_order),
        }

    @staticmethod
    def _rule_matches(
        rule: PriorityRule,
        state: DecisionState,
        action: DecisionAction,
        profile: SolverProfile | None,
    ) -> bool:
        if rule.action_id is not None and action.action_id != rule.action_id:
            return False
        if (
            rule.recovery_operator is not None
            and action.recovery_operator != rule.recovery_operator
        ):
            return False
        if (
            rule.solver_profile is not None
            and action.solver_profile != rule.solver_profile
        ):
            return False
        roots = {
            "state": state.to_dict(),
            "action": action.to_dict(),
            "profile": profile.to_dict() if profile is not None else {},
        }
        return all(
            _condition_matches(
                _read_path(roots[condition.source], condition.path),
                condition,
            )
            for condition in rule.conditions
        )

    def decide(
        self,
        decision_state: DecisionState,
        legal_actions: Sequence[DecisionAction],
        solver_portfolio: SolverPortfolio,
        budget: DecisionBudget,
    ) -> Decision:
        actions = self._validate_actions(
            decision_state,
            legal_actions,
            solver_portfolio,
            budget,
        )
        default_scores = {
            selector: -float(index)
            for index, selector in enumerate(self.default_order)
        }
        evaluations = []
        for action in actions:
            profile = (
                solver_portfolio.get(action.solver_profile)
                if action.solver_profile is not None
                else None
            )
            matched_rules = [
                rule
                for rule in self.rules
                if self._rule_matches(
                    rule,
                    decision_state,
                    action,
                    profile,
                )
            ]
            default_score = max(
                (
                    score
                    for selector, score in default_scores.items()
                    if _action_matches(action, selector)
                ),
                default=-1_000_000.0 - float(action.rank),
            )
            score = max(
                [default_score]
                + [float(rule.priority) for rule in matched_rules]
            )
            evaluations.append(
                {
                    "action_id": action.action_id,
                    "score": score,
                    "matched_rules": [
                        rule.name for rule in matched_rules
                    ],
                }
            )
        selected_evaluation = min(
            evaluations,
            key=lambda row: (
                -float(row["score"]),
                next(
                    action.rank
                    for action in actions
                    if action.action_id == row["action_id"]
                ),
                row["action_id"],
            ),
        )
        selected = next(
            action
            for action in actions
            if action.action_id == selected_evaluation["action_id"]
        )
        return Decision(
            backend_type=self.backend_type,
            selected_action=selected,
            score=float(selected_evaluation["score"]),
            reason=(
                "matched_rules="
                f"{selected_evaluation['matched_rules']}"
            ),
            backend_config=self.to_config(),
            evaluations=tuple(evaluations),
        )


class PortfolioDecisionBackend(DecisionBackend):
    """Choose a recovery operator first, then a compatible solver profile."""

    backend_type = "portfolio"

    def __init__(
        self,
        operator_backend: DecisionBackend,
        profile_priority: Sequence[str] = (),
    ):
        if isinstance(operator_backend, PortfolioDecisionBackend):
            raise ValueError("portfolio backends cannot be nested")
        self.operator_backend = operator_backend
        self.profile_priority = tuple(
            str(profile) for profile in profile_priority
        )

    def to_config(self) -> dict:
        return {
            "type": self.backend_type,
            "operator_backend": self.operator_backend.to_config(),
            "profile_priority": list(self.profile_priority),
        }

    def decide(
        self,
        decision_state: DecisionState,
        legal_actions: Sequence[DecisionAction],
        solver_portfolio: SolverPortfolio,
        budget: DecisionBudget,
    ) -> Decision:
        actions = self._validate_actions(
            decision_state,
            legal_actions,
            solver_portfolio,
            budget,
        )
        representatives = {}
        for action in actions:
            current = representatives.get(action.recovery_operator)
            if current is None or (action.rank, action.action_id) < (
                current.rank,
                current.action_id,
            ):
                representatives[action.recovery_operator] = DecisionAction(
                    action_id=action.recovery_operator,
                    recovery_operator=action.recovery_operator,
                    operator_parameters=action.operator_parameters,
                    rank=action.rank,
                    metadata=action.metadata,
                )
        operator_decision = self.operator_backend.decide(
            decision_state,
            tuple(representatives.values()),
            solver_portfolio,
            budget,
        )
        candidates = [
            action
            for action in actions
            if action.recovery_operator
            == operator_decision.selected_action.recovery_operator
        ]
        profile_scores = {
            profile: -float(index)
            for index, profile in enumerate(self.profile_priority)
        }

        def profile_score(action: DecisionAction) -> float:
            if action.solver_profile is None:
                return -1_000_000.0
            return profile_scores.get(action.solver_profile, -999_999.0)

        selected = min(
            candidates,
            key=lambda action: (
                -profile_score(action),
                action.rank,
                action.action_id,
            ),
        )
        evaluations = tuple(
            {
                "action_id": action.action_id,
                "operator_selected": (
                    action.recovery_operator
                    == operator_decision.selected_action.recovery_operator
                ),
                "profile_score": profile_score(action),
                "selected": action.action_id == selected.action_id,
            }
            for action in actions
        )
        return Decision(
            backend_type=self.backend_type,
            selected_action=selected,
            score=profile_score(selected),
            reason=(
                "operator="
                f"{operator_decision.selected_action.recovery_operator};"
                f"profile={selected.solver_profile}"
            ),
            backend_config=self.to_config(),
            evaluations=evaluations,
        )


def _reject_unknown_keys(
    config: Mapping[str, Any],
    allowed: set[str],
    context: str,
) -> None:
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"unknown {context} config keys: {unknown}")


def _condition_from_config(config: Mapping[str, Any]) -> RuleCondition:
    _reject_unknown_keys(
        config,
        {"source", "path", "operator", "value"},
        "condition",
    )
    return RuleCondition(
        source=str(config["source"]),
        path=str(config["path"]),
        operator=str(config["operator"]),
        value=deepcopy(config.get("value")),
    )


def _rule_from_config(config: Mapping[str, Any]) -> PriorityRule:
    _reject_unknown_keys(
        config,
        {
            "name",
            "priority",
            "action_id",
            "recovery_operator",
            "solver_profile",
            "conditions",
        },
        "priority rule",
    )
    return PriorityRule(
        name=str(config["name"]),
        priority=float(config["priority"]),
        action_id=config.get("action_id"),
        recovery_operator=config.get("recovery_operator"),
        solver_profile=config.get("solver_profile"),
        conditions=tuple(
            _condition_from_config(condition)
            for condition in config.get("conditions", ())
        ),
    )


def build_decision_backend(
    config: Mapping[str, Any],
) -> DecisionBackend:
    """Build a backend from a strict config and preserve it in decision audit."""

    backend_type = str(config.get("type", "")).lower()
    if backend_type == "fixed":
        _reject_unknown_keys(
            config,
            {
                "type",
                "preferred_action_id",
                "preferred_profile",
                "fallback_order",
            },
            "fixed backend",
        )
        return FixedDecisionBackend(
            preferred_action_id=str(config["preferred_action_id"]),
            preferred_profile=config.get("preferred_profile"),
            fallback_order=config.get("fallback_order", ()),
        )
    if backend_type == "priority":
        _reject_unknown_keys(
            config,
            {"type", "rules", "default_order"},
            "priority backend",
        )
        return PriorityDecisionBackend(
            rules=tuple(
                _rule_from_config(rule)
                for rule in config.get("rules", ())
            ),
            default_order=config.get("default_order", ()),
        )
    if backend_type == "portfolio":
        _reject_unknown_keys(
            config,
            {"type", "operator_backend", "profile_priority"},
            "portfolio backend",
        )
        return PortfolioDecisionBackend(
            operator_backend=build_decision_backend(
                config["operator_backend"]
            ),
            profile_priority=config.get("profile_priority", ()),
        )
    raise ValueError(f"unknown decision backend type: {backend_type!r}")
