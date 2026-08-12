"""Unified final-action schema for online solver portfolio decisions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

from experiment.skycausal.portfolio_sampling import (
    JointSolverOption,
    SolverOption,
)


PORTFOLIO_META_ACTION_SCHEMA_VERSION = (
    "skycausal.portfolio-meta-action.v1"
)

_ACTION_KINDS = {"keep_current", "solver_option"}


def _nonempty(value: Any, name: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise ValueError(f"{name} must not be empty")
    return normalized


def _json_mapping(value: Any, name: str) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    try:
        return json.loads(
            json.dumps(
                dict(value),
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must contain finite JSON data"
        ) from exc


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class PortfolioMetaAction:
    """One final online action, including the zero-probe safety action."""

    action_id: str
    action_kind: str
    probe_budget_ms: int
    solver_option: SolverOption | JointSolverOption | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "action_id",
            _nonempty(self.action_id, "action_id"),
        )
        action_kind = str(self.action_kind).strip().lower()
        if action_kind not in _ACTION_KINDS:
            allowed = ", ".join(sorted(_ACTION_KINDS))
            raise ValueError(
                f"action_kind must be one of: {allowed}"
            )
        object.__setattr__(self, "action_kind", action_kind)
        probe_budget_ms = int(self.probe_budget_ms)
        if action_kind == "keep_current":
            if self.solver_option is not None:
                raise ValueError(
                    "keep_current must not carry a solver_option"
                )
            if probe_budget_ms != 0:
                raise ValueError(
                    "keep_current probe_budget_ms must be zero"
                )
        else:
            if not isinstance(
                self.solver_option,
                (SolverOption, JointSolverOption),
            ):
                raise ValueError(
                    "solver_option action requires a solver option"
                )
            if probe_budget_ms <= 0:
                raise ValueError(
                    "solver_option probe_budget_ms must be positive"
                )
            if probe_budget_ms > self.solver_option.budget_ms:
                raise ValueError(
                    "probe_budget_ms exceeds solver option budget"
                )
        object.__setattr__(
            self,
            "probe_budget_ms",
            probe_budget_ms,
        )
        object.__setattr__(
            self,
            "metadata",
            _json_mapping(self.metadata, "metadata"),
        )

    @classmethod
    def keep_current(cls) -> "PortfolioMetaAction":
        return cls(
            action_id="keep_current",
            action_kind="keep_current",
            probe_budget_ms=0,
            metadata={
                "safety_role": "always_available",
                "execution_semantics": "preserve_current_plan",
            },
        )

    @classmethod
    def for_solver_option(
        cls,
        option: SolverOption | JointSolverOption,
        *,
        probe_budget_ms: int | None = None,
    ) -> "PortfolioMetaAction":
        exact_budget_ms = (
            option.budget_ms
            if probe_budget_ms is None
            else int(probe_budget_ms)
        )
        return cls(
            action_id=f"{option.option_id}@{exact_budget_ms}ms",
            action_kind="solver_option",
            probe_budget_ms=exact_budget_ms,
            solver_option=option,
            metadata={
                "execution_semantics": "commit_rebased_bundle",
            },
        )

    @property
    def probe_required(self) -> bool:
        return self.action_kind == "solver_option"

    def unsigned_dict(self) -> dict:
        option = self.solver_option
        return {
            "schema_version": PORTFOLIO_META_ACTION_SCHEMA_VERSION,
            "action_id": self.action_id,
            "action_kind": self.action_kind,
            "probe_required": self.probe_required,
            "probe_budget_ms": self.probe_budget_ms,
            "solver_id": (
                None
                if option is None
                else getattr(option, "solver_id", None)
            ),
            "solver_version": (
                None
                if option is None
                else getattr(option, "solver_version", None)
            ),
            "domain": (
                None if option is None else option.domain
            ),
            "config": (
                {}
                if option is None
                else deepcopy(
                    dict(getattr(option, "config", {}))
                )
            ),
            "option_id": (
                None if option is None else option.option_id
            ),
            "option_hash": (
                None if option is None else option.option_hash
            ),
            "solver_option": (
                None if option is None else option.to_dict()
            ),
            "metadata": deepcopy(dict(self.metadata)),
        }

    @property
    def action_hash(self) -> str:
        return _canonical_hash(self.unsigned_dict())

    def to_dict(self) -> dict:
        return {
            **self.unsigned_dict(),
            "action_hash": self.action_hash,
        }


def build_portfolio_meta_actions(
    options: Sequence[SolverOption | JointSolverOption],
    probe_budget_schedule_ms: Sequence[int],
) -> tuple[PortfolioMetaAction, ...]:
    """Expand solver options and exact budgets into one action schema."""
    budgets = tuple(
        sorted({int(value) for value in probe_budget_schedule_ms})
    )
    if not budgets or budgets[0] <= 0:
        raise ValueError(
            "probe_budget_schedule_ms must contain positive budgets"
        )
    actions = [PortfolioMetaAction.keep_current()]
    action_ids = {"keep_current"}
    for option in sorted(options, key=lambda item: item.option_id):
        for budget_ms in budgets:
            if budget_ms > option.budget_ms:
                continue
            action = PortfolioMetaAction.for_solver_option(
                option,
                probe_budget_ms=budget_ms,
            )
            if action.action_id in action_ids:
                raise ValueError(
                    f"duplicate meta action id: {action.action_id}"
                )
            action_ids.add(action.action_id)
            actions.append(action)
    if len(actions) == 1:
        raise ValueError(
            "no solver action fits the probe budget schedule"
        )
    return tuple(actions)
