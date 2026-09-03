"""Unified control-plane contracts for legacy SkyEngine solvers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from time import perf_counter
from typing import Any, Protocol, runtime_checkable

import requests


SOLVER_ADAPTER_STATE_SCHEMA_VERSION = "skycausal.solver-adapter-state.v1"


class SolverDomain(str, Enum):
    FJSP = "FJSP"
    ASSIGNER = "ASSIGNER"
    MAPF = "MAPF"


class SolverStatus(str, Enum):
    SUCCESS = "SUCCESS"
    INFEASIBLE = "INFEASIBLE"
    TIMEOUT = "TIMEOUT"
    UNSUPPORTED = "UNSUPPORTED"
    ERROR = "ERROR"
    NO_PATH = "NO_PATH"
    NO_ASSIGNMENT = "NO_ASSIGNMENT"
    INVALID_INPUT = "INVALID_INPUT"


@dataclass(frozen=True)
class SolverCapability:
    """Control-plane facts used for solver admission and filtering."""

    domain: SolverDomain
    online: bool
    deterministic: bool
    supports_dynamic_failure: bool
    supports_warm_start: bool
    supports_time_budget: bool
    stateful: bool
    snapshot_compatible: bool
    incremental: bool
    supports_replan: bool = False
    mutates_observation: bool = False
    uses_global_rng: bool = False
    fallback_solver: str | None = None

    def supports(self, requirements: Mapping[str, Any]) -> bool:
        for name, expected in requirements.items():
            if not hasattr(self, name):
                raise ValueError(f"unknown solver capability: {name}")
            actual = getattr(self, name)
            if isinstance(actual, Enum):
                actual = actual.value
            if isinstance(expected, Enum):
                expected = expected.value
            if actual != expected:
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain.value,
            "online": self.online,
            "deterministic": self.deterministic,
            "supports_dynamic_failure": self.supports_dynamic_failure,
            "supports_warm_start": self.supports_warm_start,
            "supports_time_budget": self.supports_time_budget,
            "stateful": self.stateful,
            "snapshot_compatible": self.snapshot_compatible,
            "incremental": self.incremental,
            "supports_replan": self.supports_replan,
            "mutates_observation": self.mutates_observation,
            "uses_global_rng": self.uses_global_rng,
            "fallback_solver": self.fallback_solver,
        }


@dataclass(frozen=True)
class SolverBudget:
    time_limit_ms: int | None = None
    max_iterations: int | None = None
    node_limit: int | None = None

    def __post_init__(self) -> None:
        for name in ("time_limit_ms", "max_iterations", "node_limit"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or int(value) <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, int(value))

    @classmethod
    def normalize(
        cls,
        value: "SolverBudget | Mapping[str, Any] | int | None",
    ) -> "SolverBudget | None":
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return cls(time_limit_ms=value)
        if isinstance(value, Mapping):
            return cls(
                time_limit_ms=value.get("time_limit_ms"),
                max_iterations=value.get("max_iterations"),
                node_limit=value.get("node_limit"),
            )
        raise TypeError("budget must be SolverBudget, mapping, integer, or None")

    def to_dict(self) -> dict[str, int | None]:
        return {
            "time_limit_ms": self.time_limit_ms,
            "max_iterations": self.max_iterations,
            "node_limit": self.node_limit,
        }


@dataclass
class SolverResult:
    status: SolverStatus
    decision: Any | None
    feasible: bool
    runtime_ms: float | None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    fallback_used: bool = False

    @property
    def succeeded(self) -> bool:
        return self.status is SolverStatus.SUCCESS


class ExpectedSolverFailure(RuntimeError):
    """Expected algorithm or infrastructure failure, not a programming bug."""

    def __init__(
        self,
        status: SolverStatus,
        message: str,
        *,
        decision: Any | None = None,
        feasible: bool = False,
        diagnostics: Mapping[str, Any] | None = None,
        fallback_used: bool = False,
    ):
        super().__init__(message)
        self.status = SolverStatus(status)
        self.decision = decision
        self.feasible = bool(feasible)
        self.diagnostics = dict(diagnostics or {})
        self.fallback_used = bool(fallback_used)


@runtime_checkable
class BaseSolverLifecycle(Protocol):
    def solve(
        self,
        observation: Any,
        *,
        constraints: Mapping[str, Any] | None = None,
        budget: SolverBudget | Mapping[str, Any] | int | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        ...

    def reset(self, context: Any | None = None) -> None:
        ...

    def export_state(self) -> dict[str, Any]:
        ...

    def import_state(self, state: Mapping[str, Any]) -> None:
        ...

    def capability(self) -> SolverCapability:
        ...


def _empty_decision(domain: SolverDomain) -> Any:
    if domain is SolverDomain.FJSP:
        return {"machine_actions": [], "transfer_requests": []}
    if domain is SolverDomain.ASSIGNER:
        return {"assignments": {}, "pending_transfers": []}
    return []


class LegacySolverAdapter:
    """Expose one existing ``plan`` solver through the Phase 2 lifecycle."""

    def __init__(
        self,
        *,
        solver_id: str,
        solver: Any,
        capability: SolverCapability,
        factory: Callable[..., Any],
        init_kwargs: Mapping[str, Any] | None = None,
    ):
        self.solver_id = str(solver_id)
        self.solver = solver
        self._capability = capability
        self._factory = factory
        self._init_kwargs = deepcopy(dict(init_kwargs or {}))

    def capability(self) -> SolverCapability:
        return self._capability

    def reset(self, context: Any | None = None) -> None:
        self.solver = self._factory(**deepcopy(self._init_kwargs))
        if context is not None and hasattr(self.solver, "set_context"):
            self.solver.set_context(context)

    @staticmethod
    def _component_state(component: Any) -> dict[str, Any]:
        get_state = getattr(component, "get_state", None)
        if callable(get_state):
            return deepcopy(get_state())
        return {"attributes": deepcopy(vars(component))}

    @staticmethod
    def _restore_component(
        component: Any,
        state: Mapping[str, Any],
    ) -> None:
        set_state = getattr(component, "set_state", None)
        if callable(set_state):
            set_state(deepcopy(dict(state)))
            return
        attributes = state.get("attributes")
        if not isinstance(attributes, Mapping):
            raise ValueError("legacy solver state lacks attributes")
        vars(component).clear()
        vars(component).update(deepcopy(dict(attributes)))

    def export_state(self) -> dict[str, Any]:
        return {
            "schema_version": SOLVER_ADAPTER_STATE_SCHEMA_VERSION,
            "solver_id": self.solver_id,
            "solver_state": self._component_state(self.solver),
        }

    def import_state(self, state: Mapping[str, Any]) -> None:
        if state.get("schema_version") != SOLVER_ADAPTER_STATE_SCHEMA_VERSION:
            raise ValueError(
                "unsupported solver adapter state schema: "
                f"{state.get('schema_version')!r}"
            )
        if state.get("solver_id") != self.solver_id:
            raise ValueError(
                f"solver state belongs to {state.get('solver_id')!r}, "
                f"not {self.solver_id!r}"
            )
        solver_state = state.get("solver_state")
        if not isinstance(solver_state, Mapping):
            raise ValueError("solver_state must be a mapping")
        self._restore_component(self.solver, solver_state)

    def clone(self) -> "LegacySolverAdapter":
        cloned = type(self)(
            solver_id=self.solver_id,
            solver=self._factory(**deepcopy(self._init_kwargs)),
            capability=self._capability,
            factory=self._factory,
            init_kwargs=self._init_kwargs,
        )
        cloned.import_state(self.export_state())
        return cloned

    def _preflight(
        self,
        observation: Any,
        constraints: Mapping[str, Any],
    ) -> SolverResult | None:
        capability = self._capability
        if (
            constraints.get("dynamic_failure")
            and not capability.supports_dynamic_failure
        ):
            return SolverResult(
                status=SolverStatus.UNSUPPORTED,
                decision=None,
                feasible=False,
                runtime_ms=0.0,
                diagnostics={
                    "solver_id": self.solver_id,
                    "reason": "dynamic_failure is unsupported",
                },
            )

        if capability.domain is SolverDomain.FJSP:
            if not isinstance(observation, Mapping):
                return self._invalid_input("FJSP observation must be a mapping")
            jobs = list(observation.get("jobs") or [])
            machines = list(observation.get("machines") or [])
            if not jobs:
                return self._success_empty()
            if not machines:
                return SolverResult(
                    status=SolverStatus.INFEASIBLE,
                    decision=None,
                    feasible=False,
                    runtime_ms=0.0,
                    diagnostics={
                        "solver_id": self.solver_id,
                        "reason": "jobs exist but no machines are available",
                    },
                )
            if all(
                str(getattr(machine, "status", "OK")).upper() != "OK"
                for machine in machines
            ):
                return SolverResult(
                    status=SolverStatus.INFEASIBLE,
                    decision=None,
                    feasible=False,
                    runtime_ms=0.0,
                    diagnostics={
                        "solver_id": self.solver_id,
                        "reason": "no operational machine is available",
                    },
                )

        if capability.domain is SolverDomain.ASSIGNER:
            if not isinstance(observation, Mapping):
                return self._invalid_input(
                    "Assigner observation must be a mapping"
                )
            transfers = list(observation.get("pending_transfers") or [])
            agents = list(observation.get("agents") or [])
            if not transfers:
                return self._success_empty()
            if not agents:
                return SolverResult(
                    status=SolverStatus.NO_ASSIGNMENT,
                    decision={
                        "assignments": {},
                        "pending_transfers": transfers,
                    },
                    feasible=False,
                    runtime_ms=0.0,
                    diagnostics={
                        "solver_id": self.solver_id,
                        "reason": "pending transfers exist but no AGVs exist",
                    },
                )
            if all(
                str(getattr(agent, "status", "OK")).upper() != "OK"
                for agent in agents
            ):
                return SolverResult(
                    status=SolverStatus.NO_ASSIGNMENT,
                    decision={
                        "assignments": {
                            getattr(agent, "id", index): None
                            for index, agent in enumerate(agents)
                        },
                        "pending_transfers": transfers,
                    },
                    feasible=False,
                    runtime_ms=0.0,
                    diagnostics={
                        "solver_id": self.solver_id,
                        "reason": "no operational AGV is available",
                    },
                )

        if capability.domain is SolverDomain.MAPF:
            if observation is None:
                return self._invalid_input("MAPF observation must not be None")
            if isinstance(observation, (list, tuple)) and not observation:
                return self._success_empty()
        return None

    def _invalid_input(self, reason: str) -> SolverResult:
        return SolverResult(
            status=SolverStatus.INVALID_INPUT,
            decision=None,
            feasible=False,
            runtime_ms=0.0,
            diagnostics={"solver_id": self.solver_id, "reason": reason},
        )

    def _success_empty(self) -> SolverResult:
        return SolverResult(
            status=SolverStatus.SUCCESS,
            decision=_empty_decision(self._capability.domain),
            feasible=True,
            runtime_ms=0.0,
            diagnostics={"solver_id": self.solver_id, "empty_problem": True},
        )

    @staticmethod
    def _diagnostics(component: Any) -> dict[str, Any]:
        diagnostics: dict[str, Any] = {}
        for method_name, key in (
            ("get_diagnostics", "solver"),
            ("get_stats", "stats"),
        ):
            method = getattr(component, method_name, None)
            if callable(method):
                value = method()
                if isinstance(value, Mapping):
                    diagnostics[key] = deepcopy(dict(value))
        query_events = getattr(component, "query_events", None)
        if query_events:
            diagnostics["last_query_event"] = deepcopy(query_events[-1])
        return diagnostics

    def _fallback_details(
        self,
        before: Mapping[str, Any],
        after: Mapping[str, Any],
    ) -> tuple[bool, dict[str, Any]]:
        before_solver = before.get("solver", {})
        after_solver = after.get("solver", {})
        changed = {}
        if isinstance(after_solver, Mapping):
            for key, value in after_solver.items():
                if "fallback" not in key:
                    continue
                old = (
                    before_solver.get(key)
                    if isinstance(before_solver, Mapping)
                    else None
                )
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and value > (old or 0)
                ):
                    changed[key] = value
                elif key.endswith("_active") and value:
                    changed[key] = value

        last_event = after.get("last_query_event")
        if isinstance(last_event, Mapping) and last_event.get("fallback_used"):
            changed["last_query_event"] = deepcopy(dict(last_event))

        if self.solver_id in {
            "assigner.hungarian",
            "assigner.coupling_hungarian",
            "assigner.adaptive_coupling",
        }:
            from sky_executor.grid_factory.factory.Component.Assigner.template_assigner import (
                assigner as assigner_module,
            )

            if not assigner_module.HAS_SCIPY:
                changed["dependency_fallback"] = "greedy_match"

        used = bool(changed)
        if used and self._capability.fallback_solver is not None:
            changed.setdefault(
                "fallback_solver",
                self._capability.fallback_solver,
            )
        return used, changed

    def _expected_exception_result(
        self,
        exc: BaseException,
        runtime_ms: float,
    ) -> SolverResult | None:
        if isinstance(exc, ExpectedSolverFailure):
            return SolverResult(
                status=exc.status,
                decision=exc.decision,
                feasible=exc.feasible,
                runtime_ms=runtime_ms,
                diagnostics={
                    "solver_id": self.solver_id,
                    "error": str(exc),
                    **deepcopy(exc.diagnostics),
                },
                fallback_used=exc.fallback_used,
            )
        if (
            self.solver_id == "assigner.nn"
            and isinstance(exc, (ImportError, ModuleNotFoundError))
        ):
            return SolverResult(
                status=SolverStatus.UNSUPPORTED,
                decision=None,
                feasible=False,
                runtime_ms=runtime_ms,
                diagnostics={
                    "solver_id": self.solver_id,
                    "error": f"{type(exc).__name__}: {exc}",
                    "reason": "optional runtime dependency is unavailable",
                },
            )
        if isinstance(exc, requests.Timeout):
            return SolverResult(
                status=SolverStatus.TIMEOUT,
                decision=None,
                feasible=False,
                runtime_ms=runtime_ms,
                diagnostics={
                    "solver_id": self.solver_id,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
        if isinstance(exc, requests.HTTPError):
            response = exc.response
            payload = {}
            if response is not None:
                try:
                    payload = response.json()
                except ValueError:
                    payload = {}
            failure_type = str(payload.get("failure_type", "")).lower()
            if response is not None and response.status_code in {408, 504}:
                status = SolverStatus.TIMEOUT
            elif failure_type in {
                "hard_deadline",
                "solver_cancelled",
                "transport_timeout",
            }:
                status = SolverStatus.TIMEOUT
            elif failure_type in {"no_solution", "invalid_path"}:
                status = (
                    SolverStatus.NO_PATH
                    if self._capability.domain is SolverDomain.MAPF
                    else SolverStatus.INFEASIBLE
                )
            elif response is not None and response.status_code == 400:
                status = SolverStatus.INVALID_INPUT
            else:
                status = SolverStatus.ERROR
            return SolverResult(
                status=status,
                decision=None,
                feasible=False,
                runtime_ms=runtime_ms,
                diagnostics={
                    "solver_id": self.solver_id,
                    "http_status": (
                        response.status_code if response is not None else None
                    ),
                    "failure_type": failure_type or None,
                    "response": deepcopy(payload),
                    "error": str(exc),
                },
            )
        if isinstance(exc, requests.RequestException):
            return SolverResult(
                status=SolverStatus.ERROR,
                decision=None,
                feasible=False,
                runtime_ms=runtime_ms,
                diagnostics={
                    "solver_id": self.solver_id,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )

        if type(exc).__name__ == "OnlineFJSPGatewayError":
            failure_type = str(
                getattr(exc, "failure_type", "solver_error")
            )
            if failure_type in {
                "hard_deadline",
                "solver_cancelled",
                "transport_timeout",
            }:
                status = SolverStatus.TIMEOUT
            elif failure_type in {"no_solution", "infeasible"}:
                status = SolverStatus.INFEASIBLE
            elif failure_type == "invalid_input":
                status = SolverStatus.INVALID_INPUT
            else:
                status = SolverStatus.ERROR
            return SolverResult(
                status=status,
                decision=None,
                feasible=False,
                runtime_ms=runtime_ms,
                diagnostics={
                    "solver_id": self.solver_id,
                    "failure_type": failure_type,
                    "error": str(exc),
                },
            )
        message = str(exc).lower()
        if type(exc).__name__ == "MAPFPlanningError":
            attempts = deepcopy(getattr(exc, "attempts", []))
            failure_types = {
                item.get("failure_type")
                for item in attempts
                if isinstance(item, Mapping)
            }
            timeout_types = {
                "hard_deadline",
                "solver_cancelled",
                "transport_timeout",
                "request_error",
            }
            status = (
                SolverStatus.TIMEOUT
                if failure_types and failure_types.issubset(timeout_types)
                else SolverStatus.NO_PATH
            )
            return SolverResult(
                status=status,
                decision=None,
                feasible=False,
                runtime_ms=runtime_ms,
                diagnostics={
                    "solver_id": self.solver_id,
                    "attempts": attempts,
                    "error": str(exc),
                },
            )
        if isinstance(exc, RuntimeError) and any(
            marker in message
            for marker in (
                "could not find a prioritized plan",
                "no unique waiting cell",
                "no solution found",
                "无可行解",
            )
        ):
            return SolverResult(
                status=(
                    SolverStatus.NO_PATH
                    if self._capability.domain is SolverDomain.MAPF
                    else SolverStatus.INFEASIBLE
                ),
                decision=None,
                feasible=False,
                runtime_ms=runtime_ms,
                diagnostics={
                    "solver_id": self.solver_id,
                    "error": str(exc),
                },
            )
        return None

    def _apply_time_budget(self, budget: SolverBudget) -> bool:
        if budget.time_limit_ms is None:
            return True
        milliseconds = int(budget.time_limit_ms)
        applied = False
        if hasattr(self.solver, "time_limit_ms"):
            self.solver.time_limit_ms = milliseconds
            applied = True
        gateway = getattr(self.solver, "gateway", None)
        if gateway is not None and hasattr(gateway, "budget_ms"):
            gateway.budget_ms = milliseconds
            if isinstance(getattr(gateway, "config", None), dict):
                gateway.config["time_limit_ms"] = milliseconds
                gateway.config["time_limit"] = milliseconds / 1000.0
            applied = True
        if isinstance(getattr(self.solver, "solver_config", None), dict):
            self.solver.solver_config["time_limit_ms"] = milliseconds
            self.solver.solver_config["time_limit"] = (
                milliseconds / 1000.0
            )
        return applied

    def _validate_decision(
        self,
        observation: Any,
        decision: Any,
        runtime_ms: float,
        diagnostics: dict[str, Any],
        fallback_used: bool,
    ) -> SolverResult:
        domain = self._capability.domain
        if decision is None:
            status = (
                SolverStatus.NO_ASSIGNMENT
                if domain is SolverDomain.ASSIGNER
                else (
                    SolverStatus.NO_PATH
                    if domain is SolverDomain.MAPF
                    else SolverStatus.ERROR
                )
            )
            return SolverResult(
                status=status,
                decision=None,
                feasible=False,
                runtime_ms=runtime_ms,
                diagnostics={
                    **diagnostics,
                    "reason": "legacy solver returned None",
                },
                fallback_used=fallback_used,
            )
        if domain in {SolverDomain.FJSP, SolverDomain.ASSIGNER} and not isinstance(
            decision, Mapping
        ):
            raise TypeError(
                f"{self.solver_id} returned {type(decision).__name__}; "
                "expected a mapping"
            )
        if domain is SolverDomain.MAPF:
            if not isinstance(decision, (list, tuple)):
                raise TypeError(
                    f"{self.solver_id} returned {type(decision).__name__}; "
                    "expected an action sequence"
                )
            if observation and not decision:
                return SolverResult(
                    status=SolverStatus.NO_PATH,
                    decision=decision,
                    feasible=False,
                    runtime_ms=runtime_ms,
                    diagnostics={
                        **diagnostics,
                        "reason": "MAPF solver returned no actions",
                    },
                    fallback_used=fallback_used,
                )
            solver_diagnostics = diagnostics.get("solver", {})
            if (
                isinstance(solver_diagnostics, Mapping)
                and solver_diagnostics.get("last_no_path_agents")
            ):
                return SolverResult(
                    status=SolverStatus.NO_PATH,
                    decision=decision,
                    feasible=False,
                    runtime_ms=runtime_ms,
                    diagnostics=diagnostics,
                    fallback_used=fallback_used,
                )

        status = SolverStatus.SUCCESS
        feasible = True
        last_event = diagnostics.get("last_query_event")
        if (
            fallback_used
            and isinstance(last_event, Mapping)
            and last_event.get("fallback_used")
        ):
            failure_types = {
                item.get("failure_type")
                for item in last_event.get("failure_attempts", [])
                if isinstance(item, Mapping)
            }
            if failure_types & {
                "hard_deadline",
                "solver_cancelled",
                "transport_timeout",
                "request_error",
            }:
                status = SolverStatus.TIMEOUT
        return SolverResult(
            status=status,
            decision=decision,
            feasible=feasible,
            runtime_ms=runtime_ms,
            diagnostics=diagnostics,
            fallback_used=fallback_used,
        )

    def solve(
        self,
        observation: Any,
        *,
        constraints: Mapping[str, Any] | None = None,
        budget: SolverBudget | Mapping[str, Any] | int | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        normalized_constraints = dict(constraints or {})
        normalized_budget = SolverBudget.normalize(budget)
        if normalized_budget is not None and not (
            self._capability.supports_time_budget
        ):
            return SolverResult(
                status=SolverStatus.UNSUPPORTED,
                decision=None,
                feasible=False,
                runtime_ms=0.0,
                diagnostics={
                    "solver_id": self.solver_id,
                    "reason": "compute budget is unsupported",
                    "budget": normalized_budget.to_dict(),
                },
            )
        if normalized_budget is not None and (
            normalized_budget.max_iterations is not None
            or normalized_budget.node_limit is not None
        ):
            return SolverResult(
                status=SolverStatus.UNSUPPORTED,
                decision=None,
                feasible=False,
                runtime_ms=0.0,
                diagnostics={
                    "solver_id": self.solver_id,
                    "reason": (
                        "iteration and node budgets are not bound by this "
                        "runtime adapter"
                    ),
                    "budget": normalized_budget.to_dict(),
                },
            )
        preflight = self._preflight(observation, normalized_constraints)
        if preflight is not None:
            return preflight
        if (
            normalized_budget is not None
            and not self._apply_time_budget(normalized_budget)
        ):
            return SolverResult(
                status=SolverStatus.UNSUPPORTED,
                decision=None,
                feasible=False,
                runtime_ms=0.0,
                diagnostics={
                    "solver_id": self.solver_id,
                    "reason": "time budget has no binding in this adapter",
                    "budget": normalized_budget.to_dict(),
                },
            )
        if context is not None and hasattr(self.solver, "set_context"):
            self.solver.set_context(context)

        before = self._diagnostics(self.solver)
        started = perf_counter()
        try:
            decision = self.solver.plan(observation)
        except Exception as exc:
            runtime_ms = (perf_counter() - started) * 1000.0
            result = self._expected_exception_result(exc, runtime_ms)
            if result is not None:
                return result
            raise
        runtime_ms = (perf_counter() - started) * 1000.0
        after = self._diagnostics(self.solver)
        fallback_used, fallback = self._fallback_details(before, after)
        diagnostics = {
            "solver_id": self.solver_id,
            "capability": self._capability.to_dict(),
            **after,
        }
        if normalized_budget is not None:
            diagnostics["budget"] = normalized_budget.to_dict()
        if fallback:
            diagnostics["fallback"] = fallback
        return self._validate_decision(
            observation,
            decision,
            runtime_ms,
            diagnostics,
            fallback_used,
        )
