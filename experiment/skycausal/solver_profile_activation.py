"""Physical activation of registered FJSP and MAPF solver profiles."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from experiment.skycausal.decision_backend import SolverProfile
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    OnlineFJSPGateway,
)


PROFILE_ACTIVATION_SCHEMA_VERSION = "skycausal.solver-profile-activation.v1"

_MAPF_CONFIG_FIELDS = {
    "time_limit_ms",
    "flg_star",
    "forbid_follow",
    "seed",
    "max_init_retries",
    "refine_plan_threshold",
    "refine_time_limit_ms",
    "probe_refinement_rate",
    "probe_time_limit_ms",
    "suboptimality",
    "planning_horizon",
    "execution_window",
    "lg_window",
    "lns_neighbor_size",
    "lns_init_algo",
    "lns_replan_algo",
    "eecbs_sipp",
    "lns_sipp",
    "cbsh2_sipp",
}


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _nonempty(value: Any, name: str) -> str:
    if value is None or not str(value).strip():
        raise ValueError(f"{name} must not be empty")
    return str(value).strip()


def _json_mapping(value: Mapping[str, Any], name: str) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    try:
        return json.loads(
            json.dumps(
                dict(value),
                allow_nan=False,
                sort_keys=True,
            )
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite JSON data") from exc


@dataclass(frozen=True)
class FJSPRuntimeProfile:
    service_url: str
    algorithm: str = "cp_sat"
    config: Mapping[str, Any] = field(default_factory=dict)
    timeout_seconds: float = 600.0
    budget_ms: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "service_url",
            _nonempty(self.service_url, "FJSP service_url").rstrip("/"),
        )
        object.__setattr__(
            self,
            "algorithm",
            _nonempty(self.algorithm, "FJSP algorithm"),
        )
        config = _json_mapping(self.config, "FJSP config")
        if not config:
            raise ValueError("FJSP config must not be empty")
        if float(self.timeout_seconds) <= 0:
            raise ValueError("FJSP timeout_seconds must be positive")
        object.__setattr__(self, "config", config)
        object.__setattr__(
            self,
            "timeout_seconds",
            float(self.timeout_seconds),
        )
        inferred_budget_ms = (
            config.get("time_limit_ms")
            if config.get("time_limit_ms") is not None
            else (
                float(config["time_limit"]) * 1000
                if config.get("time_limit") is not None
                else float(self.timeout_seconds) * 1000
            )
        )
        budget_ms = int(
            inferred_budget_ms
            if self.budget_ms is None
            else self.budget_ms
        )
        if budget_ms <= 0:
            raise ValueError("FJSP budget_ms must be positive")
        object.__setattr__(self, "budget_ms", budget_ms)

    def to_dict(self) -> dict:
        return {
            "service_url": self.service_url,
            "algorithm": self.algorithm,
            "config": deepcopy(dict(self.config)),
            "timeout_seconds": self.timeout_seconds,
            "budget_ms": self.budget_ms,
        }


@dataclass(frozen=True)
class MAPFRuntimeProfile:
    service_url: str
    config: Mapping[str, Any]
    timeout_seconds: float = 6.0
    safe_switch_boundary: str = "no_loaded_transport"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "service_url",
            _nonempty(self.service_url, "MAPF service_url").rstrip("/"),
        )
        config = _json_mapping(self.config, "MAPF config")
        unknown = sorted(set(config) - _MAPF_CONFIG_FIELDS)
        if unknown:
            raise ValueError(
                "unknown MAPF runtime config: " + ", ".join(unknown)
            )
        if not config:
            raise ValueError("MAPF config must not be empty")
        if float(self.timeout_seconds) <= 0:
            raise ValueError("MAPF timeout_seconds must be positive")
        if self.safe_switch_boundary != "no_loaded_transport":
            raise ValueError(
                "safe_switch_boundary must be no_loaded_transport"
            )
        object.__setattr__(self, "config", config)
        object.__setattr__(
            self,
            "timeout_seconds",
            float(self.timeout_seconds),
        )

    def to_dict(self) -> dict:
        return {
            "service_url": self.service_url,
            "config": deepcopy(dict(self.config)),
            "timeout_seconds": self.timeout_seconds,
            "safe_switch_boundary": self.safe_switch_boundary,
        }


def _execution_environment(env):
    current = env
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if any(
            hasattr(current, name)
            for name in ("active_transfers", "agv_current_task")
        ):
            return current
        if hasattr(current, "pogema_env"):
            current = current.pogema_env
            continue
        current = getattr(current, "env", None)
    return env


def _task_is_loaded(task) -> bool:
    if task is None:
        return False
    pickup_time = getattr(task, "pickup_time", -1)
    finish_time = getattr(task, "finish_time", -1)
    return pickup_time is not None and pickup_time >= 0 and (
        finish_time is None or finish_time < 0
    )


def _loaded_transports(env) -> list:
    execution_env = _execution_environment(env)
    tasks = []
    seen = set()
    for collection_name in ("active_transfers", "agv_current_task"):
        collection = getattr(execution_env, collection_name, None) or []
        for task in collection:
            if task is None or id(task) in seen:
                continue
            seen.add(id(task))
            if _task_is_loaded(task):
                tasks.append(task)
    return tasks


def _rolling_route_solver(route_solver):
    stack = [route_solver]
    seen = set()
    matches = []
    while stack:
        solver = stack.pop()
        if solver is None or id(solver) in seen:
            continue
        seen.add(id(solver))
        if all(
            hasattr(solver, attribute)
            for attribute in (
                "service_url",
                "_goal_signature",
                "_remote_init_payload",
                "_remote_steps_consumed",
            )
        ):
            matches.append(solver)
        for child_name in ("primary", "fallback"):
            child = getattr(solver, child_name, None)
            if child is not None:
                stack.append(child)
    if len(matches) != 1:
        raise TypeError(
            "MAPF profile requires exactly one rolling HTTP route solver"
        )
    return matches[0]


class SolverProfileActivator:
    """Resolve profile labels to physical solver endpoints and parameters."""

    def __init__(
        self,
        *,
        fjsp_profiles: Mapping[str, FJSPRuntimeProfile] | None = None,
        mapf_profiles: Mapping[str, MAPFRuntimeProfile] | None = None,
    ):
        self.fjsp_profiles = self._normalize_registry(
            fjsp_profiles or {},
            FJSPRuntimeProfile,
            "FJSP",
        )
        self.mapf_profiles = self._normalize_registry(
            mapf_profiles or {},
            MAPFRuntimeProfile,
            "MAPF",
        )

    @staticmethod
    def _normalize_registry(registry, expected_type, label):
        if not isinstance(registry, Mapping):
            raise ValueError(f"{label} profile registry must be a mapping")
        normalized = {}
        for name, runtime_profile in registry.items():
            normalized_name = _nonempty(name, f"{label} profile name")
            if not isinstance(runtime_profile, expected_type):
                raise TypeError(
                    f"{label} profile {normalized_name!r} must be "
                    f"{expected_type.__name__}"
                )
            normalized[normalized_name] = runtime_profile
        return normalized

    def _resolve(self, profile: SolverProfile):
        fjsp = None
        if profile.fjsp_profile is not None:
            try:
                fjsp = self.fjsp_profiles[profile.fjsp_profile]
            except KeyError as exc:
                raise ValueError(
                    f"unregistered FJSP profile: {profile.fjsp_profile!r}"
                ) from exc
        mapf = None
        if profile.mapf_profile is not None:
            try:
                mapf = self.mapf_profiles[profile.mapf_profile]
            except KeyError as exc:
                raise ValueError(
                    f"unregistered MAPF profile: {profile.mapf_profile!r}"
                ) from exc
        if fjsp is None and mapf is None:
            raise ValueError(
                "solver profile must activate FJSP or MAPF behavior"
            )
        return fjsp, mapf

    @staticmethod
    def _validate_job_solver(job_solver) -> None:
        required = {
            "gateway",
            "service_url",
            "solver_config",
            "algorithm",
            "timeout",
        }
        missing = sorted(
            attribute
            for attribute in required
            if not hasattr(job_solver, attribute)
        )
        if missing:
            raise TypeError(
                "FJSP profile requires replayable HTTP job solver; "
                "missing " + ", ".join(missing)
            )

    @staticmethod
    def _activate_fjsp(job_solver, runtime: FJSPRuntimeProfile) -> dict:
        previous = {
            "service_url": str(job_solver.service_url),
            "algorithm": str(job_solver.algorithm),
            "config": deepcopy(dict(job_solver.solver_config)),
            "timeout_seconds": float(job_solver.timeout),
            "cached_artifact_count": len(
                getattr(job_solver.gateway, "_artifact_cache", {})
            ),
            "budget_ms": int(job_solver.gateway.budget_ms),
            "request_id_prefix": getattr(
                job_solver.gateway,
                "_request_id_prefix",
                None,
            ),
        }
        job_solver.service_url = runtime.service_url
        job_solver.algorithm = runtime.algorithm
        job_solver.solver_config = deepcopy(dict(runtime.config))
        job_solver.timeout = runtime.timeout_seconds
        job_solver.gateway = OnlineFJSPGateway(
            service_url=runtime.service_url,
            config=runtime.config,
            timeout=runtime.timeout_seconds,
            budget_ms=runtime.budget_ms,
            request_id_prefix=previous["request_id_prefix"],
        )
        active = runtime.to_dict()
        return {
            "previous": previous,
            "active": active,
            "active_config_hash": _canonical_hash(active),
            "cache_reset": True,
        }

    @staticmethod
    def _activate_mapf(route_solver, runtime: MAPFRuntimeProfile) -> dict:
        previous_config = {
            field: deepcopy(getattr(route_solver, field))
            for field in _MAPF_CONFIG_FIELDS
            if hasattr(route_solver, field)
        }
        previous = {
            "service_url": str(route_solver.service_url),
            "timeout_seconds": float(route_solver.timeout),
            "config": previous_config,
            "had_remote_plan": (
                route_solver._remote_init_payload is not None
            ),
            "remote_steps_consumed": int(
                route_solver._remote_steps_consumed
            ),
        }
        close_session = getattr(
            route_solver,
            "close_remote_session",
            None,
        )
        session_close = (
            close_session() if callable(close_session) else None
        )
        route_solver.service_url = runtime.service_url
        route_solver.timeout = runtime.timeout_seconds
        for field_name, value in runtime.config.items():
            if not hasattr(route_solver, field_name):
                raise TypeError(
                    f"rolling MAPF solver does not expose {field_name!r}"
                )
            setattr(route_solver, field_name, deepcopy(value))
        if "seed" in runtime.config:
            route_solver._probe_rng = np.random.RandomState(
                int(runtime.config["seed"]) + 991
            )
            route_solver._solver_seed_count = 0
        route_solver._goal_signature = None
        route_solver._expected_positions = None
        route_solver._steps_since_replan = 0
        route_solver._remote_init_payload = None
        route_solver._remote_steps_consumed = 0
        route_solver._remote_consumed_actions = []
        route_solver.start_new_remote_session()
        active = runtime.to_dict()
        return {
            "previous": previous,
            "active": active,
            "active_config_hash": _canonical_hash(active),
            "trajectory_cache_reset": True,
            "previous_session_close": session_close,
        }

    def __call__(self, env, coordinator, profile: SolverProfile) -> dict:
        if not isinstance(profile, SolverProfile):
            raise TypeError("profile must be SolverProfile")
        fjsp_runtime, mapf_runtime = self._resolve(profile)

        job_solver = getattr(coordinator, "job_solver", None)
        route_solver = getattr(coordinator, "route_solver", None)
        rolling_solver = None
        if fjsp_runtime is not None:
            self._validate_job_solver(job_solver)
        if mapf_runtime is not None:
            loaded = _loaded_transports(env)
            if loaded:
                raise RuntimeError(
                    "MAPF profile switch is unsafe during loaded transport"
                )
            rolling_solver = _rolling_route_solver(route_solver)
            missing_fields = sorted(
                field_name
                for field_name in mapf_runtime.config
                if not hasattr(rolling_solver, field_name)
            )
            if missing_fields:
                raise TypeError(
                    "rolling MAPF solver is missing runtime fields: "
                    + ", ".join(missing_fields)
                )

        fjsp_audit = (
            self._activate_fjsp(job_solver, fjsp_runtime)
            if fjsp_runtime is not None
            else None
        )
        mapf_audit = (
            self._activate_mapf(rolling_solver, mapf_runtime)
            if mapf_runtime is not None
            else None
        )
        audit = {
            "schema_version": PROFILE_ACTIVATION_SCHEMA_VERSION,
            "status": "applied",
            "solver_profile": profile.name,
            "fjsp_profile": profile.fjsp_profile,
            "mapf_profile": profile.mapf_profile,
            "fjsp_activation": fjsp_audit,
            "mapf_activation": mapf_audit,
        }
        audit["activation_hash"] = _canonical_hash(audit)
        return audit
