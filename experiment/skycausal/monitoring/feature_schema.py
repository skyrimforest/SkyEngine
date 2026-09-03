"""Stable JSON artifacts for online monitoring and trigger features."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any

from experiment.skycausal.solver_recipe import canonical_hash, canonical_json


STATE_OBSERVATION_SCHEMA_VERSION = "skycausal.state-observation.v1"
MONITORING_WINDOW_SCHEMA_VERSION = "skycausal.monitoring-window.v1"
STATE_FEATURE_SCHEMA_VERSION = "skycausal.state-feature-vector.v1"


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _json_value(item)
            for key, item in sorted(
                value.items(),
                key=lambda pair: str(pair[0]),
            )
        }
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("monitoring artifacts require finite floats")
        return float(value)
    raise TypeError(
        "monitoring artifacts must be JSON-compatible; "
        f"got {type(value).__name__}"
    )


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(_json_value(value))


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _thaw(item)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    if isinstance(value, list):
        return [_thaw(item) for item in value]
    return deepcopy(value)


@dataclass(frozen=True)
class RuntimeEvent:
    step: int
    event_type: str
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if int(self.step) < 0:
            raise ValueError("event step must not be negative")
        object.__setattr__(self, "step", int(self.step))
        object.__setattr__(self, "event_type", str(self.event_type))
        object.__setattr__(self, "payload", _freeze_mapping(self.payload))

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "event_type": self.event_type,
            "payload": _thaw(self.payload),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RuntimeEvent":
        return cls(
            step=int(payload["step"]),
            event_type=str(payload["event_type"]),
            payload=payload.get("payload") or {},
        )


@dataclass(frozen=True)
class StateObservation:
    step: int
    machines: tuple[Mapping[str, Any], ...]
    agents: tuple[Mapping[str, Any], ...]
    pending_transfer_count: int
    active_transfer_count: int
    buffered_transfer_count: int
    completed_transfers: tuple[Mapping[str, Any], ...]
    operations_total: int
    operations_completed: int
    jobs_total: int
    jobs_completed: int
    remaining_work: float
    metrics: Mapping[str, Any]
    runtime_counters: Mapping[str, float]
    runtime_availability: Mapping[str, bool]
    events: tuple[RuntimeEvent, ...] = ()
    agent_actions: tuple[int, ...] = ()
    decision_runtime_ms: float = 0.0
    decision_fallback_used: bool = False
    decision_status: str = "UNKNOWN"
    schema_version: str = STATE_OBSERVATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != STATE_OBSERVATION_SCHEMA_VERSION:
            raise ValueError("unsupported state observation schema")
        scalar_ints = (
            "step",
            "pending_transfer_count",
            "active_transfer_count",
            "buffered_transfer_count",
            "operations_total",
            "operations_completed",
            "jobs_total",
            "jobs_completed",
        )
        for name in scalar_ints:
            value = int(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must not be negative")
            object.__setattr__(self, name, value)
        remaining = float(self.remaining_work)
        runtime_ms = float(self.decision_runtime_ms)
        if not math.isfinite(remaining) or remaining < 0:
            raise ValueError("remaining_work must be finite and non-negative")
        if not math.isfinite(runtime_ms) or runtime_ms < 0:
            raise ValueError(
                "decision_runtime_ms must be finite and non-negative"
            )
        object.__setattr__(self, "remaining_work", remaining)
        object.__setattr__(self, "decision_runtime_ms", runtime_ms)
        for name in ("machines", "agents", "completed_transfers"):
            object.__setattr__(
                self,
                name,
                tuple(
                    _freeze_mapping(item)
                    for item in getattr(self, name)
                ),
            )
        object.__setattr__(self, "metrics", _freeze_mapping(self.metrics))
        counters = {
            str(key): float(value)
            for key, value in self.runtime_counters.items()
        }
        if any(not math.isfinite(value) for value in counters.values()):
            raise ValueError("runtime counters must be finite")
        object.__setattr__(
            self,
            "runtime_counters",
            MappingProxyType(dict(sorted(counters.items()))),
        )
        object.__setattr__(
            self,
            "runtime_availability",
            MappingProxyType(
                {
                    str(key): bool(value)
                    for key, value in sorted(
                        self.runtime_availability.items()
                    )
                }
            ),
        )
        object.__setattr__(
            self,
            "events",
            tuple(
                event
                if isinstance(event, RuntimeEvent)
                else RuntimeEvent.from_dict(event)
                for event in self.events
            ),
        )
        object.__setattr__(
            self,
            "agent_actions",
            tuple(int(action) for action in self.agent_actions),
        )
        object.__setattr__(
            self,
            "decision_fallback_used",
            bool(self.decision_fallback_used),
        )
        object.__setattr__(
            self,
            "decision_status",
            str(self.decision_status),
        )
        canonical_json(self.to_dict())

    @property
    def digest(self) -> str:
        return canonical_hash(self.deterministic_payload())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "step": self.step,
            "machines": [_thaw(item) for item in self.machines],
            "agents": [_thaw(item) for item in self.agents],
            "pending_transfer_count": self.pending_transfer_count,
            "active_transfer_count": self.active_transfer_count,
            "buffered_transfer_count": self.buffered_transfer_count,
            "completed_transfers": [
                _thaw(item) for item in self.completed_transfers
            ],
            "operations_total": self.operations_total,
            "operations_completed": self.operations_completed,
            "jobs_total": self.jobs_total,
            "jobs_completed": self.jobs_completed,
            "remaining_work": self.remaining_work,
            "metrics": _thaw(self.metrics),
            "runtime_counters": dict(self.runtime_counters),
            "runtime_availability": dict(self.runtime_availability),
            "events": [event.to_dict() for event in self.events],
            "agent_actions": list(self.agent_actions),
            "decision_runtime_ms": self.decision_runtime_ms,
            "decision_fallback_used": self.decision_fallback_used,
            "decision_status": self.decision_status,
        }

    def deterministic_payload(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload.pop("decision_runtime_ms", None)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StateObservation":
        return cls(
            schema_version=str(payload.get("schema_version", "")),
            step=int(payload["step"]),
            machines=tuple(payload.get("machines") or ()),
            agents=tuple(payload.get("agents") or ()),
            pending_transfer_count=int(
                payload.get("pending_transfer_count", 0)
            ),
            active_transfer_count=int(
                payload.get("active_transfer_count", 0)
            ),
            buffered_transfer_count=int(
                payload.get("buffered_transfer_count", 0)
            ),
            completed_transfers=tuple(
                payload.get("completed_transfers") or ()
            ),
            operations_total=int(payload.get("operations_total", 0)),
            operations_completed=int(
                payload.get("operations_completed", 0)
            ),
            jobs_total=int(payload.get("jobs_total", 0)),
            jobs_completed=int(payload.get("jobs_completed", 0)),
            remaining_work=float(payload.get("remaining_work", 0.0)),
            metrics=payload.get("metrics") or {},
            runtime_counters=payload.get("runtime_counters") or {},
            runtime_availability=(
                payload.get("runtime_availability") or {}
            ),
            events=tuple(
                RuntimeEvent.from_dict(item)
                for item in payload.get("events") or ()
            ),
            agent_actions=tuple(payload.get("agent_actions") or ()),
            decision_runtime_ms=float(
                payload.get("decision_runtime_ms", 0.0)
            ),
            decision_fallback_used=bool(
                payload.get("decision_fallback_used", False)
            ),
            decision_status=str(
                payload.get("decision_status", "UNKNOWN")
            ),
        )


@dataclass(frozen=True)
class MonitoringWindow:
    start_step: int
    end_step: int
    samples: tuple[StateObservation, ...]
    events: tuple[RuntimeEvent, ...] = ()
    previous_samples: tuple[StateObservation, ...] = ()
    schema_version: str = MONITORING_WINDOW_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MONITORING_WINDOW_SCHEMA_VERSION:
            raise ValueError("unsupported monitoring window schema")
        start = int(self.start_step)
        end = int(self.end_step)
        if start < 0 or end < start:
            raise ValueError("invalid monitoring window bounds")
        object.__setattr__(self, "start_step", start)
        object.__setattr__(self, "end_step", end)
        for name in ("samples", "previous_samples"):
            samples = tuple(
                item
                if isinstance(item, StateObservation)
                else StateObservation.from_dict(item)
                for item in getattr(self, name)
            )
            if any(
                left.step >= right.step
                for left, right in zip(samples, samples[1:])
            ):
                raise ValueError(f"{name} must be strictly step ordered")
            object.__setattr__(self, name, samples)
        events = tuple(
            item
            if isinstance(item, RuntimeEvent)
            else RuntimeEvent.from_dict(item)
            for item in self.events
        )
        object.__setattr__(self, "events", events)
        if self.samples:
            if self.samples[0].step < start or self.samples[-1].step > end:
                raise ValueError("current samples are outside window bounds")
        canonical_json(self.to_dict())

    @property
    def window_size(self) -> int:
        return self.end_step - self.start_step

    @property
    def digest(self) -> str:
        return canonical_hash(self.deterministic_payload())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "start_step": self.start_step,
            "end_step": self.end_step,
            "samples": [sample.to_dict() for sample in self.samples],
            "events": [event.to_dict() for event in self.events],
            "previous_samples": [
                sample.to_dict() for sample in self.previous_samples
            ],
        }

    def deterministic_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "start_step": self.start_step,
            "end_step": self.end_step,
            "samples": [
                sample.deterministic_payload() for sample in self.samples
            ],
            "events": [event.to_dict() for event in self.events],
            "previous_samples": [
                sample.deterministic_payload()
                for sample in self.previous_samples
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MonitoringWindow":
        return cls(
            schema_version=str(payload.get("schema_version", "")),
            start_step=int(payload["start_step"]),
            end_step=int(payload["end_step"]),
            samples=tuple(
                StateObservation.from_dict(item)
                for item in payload.get("samples") or ()
            ),
            events=tuple(
                RuntimeEvent.from_dict(item)
                for item in payload.get("events") or ()
            ),
            previous_samples=tuple(
                StateObservation.from_dict(item)
                for item in payload.get("previous_samples") or ()
            ),
        )


@dataclass(frozen=True)
class StateFeatureVector:
    step: int
    window_size: int
    production: Mapping[str, float]
    transport: Mapping[str, float]
    traffic: Mapping[str, float]
    solver: Mapping[str, float]
    progress: Mapping[str, float]
    availability: Mapping[str, bool]
    schema_version: str = STATE_FEATURE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != STATE_FEATURE_SCHEMA_VERSION:
            raise ValueError("unsupported state feature schema")
        step = int(self.step)
        window_size = int(self.window_size)
        if step < 0 or window_size <= 0:
            raise ValueError("feature step/window_size is invalid")
        object.__setattr__(self, "step", step)
        object.__setattr__(self, "window_size", window_size)
        for name in (
            "production",
            "transport",
            "traffic",
            "solver",
            "progress",
        ):
            values = {
                str(key): float(value)
                for key, value in getattr(self, name).items()
            }
            if any(not math.isfinite(value) for value in values.values()):
                raise ValueError(f"{name} features must be finite")
            object.__setattr__(
                self,
                name,
                MappingProxyType(dict(sorted(values.items()))),
            )
        object.__setattr__(
            self,
            "availability",
            MappingProxyType(
                {
                    str(key): bool(value)
                    for key, value in sorted(self.availability.items())
                }
            ),
        )
        canonical_json(self.to_dict())

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_dict())

    def value(self, family: str, name: str, default: float = 0.0) -> float:
        values = getattr(self, family)
        return float(values.get(name, default))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "step": self.step,
            "window_size": self.window_size,
            "production": dict(self.production),
            "transport": dict(self.transport),
            "traffic": dict(self.traffic),
            "solver": dict(self.solver),
            "progress": dict(self.progress),
            "availability": dict(self.availability),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StateFeatureVector":
        return cls(
            schema_version=str(payload.get("schema_version", "")),
            step=int(payload["step"]),
            window_size=int(payload["window_size"]),
            production=payload.get("production") or {},
            transport=payload.get("transport") or {},
            traffic=payload.get("traffic") or {},
            solver=payload.get("solver") or {},
            progress=payload.get("progress") or {},
            availability=payload.get("availability") or {},
        )


def ensure_strict_steps(samples: Sequence[StateObservation]) -> None:
    if any(
        left.step >= right.step
        for left, right in zip(samples, samples[1:])
    ):
        raise ValueError("state observations must be strictly step ordered")
