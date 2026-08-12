"""Append-only trajectory records for solver orchestration experiments."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any


SOLVER_TRAJECTORY_EVENT_SCHEMA_VERSION = (
    "skycausal.solver-trajectory-event.v1"
)
SOLVER_TRAJECTORY_LOG_SCHEMA_VERSION = (
    "skycausal.solver-trajectory-log.v1"
)


def _nonempty(value: Any, name: str) -> str:
    if value is None or not str(value).strip():
        raise ValueError(f"{name} must not be empty")
    return str(value).strip()


def _finite_float(value: Any, name: str) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be a finite number")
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
        raise ValueError(f"{name} must contain finite JSON data") from exc


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class SolverTrajectoryEvent:
    """One immutable observation or transition in a solver trajectory."""

    experiment_id: str
    cluster_id: str
    alternative_id: str
    stage_id: str
    event_index: int
    timestamp_monotonic_ns: int
    elapsed_wall_ms: float
    remaining_wall_ms: float
    solver_id: str
    solver_version: str
    config_hash: str
    event_type: str
    incumbent: Mapping[str, Any] = field(default_factory=dict)
    progress: Mapping[str, Any] = field(default_factory=dict)
    transition: Mapping[str, Any] = field(default_factory=dict)
    resources: Mapping[str, Any] = field(default_factory=dict)
    audit: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "experiment_id",
            "cluster_id",
            "alternative_id",
            "stage_id",
            "solver_id",
            "solver_version",
            "config_hash",
            "event_type",
        ):
            object.__setattr__(
                self,
                name,
                _nonempty(getattr(self, name), name),
            )
        event_index = int(self.event_index)
        if event_index < 0:
            raise ValueError("event_index must not be negative")
        object.__setattr__(self, "event_index", event_index)
        timestamp = int(self.timestamp_monotonic_ns)
        if timestamp < 0:
            raise ValueError(
                "timestamp_monotonic_ns must not be negative"
            )
        object.__setattr__(
            self,
            "timestamp_monotonic_ns",
            timestamp,
        )
        elapsed = _finite_float(
            self.elapsed_wall_ms,
            "elapsed_wall_ms",
        )
        remaining = _finite_float(
            self.remaining_wall_ms,
            "remaining_wall_ms",
        )
        if elapsed < 0 or remaining < 0:
            raise ValueError(
                "elapsed and remaining wall time must not be negative"
            )
        object.__setattr__(self, "elapsed_wall_ms", elapsed)
        object.__setattr__(self, "remaining_wall_ms", remaining)
        for name in (
            "incumbent",
            "progress",
            "transition",
            "resources",
            "audit",
        ):
            object.__setattr__(
                self,
                name,
                _json_mapping(getattr(self, name), name),
            )

    def unsigned_dict(self) -> dict:
        return {
            "schema_version": SOLVER_TRAJECTORY_EVENT_SCHEMA_VERSION,
            "experiment_id": self.experiment_id,
            "cluster_id": self.cluster_id,
            "alternative_id": self.alternative_id,
            "stage_id": self.stage_id,
            "event_index": self.event_index,
            "timestamp_monotonic_ns": self.timestamp_monotonic_ns,
            "elapsed_wall_ms": self.elapsed_wall_ms,
            "remaining_wall_ms": self.remaining_wall_ms,
            "solver_id": self.solver_id,
            "solver_version": self.solver_version,
            "config_hash": self.config_hash,
            "event_type": self.event_type,
            "incumbent": deepcopy(dict(self.incumbent)),
            "progress": deepcopy(dict(self.progress)),
            "transition": deepcopy(dict(self.transition)),
            "resources": deepcopy(dict(self.resources)),
            "audit": deepcopy(dict(self.audit)),
        }

    @property
    def event_hash(self) -> str:
        return _canonical_hash(self.unsigned_dict())

    def to_dict(self) -> dict:
        return {
            **self.unsigned_dict(),
            "event_hash": self.event_hash,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]):
        record = _json_mapping(value, "solver trajectory event")
        if record.pop("schema_version", None) != (
            SOLVER_TRAJECTORY_EVENT_SCHEMA_VERSION
        ):
            raise ValueError("unsupported solver trajectory event schema")
        expected_hash = _nonempty(
            record.pop("event_hash", None),
            "event_hash",
        )
        event = cls(**record)
        if event.event_hash != expected_hash:
            raise ValueError("solver trajectory event hash mismatch")
        return event


class SolverTrajectoryLog:
    """Validate append-only ordering for one experiment alternative."""

    def __init__(self):
        self._events: list[SolverTrajectoryEvent] = []

    @property
    def events(self) -> tuple[SolverTrajectoryEvent, ...]:
        return tuple(self._events)

    def append(self, event: SolverTrajectoryEvent) -> None:
        if not isinstance(event, SolverTrajectoryEvent):
            raise TypeError(
                "trajectory log accepts SolverTrajectoryEvent only"
            )
        if not self._events:
            if event.event_index != 0:
                raise ValueError(
                    "first trajectory event_index must be zero"
                )
            self._events.append(event)
            return

        previous = self._events[-1]
        identity_fields = (
            "experiment_id",
            "cluster_id",
            "alternative_id",
        )
        for name in identity_fields:
            if getattr(previous, name) != getattr(event, name):
                raise ValueError(
                    f"trajectory {name} changed within one log"
                )
        if event.event_index != previous.event_index + 1:
            raise ValueError(
                "trajectory event_index must increase by one"
            )
        if (
            event.timestamp_monotonic_ns
            < previous.timestamp_monotonic_ns
        ):
            raise ValueError(
                "trajectory timestamp must not move backwards"
            )
        if event.elapsed_wall_ms < previous.elapsed_wall_ms:
            raise ValueError(
                "trajectory elapsed_wall_ms must not decrease"
            )
        if event.remaining_wall_ms > previous.remaining_wall_ms:
            raise ValueError(
                "trajectory remaining_wall_ms must not increase"
            )
        self._events.append(event)

    def to_dict(self) -> dict:
        events = [event.to_dict() for event in self._events]
        payload = {
            "schema_version": SOLVER_TRAJECTORY_LOG_SCHEMA_VERSION,
            "events": events,
            "event_count": len(events),
        }
        return {**payload, "log_hash": _canonical_hash(payload)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]):
        record = _json_mapping(value, "solver trajectory log")
        if record.pop("schema_version", None) != (
            SOLVER_TRAJECTORY_LOG_SCHEMA_VERSION
        ):
            raise ValueError("unsupported solver trajectory log schema")
        expected_hash = _nonempty(
            record.pop("log_hash", None),
            "log_hash",
        )
        events = record.pop("events", ())
        expected_count = int(record.pop("event_count", -1))
        if record:
            raise ValueError(
                "solver trajectory log contains unknown fields"
            )
        log = cls()
        for event_record in events:
            log.append(SolverTrajectoryEvent.from_dict(event_record))
        if len(log.events) != expected_count:
            raise ValueError("solver trajectory event_count mismatch")
        if log.to_dict()["log_hash"] != expected_hash:
            raise ValueError("solver trajectory log hash mismatch")
        return log
