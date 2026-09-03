"""Versioned snapshots and action-independent exogenous replay tapes."""

from __future__ import annotations

import hashlib
import json
import pickle
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Mapping


SNAPSHOT_SCHEMA_VERSION = "skycausal.counterfactual-state.v1"
EXOGENOUS_TAPE_SCHEMA_VERSION = "skycausal.exogenous-tape.v1"

_REQUIRED_SNAPSHOT_FIELDS = {
    "schema_version",
    "env_timeline",
    "pogema_env",
    "exception_injector",
    "metrics_hub",
    "python_random_state",
    "numpy_random_state",
}


class SnapshotValidationError(ValueError):
    """Raised when a snapshot or exogenous tape violates its contract."""


def validate_snapshot(snapshot: Mapping[str, Any]) -> None:
    if not isinstance(snapshot, Mapping):
        raise SnapshotValidationError("snapshot must be a mapping")
    if snapshot.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        raise SnapshotValidationError(
            "unsupported snapshot schema: "
            f"{snapshot.get('schema_version')!r}"
        )
    missing = sorted(_REQUIRED_SNAPSHOT_FIELDS - set(snapshot))
    if missing:
        raise SnapshotValidationError(
            f"snapshot is missing required fields: {missing}"
        )


def snapshot_hash(snapshot: Mapping[str, Any]) -> str:
    """Return the content digest used by freshness and replay audits.

    The snapshot is a Python-native object graph containing NumPy arrays,
    RNG states and shared Operation references. Protocol-4 pickle preserves
    that graph and is already the project's frozen snapshot representation.
    """

    validate_snapshot(snapshot)
    payload = pickle.dumps(snapshot, protocol=4)
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ExogenousTape:
    """Explicit future disturbances and processing-time draws.

    Exception event positions are relative to the restored branch point.
    Processing draws are keyed by operation and machine, so changing solver
    execution order does not consume a different random-number prefix.
    """

    exception_events: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    processing_times: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    strict_processing_times: bool = True
    schema_version: str = EXOGENOUS_TAPE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != EXOGENOUS_TAPE_SCHEMA_VERSION:
            raise SnapshotValidationError(
                "unsupported exogenous tape schema: "
                f"{self.schema_version!r}"
            )
        events = tuple(
            _normalize_exception_event(event)
            for event in self.exception_events
        )
        processing = tuple(
            _normalize_processing_time(item)
            for item in self.processing_times
        )
        keys = [
            (item["job_id"], item["op_id"], item["machine_id"])
            for item in processing
        ]
        if len(keys) != len(set(keys)):
            raise SnapshotValidationError(
                "processing-time tape contains duplicate operation keys"
            )
        object.__setattr__(self, "exception_events", events)
        object.__setattr__(self, "processing_times", processing)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExogenousTape":
        if not isinstance(payload, Mapping):
            raise SnapshotValidationError(
                "exogenous tape payload must be a mapping"
            )
        return cls(
            schema_version=str(
                payload.get(
                    "schema_version",
                    EXOGENOUS_TAPE_SCHEMA_VERSION,
                )
            ),
            exception_events=tuple(
                deepcopy(payload.get("exception_events") or ())
            ),
            processing_times=tuple(
                deepcopy(payload.get("processing_times") or ())
            ),
            strict_processing_times=bool(
                payload.get("strict_processing_times", True)
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "exception_events": deepcopy(list(self.exception_events)),
            "processing_times": deepcopy(list(self.processing_times)),
            "strict_processing_times": self.strict_processing_times,
        }

    @property
    def digest(self) -> str:
        payload = json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        return hashlib.sha256(payload).hexdigest()


def normalize_exogenous_tape(
    tape: ExogenousTape | Mapping[str, Any],
) -> ExogenousTape:
    if isinstance(tape, ExogenousTape):
        return tape
    return ExogenousTape.from_dict(tape)


def apply_exogenous_tape(
    env: Any,
    tape: ExogenousTape | Mapping[str, Any],
) -> ExogenousTape:
    normalized = normalize_exogenous_tape(tape)
    env.exception_injector.set_exogenous_tape(
        normalized.exception_events,
        current_step=int(env.env_timeline),
    )
    env.pogema_env.processing_time_sampler.set_exogenous_tape(
        normalized.processing_times,
        strict=normalized.strict_processing_times,
    )
    return normalized


def _normalize_exception_event(
    event: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(event, Mapping):
        raise SnapshotValidationError(
            "exception tape entries must be mappings"
        )
    normalized = deepcopy(dict(event))
    if "step_offset" not in normalized:
        raise SnapshotValidationError(
            "exception tape entry requires step_offset"
        )
    offset = int(normalized["step_offset"])
    if offset <= 0:
        raise SnapshotValidationError(
            "exception step_offset must be positive"
        )
    event_type = str(normalized.get("type", "")).strip()
    if not event_type:
        raise SnapshotValidationError(
            "exception tape entry requires type"
        )
    normalized["step_offset"] = offset
    normalized["type"] = event_type
    return normalized


def _normalize_processing_time(
    item: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise SnapshotValidationError(
            "processing-time tape entries must be mappings"
        )
    required = {"job_id", "op_id", "machine_id", "value"}
    missing = sorted(required - set(item))
    if missing:
        raise SnapshotValidationError(
            f"processing-time tape entry is missing: {missing}"
        )
    value = float(item["value"])
    if value <= 0:
        raise SnapshotValidationError(
            "processing-time tape value must be positive"
        )
    return {
        "job_id": int(item["job_id"]),
        "op_id": int(item["op_id"]),
        "machine_id": int(item["machine_id"]),
        "value": value,
    }
