"""Frozen oracle-labelled dataset for search-opportunity calibration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import math
import re
from typing import Any

from experiment.skycausal.monitoring.feature_schema import StateFeatureVector
from experiment.skycausal.solver_recipe import canonical_hash


TRIGGER_RECORD_SCHEMA_VERSION = "skycausal.search-trigger-record.v1"
TRIGGER_DATASET_SCHEMA_VERSION = "skycausal.search-trigger-dataset.v1"
_DIGEST = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class SearchTriggerRecord:
    context_id: str
    snapshot_id: str
    snapshot_hash: str
    tape_id: str
    tape_hash: str
    step: int
    state_category: str
    active_recipe_id: str
    active_recipe_hash: str
    active_runtime_hash: str
    window_size: int
    feature_vector: StateFeatureVector
    keep_terminal_outcome: float | None
    keep_status: str
    oracle_best_outcome: float | None
    oracle_status: str
    oracle_best_action: str | None
    oracle_gain: float | None
    search_cost: Mapping[str, float]
    oracle_switch_count: int
    fallback_used: bool
    failure_reason: str | None = None
    schema_version: str = TRIGGER_RECORD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TRIGGER_RECORD_SCHEMA_VERSION:
            raise ValueError("unsupported trigger record schema")
        for name in (
            "snapshot_hash",
            "tape_hash",
            "active_recipe_hash",
            "active_runtime_hash",
        ):
            if not _DIGEST.fullmatch(str(getattr(self, name))):
                raise ValueError(f"{name} must be a lowercase SHA256 digest")
        step = int(self.step)
        window = int(self.window_size)
        if step < 0 or window <= 0:
            raise ValueError("record step/window_size is invalid")
        object.__setattr__(self, "step", step)
        object.__setattr__(self, "window_size", window)
        if self.feature_vector.step != step:
            raise ValueError("feature vector step does not match record")
        if self.feature_vector.window_size != window:
            raise ValueError("feature window does not match record")
        for name in (
            "keep_terminal_outcome",
            "oracle_best_outcome",
            "oracle_gain",
        ):
            value = getattr(self, name)
            if value is not None:
                numeric = float(value)
                if not math.isfinite(numeric):
                    raise ValueError(f"{name} must be finite")
                object.__setattr__(self, name, numeric)
        if (
            self.keep_terminal_outcome is not None
            and self.oracle_best_outcome is not None
        ):
            expected = (
                self.keep_terminal_outcome - self.oracle_best_outcome
            )
            if self.oracle_gain is None or not math.isclose(
                self.oracle_gain,
                expected,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError("oracle_gain does not match paired outcomes")
        elif self.oracle_gain is not None:
            raise ValueError(
                "oracle_gain requires KEEP and oracle terminal outcomes"
            )
        costs = {
            str(key): float(value)
            for key, value in sorted(self.search_cost.items())
        }
        if any(value < 0 or not math.isfinite(value) for value in costs.values()):
            raise ValueError("search_cost values must be finite and non-negative")
        object.__setattr__(self, "search_cost", costs)
        switches = int(self.oracle_switch_count)
        if switches < 0:
            raise ValueError("oracle_switch_count must not be negative")
        object.__setattr__(self, "oracle_switch_count", switches)

    @property
    def record_id(self) -> str:
        return canonical_hash(
            {
                "context_id": self.context_id,
                "snapshot_hash": self.snapshot_hash,
                "tape_hash": self.tape_hash,
                "step": self.step,
                "active_recipe_hash": self.active_recipe_hash,
                "active_runtime_hash": self.active_runtime_hash,
                "window_size": self.window_size,
            }
        )

    def search_worthwhile(self, delta: float = 0.0) -> bool | None:
        if self.oracle_gain is None:
            return None
        return self.oracle_gain > float(delta)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "record_id": self.record_id,
            "context_id": self.context_id,
            "snapshot_id": self.snapshot_id,
            "snapshot_hash": self.snapshot_hash,
            "tape_id": self.tape_id,
            "tape_hash": self.tape_hash,
            "step": self.step,
            "state_category": self.state_category,
            "active_recipe_id": self.active_recipe_id,
            "active_recipe_hash": self.active_recipe_hash,
            "active_runtime_hash": self.active_runtime_hash,
            "window_size": self.window_size,
            "feature_vector": self.feature_vector.to_dict(),
            "keep_terminal_outcome": self.keep_terminal_outcome,
            "keep_status": self.keep_status,
            "oracle_best_outcome": self.oracle_best_outcome,
            "oracle_status": self.oracle_status,
            "oracle_best_action": self.oracle_best_action,
            "oracle_gain": self.oracle_gain,
            "search_cost": dict(self.search_cost),
            "oracle_switch_count": self.oracle_switch_count,
            "fallback_used": self.fallback_used,
            "failure_reason": self.failure_reason,
        }

    def deterministic_payload(self) -> dict[str, Any]:
        """Return label semantics without wall-clock cost telemetry."""
        payload = self.to_dict()
        payload["search_cost"] = {
            key: value
            for key, value in self.search_cost.items()
            if not key.endswith("_runtime_ms")
            and key not in {"runtime_ms", "wall_clock_ms"}
        }
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SearchTriggerRecord":
        record = cls(
            schema_version=str(payload.get("schema_version", "")),
            context_id=str(payload["context_id"]),
            snapshot_id=str(payload["snapshot_id"]),
            snapshot_hash=str(payload["snapshot_hash"]),
            tape_id=str(payload["tape_id"]),
            tape_hash=str(payload["tape_hash"]),
            step=int(payload["step"]),
            state_category=str(payload["state_category"]),
            active_recipe_id=str(payload["active_recipe_id"]),
            active_recipe_hash=str(payload["active_recipe_hash"]),
            active_runtime_hash=str(payload["active_runtime_hash"]),
            window_size=int(payload["window_size"]),
            feature_vector=StateFeatureVector.from_dict(
                payload["feature_vector"]
            ),
            keep_terminal_outcome=payload.get("keep_terminal_outcome"),
            keep_status=str(payload["keep_status"]),
            oracle_best_outcome=payload.get("oracle_best_outcome"),
            oracle_status=str(payload["oracle_status"]),
            oracle_best_action=payload.get("oracle_best_action"),
            oracle_gain=payload.get("oracle_gain"),
            search_cost=payload.get("search_cost") or {},
            oracle_switch_count=int(
                payload.get("oracle_switch_count", 0)
            ),
            fallback_used=bool(payload.get("fallback_used", False)),
            failure_reason=payload.get("failure_reason"),
        )
        if payload.get("record_id") not in {None, record.record_id}:
            raise ValueError("trigger record identity hash mismatch")
        return record


@dataclass(frozen=True)
class SearchTriggerDataset:
    records: tuple[SearchTriggerRecord, ...]
    metadata: Mapping[str, Any]
    schema_version: str = TRIGGER_DATASET_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TRIGGER_DATASET_SCHEMA_VERSION:
            raise ValueError("unsupported trigger dataset schema")
        records = tuple(self.records)
        if not records:
            raise ValueError("trigger dataset must not be empty")
        record_ids = [record.record_id for record in records]
        if len(record_ids) != len(set(record_ids)):
            raise ValueError("trigger dataset contains duplicate identities")
        ordered = tuple(
            sorted(
                records,
                key=lambda item: (
                    item.context_id,
                    item.tape_id,
                    item.step,
                    item.active_recipe_id,
                ),
            )
        )
        object.__setattr__(self, "records", ordered)
        metadata = deepcopy(dict(self.metadata))
        expected = metadata.get("expected_record_count")
        if expected is not None and int(expected) != len(ordered):
            raise ValueError("trigger dataset record count mismatch")
        object.__setattr__(self, "metadata", metadata)

    @property
    def dataset_hash(self) -> str:
        return canonical_hash(
            {
                "schema_version": self.schema_version,
                "records": [
                    record.deterministic_payload()
                    for record in self.records
                ],
                "metadata": self.metadata,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dataset_hash": self.dataset_hash,
            "records": [record.to_dict() for record in self.records],
            "metadata": deepcopy(dict(self.metadata)),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SearchTriggerDataset":
        dataset = cls(
            schema_version=str(payload.get("schema_version", "")),
            records=tuple(
                SearchTriggerRecord.from_dict(item)
                for item in payload.get("records") or ()
            ),
            metadata=payload.get("metadata") or {},
        )
        if payload.get("dataset_hash") != dataset.dataset_hash:
            raise ValueError("trigger dataset hash mismatch")
        return dataset


def dataset_label_counts(
    records: Sequence[SearchTriggerRecord],
    *,
    delta: float,
) -> dict[str, int]:
    labels = [record.search_worthwhile(delta) for record in records]
    return {
        "positive": sum(label is True for label in labels),
        "negative": sum(label is False for label in labels),
        "unavailable": sum(label is None for label in labels),
    }
