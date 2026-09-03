"""Frozen records for Phase 4 short-horizon value calibration."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from experiment.skycausal.solver_recipe import canonical_hash


CALIBRATION_RECORD_SCHEMA_VERSION = (
    "skycausal.counterfactual-calibration-record.v1"
)
CALIBRATION_DATASET_SCHEMA_VERSION = (
    "skycausal.counterfactual-calibration-dataset.v1"
)


@dataclass(frozen=True)
class CalibrationRecord:
    context_id: str
    snapshot_hash: str
    tape_id: str
    tape_hash: str
    state_category: str
    recipe_id: str
    recipe_hash: str
    horizon: int | None
    score: float | None
    rollout_status: str
    terminal_makespan: float | None
    terminal_status: str
    failure_reason: str | None
    fallback_used: bool
    solver_runtime_ms: float
    rollout_runtime_ms: float

    @property
    def is_terminal_label(self) -> bool:
        return self.horizon is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CALIBRATION_RECORD_SCHEMA_VERSION,
            "context_id": self.context_id,
            "snapshot_hash": self.snapshot_hash,
            "tape_id": self.tape_id,
            "tape_hash": self.tape_hash,
            "state_category": self.state_category,
            "recipe_id": self.recipe_id,
            "recipe_hash": self.recipe_hash,
            "horizon": self.horizon,
            "truncated_score": (
                None if self.is_terminal_label else self.score
            ),
            "terminal_makespan": self.terminal_makespan,
            "rollout_status": self.rollout_status,
            "terminal_status": self.terminal_status,
            "failure_reason": self.failure_reason,
            "fallback_used": self.fallback_used,
            "solver_runtime_ms": self.solver_runtime_ms,
            "rollout_runtime_ms": self.rollout_runtime_ms,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CalibrationRecord":
        if payload.get("schema_version") != (
            CALIBRATION_RECORD_SCHEMA_VERSION
        ):
            raise ValueError(
                "unsupported calibration record schema: "
                f"{payload.get('schema_version')!r}"
            )
        horizon = payload.get("horizon")
        return cls(
            context_id=str(payload["context_id"]),
            snapshot_hash=str(payload["snapshot_hash"]),
            tape_id=str(payload["tape_id"]),
            tape_hash=str(payload["tape_hash"]),
            state_category=str(payload["state_category"]),
            recipe_id=str(payload["recipe_id"]),
            recipe_hash=str(payload["recipe_hash"]),
            horizon=None if horizon is None else int(horizon),
            score=(
                payload.get("terminal_makespan")
                if horizon is None
                else payload.get("truncated_score")
            ),
            rollout_status=str(payload["rollout_status"]),
            terminal_makespan=payload.get("terminal_makespan"),
            terminal_status=str(payload["terminal_status"]),
            failure_reason=payload.get("failure_reason"),
            fallback_used=bool(payload["fallback_used"]),
            solver_runtime_ms=float(payload["solver_runtime_ms"]),
            rollout_runtime_ms=float(payload["rollout_runtime_ms"]),
        )


@dataclass(frozen=True)
class CalibrationDataset:
    records: tuple[CalibrationRecord, ...]
    horizons: tuple[int, ...]
    metadata: Mapping[str, Any]
    schema_version: str = CALIBRATION_DATASET_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != CALIBRATION_DATASET_SCHEMA_VERSION:
            raise ValueError(
                "unsupported calibration dataset schema: "
                f"{self.schema_version!r}"
            )
        horizons = tuple(sorted({int(value) for value in self.horizons}))
        if not horizons or any(value <= 0 for value in horizons):
            raise ValueError("calibration horizons must be positive")
        object.__setattr__(self, "horizons", horizons)
        object.__setattr__(self, "records", tuple(self.records))
        object.__setattr__(self, "metadata", deepcopy(dict(self.metadata)))
        self.validate_protocol()

    def validate_protocol(self) -> None:
        if not self.records:
            raise ValueError("calibration dataset must not be empty")
        grouped: dict[tuple[str, str], list[CalibrationRecord]] = defaultdict(
            list
        )
        record_keys = set()
        context_identity = {}
        tape_identity = {}
        recipe_identity = {}
        for record in self.records:
            group_key = (record.context_id, record.tape_id)
            record_key = (
                *group_key,
                record.horizon,
                record.recipe_id,
            )
            if record_key in record_keys:
                raise ValueError(
                    "duplicate calibration evaluation key: "
                    f"{record_key!r}"
                )
            record_keys.add(record_key)
            grouped[group_key].append(record)

            context = (record.snapshot_hash, record.state_category)
            previous_context = context_identity.setdefault(
                record.context_id,
                context,
            )
            if previous_context != context:
                raise ValueError(
                    f"context identity changed for {record.context_id!r}"
                )
            tape_key = (record.context_id, record.tape_id)
            previous_tape = tape_identity.setdefault(
                tape_key,
                record.tape_hash,
            )
            if previous_tape != record.tape_hash:
                raise ValueError(
                    f"tape hash changed within context {tape_key!r}"
                )
            previous_recipe = recipe_identity.setdefault(
                record.recipe_id,
                record.recipe_hash,
            )
            if previous_recipe != record.recipe_hash:
                raise ValueError(
                    f"recipe hash changed for {record.recipe_id!r}"
                )

        expected_groups = self.metadata.get("expected_context_tapes")
        if expected_groups is not None:
            expected_keys = {
                (str(item["context_id"]), str(item["tape_id"]))
                for item in expected_groups
            }
            actual_keys = set(grouped)
            if actual_keys != expected_keys:
                raise ValueError(
                    "calibration context/tape manifest mismatch: "
                    f"missing={sorted(expected_keys - actual_keys)!r}, "
                    f"unexpected={sorted(actual_keys - expected_keys)!r}"
                )
        expected_recipes = self.metadata.get("recipe_ids")
        if expected_recipes is not None:
            unexpected = set(recipe_identity) - {
                str(item) for item in expected_recipes
            }
            if unexpected:
                raise ValueError(
                    "dataset contains recipes outside frozen manifest: "
                    f"{sorted(unexpected)!r}"
                )

        for key, rows in grouped.items():
            by_horizon: dict[int | None, set[str]] = defaultdict(set)
            terminal_by_recipe = {}
            for row in rows:
                by_horizon[row.horizon].add(row.recipe_id)
                terminal = (
                    row.terminal_makespan,
                    row.terminal_status,
                )
                previous = terminal_by_recipe.setdefault(
                    row.recipe_id,
                    terminal,
                )
                if previous != terminal:
                    raise ValueError(
                        f"terminal label changed within context {key}"
                    )
            expected_horizons = {None, *self.horizons}
            if set(by_horizon) != expected_horizons:
                raise ValueError(
                    f"context {key} lacks required horizons: "
                    f"{set(by_horizon)}"
                )
            candidate_sets = list(by_horizon.values())
            if not candidate_sets[0]:
                raise ValueError(
                    f"context {key} has no admitted calibration recipes"
                )
            if any(
                candidate != candidate_sets[0]
                for candidate in candidate_sets[1:]
            ):
                raise ValueError(
                    f"candidate set changed across horizons for {key}"
                )

    @property
    def terminal_label_hash(self) -> str:
        labels = sorted(
            (
                row.context_id,
                row.snapshot_hash,
                row.tape_id,
                row.tape_hash,
                row.recipe_id,
                row.recipe_hash,
                row.terminal_status,
                row.terminal_makespan,
            )
            for row in self.records
            if row.is_terminal_label
        )
        return canonical_hash(labels)

    @property
    def digest(self) -> str:
        return canonical_hash(
            {
                "schema_version": self.schema_version,
                "horizons": self.horizons,
                "terminal_label_hash": self.terminal_label_hash,
                "records": [
                    record.to_dict()
                    for record in self.records
                ],
                "metadata": self.metadata,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "horizons": list(self.horizons),
            "terminal_label_hash": self.terminal_label_hash,
            "dataset_hash": self.digest,
            "metadata": deepcopy(dict(self.metadata)),
            "records": [record.to_dict() for record in self.records],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CalibrationDataset":
        dataset = cls(
            schema_version=str(payload.get("schema_version", "")),
            records=tuple(
                CalibrationRecord.from_dict(item)
                for item in payload.get("records", ())
            ),
            horizons=tuple(payload.get("horizons", ())),
            metadata=payload.get("metadata") or {},
        )
        expected_terminal = payload.get("terminal_label_hash")
        if (
            expected_terminal is not None
            and str(expected_terminal) != dataset.terminal_label_hash
        ):
            raise ValueError("terminal label hash mismatch")
        expected_dataset = payload.get("dataset_hash")
        if (
            expected_dataset is not None
            and str(expected_dataset) != dataset.digest
        ):
            raise ValueError("calibration dataset hash mismatch")
        return dataset

    def records_for(
        self,
        horizon: int | None,
    ) -> tuple[CalibrationRecord, ...]:
        return tuple(
            record
            for record in self.records
            if record.horizon == horizon
        )
