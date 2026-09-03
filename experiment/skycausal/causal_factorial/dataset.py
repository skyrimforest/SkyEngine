"""Canonical raw-outcome and paired-effect datasets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import math
from typing import Any

from experiment.skycausal.solver_recipe import canonical_hash


FACTORIAL_RECORD_SCHEMA_VERSION = "skycausal.factorial-causal-record.v1"
FACTORIAL_DATASET_SCHEMA_VERSION = "skycausal.factorial-causal-dataset.v1"
FACTORIAL_EFFECT_SCHEMA_VERSION = "skycausal.factorial-effect-record.v1"


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class FactorialCausalRecord:
    state_id: str
    state_hash: str
    runtime_hash: str | None
    workload_id: str
    workload_family: str
    map_topology_hash: str
    source_split: str
    state_stratum: str
    tape_id: str
    tape_hash: str
    recipe_id: str
    recipe_hash: str
    fjsp_level: str
    assigner_level: str
    mapf_level: str
    initialization_mode: str
    terminal_makespan: float | None
    transition_count: int
    simulated_steps: int
    fallback_count: int
    terminal_status: str
    root_unchanged: bool
    trajectory_hash: str | None
    feature_vector: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = FACTORIAL_RECORD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FACTORIAL_RECORD_SCHEMA_VERSION:
            raise ValueError("unsupported factorial record schema")
        for name in (
            "state_id",
            "state_hash",
            "workload_id",
            "workload_family",
            "map_topology_hash",
            "source_split",
            "state_stratum",
            "tape_id",
            "tape_hash",
            "recipe_id",
            "recipe_hash",
            "fjsp_level",
            "assigner_level",
            "mapf_level",
            "initialization_mode",
            "terminal_status",
        ):
            value = str(getattr(self, name)).strip()
            if not value:
                raise ValueError(f"{name} must not be empty")
            object.__setattr__(self, name, value)
        if self.runtime_hash is not None:
            object.__setattr__(self, "runtime_hash", str(self.runtime_hash))
        if self.terminal_makespan is not None:
            object.__setattr__(
                self,
                "terminal_makespan",
                _finite(self.terminal_makespan, "terminal_makespan"),
            )
        for name in (
            "transition_count",
            "simulated_steps",
            "fallback_count",
        ):
            value = int(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must not be negative")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "root_unchanged", bool(self.root_unchanged))
        object.__setattr__(
            self,
            "feature_vector",
            deepcopy(dict(self.feature_vector)),
        )

    @property
    def identity(self) -> tuple[str, str, str]:
        return self.state_id, self.tape_id, self.recipe_id

    @property
    def cell_id(self) -> str:
        return (
            f"fjsp={self.fjsp_level}|"
            f"assigner={self.assigner_level}|"
            f"mapf={self.mapf_level}"
        )

    @property
    def valid_terminal(self) -> bool:
        return (
            self.terminal_status == "TERMINAL"
            and self.terminal_makespan is not None
            and self.root_unchanged
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "state_id": self.state_id,
            "state_hash": self.state_hash,
            "runtime_hash": self.runtime_hash,
            "workload_id": self.workload_id,
            "workload_family": self.workload_family,
            "map_topology_hash": self.map_topology_hash,
            "source_split": self.source_split,
            "state_stratum": self.state_stratum,
            "tape_id": self.tape_id,
            "tape_hash": self.tape_hash,
            "recipe_id": self.recipe_id,
            "recipe_hash": self.recipe_hash,
            "cell_id": self.cell_id,
            "fjsp_level": self.fjsp_level,
            "assigner_level": self.assigner_level,
            "mapf_level": self.mapf_level,
            "initialization_mode": self.initialization_mode,
            "terminal_makespan": self.terminal_makespan,
            "transition_count": self.transition_count,
            "simulated_steps": self.simulated_steps,
            "fallback_count": self.fallback_count,
            "terminal_status": self.terminal_status,
            "root_unchanged": self.root_unchanged,
            "trajectory_hash": self.trajectory_hash,
            "feature_vector": deepcopy(dict(self.feature_vector)),
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
    ) -> "FactorialCausalRecord":
        values = dict(payload)
        values.pop("cell_id", None)
        return cls(**values)


@dataclass(frozen=True)
class FactorialEffectRecord:
    state_id: str
    effect_name: str
    effect_type: str
    mean_effect: float
    median_effect: float
    std_effect: float
    min_effect: float
    max_effect: float
    positive_fraction: float
    negative_fraction: float
    zero_fraction: float
    bootstrap_low: float
    bootstrap_high: float
    valid_tapes: int
    schema_version: str = FACTORIAL_EFFECT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FACTORIAL_EFFECT_SCHEMA_VERSION:
            raise ValueError("unsupported factorial effect schema")
        for name in (
            "mean_effect",
            "median_effect",
            "std_effect",
            "min_effect",
            "max_effect",
            "positive_fraction",
            "negative_fraction",
            "zero_fraction",
            "bootstrap_low",
            "bootstrap_high",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if int(self.valid_tapes) <= 0:
            raise ValueError("valid_tapes must be positive")
        object.__setattr__(self, "valid_tapes", int(self.valid_tapes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "state_id": self.state_id,
            "effect_name": self.effect_name,
            "effect_type": self.effect_type,
            "mean_effect": self.mean_effect,
            "median_effect": self.median_effect,
            "std_effect": self.std_effect,
            "min_effect": self.min_effect,
            "max_effect": self.max_effect,
            "positive_fraction": self.positive_fraction,
            "negative_fraction": self.negative_fraction,
            "zero_fraction": self.zero_fraction,
            "bootstrap_low": self.bootstrap_low,
            "bootstrap_high": self.bootstrap_high,
            "valid_tapes": self.valid_tapes,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
    ) -> "FactorialEffectRecord":
        return cls(**dict(payload))


@dataclass(frozen=True)
class FactorialCausalDataset:
    records: tuple[FactorialCausalRecord, ...]
    protocol_hash: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = FACTORIAL_DATASET_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FACTORIAL_DATASET_SCHEMA_VERSION:
            raise ValueError("unsupported factorial dataset schema")
        records = tuple(
            sorted(
                self.records,
                key=lambda row: (
                    row.state_id,
                    row.tape_id,
                    row.recipe_id,
                ),
            )
        )
        identities = [row.identity for row in records]
        if len(identities) != len(set(identities)):
            raise ValueError(
                "factorial records must be unique by state/tape/recipe"
            )
        object.__setattr__(self, "records", records)
        object.__setattr__(
            self,
            "metadata",
            deepcopy(dict(self.metadata)),
        )

    @property
    def semantic_hash(self) -> str:
        return canonical_hash(
            {
                "schema_version": self.schema_version,
                "protocol_hash": self.protocol_hash,
                "records": [row.to_dict() for row in self.records],
                "metadata": deepcopy(dict(self.metadata)),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "protocol_hash": self.protocol_hash,
            "semantic_hash": self.semantic_hash,
            "records": [row.to_dict() for row in self.records],
            "metadata": deepcopy(dict(self.metadata)),
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
    ) -> "FactorialCausalDataset":
        dataset = cls(
            schema_version=str(payload.get("schema_version", "")),
            protocol_hash=str(payload["protocol_hash"]),
            records=tuple(
                FactorialCausalRecord.from_dict(row)
                for row in payload.get("records") or ()
            ),
            metadata=payload.get("metadata") or {},
        )
        expected = payload.get("semantic_hash")
        if expected is not None and dataset.semantic_hash != str(expected):
            raise ValueError("factorial dataset semantic hash mismatch")
        return dataset

    @classmethod
    def from_records(
        cls,
        records: Sequence[FactorialCausalRecord],
        *,
        protocol_hash: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> "FactorialCausalDataset":
        return cls(
            records=tuple(records),
            protocol_hash=protocol_hash,
            metadata=metadata or {},
        )
