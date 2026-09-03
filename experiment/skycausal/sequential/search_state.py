"""Immutable artifacts for sequential counterfactual search states."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
import pickle
import random
import re
from types import FunctionType
from typing import Any

import numpy as np

from experiment.skycausal.solver_recipe import SolverRecipe, canonical_hash
from sky_executor.grid_factory.factory.snapshot import (
    snapshot_hash,
    validate_snapshot,
)


RUNTIME_SNAPSHOT_SCHEMA_VERSION = (
    "skycausal.recipe-runtime-snapshot.v1"
)
SEARCH_NODE_STATE_SCHEMA_VERSION = "skycausal.search-node-state.v1"
_DIGEST_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _artifact_hash(value: Any) -> str:
    return hashlib.sha256(
        pickle.dumps(value, protocol=4)
    ).hexdigest()


def _stable_value(
    value: Any,
    *,
    active: set[int],
    omit_runtime_telemetry: bool,
) -> Any:
    """Convert a Python object graph to an alias-insensitive value tree."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            encoded = "nan"
        elif math.isinf(value):
            encoded = "inf" if value > 0 else "-inf"
        else:
            encoded = value.hex()
        return {"__float__": encoded}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__bytes__": bytes(value).hex()}
    if isinstance(value, np.generic):
        return {
            "__numpy_scalar__": str(value.dtype),
            "value": _stable_value(
                value.item(),
                active=active,
                omit_runtime_telemetry=omit_runtime_telemetry,
            ),
        }
    if isinstance(value, np.ndarray):
        contiguous = np.ascontiguousarray(value)
        return {
            "__numpy_array__": True,
            "dtype": str(contiguous.dtype),
            "shape": list(contiguous.shape),
            "data_sha256": hashlib.sha256(
                contiguous.tobytes(order="C")
            ).hexdigest(),
        }
    if isinstance(value, Enum):
        return {
            "__enum__": _type_name(value),
            "value": _stable_value(
                value.value,
                active=active,
                omit_runtime_telemetry=omit_runtime_telemetry,
            ),
        }
    if isinstance(value, type):
        return {"__type__": _type_name(value)}
    if isinstance(value, FunctionType):
        return {"__function__": _type_name(value)}

    object_id = id(value)
    if object_id in active:
        return {"__cycle__": _type_name(value)}
    active.add(object_id)
    try:
        if isinstance(value, np.random.RandomState):
            return {
                "__numpy_random_state__": _stable_value(
                    value.get_state(),
                    active=active,
                    omit_runtime_telemetry=omit_runtime_telemetry,
                )
            }
        if isinstance(value, random.Random):
            return {
                "__python_random__": _stable_value(
                    value.getstate(),
                    active=active,
                    omit_runtime_telemetry=omit_runtime_telemetry,
                )
            }
        if isinstance(value, Mapping):
            rows = []
            for key, item in value.items():
                if (
                    omit_runtime_telemetry
                    and (
                        str(key) in _VOLATILE_RUNTIME_KEYS
                        or str(key).endswith("_unix_ns")
                    )
                ):
                    continue
                stable_key = _stable_value(
                    key,
                    active=active,
                    omit_runtime_telemetry=omit_runtime_telemetry,
                )
                stable_item = _stable_value(
                    item,
                    active=active,
                    omit_runtime_telemetry=omit_runtime_telemetry,
                )
                rows.append((stable_key, stable_item))
            rows.sort(
                key=lambda row: json.dumps(
                    row[0],
                    ensure_ascii=True,
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
            return {
                "__mapping__": _type_name(value),
                "items": rows,
            }
        if isinstance(value, (list, tuple)):
            return {
                "__sequence__": _type_name(value),
                "items": [
                    _stable_value(
                        item,
                        active=active,
                        omit_runtime_telemetry=omit_runtime_telemetry,
                    )
                    for item in value
                ],
            }
        if isinstance(value, (set, frozenset)):
            items = [
                _stable_value(
                    item,
                    active=active,
                    omit_runtime_telemetry=omit_runtime_telemetry,
                )
                for item in value
            ]
            items.sort(
                key=lambda item: json.dumps(
                    item,
                    ensure_ascii=True,
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
            return {
                "__set__": _type_name(value),
                "items": items,
            }
        if hasattr(value, "__dict__"):
            attributes = {
                str(key): item
                for key, item in vars(value).items()
                if (
                    not omit_runtime_telemetry
                    or (
                        str(key) not in _VOLATILE_RUNTIME_KEYS
                        and not str(key).endswith("_unix_ns")
                    )
                )
            }
            return {
                "__object__": _type_name(value),
                "attributes": _stable_value(
                    attributes,
                    active=active,
                    omit_runtime_telemetry=omit_runtime_telemetry,
                ),
            }
        slots = getattr(type(value), "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        if slots:
            attributes = {
                str(name): getattr(value, name)
                for name in slots
                if hasattr(value, name)
            }
            return {
                "__slots_object__": _type_name(value),
                "attributes": _stable_value(
                    attributes,
                    active=active,
                    omit_runtime_telemetry=omit_runtime_telemetry,
                ),
            }
        return {"__opaque_type__": _type_name(value)}
    finally:
        active.remove(object_id)


def _stable_hash(
    value: Any,
    *,
    omit_runtime_telemetry: bool = False,
) -> str:
    normalized = _stable_value(
        value,
        active=set(),
        omit_runtime_telemetry=omit_runtime_telemetry,
    )
    payload = json.dumps(
        normalized,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _type_name(value: Any) -> str:
    value_type = type(value)
    return f"{value_type.__module__}.{value_type.__qualname__}"


def _pickle_sort_key(value: Any) -> bytes:
    return pickle.dumps(value, protocol=4)


def _canonicalize_unordered(
    value: Any,
    *,
    memo: dict[int, Any],
) -> Any:
    """Normalize unordered containers in a private snapshot copy."""
    object_id = id(value)
    if object_id in memo:
        return memo[object_id]

    if isinstance(value, dict):
        memo[object_id] = value
        items = [
            (
                _canonicalize_unordered(key, memo=memo),
                _canonicalize_unordered(item, memo=memo),
            )
            for key, item in value.items()
        ]
        items.sort(key=lambda pair: _pickle_sort_key(pair[0]))
        value.clear()
        value.update(items)
        return value
    if isinstance(value, list):
        memo[object_id] = value
        for index, item in enumerate(value):
            value[index] = _canonicalize_unordered(item, memo=memo)
        return value
    if isinstance(value, tuple):
        normalized = tuple(
            _canonicalize_unordered(item, memo=memo)
            for item in value
        )
        memo[object_id] = normalized
        return normalized
    if isinstance(value, (set, frozenset)):
        normalized_items = [
            _canonicalize_unordered(item, memo=memo)
            for item in value
        ]
        normalized_items.sort(key=_pickle_sort_key)
        normalized = (
            "__skycausal_unordered__",
            _type_name(value),
            tuple(normalized_items),
        )
        memo[object_id] = normalized
        return normalized
    if hasattr(value, "__dict__"):
        memo[object_id] = value
        state = vars(value)
        items = [
            (
                key,
                _canonicalize_unordered(item, memo=memo),
            )
            for key, item in state.items()
        ]
        items.sort(key=lambda pair: _pickle_sort_key(pair[0]))
        state.clear()
        state.update(items)
        if hasattr(value, "__fields_set__"):
            fields = tuple(
                sorted(
                    str(item)
                    for item in value.__fields_set__
                )
            )
            object.__setattr__(value, "__fields_set__", fields)
        return value
    return value


def semantic_snapshot_hash(snapshot: Mapping[str, Any]) -> str:
    """Hash physical snapshot values without unordered pickle noise."""
    validate_snapshot(snapshot)
    return _stable_hash(snapshot)


_VOLATILE_RUNTIME_KEYS = {
    "artifact_hash",
    "cancel_requested_at_unix_ns",
    "completed_at_unix_ns",
    "elapsed_ms",
    "hard_deadline_unix_ns",
    "observed_at_unix_ns",
    "requested_at_unix_ns",
    "response_hash",
    "solver_runtime_ms",
    "solver_wall_time",
    "started_at_unix_ns",
    "wall_time",
}


def _semantic_runtime_state(value: Any) -> Any:
    """Remove telemetry that cannot influence future solver decisions."""
    if isinstance(value, Mapping):
        return {
            key: _semantic_runtime_state(item)
            for key, item in value.items()
            if (
                str(key) not in _VOLATILE_RUNTIME_KEYS
                and not str(key).endswith("_unix_ns")
            )
        }
    if isinstance(value, list):
        return [_semantic_runtime_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_semantic_runtime_state(item) for item in value)
    return value


@dataclass(frozen=True)
class RecipeRuntimeSnapshot:
    """Complete private state for the three adapters in one recipe runtime."""

    recipe_id: str
    recipe_hash: str
    fjsp_state: Mapping[str, Any]
    assigner_state: Mapping[str, Any]
    mapf_state: Mapping[str, Any]
    schema_version: str = RUNTIME_SNAPSHOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RUNTIME_SNAPSHOT_SCHEMA_VERSION:
            raise ValueError(
                "unsupported recipe runtime snapshot schema: "
                f"{self.schema_version!r}"
            )
        if not _DIGEST_PATTERN.fullmatch(str(self.recipe_hash)):
            raise ValueError("recipe_hash must be a lowercase SHA256 digest")
        for name in ("fjsp_state", "assigner_state", "mapf_state"):
            state = getattr(self, name)
            if not isinstance(state, Mapping):
                raise TypeError(f"{name} must be a mapping")
            object.__setattr__(self, name, deepcopy(dict(state)))

    @property
    def digest(self) -> str:
        semantic = _semantic_runtime_state(self.to_artifact())
        return _stable_hash(
            semantic,
            omit_runtime_telemetry=True,
        )

    @property
    def artifact_digest(self) -> str:
        return _stable_hash(self.to_artifact())

    def to_artifact(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "recipe_id": self.recipe_id,
            "recipe_hash": self.recipe_hash,
            "fjsp_state": deepcopy(dict(self.fjsp_state)),
            "assigner_state": deepcopy(dict(self.assigner_state)),
            "mapf_state": deepcopy(dict(self.mapf_state)),
        }

    @classmethod
    def from_artifact(
        cls,
        payload: Mapping[str, Any],
    ) -> "RecipeRuntimeSnapshot":
        return cls(
            schema_version=str(payload.get("schema_version", "")),
            recipe_id=str(payload["recipe_id"]),
            recipe_hash=str(payload["recipe_hash"]),
            fjsp_state=payload["fjsp_state"],
            assigner_state=payload["assigner_state"],
            mapf_state=payload["mapf_state"],
        )


@dataclass(frozen=True)
class SearchNodeState:
    """Physical state, active recipe, private runtime and tape position."""

    env_snapshot: Mapping[str, Any]
    active_recipe: SolverRecipe | None
    runtime_snapshot: RecipeRuntimeSnapshot | None
    tape_hash: str
    tape_offset: int
    physical_step: int
    search_depth: int
    schema_version: str = SEARCH_NODE_STATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SEARCH_NODE_STATE_SCHEMA_VERSION:
            raise ValueError(
                "unsupported search node state schema: "
                f"{self.schema_version!r}"
            )
        physical = deepcopy(dict(self.env_snapshot))
        validate_snapshot(physical)
        # Runtime state is represented separately and must not be hidden in X_t.
        physical["runtime_state"] = {}
        object.__setattr__(self, "env_snapshot", physical)

        tape_hash = str(self.tape_hash)
        if not _DIGEST_PATTERN.fullmatch(tape_hash):
            raise ValueError("tape_hash must be a lowercase SHA256 digest")
        object.__setattr__(self, "tape_hash", tape_hash)

        for name in ("tape_offset", "physical_step", "search_depth"):
            value = int(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must not be negative")
            object.__setattr__(self, name, value)
        if self.physical_step != int(physical["env_timeline"]):
            raise ValueError(
                "physical_step does not match env_snapshot.env_timeline"
            )

        if (self.active_recipe is None) != (self.runtime_snapshot is None):
            raise ValueError(
                "active_recipe and runtime_snapshot must both be present "
                "or both be absent"
            )
        if self.active_recipe is not None:
            runtime = self.runtime_snapshot
            assert runtime is not None
            if runtime.recipe_id != self.active_recipe.recipe_id:
                raise ValueError(
                    "runtime snapshot recipe_id does not match active recipe"
                )
            if runtime.recipe_hash != self.active_recipe.recipe_hash:
                raise ValueError(
                    "runtime snapshot recipe_hash does not match active recipe"
                )

    @property
    def env_snapshot_hash(self) -> str:
        return semantic_snapshot_hash(self.env_snapshot)

    @property
    def env_artifact_hash(self) -> str:
        return _stable_hash(self.env_snapshot)

    @property
    def search_state_hash(self) -> str:
        return canonical_hash(
            {
                "env_snapshot_hash": self.env_snapshot_hash,
                "active_recipe_hash": (
                    self.active_recipe.recipe_hash
                    if self.active_recipe is not None
                    else None
                ),
                "runtime_snapshot_hash": (
                    self.runtime_snapshot.digest
                    if self.runtime_snapshot is not None
                    else None
                ),
                "tape_hash": self.tape_hash,
                "tape_offset": self.tape_offset,
                "physical_step": self.physical_step,
            }
        )

    def to_artifact(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "env_snapshot": deepcopy(dict(self.env_snapshot)),
            "env_artifact_hash": self.env_artifact_hash,
            "active_recipe": (
                self.active_recipe.to_dict()
                if self.active_recipe is not None
                else None
            ),
            "runtime_snapshot": (
                self.runtime_snapshot.to_artifact()
                if self.runtime_snapshot is not None
                else None
            ),
            "runtime_artifact_hash": (
                self.runtime_snapshot.artifact_digest
                if self.runtime_snapshot is not None
                else None
            ),
            "tape_hash": self.tape_hash,
            "tape_offset": self.tape_offset,
            "physical_step": self.physical_step,
            "search_depth": self.search_depth,
            "search_state_hash": self.search_state_hash,
        }

    @classmethod
    def from_artifact(
        cls,
        payload: Mapping[str, Any],
    ) -> "SearchNodeState":
        recipe_payload = payload.get("active_recipe")
        runtime_payload = payload.get("runtime_snapshot")
        state = cls(
            schema_version=str(payload.get("schema_version", "")),
            env_snapshot=payload["env_snapshot"],
            active_recipe=(
                SolverRecipe.from_dict(recipe_payload)
                if recipe_payload is not None
                else None
            ),
            runtime_snapshot=(
                RecipeRuntimeSnapshot.from_artifact(runtime_payload)
                if runtime_payload is not None
                else None
            ),
            tape_hash=str(payload["tape_hash"]),
            tape_offset=int(payload["tape_offset"]),
            physical_step=int(payload["physical_step"]),
            search_depth=int(payload["search_depth"]),
        )
        expected_runtime_artifact = payload.get("runtime_artifact_hash")
        if (
            expected_runtime_artifact is not None
            and state.runtime_snapshot is not None
            and str(expected_runtime_artifact)
            != state.runtime_snapshot.artifact_digest
        ):
            raise ValueError("runtime snapshot artifact hash mismatch")
        expected_env_artifact = payload.get("env_artifact_hash")
        if (
            expected_env_artifact is not None
            and str(expected_env_artifact) != state.env_artifact_hash
        ):
            raise ValueError("environment snapshot artifact hash mismatch")
        expected = payload.get("search_state_hash")
        if expected is not None and str(expected) != state.search_state_hash:
            raise ValueError("search state artifact hash mismatch")
        return state
