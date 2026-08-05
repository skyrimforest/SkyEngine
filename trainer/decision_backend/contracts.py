"""Versioned contracts for decision-backend datasets and model artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


TRANSITION_SCHEMA_VERSION = "skycausal.decision-transition.v1"
RECIPE_SCHEMA_VERSION = "skycausal.training-recipe.v1"
ARTIFACT_SCHEMA_VERSION = "skycausal.model-artifact.v1"

PROMOTION_STATUSES = (
    "candidate",
    "estimator_passed",
    "calibration_passed",
    "shadow_passed",
    "terminal_value_passed",
    "promoted",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _nonempty(value: Any, field_name: str) -> str:
    if value is None:
        raise ValueError(f"{field_name} must not be empty")
    normalized = str(value).strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty")
    return normalized


def _sha256(value: Any, field_name: str) -> str:
    normalized = str(value).lower()
    if not _SHA256_RE.fullmatch(normalized):
        raise ValueError(f"{field_name} must be a lowercase SHA256 hex digest")
    return normalized


def _json_copy(value: Any, field_name: str) -> Any:
    try:
        encoded = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must contain finite JSON data") from exc
    return json.loads(encoded)


def _mapping(value: Any, field_name: str) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    return _json_copy(dict(value), field_name)


def _string_tuple(
    value: Sequence[Any],
    field_name: str,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{field_name} must be a sequence")
    normalized = tuple(_nonempty(item, field_name) for item in value)
    if not allow_empty and not normalized:
        raise ValueError(f"{field_name} must not be empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{field_name} must not contain duplicates")
    return normalized


def _numeric_mapping(value: Any, field_name: str) -> dict[str, float]:
    normalized = _mapping(value, field_name)
    result = {}
    for key, item in normalized.items():
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{field_name}.{key} must be numeric")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"{field_name}.{key} must be finite")
        result[str(key)] = number
    return result


def _strict_mapping(
    value: Mapping[str, Any],
    expected: set[str],
    required: set[str],
    contract_name: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{contract_name} must be a mapping")
    normalized = dict(value)
    unknown = sorted(set(normalized) - expected)
    if unknown:
        raise ValueError(
            f"unknown {contract_name} fields: {', '.join(unknown)}"
        )
    missing = sorted(required - set(normalized))
    if missing:
        raise ValueError(
            f"missing {contract_name} fields: {', '.join(missing)}"
        )
    return normalized


def canonical_json_bytes(value: Any) -> bytes:
    """Return deterministic finite-JSON bytes."""

    normalized = _json_copy(value, "canonical payload")
    return json.dumps(
        normalized,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            _mapping(value, "JSON document"),
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON document: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON document must contain an object: {path}")
    return value


@dataclass(frozen=True, kw_only=True)
class DecisionTransition:
    decision_id: str
    counterfactual_group_id: str
    cluster_id: str
    snapshot_hash: str
    event_type: str
    decision_state: Mapping[str, Any]
    feature_schema_hash: str
    action_vocabulary: tuple[str, ...]
    legal_action_ids: tuple[str, ...]
    legal_action_mask: tuple[bool, ...]
    selected_action_id: str
    behavior_backend: str
    behavior_config_hash: str
    duration_steps: int
    cumulative_cost: Mapping[str, float]
    terminal: bool
    physical_invariants: Mapping[str, bool]
    planning_seed: int
    execution_seed: int
    code_commit: str
    container_digest: str
    input_artifact_hash: str
    event_intensity: Mapping[str, Any] | None = None
    selected_solver_profile: str | None = None
    behavior_propensity: float | None = None
    next_decision_state: Mapping[str, Any] | None = None
    terminal_makespan: float | None = None
    terminal_twt: float | None = None
    terminal_otd: float | None = None
    terminal_nervousness: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "decision_id", _nonempty(self.decision_id, "decision_id")
        )
        object.__setattr__(
            self,
            "counterfactual_group_id",
            _nonempty(
                self.counterfactual_group_id,
                "counterfactual_group_id",
            ),
        )
        object.__setattr__(
            self, "cluster_id", _nonempty(self.cluster_id, "cluster_id")
        )
        for field_name in (
            "snapshot_hash",
            "feature_schema_hash",
            "behavior_config_hash",
            "input_artifact_hash",
        ):
            object.__setattr__(
                self,
                field_name,
                _sha256(getattr(self, field_name), field_name),
            )
        object.__setattr__(
            self, "event_type", _nonempty(self.event_type, "event_type")
        )
        object.__setattr__(
            self,
            "decision_state",
            _mapping(self.decision_state, "decision_state"),
        )

        vocabulary = _string_tuple(
            self.action_vocabulary,
            "action_vocabulary",
        )
        legal_ids = _string_tuple(
            self.legal_action_ids,
            "legal_action_ids",
        )
        mask = tuple(self.legal_action_mask)
        if len(mask) != len(vocabulary) or not all(
            isinstance(item, bool) for item in mask
        ):
            raise ValueError(
                "legal_action_mask must contain one bool per action"
            )
        masked_ids = tuple(
            action_id
            for action_id, is_legal in zip(vocabulary, mask)
            if is_legal
        )
        if masked_ids != legal_ids:
            raise ValueError(
                "legal_action_ids must match legal_action_mask order"
            )
        selected_action_id = _nonempty(
            self.selected_action_id,
            "selected_action_id",
        )
        if selected_action_id not in legal_ids:
            raise ValueError("selected_action_id must be legal")
        object.__setattr__(self, "action_vocabulary", vocabulary)
        object.__setattr__(self, "legal_action_ids", legal_ids)
        object.__setattr__(self, "legal_action_mask", mask)
        object.__setattr__(
            self, "selected_action_id", selected_action_id
        )

        object.__setattr__(
            self,
            "behavior_backend",
            _nonempty(self.behavior_backend, "behavior_backend"),
        )
        if self.duration_steps <= 0:
            raise ValueError("duration_steps must be positive")
        object.__setattr__(
            self,
            "cumulative_cost",
            _numeric_mapping(self.cumulative_cost, "cumulative_cost"),
        )
        if not isinstance(self.terminal, bool):
            raise ValueError("terminal must be bool")

        invariants = _mapping(
            self.physical_invariants,
            "physical_invariants",
        )
        if not invariants or not all(
            isinstance(value, bool) for value in invariants.values()
        ):
            raise ValueError(
                "physical_invariants must be a nonempty bool mapping"
            )
        object.__setattr__(self, "physical_invariants", invariants)

        if (
            isinstance(self.planning_seed, bool)
            or not isinstance(self.planning_seed, int)
            or isinstance(self.execution_seed, bool)
            or not isinstance(self.execution_seed, int)
        ):
            raise ValueError("planning_seed and execution_seed must be ints")
        if self.planning_seed == self.execution_seed:
            raise ValueError(
                "planning_seed and execution_seed must be independent"
            )
        object.__setattr__(
            self, "code_commit", _nonempty(self.code_commit, "code_commit")
        )
        object.__setattr__(
            self,
            "container_digest",
            _nonempty(self.container_digest, "container_digest"),
        )

        if self.event_intensity is not None:
            object.__setattr__(
                self,
                "event_intensity",
                _mapping(self.event_intensity, "event_intensity"),
            )

        for field_name in (
            "terminal_makespan",
            "terminal_twt",
            "terminal_otd",
            "terminal_nervousness",
        ):
            value = getattr(self, field_name)
            if value is not None:
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError(f"{field_name} must be finite")
                object.__setattr__(self, field_name, number)

        if self.selected_solver_profile is not None:
            object.__setattr__(
                self,
                "selected_solver_profile",
                _nonempty(
                    self.selected_solver_profile,
                    "selected_solver_profile",
                ),
            )
        if self.behavior_propensity is not None:
            propensity = float(self.behavior_propensity)
            if not 0.0 < propensity <= 1.0:
                raise ValueError(
                    "behavior_propensity must be in (0, 1]"
                )
            object.__setattr__(
                self, "behavior_propensity", propensity
            )
        if self.next_decision_state is not None:
            object.__setattr__(
                self,
                "next_decision_state",
                _mapping(
                    self.next_decision_state,
                    "next_decision_state",
                ),
            )
        object.__setattr__(
            self, "metadata", _mapping(self.metadata, "metadata")
        )

    @property
    def schema_version(self) -> str:
        return TRANSITION_SCHEMA_VERSION

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "decision_id": self.decision_id,
            "counterfactual_group_id": self.counterfactual_group_id,
            "cluster_id": self.cluster_id,
            "snapshot_hash": self.snapshot_hash,
            "event_type": self.event_type,
            "event_intensity": _json_copy(
                self.event_intensity,
                "event_intensity",
            ),
            "decision_state": _json_copy(
                self.decision_state,
                "decision_state",
            ),
            "feature_schema_hash": self.feature_schema_hash,
            "action_vocabulary": list(self.action_vocabulary),
            "legal_action_ids": list(self.legal_action_ids),
            "legal_action_mask": list(self.legal_action_mask),
            "selected_action_id": self.selected_action_id,
            "selected_solver_profile": self.selected_solver_profile,
            "behavior_backend": self.behavior_backend,
            "behavior_config_hash": self.behavior_config_hash,
            "behavior_propensity": self.behavior_propensity,
            "duration_steps": self.duration_steps,
            "cumulative_cost": dict(self.cumulative_cost),
            "next_decision_state": _json_copy(
                self.next_decision_state,
                "next_decision_state",
            ),
            "terminal": self.terminal,
            "terminal_makespan": self.terminal_makespan,
            "terminal_twt": self.terminal_twt,
            "terminal_otd": self.terminal_otd,
            "terminal_nervousness": self.terminal_nervousness,
            "physical_invariants": dict(self.physical_invariants),
            "planning_seed": self.planning_seed,
            "execution_seed": self.execution_seed,
            "code_commit": self.code_commit,
            "container_digest": self.container_digest,
            "input_artifact_hash": self.input_artifact_hash,
            "metadata": _json_copy(self.metadata, "metadata"),
        }

    @property
    def record_hash(self) -> str:
        return canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DecisionTransition":
        expected = {
            "schema_version",
            "decision_id",
            "counterfactual_group_id",
            "cluster_id",
            "snapshot_hash",
            "event_type",
            "event_intensity",
            "decision_state",
            "feature_schema_hash",
            "action_vocabulary",
            "legal_action_ids",
            "legal_action_mask",
            "selected_action_id",
            "selected_solver_profile",
            "behavior_backend",
            "behavior_config_hash",
            "behavior_propensity",
            "duration_steps",
            "cumulative_cost",
            "next_decision_state",
            "terminal",
            "terminal_makespan",
            "terminal_twt",
            "terminal_otd",
            "terminal_nervousness",
            "physical_invariants",
            "planning_seed",
            "execution_seed",
            "code_commit",
            "container_digest",
            "input_artifact_hash",
            "metadata",
        }
        required = expected - {
            "event_intensity",
            "selected_solver_profile",
            "behavior_propensity",
            "next_decision_state",
            "terminal_makespan",
            "terminal_twt",
            "terminal_otd",
            "terminal_nervousness",
            "metadata",
        }
        data = _strict_mapping(
            value,
            expected,
            required,
            "decision transition",
        )
        schema_version = data.pop(
            "schema_version",
            TRANSITION_SCHEMA_VERSION,
        )
        if schema_version != TRANSITION_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported transition schema: {schema_version!r}"
            )
        return cls(**data)


@dataclass(frozen=True, kw_only=True)
class TrainingRecipe:
    recipe_id: str
    model_family: str
    model_architecture: Mapping[str, Any]
    feature_schema_version: str
    feature_schema_hash: str
    action_vocabulary: tuple[str, ...]
    target_definitions: Mapping[str, Any]
    losses: Mapping[str, Any]
    optimizer: Mapping[str, Any]
    scheduler: Mapping[str, Any]
    random_seeds: tuple[int, ...]
    data_filters: Mapping[str, Any]
    split_manifest_hash: str
    early_stopping_metric: str
    calibration: Mapping[str, Any]
    fallback_backend_config: Mapping[str, Any]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in (
            "recipe_id",
            "model_family",
            "feature_schema_version",
            "early_stopping_metric",
        ):
            object.__setattr__(
                self,
                field_name,
                _nonempty(getattr(self, field_name), field_name),
            )
        for field_name in (
            "feature_schema_hash",
            "split_manifest_hash",
        ):
            object.__setattr__(
                self,
                field_name,
                _sha256(getattr(self, field_name), field_name),
            )
        for field_name in (
            "model_architecture",
            "target_definitions",
            "losses",
            "optimizer",
            "scheduler",
            "data_filters",
            "calibration",
            "fallback_backend_config",
            "metadata",
        ):
            normalized = _mapping(getattr(self, field_name), field_name)
            if field_name in {
                "model_architecture",
                "target_definitions",
                "losses",
                "optimizer",
                "fallback_backend_config",
            } and not normalized:
                raise ValueError(f"{field_name} must not be empty")
            object.__setattr__(self, field_name, normalized)
        object.__setattr__(
            self,
            "action_vocabulary",
            _string_tuple(
                self.action_vocabulary,
                "action_vocabulary",
            ),
        )
        seeds = tuple(self.random_seeds)
        if not seeds or any(
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed < 0
            for seed in seeds
        ):
            raise ValueError(
                "random_seeds must contain nonnegative ints"
            )
        if len(set(seeds)) != len(seeds):
            raise ValueError("random_seeds must not contain duplicates")
        object.__setattr__(self, "random_seeds", seeds)

    @property
    def schema_version(self) -> str:
        return RECIPE_SCHEMA_VERSION

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "recipe_id": self.recipe_id,
            "model_family": self.model_family,
            "model_architecture": dict(self.model_architecture),
            "feature_schema_version": self.feature_schema_version,
            "feature_schema_hash": self.feature_schema_hash,
            "action_vocabulary": list(self.action_vocabulary),
            "target_definitions": dict(self.target_definitions),
            "losses": dict(self.losses),
            "optimizer": dict(self.optimizer),
            "scheduler": dict(self.scheduler),
            "random_seeds": list(self.random_seeds),
            "data_filters": dict(self.data_filters),
            "split_manifest_hash": self.split_manifest_hash,
            "early_stopping_metric": self.early_stopping_metric,
            "calibration": dict(self.calibration),
            "fallback_backend_config": dict(
                self.fallback_backend_config
            ),
            "metadata": dict(self.metadata),
        }

    @property
    def recipe_hash(self) -> str:
        return canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TrainingRecipe":
        expected = {
            "schema_version",
            "recipe_id",
            "model_family",
            "model_architecture",
            "feature_schema_version",
            "feature_schema_hash",
            "action_vocabulary",
            "target_definitions",
            "losses",
            "optimizer",
            "scheduler",
            "random_seeds",
            "data_filters",
            "split_manifest_hash",
            "early_stopping_metric",
            "calibration",
            "fallback_backend_config",
            "metadata",
        }
        data = _strict_mapping(
            value,
            expected,
            expected - {"metadata"},
            "training recipe",
        )
        schema_version = data.pop(
            "schema_version",
            RECIPE_SCHEMA_VERSION,
        )
        if schema_version != RECIPE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported recipe schema: {schema_version!r}"
            )
        return cls(**data)


@dataclass(frozen=True, kw_only=True)
class ModelArtifactManifest:
    backend_family: str
    model_architecture: Mapping[str, Any]
    weights_sha256: str
    feature_schema_hash: str
    action_schema_hash: str
    training_recipe_hash: str
    dataset_manifest_hash: str
    split_manifest_hash: str
    code_commit: str
    container_digest: str
    random_seeds: tuple[int, ...]
    fallback_backend_config: Mapping[str, Any]
    promotion_status: str
    file_hashes: Mapping[str, str]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "backend_family",
            _nonempty(self.backend_family, "backend_family"),
        )
        architecture = _mapping(
            self.model_architecture,
            "model_architecture",
        )
        if not architecture:
            raise ValueError("model_architecture must not be empty")
        object.__setattr__(self, "model_architecture", architecture)
        for field_name in (
            "weights_sha256",
            "feature_schema_hash",
            "action_schema_hash",
            "training_recipe_hash",
            "dataset_manifest_hash",
            "split_manifest_hash",
        ):
            object.__setattr__(
                self,
                field_name,
                _sha256(getattr(self, field_name), field_name),
            )
        object.__setattr__(
            self, "code_commit", _nonempty(self.code_commit, "code_commit")
        )
        object.__setattr__(
            self,
            "container_digest",
            _nonempty(self.container_digest, "container_digest"),
        )
        seeds = tuple(self.random_seeds)
        if not seeds or any(
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed < 0
            for seed in seeds
        ):
            raise ValueError(
                "random_seeds must contain nonnegative ints"
            )
        object.__setattr__(self, "random_seeds", seeds)
        fallback = _mapping(
            self.fallback_backend_config,
            "fallback_backend_config",
        )
        if not fallback:
            raise ValueError("fallback_backend_config must not be empty")
        object.__setattr__(
            self, "fallback_backend_config", fallback
        )
        if self.promotion_status not in PROMOTION_STATUSES:
            raise ValueError(
                "promotion_status must follow the declared gate sequence"
            )

        raw_hashes = _mapping(self.file_hashes, "file_hashes")
        file_hashes = {
            _nonempty(path, "artifact file path"): _sha256(
                digest,
                f"file_hashes.{path}",
            )
            for path, digest in raw_hashes.items()
        }
        if file_hashes.get("model.pt") != self.weights_sha256:
            raise ValueError(
                "weights_sha256 must match file_hashes['model.pt']"
            )
        object.__setattr__(self, "file_hashes", file_hashes)
        object.__setattr__(
            self, "metadata", _mapping(self.metadata, "metadata")
        )

    @property
    def schema_version(self) -> str:
        return ARTIFACT_SCHEMA_VERSION

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "backend_family": self.backend_family,
            "model_architecture": dict(self.model_architecture),
            "weights_sha256": self.weights_sha256,
            "feature_schema_hash": self.feature_schema_hash,
            "action_schema_hash": self.action_schema_hash,
            "training_recipe_hash": self.training_recipe_hash,
            "dataset_manifest_hash": self.dataset_manifest_hash,
            "split_manifest_hash": self.split_manifest_hash,
            "code_commit": self.code_commit,
            "container_digest": self.container_digest,
            "random_seeds": list(self.random_seeds),
            "fallback_backend_config": dict(
                self.fallback_backend_config
            ),
            "promotion_status": self.promotion_status,
            "file_hashes": dict(self.file_hashes),
            "metadata": dict(self.metadata),
        }

    @property
    def artifact_hash(self) -> str:
        return canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
    ) -> "ModelArtifactManifest":
        expected = {
            "schema_version",
            "backend_family",
            "model_architecture",
            "weights_sha256",
            "feature_schema_hash",
            "action_schema_hash",
            "training_recipe_hash",
            "dataset_manifest_hash",
            "split_manifest_hash",
            "code_commit",
            "container_digest",
            "random_seeds",
            "fallback_backend_config",
            "promotion_status",
            "file_hashes",
            "metadata",
        }
        data = _strict_mapping(
            value,
            expected,
            expected - {"metadata"},
            "model artifact manifest",
        )
        schema_version = data.pop(
            "schema_version",
            ARTIFACT_SCHEMA_VERSION,
        )
        if schema_version != ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported artifact schema: {schema_version!r}"
            )
        return cls(**data)
