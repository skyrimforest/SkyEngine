"""Versioned manifests for open solver-catalog admission."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from experiment.skycausal.portfolio_sampling import SolverOption
from experiment.skycausal.solver_orchestration_contract import (
    AdapterCapability,
    SolverDomain,
)


SOLVER_MANIFEST_SCHEMA_VERSION = "skycausal.solver-manifest.v1"

_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_SUPPORTED_CONFIG_TYPES = {
    "array",
    "boolean",
    "integer",
    "number",
    "object",
    "string",
}
_ADMISSION_TIERS = {"contract", "shadow", "portfolio", "transfer"}


def _nonempty(value: Any, name: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise ValueError(f"{name} must not be empty")
    return normalized


def _json_value(value: Any, name: str) -> Any:
    try:
        return json.loads(
            json.dumps(
                value,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must contain finite JSON data"
        ) from exc


def _json_mapping(value: Any, name: str) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return _json_value(dict(value), name)


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _capability_value(value: Any) -> str:
    raw = (
        value.value
        if isinstance(value, AdapterCapability)
        else str(value)
    )
    try:
        return AdapterCapability(raw).value
    except ValueError as exc:
        raise ValueError(
            f"unsupported adapter capability: {raw!r}"
        ) from exc


def _matches_type(value: Any, declared_type: str) -> bool:
    if declared_type == "object":
        return isinstance(value, Mapping)
    if declared_type == "array":
        return isinstance(value, list)
    if declared_type == "string":
        return isinstance(value, str)
    if declared_type == "boolean":
        return isinstance(value, bool)
    if declared_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if declared_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    return False


def _validate_config_value(
    value: Any,
    schema: Mapping[str, Any],
    *,
    path: str,
) -> None:
    declared_type = str(schema.get("type", "")).strip()
    if declared_type not in _SUPPORTED_CONFIG_TYPES:
        raise ValueError(
            f"{path} schema type must be one of "
            f"{sorted(_SUPPORTED_CONFIG_TYPES)}"
        )
    if not _matches_type(value, declared_type):
        raise ValueError(
            f"{path} must have config type {declared_type}"
        )

    allowed = schema.get("enum")
    if allowed is not None:
        if not isinstance(allowed, list) or not allowed:
            raise ValueError(f"{path} enum must be a non-empty list")
        if value not in allowed:
            raise ValueError(
                f"{path} must be one of {allowed!r}"
            )

    if declared_type in {"integer", "number"}:
        numeric = float(value)
        if "minimum" in schema and numeric < float(schema["minimum"]):
            raise ValueError(
                f"{path} must be >= {schema['minimum']}"
            )
        if "maximum" in schema and numeric > float(schema["maximum"]):
            raise ValueError(
                f"{path} must be <= {schema['maximum']}"
            )

    if declared_type == "string":
        if (
            "min_length" in schema
            and len(value) < int(schema["min_length"])
        ):
            raise ValueError(
                f"{path} is shorter than min_length"
            )

    if declared_type == "array":
        if (
            "min_items" in schema
            and len(value) < int(schema["min_items"])
        ):
            raise ValueError(
                f"{path} has fewer than min_items"
            )
        if (
            "max_items" in schema
            and len(value) > int(schema["max_items"])
        ):
            raise ValueError(
                f"{path} has more than max_items"
            )
        items = schema.get("items")
        if not isinstance(items, Mapping):
            raise ValueError(f"{path} array schema requires items")
        for index, item in enumerate(value):
            _validate_config_value(
                item,
                items,
                path=f"{path}[{index}]",
            )

    if declared_type == "object":
        properties = schema.get("properties", {})
        if not isinstance(properties, Mapping):
            raise ValueError(
                f"{path} properties must be a mapping"
            )
        required = schema.get("required", [])
        if not isinstance(required, list):
            raise ValueError(f"{path} required must be a list")
        missing = sorted(set(required) - set(value))
        if missing:
            raise ValueError(
                f"{path} is missing required keys: {missing}"
            )
        unknown = sorted(set(value) - set(properties))
        if unknown and not bool(
            schema.get("additional_properties", False)
        ):
            raise ValueError(
                f"{path} contains unknown keys: {unknown}"
            )
        for key, item in value.items():
            if key not in properties:
                continue
            item_schema = properties[key]
            if not isinstance(item_schema, Mapping):
                raise ValueError(
                    f"{path}.{key} schema must be a mapping"
                )
            _validate_config_value(
                item,
                item_schema,
                path=f"{path}.{key}",
            )


@dataclass(frozen=True)
class SolverManifest:
    """One admitted solver implementation and its public configuration."""

    solver_id: str
    solver_version: str
    domain: str
    algorithm: str
    service_url: str
    image_digest: str
    config_schema: Mapping[str, Any]
    default_config: Mapping[str, Any]
    min_budget_ms: int
    max_budget_ms: int
    capabilities: tuple[str, ...]
    safe_switch_boundaries: tuple[str, ...] = ()
    runtime: Mapping[str, Any] = field(default_factory=dict)
    resources: Mapping[str, Any] = field(default_factory=dict)
    admission_tier: str = "contract"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "solver_id",
            "solver_version",
            "algorithm",
            "service_url",
            "admission_tier",
        ):
            object.__setattr__(
                self,
                name,
                _nonempty(getattr(self, name), name),
            )
        try:
            domain = SolverDomain(str(self.domain)).value
        except ValueError as exc:
            raise ValueError("manifest domain is unsupported") from exc
        if domain == SolverDomain.JOINT.value:
            raise ValueError(
                "solver manifest must describe an atomic domain"
            )
        object.__setattr__(self, "domain", domain)
        if self.admission_tier not in _ADMISSION_TIERS:
            raise ValueError(
                "admission_tier must be one of: "
                f"{sorted(_ADMISSION_TIERS)}"
            )

        if not self.service_url.startswith(("http://", "https://")):
            raise ValueError(
                "service_url must use http or https"
            )
        digest = str(self.image_digest).strip().lower()
        if not _DIGEST_RE.fullmatch(digest):
            raise ValueError(
                "image_digest must be an immutable SHA256 digest"
            )
        object.__setattr__(self, "image_digest", digest)

        minimum = int(self.min_budget_ms)
        maximum = int(self.max_budget_ms)
        if minimum <= 0 or maximum < minimum:
            raise ValueError("manifest budget range is invalid")
        object.__setattr__(self, "min_budget_ms", minimum)
        object.__setattr__(self, "max_budget_ms", maximum)

        normalized_capabilities = tuple(
            sorted(
                {
                    _capability_value(item)
                    for item in self.capabilities
                }
            )
        )
        object.__setattr__(
            self,
            "capabilities",
            normalized_capabilities,
        )
        boundaries = tuple(
            sorted(
                {
                    _nonempty(item, "safe switch boundary")
                    for item in self.safe_switch_boundaries
                }
            )
        )
        object.__setattr__(
            self,
            "safe_switch_boundaries",
            boundaries,
        )

        for name in (
            "config_schema",
            "default_config",
            "runtime",
            "resources",
            "metadata",
        ):
            object.__setattr__(
                self,
                name,
                _json_mapping(getattr(self, name), name),
            )
        _validate_config_value(
            self.default_config,
            self.config_schema,
            path="config",
        )
        self._validate_runtime_contract()

    def _validate_runtime_contract(self) -> None:
        allowed = {
            "budget_binding",
            "cancel_ack_timeout_ms",
            "cancellation_grace_ms",
            "cooperative_finalize_reserve_ms",
            "poll_interval_ms",
            "require_solver_progress_trace",
            "seed_parameter",
            "timeout_grace_ms",
        }
        unknown = sorted(set(self.runtime) - allowed)
        if unknown:
            raise ValueError(
                f"runtime contains unknown keys: {unknown}"
            )
        for name in (
            "cancel_ack_timeout_ms",
            "cancellation_grace_ms",
            "cooperative_finalize_reserve_ms",
            "poll_interval_ms",
            "timeout_grace_ms",
        ):
            if name not in self.runtime:
                continue
            value = int(self.runtime[name])
            if value < 0 or (
                name
                in {
                    "cancel_ack_timeout_ms",
                    "cooperative_finalize_reserve_ms",
                    "poll_interval_ms",
                }
                and value <= 0
            ):
                raise ValueError(
                    f"runtime.{name} has an invalid value"
                )
        if not isinstance(
            self.runtime.get("require_solver_progress_trace", True),
            bool,
        ):
            raise ValueError(
                "runtime.require_solver_progress_trace must be boolean"
            )
        reserve = int(
            self.runtime.get(
                "cooperative_finalize_reserve_ms",
                0,
            )
        )
        poll = int(self.runtime.get("poll_interval_ms", 1))
        if reserve >= self.min_budget_ms:
            raise ValueError(
                "cooperative finalize reserve must be smaller than "
                "min_budget_ms"
            )
        if reserve > 0 and poll > reserve:
            raise ValueError(
                "poll interval cannot exceed finalize reserve"
            )
        seed_parameter = self.runtime.get("seed_parameter")
        if seed_parameter is not None:
            self._require_config_property(
                str(seed_parameter),
                expected_types={"integer"},
            )
        binding = self.runtime.get("budget_binding")
        if binding is None:
            return
        if not isinstance(binding, Mapping):
            raise ValueError(
                "runtime.budget_binding must be a mapping"
            )
        unknown_binding = sorted(
            set(binding) - {"parameter", "unit"}
        )
        if unknown_binding:
            raise ValueError(
                "runtime.budget_binding contains unknown keys: "
                f"{unknown_binding}"
            )
        parameter = _nonempty(
            binding.get("parameter"),
            "runtime.budget_binding.parameter",
        )
        unit = str(binding.get("unit", "")).strip()
        if unit not in {"milliseconds", "seconds"}:
            raise ValueError(
                "runtime budget binding unit must be milliseconds "
                "or seconds"
            )
        self._require_config_property(
            parameter,
            expected_types={"integer", "number"},
        )

    def _require_config_property(
        self,
        name: str,
        *,
        expected_types: set[str],
    ) -> None:
        properties = self.config_schema.get("properties", {})
        schema = properties.get(name)
        if not isinstance(schema, Mapping):
            raise ValueError(
                f"runtime parameter {name!r} is absent from config schema"
            )
        if schema.get("type") not in expected_types:
            raise ValueError(
                f"runtime parameter {name!r} has incompatible type"
            )

    def unsigned_dict(self) -> dict:
        return {
            "schema_version": SOLVER_MANIFEST_SCHEMA_VERSION,
            "solver_id": self.solver_id,
            "solver_version": self.solver_version,
            "domain": self.domain,
            "algorithm": self.algorithm,
            "service_url": self.service_url,
            "image_digest": self.image_digest,
            "config_schema": deepcopy(dict(self.config_schema)),
            "default_config": deepcopy(dict(self.default_config)),
            "min_budget_ms": self.min_budget_ms,
            "max_budget_ms": self.max_budget_ms,
            "capabilities": list(self.capabilities),
            "safe_switch_boundaries": list(
                self.safe_switch_boundaries
            ),
            "runtime": deepcopy(dict(self.runtime)),
            "resources": deepcopy(dict(self.resources)),
            "admission_tier": self.admission_tier,
            "metadata": deepcopy(dict(self.metadata)),
        }

    @property
    def manifest_hash(self) -> str:
        return _canonical_hash(self.unsigned_dict())

    def to_dict(self) -> dict:
        return {
            **self.unsigned_dict(),
            "manifest_hash": self.manifest_hash,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]):
        record = _json_mapping(value, "solver manifest")
        if record.pop("schema_version", None) != (
            SOLVER_MANIFEST_SCHEMA_VERSION
        ):
            raise ValueError("unsupported solver manifest schema")
        expected_hash = record.pop("manifest_hash", None)
        manifest = cls(**record)
        if (
            expected_hash is not None
            and str(expected_hash) != manifest.manifest_hash
        ):
            raise ValueError("solver manifest hash mismatch")
        return manifest

    @classmethod
    def from_path(cls, path: str | Path):
        manifest_path = Path(path)
        try:
            payload = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"cannot load solver manifest {manifest_path}"
            ) from exc
        return cls.from_dict(payload)

    def validate_budget(self, budget_ms: int) -> int:
        budget = int(budget_ms)
        if not self.min_budget_ms <= budget <= self.max_budget_ms:
            raise ValueError(
                f"budget_ms for {self.solver_id} must be within "
                f"[{self.min_budget_ms}, {self.max_budget_ms}]"
            )
        return budget

    def validate_config(
        self,
        config: Mapping[str, Any],
    ) -> dict:
        normalized = _json_mapping(config, "config")
        _validate_config_value(
            normalized,
            self.config_schema,
            path="config",
        )
        return normalized

    def option_config(
        self,
        overrides: Mapping[str, Any] | None = None,
    ) -> dict:
        config = deepcopy(dict(self.default_config))
        if overrides is not None:
            config.update(_json_mapping(overrides, "config overrides"))
        return self.validate_config(config)

    def execution_config(
        self,
        config: Mapping[str, Any],
        *,
        budget_ms: int,
        planning_seed: int,
    ) -> dict:
        budget = self.validate_budget(budget_ms)
        runtime_config = self.validate_config(config)
        seed_parameter = self.runtime.get("seed_parameter")
        if seed_parameter is not None:
            runtime_config[str(seed_parameter)] = int(planning_seed)
        binding = self.runtime.get("budget_binding")
        if isinstance(binding, Mapping):
            parameter = str(binding["parameter"])
            value: int | float = budget
            if binding["unit"] == "seconds":
                value = budget / 1000.0
            schema = self.config_schema["properties"][parameter]
            if schema["type"] == "integer":
                value = int(math.ceil(float(value)))
            runtime_config[parameter] = value
        return self.validate_config(runtime_config)

    def create_option(
        self,
        *,
        budget_ms: int,
        config_overrides: Mapping[str, Any] | None = None,
        prior_score: float = 0.0,
        required_capabilities: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> SolverOption:
        budget = self.validate_budget(budget_ms)
        required = tuple(
            sorted(
                {
                    _capability_value(item)
                    for item in required_capabilities
                }
            )
        )
        missing = sorted(set(required) - set(self.capabilities))
        if missing:
            raise ValueError(
                f"{self.solver_id} lacks capabilities: {missing}"
            )
        config = self.option_config(config_overrides)
        option_payload = {
            "manifest_hash": self.manifest_hash,
            "config": config,
            "budget_ms": budget,
            "required_capabilities": list(required),
        }
        option_id = (
            f"{self.solver_id}:{_canonical_hash(option_payload)[:20]}"
        )
        return SolverOption(
            option_id=option_id,
            solver_id=self.solver_id,
            solver_version=self.solver_version,
            domain=self.domain,
            config=config,
            budget_ms=budget,
            prior_score=prior_score,
            required_capabilities=required,
            metadata={
                "manifest_hash": self.manifest_hash,
                "image_digest": self.image_digest,
                "admission_tier": self.admission_tier,
                **(
                    {}
                    if metadata is None
                    else _json_mapping(metadata, "option metadata")
                ),
            },
        )

    def validate_option(self, option: SolverOption) -> None:
        if not isinstance(option, SolverOption):
            raise TypeError("manifest requires a SolverOption")
        if (
            option.solver_id != self.solver_id
            or option.solver_version != self.solver_version
            or option.domain != self.domain
        ):
            raise ValueError(
                "solver option identity does not match manifest"
            )
        self.validate_budget(option.budget_ms)
        self.validate_config(option.config)
        missing = sorted(
            set(option.required_capabilities)
            - set(self.capabilities)
        )
        if missing:
            raise ValueError(
                f"solver option requires missing capabilities: {missing}"
            )
        option_manifest_hash = option.metadata.get("manifest_hash")
        if (
            option_manifest_hash is not None
            and option_manifest_hash != self.manifest_hash
        ):
            raise ValueError(
                "solver option manifest hash does not match catalog"
            )
