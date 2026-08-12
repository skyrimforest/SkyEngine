"""Typed contracts for auditable multi-stage solver orchestration.

This module defines data and capability contracts only. It does not claim that
the current FJSP or MAPF services support checkpointing or warm starts.
Unknown transfers are denied by default.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
import re
from typing import Any


PORTABLE_INCUMBENT_SCHEMA_VERSION = (
    "skycausal.portable-incumbent-bundle.v1"
)
NATIVE_CHECKPOINT_SCHEMA_VERSION = (
    "skycausal.native-solver-checkpoint.v1"
)
ADAPTER_DESCRIPTOR_SCHEMA_VERSION = (
    "skycausal.solver-adapter-descriptor.v1"
)
ADAPTER_OPERATION_AUDIT_SCHEMA_VERSION = (
    "skycausal.solver-adapter-operation-audit.v1"
)
COMPATIBILITY_MATRIX_SCHEMA_VERSION = (
    "skycausal.solver-compatibility-matrix.v1"
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FEASIBILITY_STATUSES = {
    "certified",
    "feasible_unverified",
    "infeasible",
    "unknown",
}
_RELATIONSHIPS = {"same_domain", "pipeline"}


class SolverDomain(str, Enum):
    FJSP = "fjsp"
    MAPF = "mapf"
    JOINT = "joint"


class AdapterCapability(str, Enum):
    START = "start"
    OBSERVE = "observe"
    EXPORT_INCUMBENT = "export_incumbent"
    IMPORT_WARM_START = "import_warm_start"
    NATIVE_CHECKPOINT = "native_checkpoint"
    NATIVE_RESUME = "native_resume"
    CONTINUE_RUN = "continue_run"
    START_RUN = "start_run"
    AWAIT_RUN = "await_run"
    LIVE_OBSERVE = "live_observe"
    REQUEST_STOP = "request_stop"
    STOP = "stop"
    CLEANUP = "cleanup"
    AUDIT = "audit"


class TransitionMode(str, Enum):
    UNINTERRUPTED = "uninterrupted"
    NATIVE_CHECKPOINT_RESUME = "native_checkpoint_resume"
    COLD_SWITCH = "cold_switch"
    WARM_SWITCH = "warm_switch"


class OperationStatus(str, Enum):
    COMPLETED = "completed"
    RUNNING = "running"
    REJECTED = "rejected"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"
    CANCELLED = "cancelled"
    HARD_DEADLINE = "hard_deadline"


def _nonempty(value: Any, name: str) -> str:
    if value is None or not str(value).strip():
        raise ValueError(f"{name} must not be empty")
    return str(value).strip()


def _enum_value(value: Any, enum_type, name: str) -> str:
    raw = value.value if isinstance(value, enum_type) else str(value)
    try:
        return enum_type(raw).value
    except ValueError as exc:
        allowed = ", ".join(item.value for item in enum_type)
        raise ValueError(f"{name} must be one of: {allowed}") from exc


def _finite_float(value: Any, name: str) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be a finite number")
    return normalized


def _sha256(value: Any, name: str) -> str:
    normalized = _nonempty(value, name).lower()
    if normalized.startswith("sha256:"):
        normalized = normalized.removeprefix("sha256:")
    if not _SHA256_RE.fullmatch(normalized):
        raise ValueError(f"{name} must be a SHA256 digest")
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
        raise ValueError(f"{name} must contain finite JSON data") from exc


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


@dataclass(frozen=True)
class PortableIncumbentBundle:
    """Cross-solver state that can be independently validated."""

    domain: str
    problem_hash: str
    snapshot_hash: str
    scope_hash: str
    incumbent_id: str
    payload: Mapping[str, Any]
    objective_name: str
    objective_value: float
    producer_solver: str
    producer_config_hash: str
    created_at_monotonic_ns: int
    feasibility_status: str = "unknown"
    feasibility_certificate: Mapping[str, Any] = field(
        default_factory=dict
    )
    certificate_scope: str | None = None
    certificate_hash: str | None = None
    parent_incumbent_id: str | None = None
    lower_bound: float | None = None
    bound_scope: str | None = None
    bound_source: str | None = None
    bound_assumption_hash: str | None = None
    optimality_gap: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        domain = _enum_value(self.domain, SolverDomain, "domain")
        object.__setattr__(self, "domain", domain)
        for name in ("problem_hash", "snapshot_hash", "scope_hash"):
            object.__setattr__(
                self,
                name,
                _sha256(getattr(self, name), name),
            )
        object.__setattr__(
            self,
            "producer_config_hash",
            _sha256(
                self.producer_config_hash,
                "producer_config_hash",
            ),
        )
        object.__setattr__(
            self,
            "incumbent_id",
            _nonempty(self.incumbent_id, "incumbent_id"),
        )
        object.__setattr__(
            self,
            "objective_name",
            _nonempty(self.objective_name, "objective_name"),
        )
        object.__setattr__(
            self,
            "objective_value",
            _finite_float(self.objective_value, "objective_value"),
        )
        object.__setattr__(
            self,
            "producer_solver",
            _nonempty(self.producer_solver, "producer_solver"),
        )
        if int(self.created_at_monotonic_ns) < 0:
            raise ValueError(
                "created_at_monotonic_ns must not be negative"
            )
        object.__setattr__(
            self,
            "created_at_monotonic_ns",
            int(self.created_at_monotonic_ns),
        )

        payload = _json_mapping(self.payload, "payload")
        if domain == SolverDomain.FJSP.value and not (
            payload.get("schedule")
            or payload.get("machine_assignments")
        ):
            raise ValueError(
                "FJSP bundle requires schedule or machine_assignments"
            )
        if (
            domain == SolverDomain.MAPF.value
            and not payload.get("agv_paths")
        ):
            raise ValueError("MAPF bundle requires agv_paths")
        if domain == SolverDomain.JOINT.value and not (
            (payload.get("schedule") or payload.get("machine_assignments"))
            and payload.get("agv_paths")
        ):
            raise ValueError(
                "joint bundle requires schedule and agv_paths"
            )
        object.__setattr__(self, "payload", payload)
        object.__setattr__(
            self,
            "metadata",
            _json_mapping(self.metadata, "metadata"),
        )

        feasibility_status = str(self.feasibility_status)
        if feasibility_status not in _FEASIBILITY_STATUSES:
            allowed = ", ".join(sorted(_FEASIBILITY_STATUSES))
            raise ValueError(
                f"feasibility_status must be one of: {allowed}"
            )
        object.__setattr__(
            self,
            "feasibility_status",
            feasibility_status,
        )
        certificate = _json_mapping(
            self.feasibility_certificate,
            "feasibility_certificate",
        )
        object.__setattr__(
            self,
            "feasibility_certificate",
            certificate,
        )
        if feasibility_status == "certified":
            if not certificate:
                raise ValueError(
                    "certified bundle requires feasibility_certificate"
                )
            object.__setattr__(
                self,
                "certificate_scope",
                _nonempty(
                    self.certificate_scope,
                    "certificate_scope",
                ),
            )
            certificate_hash = _sha256(
                self.certificate_hash,
                "certificate_hash",
            )
            if certificate_hash != _canonical_hash(certificate):
                raise ValueError(
                    "certificate_hash does not match certificate"
                )
            object.__setattr__(
                self,
                "certificate_hash",
                certificate_hash,
            )
        elif self.certificate_hash is not None:
            object.__setattr__(
                self,
                "certificate_hash",
                _sha256(
                    self.certificate_hash,
                    "certificate_hash",
                ),
            )

        if self.parent_incumbent_id is not None:
            object.__setattr__(
                self,
                "parent_incumbent_id",
                _nonempty(
                    self.parent_incumbent_id,
                    "parent_incumbent_id",
                ),
            )

        bound_fields = (
            self.bound_scope,
            self.bound_source,
            self.bound_assumption_hash,
        )
        if self.lower_bound is None:
            if any(value is not None for value in bound_fields):
                raise ValueError(
                    "bound metadata requires lower_bound"
                )
        else:
            object.__setattr__(
                self,
                "lower_bound",
                _finite_float(self.lower_bound, "lower_bound"),
            )
            object.__setattr__(
                self,
                "bound_scope",
                _nonempty(self.bound_scope, "bound_scope"),
            )
            object.__setattr__(
                self,
                "bound_source",
                _nonempty(self.bound_source, "bound_source"),
            )
            object.__setattr__(
                self,
                "bound_assumption_hash",
                _sha256(
                    self.bound_assumption_hash,
                    "bound_assumption_hash",
                ),
            )
        if self.optimality_gap is not None:
            gap = _finite_float(self.optimality_gap, "optimality_gap")
            if gap < 0:
                raise ValueError("optimality_gap must not be negative")
            object.__setattr__(self, "optimality_gap", gap)

    def unsigned_dict(self) -> dict:
        return {
            "schema_version": PORTABLE_INCUMBENT_SCHEMA_VERSION,
            "domain": self.domain,
            "problem_hash": self.problem_hash,
            "snapshot_hash": self.snapshot_hash,
            "scope_hash": self.scope_hash,
            "incumbent_id": self.incumbent_id,
            "parent_incumbent_id": self.parent_incumbent_id,
            "payload": deepcopy(dict(self.payload)),
            "objective_name": self.objective_name,
            "objective_value": self.objective_value,
            "lower_bound": self.lower_bound,
            "bound_scope": self.bound_scope,
            "bound_source": self.bound_source,
            "bound_assumption_hash": self.bound_assumption_hash,
            "optimality_gap": self.optimality_gap,
            "feasibility_status": self.feasibility_status,
            "feasibility_certificate": deepcopy(
                dict(self.feasibility_certificate)
            ),
            "certificate_scope": self.certificate_scope,
            "certificate_hash": self.certificate_hash,
            "producer_solver": self.producer_solver,
            "producer_config_hash": self.producer_config_hash,
            "created_at_monotonic_ns": self.created_at_monotonic_ns,
            "metadata": deepcopy(dict(self.metadata)),
        }

    @property
    def bundle_hash(self) -> str:
        return _canonical_hash(self.unsigned_dict())

    def to_dict(self) -> dict:
        return {
            **self.unsigned_dict(),
            "bundle_hash": self.bundle_hash,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]):
        record = _json_mapping(value, "portable incumbent record")
        if record.pop("schema_version", None) != (
            PORTABLE_INCUMBENT_SCHEMA_VERSION
        ):
            raise ValueError("unsupported portable incumbent schema")
        expected_hash = _sha256(
            record.pop("bundle_hash", None),
            "bundle_hash",
        )
        bundle = cls(**record)
        if bundle.bundle_hash != expected_hash:
            raise ValueError("portable incumbent bundle hash mismatch")
        return bundle


@dataclass(frozen=True)
class NativeSolverCheckpoint:
    """Opaque checkpoint that can only resume the same solver contract."""

    domain: str
    solver_id: str
    solver_version: str
    config_hash: str
    problem_hash: str
    snapshot_hash: str
    checkpoint_uri: str
    checkpoint_sha256: str
    created_at_monotonic_ns: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "domain",
            _enum_value(self.domain, SolverDomain, "domain"),
        )
        for name in ("solver_id", "solver_version", "checkpoint_uri"):
            object.__setattr__(
                self,
                name,
                _nonempty(getattr(self, name), name),
            )
        for name in (
            "config_hash",
            "problem_hash",
            "snapshot_hash",
            "checkpoint_sha256",
        ):
            object.__setattr__(
                self,
                name,
                _sha256(getattr(self, name), name),
            )
        if int(self.created_at_monotonic_ns) < 0:
            raise ValueError(
                "created_at_monotonic_ns must not be negative"
            )
        object.__setattr__(
            self,
            "created_at_monotonic_ns",
            int(self.created_at_monotonic_ns),
        )
        object.__setattr__(
            self,
            "metadata",
            _json_mapping(self.metadata, "metadata"),
        )

    def unsigned_dict(self) -> dict:
        return {
            "schema_version": NATIVE_CHECKPOINT_SCHEMA_VERSION,
            "domain": self.domain,
            "solver_id": self.solver_id,
            "solver_version": self.solver_version,
            "config_hash": self.config_hash,
            "problem_hash": self.problem_hash,
            "snapshot_hash": self.snapshot_hash,
            "checkpoint_uri": self.checkpoint_uri,
            "checkpoint_sha256": self.checkpoint_sha256,
            "created_at_monotonic_ns": self.created_at_monotonic_ns,
            "metadata": deepcopy(dict(self.metadata)),
        }

    @property
    def checkpoint_record_hash(self) -> str:
        return _canonical_hash(self.unsigned_dict())

    def to_dict(self) -> dict:
        return {
            **self.unsigned_dict(),
            "checkpoint_record_hash": self.checkpoint_record_hash,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]):
        record = _json_mapping(value, "native checkpoint record")
        if record.pop("schema_version", None) != (
            NATIVE_CHECKPOINT_SCHEMA_VERSION
        ):
            raise ValueError("unsupported native checkpoint schema")
        expected_hash = _sha256(
            record.pop("checkpoint_record_hash", None),
            "checkpoint_record_hash",
        )
        checkpoint = cls(**record)
        if checkpoint.checkpoint_record_hash != expected_hash:
            raise ValueError("native checkpoint record hash mismatch")
        return checkpoint


@dataclass(frozen=True)
class SolverAdapterDescriptor:
    """Static, versioned declaration of an orchestration adapter."""

    solver_id: str
    solver_version: str
    domain: str
    config_hash: str
    capabilities: frozenset[str] = frozenset()
    portable_bundle_schema_versions: tuple[str, ...] = ()
    native_checkpoint_schema_versions: tuple[str, ...] = ()
    safe_switch_boundaries: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "solver_id",
            _nonempty(self.solver_id, "solver_id"),
        )
        object.__setattr__(
            self,
            "solver_version",
            _nonempty(self.solver_version, "solver_version"),
        )
        object.__setattr__(
            self,
            "domain",
            _enum_value(self.domain, SolverDomain, "domain"),
        )
        object.__setattr__(
            self,
            "config_hash",
            _sha256(self.config_hash, "config_hash"),
        )
        normalized_capabilities = frozenset(
            _enum_value(
                capability,
                AdapterCapability,
                "capability",
            )
            for capability in self.capabilities
        )
        object.__setattr__(
            self,
            "capabilities",
            normalized_capabilities,
        )
        object.__setattr__(
            self,
            "portable_bundle_schema_versions",
            tuple(
                _nonempty(version, "portable bundle schema version")
                for version in self.portable_bundle_schema_versions
            ),
        )
        object.__setattr__(
            self,
            "native_checkpoint_schema_versions",
            tuple(
                _nonempty(version, "native checkpoint schema version")
                for version in self.native_checkpoint_schema_versions
            ),
        )
        object.__setattr__(
            self,
            "safe_switch_boundaries",
            tuple(
                _nonempty(boundary, "safe switch boundary")
                for boundary in self.safe_switch_boundaries
            ),
        )
        object.__setattr__(
            self,
            "metadata",
            _json_mapping(self.metadata, "metadata"),
        )

    def supports(self, capability: str | AdapterCapability) -> bool:
        normalized = _enum_value(
            capability,
            AdapterCapability,
            "capability",
        )
        return normalized in self.capabilities

    def missing_capabilities(
        self,
        required: Sequence[str | AdapterCapability],
    ) -> tuple[str, ...]:
        missing = {
            _enum_value(item, AdapterCapability, "capability")
            for item in required
            if not self.supports(item)
        }
        return tuple(sorted(missing))

    def to_dict(self) -> dict:
        payload = {
            "schema_version": ADAPTER_DESCRIPTOR_SCHEMA_VERSION,
            "solver_id": self.solver_id,
            "solver_version": self.solver_version,
            "domain": self.domain,
            "config_hash": self.config_hash,
            "capabilities": sorted(self.capabilities),
            "portable_bundle_schema_versions": list(
                self.portable_bundle_schema_versions
            ),
            "native_checkpoint_schema_versions": list(
                self.native_checkpoint_schema_versions
            ),
            "safe_switch_boundaries": list(
                self.safe_switch_boundaries
            ),
            "metadata": deepcopy(dict(self.metadata)),
        }
        return {**payload, "descriptor_hash": _canonical_hash(payload)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]):
        record = _json_mapping(value, "adapter descriptor record")
        if record.pop("schema_version", None) != (
            ADAPTER_DESCRIPTOR_SCHEMA_VERSION
        ):
            raise ValueError("unsupported adapter descriptor schema")
        expected_hash = _sha256(
            record.pop("descriptor_hash", None),
            "descriptor_hash",
        )
        capabilities = frozenset(record.pop("capabilities", ()))
        portable_versions = tuple(
            record.pop("portable_bundle_schema_versions", ())
        )
        native_versions = tuple(
            record.pop("native_checkpoint_schema_versions", ())
        )
        safe_boundaries = tuple(
            record.pop("safe_switch_boundaries", ())
        )
        descriptor = cls(
            **record,
            capabilities=capabilities,
            portable_bundle_schema_versions=portable_versions,
            native_checkpoint_schema_versions=native_versions,
            safe_switch_boundaries=safe_boundaries,
        )
        if descriptor.to_dict()["descriptor_hash"] != expected_hash:
            raise ValueError("adapter descriptor hash mismatch")
        return descriptor


@dataclass(frozen=True)
class AdapterOperationAudit:
    """Audited result of exactly one adapter operation."""

    solver_id: str
    operation: str
    supported: bool
    status: str
    started_at_monotonic_ns: int
    completed_at_monotonic_ns: int
    service_time_ms: float = 0.0
    request_ids: tuple[str, ...] = ()
    session_ids: tuple[str, ...] = ()
    input_hash: str | None = None
    output_hash: str | None = None
    deadline_audit: Mapping[str, Any] = field(default_factory=dict)
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "solver_id",
            _nonempty(self.solver_id, "solver_id"),
        )
        object.__setattr__(
            self,
            "operation",
            _enum_value(
                self.operation,
                AdapterCapability,
                "operation",
            ),
        )
        status = _enum_value(
            self.status,
            OperationStatus,
            "status",
        )
        object.__setattr__(self, "status", status)
        if not self.supported and status != OperationStatus.UNSUPPORTED.value:
            raise ValueError(
                "unsupported operation must use unsupported status"
            )
        if self.supported and status == OperationStatus.UNSUPPORTED.value:
            raise ValueError(
                "supported operation cannot use unsupported status"
            )
        started = int(self.started_at_monotonic_ns)
        completed = int(self.completed_at_monotonic_ns)
        if started < 0 or completed < started:
            raise ValueError("operation timestamps are not monotonic")
        object.__setattr__(
            self,
            "started_at_monotonic_ns",
            started,
        )
        object.__setattr__(
            self,
            "completed_at_monotonic_ns",
            completed,
        )
        service_time_ms = _finite_float(
            self.service_time_ms,
            "service_time_ms",
        )
        if service_time_ms < 0:
            raise ValueError("service_time_ms must not be negative")
        object.__setattr__(
            self,
            "service_time_ms",
            service_time_ms,
        )
        object.__setattr__(
            self,
            "request_ids",
            tuple(
                _nonempty(value, "request_id")
                for value in self.request_ids
            ),
        )
        object.__setattr__(
            self,
            "session_ids",
            tuple(
                _nonempty(value, "session_id")
                for value in self.session_ids
            ),
        )
        for name in ("input_hash", "output_hash"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self,
                    name,
                    _sha256(value, name),
                )
        object.__setattr__(
            self,
            "deadline_audit",
            _json_mapping(
                self.deadline_audit,
                "deadline_audit",
            ),
        )
        object.__setattr__(
            self,
            "details",
            _json_mapping(self.details, "details"),
        )

    @property
    def wall_time_ms(self) -> float:
        return (
            self.completed_at_monotonic_ns
            - self.started_at_monotonic_ns
        ) / 1_000_000.0

    def to_dict(self) -> dict:
        payload = {
            "schema_version": (
                ADAPTER_OPERATION_AUDIT_SCHEMA_VERSION
            ),
            "solver_id": self.solver_id,
            "operation": self.operation,
            "supported": bool(self.supported),
            "status": self.status,
            "started_at_monotonic_ns": (
                self.started_at_monotonic_ns
            ),
            "completed_at_monotonic_ns": (
                self.completed_at_monotonic_ns
            ),
            "wall_time_ms": self.wall_time_ms,
            "service_time_ms": self.service_time_ms,
            "request_ids": list(self.request_ids),
            "session_ids": list(self.session_ids),
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "deadline_audit": deepcopy(dict(self.deadline_audit)),
            "details": deepcopy(dict(self.details)),
        }
        return {**payload, "audit_hash": _canonical_hash(payload)}


class SolverOrchestrationAdapter(ABC):
    """Required adapter surface for future orchestration experiments."""

    @property
    @abstractmethod
    def descriptor(self) -> SolverAdapterDescriptor:
        """Return the immutable capability declaration."""

    @abstractmethod
    def start(
        self,
        problem: Mapping[str, Any],
        budget_context: Mapping[str, Any],
    ) -> AdapterOperationAudit:
        """Start a solver session."""

    @abstractmethod
    def observe(self) -> tuple[Mapping[str, Any], AdapterOperationAudit]:
        """Read current solver progress without changing semantics."""

    @abstractmethod
    def export_incumbent(
        self,
    ) -> tuple[PortableIncumbentBundle | None, AdapterOperationAudit]:
        """Export portable state or explicitly reject the operation."""

    @abstractmethod
    def import_warm_start(
        self,
        bundle: PortableIncumbentBundle,
    ) -> AdapterOperationAudit:
        """Validate and import portable state."""

    @abstractmethod
    def native_checkpoint(
        self,
    ) -> tuple[NativeSolverCheckpoint | None, AdapterOperationAudit]:
        """Checkpoint solver-private state."""

    @abstractmethod
    def native_resume(
        self,
        checkpoint: NativeSolverCheckpoint,
    ) -> AdapterOperationAudit:
        """Resume the same solver contract from private state."""

    @abstractmethod
    def continue_run(
        self,
        delta_budget_ms: int,
    ) -> AdapterOperationAudit:
        """Continue the active solver for an admitted budget."""

    @abstractmethod
    def start_run(
        self,
        delta_budget_ms: int,
    ) -> AdapterOperationAudit:
        """Start a non-blocking solver run."""

    @abstractmethod
    def await_run(
        self,
        timeout_ms: int | None = None,
    ) -> AdapterOperationAudit:
        """Wait for a non-blocking solver run to finish."""

    @abstractmethod
    def request_stop(self, reason: str) -> AdapterOperationAudit:
        """Request cooperative finalization of the current incumbent."""

    @abstractmethod
    def stop(self, reason: str) -> AdapterOperationAudit:
        """Stop further solver mutation."""

    @abstractmethod
    def cleanup(self) -> AdapterOperationAudit:
        """Release requests, sessions and owned caches."""

    @abstractmethod
    def audit(self) -> AdapterOperationAudit:
        """Return a final operation and resource audit."""


@dataclass(frozen=True)
class SolverTransferRule:
    source_solver: str
    target_solver: str
    transition_mode: str
    allowed: bool
    relationship: str = "same_domain"
    portable_schema_version: str | None = None
    safe_switch_boundary: str | None = None
    reason: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_solver",
            _nonempty(self.source_solver, "source_solver"),
        )
        object.__setattr__(
            self,
            "target_solver",
            _nonempty(self.target_solver, "target_solver"),
        )
        object.__setattr__(
            self,
            "transition_mode",
            _enum_value(
                self.transition_mode,
                TransitionMode,
                "transition_mode",
            ),
        )
        relationship = str(self.relationship)
        if relationship not in _RELATIONSHIPS:
            allowed = ", ".join(sorted(_RELATIONSHIPS))
            raise ValueError(
                f"relationship must be one of: {allowed}"
            )
        object.__setattr__(self, "relationship", relationship)
        if not self.allowed:
            object.__setattr__(
                self,
                "reason",
                _nonempty(self.reason, "denial reason"),
            )
        if self.portable_schema_version is not None:
            object.__setattr__(
                self,
                "portable_schema_version",
                _nonempty(
                    self.portable_schema_version,
                    "portable_schema_version",
                ),
            )
        if self.safe_switch_boundary is not None:
            object.__setattr__(
                self,
                "safe_switch_boundary",
                _nonempty(
                    self.safe_switch_boundary,
                    "safe_switch_boundary",
                ),
            )
        object.__setattr__(
            self,
            "metadata",
            _json_mapping(self.metadata, "metadata"),
        )

    @property
    def key(self) -> tuple[str, str, str]:
        return (
            self.source_solver,
            self.target_solver,
            self.transition_mode,
        )

    def to_dict(self) -> dict:
        return {
            "source_solver": self.source_solver,
            "target_solver": self.target_solver,
            "transition_mode": self.transition_mode,
            "allowed": bool(self.allowed),
            "relationship": self.relationship,
            "portable_schema_version": (
                self.portable_schema_version
            ),
            "safe_switch_boundary": self.safe_switch_boundary,
            "reason": self.reason,
            "metadata": deepcopy(dict(self.metadata)),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]):
        return cls(**_json_mapping(value, "solver transfer rule"))


@dataclass(frozen=True)
class CompatibilityDecision:
    source_solver: str
    target_solver: str
    transition_mode: str
    allowed: bool
    reasons: tuple[str, ...]
    rule: Mapping[str, Any] | None

    def to_dict(self) -> dict:
        return {
            "source_solver": self.source_solver,
            "target_solver": self.target_solver,
            "transition_mode": self.transition_mode,
            "allowed": bool(self.allowed),
            "reasons": list(self.reasons),
            "rule": (
                None
                if self.rule is None
                else deepcopy(dict(self.rule))
            ),
        }


class SolverCompatibilityMatrix:
    """Versioned, directed and deny-by-default transfer grammar."""

    _COMMON_FINALIZATION = (
        AdapterCapability.STOP,
        AdapterCapability.CLEANUP,
        AdapterCapability.AUDIT,
    )

    def __init__(
        self,
        *,
        version: str,
        descriptors: Sequence[SolverAdapterDescriptor],
        rules: Sequence[SolverTransferRule],
    ):
        self.version = _nonempty(version, "version")
        descriptor_list = tuple(descriptors)
        names = [item.solver_id for item in descriptor_list]
        if len(names) != len(set(names)):
            raise ValueError(
                "compatibility matrix has duplicate solver_id"
            )
        self._descriptors = {
            item.solver_id: item for item in descriptor_list
        }
        rule_list = tuple(rules)
        keys = [item.key for item in rule_list]
        if len(keys) != len(set(keys)):
            raise ValueError(
                "compatibility matrix has duplicate transfer rule"
            )
        self._rules = {item.key: item for item in rule_list}
        for rule in rule_list:
            self._validate_registered_rule(rule)

    @property
    def descriptors(self) -> tuple[SolverAdapterDescriptor, ...]:
        return tuple(self._descriptors.values())

    @property
    def rules(self) -> tuple[SolverTransferRule, ...]:
        return tuple(self._rules.values())

    def _descriptor(self, solver_id: str) -> SolverAdapterDescriptor:
        try:
            return self._descriptors[solver_id]
        except KeyError as exc:
            raise ValueError(
                f"unregistered solver: {solver_id!r}"
            ) from exc

    @staticmethod
    def _requirements(
        transition_mode: str,
    ) -> tuple[
        tuple[AdapterCapability, ...],
        tuple[AdapterCapability, ...],
    ]:
        mode = TransitionMode(transition_mode)
        finalization = SolverCompatibilityMatrix._COMMON_FINALIZATION
        if mode is TransitionMode.UNINTERRUPTED:
            return (
                (
                    AdapterCapability.START,
                    AdapterCapability.OBSERVE,
                    AdapterCapability.CONTINUE_RUN,
                    *finalization,
                ),
                (),
            )
        if mode is TransitionMode.NATIVE_CHECKPOINT_RESUME:
            return (
                (
                    AdapterCapability.START,
                    AdapterCapability.OBSERVE,
                    AdapterCapability.NATIVE_CHECKPOINT,
                    AdapterCapability.NATIVE_RESUME,
                    AdapterCapability.CONTINUE_RUN,
                    *finalization,
                ),
                (),
            )
        if mode is TransitionMode.COLD_SWITCH:
            return (
                (
                    AdapterCapability.START,
                    AdapterCapability.OBSERVE,
                    AdapterCapability.CONTINUE_RUN,
                    *finalization,
                ),
                (
                    AdapterCapability.START,
                    AdapterCapability.OBSERVE,
                    AdapterCapability.CONTINUE_RUN,
                    *finalization,
                ),
            )
        return (
            (
                AdapterCapability.START,
                AdapterCapability.OBSERVE,
                AdapterCapability.CONTINUE_RUN,
                AdapterCapability.EXPORT_INCUMBENT,
                *finalization,
            ),
            (
                AdapterCapability.START,
                AdapterCapability.OBSERVE,
                AdapterCapability.CONTINUE_RUN,
                AdapterCapability.IMPORT_WARM_START,
                *finalization,
            ),
        )

    def _rule_errors(
        self,
        rule: SolverTransferRule,
    ) -> tuple[str, ...]:
        source = self._descriptor(rule.source_solver)
        target = self._descriptor(rule.target_solver)
        errors = []
        mode = TransitionMode(rule.transition_mode)

        if mode in {
            TransitionMode.UNINTERRUPTED,
            TransitionMode.NATIVE_CHECKPOINT_RESUME,
        } and source.solver_id != target.solver_id:
            errors.append("same_solver_required")

        if rule.relationship == "same_domain" and (
            source.domain != target.domain
        ):
            errors.append("same_domain_required")

        source_required, target_required = self._requirements(
            rule.transition_mode
        )
        for capability in source.missing_capabilities(source_required):
            errors.append(f"source_missing:{capability}")
        for capability in target.missing_capabilities(target_required):
            errors.append(f"target_missing:{capability}")

        if mode is TransitionMode.NATIVE_CHECKPOINT_RESUME:
            if not source.native_checkpoint_schema_versions:
                errors.append("native_checkpoint_schema_missing")

        if mode is TransitionMode.WARM_SWITCH:
            if rule.portable_schema_version is None:
                errors.append("portable_schema_not_frozen")
            else:
                if rule.portable_schema_version not in (
                    source.portable_bundle_schema_versions
                ):
                    errors.append(
                        "source_portable_schema_unsupported"
                    )
                if rule.portable_schema_version not in (
                    target.portable_bundle_schema_versions
                ):
                    errors.append(
                        "target_portable_schema_unsupported"
                    )
            if rule.safe_switch_boundary is None:
                errors.append("safe_switch_boundary_not_frozen")
            else:
                if rule.safe_switch_boundary not in (
                    source.safe_switch_boundaries
                ):
                    errors.append(
                        "source_safe_boundary_unsupported"
                    )
                if rule.safe_switch_boundary not in (
                    target.safe_switch_boundaries
                ):
                    errors.append(
                        "target_safe_boundary_unsupported"
                    )
        return tuple(sorted(set(errors)))

    def _validate_registered_rule(
        self,
        rule: SolverTransferRule,
    ) -> None:
        errors = self._rule_errors(rule)
        if rule.allowed and errors:
            raise ValueError(
                f"invalid allowed rule {rule.key!r}: "
                + ", ".join(errors)
            )

    def evaluate(
        self,
        source_solver: str,
        target_solver: str,
        transition_mode: str | TransitionMode,
    ) -> CompatibilityDecision:
        source = _nonempty(source_solver, "source_solver")
        target = _nonempty(target_solver, "target_solver")
        mode = _enum_value(
            transition_mode,
            TransitionMode,
            "transition_mode",
        )
        if source not in self._descriptors:
            return CompatibilityDecision(
                source,
                target,
                mode,
                False,
                ("source_not_registered",),
                None,
            )
        if target not in self._descriptors:
            return CompatibilityDecision(
                source,
                target,
                mode,
                False,
                ("target_not_registered",),
                None,
            )
        rule = self._rules.get((source, target, mode))
        if rule is None:
            return CompatibilityDecision(
                source,
                target,
                mode,
                False,
                ("rule_not_registered",),
                None,
            )
        if not rule.allowed:
            return CompatibilityDecision(
                source,
                target,
                mode,
                False,
                (str(rule.reason),),
                rule.to_dict(),
            )
        errors = self._rule_errors(rule)
        return CompatibilityDecision(
            source,
            target,
            mode,
            not errors,
            errors,
            rule.to_dict(),
        )

    def to_dict(self) -> dict:
        payload = {
            "schema_version": COMPATIBILITY_MATRIX_SCHEMA_VERSION,
            "version": self.version,
            "descriptors": [
                descriptor.to_dict()
                for descriptor in self.descriptors
            ],
            "rules": [rule.to_dict() for rule in self.rules],
        }
        return {**payload, "matrix_hash": _canonical_hash(payload)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]):
        record = _json_mapping(value, "compatibility matrix record")
        if record.pop("schema_version", None) != (
            COMPATIBILITY_MATRIX_SCHEMA_VERSION
        ):
            raise ValueError("unsupported compatibility matrix schema")
        expected_hash = _sha256(
            record.pop("matrix_hash", None),
            "matrix_hash",
        )
        descriptors = tuple(
            SolverAdapterDescriptor.from_dict(item)
            for item in record.pop("descriptors", ())
        )
        rules = tuple(
            SolverTransferRule.from_dict(item)
            for item in record.pop("rules", ())
        )
        matrix = cls(
            descriptors=descriptors,
            rules=rules,
            **record,
        )
        if matrix.to_dict()["matrix_hash"] != expected_hash:
            raise ValueError("compatibility matrix hash mismatch")
        return matrix
