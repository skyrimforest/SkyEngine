"""Strict contracts for Flat Root Teacher paired-cost data."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contracts import (
    DecisionTransition,
    _json_copy,
    _mapping,
    _nonempty,
    _sha256,
    _strict_mapping,
    _string_tuple,
    canonical_sha256,
    read_json,
    write_json,
)


FLAT_ROOT_TEACHER_PROTOCOL_VERSION = (
    "skycausal.flat-root-teacher-protocol.v1"
)
FLAT_ROOT_TEACHER_BRANCH_SCHEMA_VERSION = (
    "skycausal.flat-root-teacher-branch.v1"
)
FLAT_ROOT_TEACHER_GROUP_SCHEMA_VERSION = (
    "skycausal.flat-root-teacher-group.v1"
)
FLAT_ROOT_FEATURE_SCHEMA_VERSION = "skycausal.flat-root-features.v1"
FLAT_ROOT_ACTION_SCHEMA_VERSION = "skycausal.flat-root-actions.v1"
ROOT_RUN_SCHEMA_VERSION = "skycausal.root-monte-carlo-run.v1"

TEACHER_PLANNING_ROLE = "teacher_planning"
HELDOUT_EXECUTION_ROLE = "heldout_execution"
SEED_ROLES = (TEACHER_PLANNING_ROLE, HELDOUT_EXECUTION_ROLE)

FLAT_ROOT_ACTION_VOCABULARY = (
    "CP-SAT+EECBS",
    "CP-SAT+LG-LaCAM",
    "DE+EECBS",
    "DE+LG-LaCAM",
    "PSO+LG-LaCAM",
    "PSO+MAPF-LNS2",
)
FALLBACK_ACTION_ID = "CP-SAT+LG-LaCAM"
BEST_FIXED_ACTION_ID = "CP-SAT+EECBS"

FLAT_ROOT_MODEL_FEATURES = (
    "event_type",
    "topology",
    "current_operation_on_critical_path",
    "num_jobs",
    "num_machines",
    "num_agv",
    "total_operation_count",
    "branch_step",
    "branch_progress",
    "decision_wait_steps",
    "decision_wait_ratio",
    "affected_operation_count",
    "affected_operation_ratio",
    "alternative_operation_count",
    "alternative_operation_ratio",
    "frozen_operation_count",
    "frozen_operation_ratio",
    "planned_failed_machine_count",
    "planned_failed_machine_ratio",
    "repair_scope_count",
    "repair_scope_ratio",
    "safe_switch_loaded_transport_count",
    "safe_switch_loaded_transport_ratio",
)

TEACHER_BRANCHES_FILE = "teacher_branches.jsonl"
TEACHER_GROUP_FILE = "teacher_group.json"
TEACHER_TRANSITIONS_FILE = "transitions.jsonl"

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
_IMAGE_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def _integer(value: Any, field_name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an int")
    if value < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}")
    return value


def _number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be numeric")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{field_name} must be finite")
    return normalized


def _commit(value: Any, field_name: str) -> str:
    normalized = str(value).lower()
    if not _COMMIT_RE.fullmatch(normalized):
        raise ValueError(
            f"{field_name} must be a full lowercase Git commit"
        )
    return normalized


def _image_digest(value: Any, field_name: str) -> str:
    normalized = str(value).lower()
    if not _IMAGE_DIGEST_RE.fullmatch(normalized):
        raise ValueError(
            f"{field_name} must be a full sha256 container digest"
        )
    return normalized


def _bool_mapping(value: Any, field_name: str) -> dict[str, bool]:
    normalized = _mapping(value, field_name)
    if not normalized:
        raise ValueError(f"{field_name} must not be empty")
    if not all(isinstance(item, bool) for item in normalized.values()):
        raise ValueError(f"{field_name} must contain only bool values")
    return {str(key): item for key, item in normalized.items()}


def _record_id(
    *,
    protocol_sha256: str,
    counterfactual_group_id: str,
    seed_role: str,
    action_id: str,
) -> str:
    return canonical_sha256(
        {
            "protocol_sha256": protocol_sha256,
            "counterfactual_group_id": counterfactual_group_id,
            "seed_role": seed_role,
            "action_id": action_id,
        }
    )


def flat_root_cluster_id(
    *,
    family: str,
    fjsp_input_sha256: str,
    topology: str,
    mapf_input_sha256: str,
    state_seed: int,
    snapshot_artifact_sha256: str,
) -> str:
    return canonical_sha256(
        {
            "family": _nonempty(family, "family"),
            "fjsp_input_sha256": _sha256(
                fjsp_input_sha256,
                "fjsp_input_sha256",
            ),
            "topology": _nonempty(topology, "topology"),
            "mapf_input_sha256": _sha256(
                mapf_input_sha256,
                "mapf_input_sha256",
            ),
            "state_seed": _integer(state_seed, "state_seed"),
            "snapshot_artifact_sha256": _sha256(
                snapshot_artifact_sha256,
                "snapshot_artifact_sha256",
            ),
        }
    )


def flat_root_counterfactual_group_id(
    *,
    cluster_id: str,
    seed_role: str,
    rollout_seed: int,
) -> str:
    if seed_role not in SEED_ROLES:
        raise ValueError(f"unsupported seed_role: {seed_role!r}")
    return canonical_sha256(
        {
            "cluster_id": _sha256(cluster_id, "cluster_id"),
            "seed_role": seed_role,
            "rollout_seed": _integer(
                rollout_seed,
                "rollout_seed",
            ),
        }
    )


@dataclass(frozen=True, kw_only=True)
class FlatRootTeacherBranch:
    protocol_version: str
    protocol_sha256: str
    record_id: str
    counterfactual_group_id: str
    cluster_id: str
    seed_role: str
    state_seed: int
    rollout_seed: int
    reserved_execution_seed: int
    solver_seed: int
    snapshot_hash: str
    snapshot_artifact_sha256: str
    state_payload: Mapping[str, Any]
    state_payload_hash: str
    feature_schema_version: str
    feature_schema_sha256: str
    model_features: Mapping[str, Any]
    model_features_hash: str
    event_type: str
    action_schema_version: str
    action_schema_sha256: str
    action_vocabulary: tuple[str, ...]
    legal_action_ids: tuple[str, ...]
    legal_action_mask: tuple[bool, ...]
    action_id: str
    action_rank: int
    fjsp_algorithm: str
    mapf_algorithm: str
    profile_config_hash: str
    status: str
    horizon_type: str
    horizon_completed: bool
    terminal_done: bool
    terminal_raw_makespan: float | None
    terminal_capped_makespan: float
    episode_cap: int
    rollout_step_count: int
    physical_outcome_hash: str
    fjsp_fallback_used: bool
    mapf_fallback_count: int
    accepted_for_atomic_commit: bool
    late_completed: bool
    process_deadline_audit: Mapping[str, Any]
    fjsp_deadline_audit: Mapping[str, Any]
    mapf_deadline_audits_hash: str
    physical_invariants: Mapping[str, bool]
    failed_physical_invariants: tuple[str, ...]
    skyengine_commit: str
    mapf_commit: str
    fjsp_commit: str
    skyengine_image_digest: str
    mapf_image_digest: str
    fjsp_image_digest: str
    profile_config_sha256: str
    snapshot_source_sha256: str
    fjsp_input_sha256: str
    mapf_input_sha256: str
    source_run_sha256: str
    source_manifest_sha256: str

    def __post_init__(self) -> None:
        if self.protocol_version != FLAT_ROOT_TEACHER_PROTOCOL_VERSION:
            raise ValueError("unsupported Flat Root Teacher protocol")
        for field_name in (
            "protocol_sha256",
            "record_id",
            "counterfactual_group_id",
            "cluster_id",
            "snapshot_hash",
            "snapshot_artifact_sha256",
            "state_payload_hash",
            "feature_schema_sha256",
            "model_features_hash",
            "action_schema_sha256",
            "profile_config_hash",
            "mapf_deadline_audits_hash",
            "profile_config_sha256",
            "snapshot_source_sha256",
            "fjsp_input_sha256",
            "mapf_input_sha256",
            "source_run_sha256",
            "source_manifest_sha256",
        ):
            object.__setattr__(
                self,
                field_name,
                _sha256(getattr(self, field_name), field_name),
            )

        if self.seed_role not in SEED_ROLES:
            raise ValueError(f"unsupported seed_role: {self.seed_role!r}")
        for field_name in (
            "state_seed",
            "rollout_seed",
            "reserved_execution_seed",
            "solver_seed",
        ):
            object.__setattr__(
                self,
                field_name,
                _integer(getattr(self, field_name), field_name),
            )
        if self.rollout_seed == self.reserved_execution_seed:
            raise ValueError(
                "rollout_seed and reserved_execution_seed must differ"
            )

        state_payload = _mapping(self.state_payload, "state_payload")
        if canonical_sha256(state_payload) != self.state_payload_hash:
            raise ValueError("state_payload_hash mismatch")
        object.__setattr__(self, "state_payload", state_payload)
        model_features = _mapping(
            self.model_features,
            "model_features",
        )
        if set(model_features) != set(FLAT_ROOT_MODEL_FEATURES):
            raise ValueError(
                "model_features must contain the frozen v1 features"
            )
        model_features = {
            name: model_features[name]
            for name in FLAT_ROOT_MODEL_FEATURES
        }
        if canonical_sha256(model_features) != self.model_features_hash:
            raise ValueError("model_features_hash mismatch")
        object.__setattr__(self, "model_features", model_features)

        if self.feature_schema_version != FLAT_ROOT_FEATURE_SCHEMA_VERSION:
            raise ValueError("unsupported Flat Root feature schema")
        if self.action_schema_version != FLAT_ROOT_ACTION_SCHEMA_VERSION:
            raise ValueError("unsupported Flat Root action schema")
        event_type = _nonempty(self.event_type, "event_type")
        if state_payload.get("event_type") != event_type:
            raise ValueError("state payload event_type mismatch")
        object.__setattr__(self, "event_type", event_type)

        vocabulary = _string_tuple(
            self.action_vocabulary,
            "action_vocabulary",
        )
        if vocabulary != FLAT_ROOT_ACTION_VOCABULARY:
            raise ValueError("unexpected Flat Root action vocabulary")
        legal_ids = _string_tuple(
            self.legal_action_ids,
            "legal_action_ids",
        )
        mask = tuple(self.legal_action_mask)
        if legal_ids != vocabulary or mask != (True,) * len(vocabulary):
            raise ValueError(
                "Teacher v1 requires all six actions to be legal"
            )
        object.__setattr__(self, "action_vocabulary", vocabulary)
        object.__setattr__(self, "legal_action_ids", legal_ids)
        object.__setattr__(self, "legal_action_mask", mask)

        action_id = _nonempty(self.action_id, "action_id")
        action_rank = _integer(self.action_rank, "action_rank")
        if action_id not in vocabulary:
            raise ValueError("action_id is outside the frozen vocabulary")
        if vocabulary[action_rank] != action_id:
            raise ValueError("action_rank does not match action vocabulary")
        object.__setattr__(self, "action_id", action_id)
        object.__setattr__(self, "action_rank", action_rank)
        object.__setattr__(
            self,
            "fjsp_algorithm",
            _nonempty(self.fjsp_algorithm, "fjsp_algorithm"),
        )
        object.__setattr__(
            self,
            "mapf_algorithm",
            _nonempty(self.mapf_algorithm, "mapf_algorithm"),
        )

        expected_record_id = _record_id(
            protocol_sha256=self.protocol_sha256,
            counterfactual_group_id=self.counterfactual_group_id,
            seed_role=self.seed_role,
            action_id=self.action_id,
        )
        if self.record_id != expected_record_id:
            raise ValueError("record_id mismatch")

        if self.status != "completed":
            raise ValueError("Teacher branch status must be completed")
        if self.horizon_type != "terminal":
            raise ValueError("Teacher v1 requires terminal horizon")
        if self.horizon_completed is not True:
            raise ValueError("Teacher branch horizon must be complete")
        if not isinstance(self.terminal_done, bool):
            raise ValueError("terminal_done must be bool")

        capped = _number(
            self.terminal_capped_makespan,
            "terminal_capped_makespan",
        )
        if capped < 0 or not capped.is_integer():
            raise ValueError(
                "terminal_capped_makespan must be a nonnegative "
                "integer time step"
            )
        episode_cap = _integer(
            self.episode_cap,
            "episode_cap",
            minimum=1,
        )
        if self.terminal_done:
            raw = _number(
                self.terminal_raw_makespan,
                "terminal_raw_makespan",
            )
            if raw != capped:
                raise ValueError(
                    "completed raw and capped makespan must match"
                )
            object.__setattr__(self, "terminal_raw_makespan", raw)
        else:
            if self.terminal_raw_makespan is not None:
                raise ValueError(
                    "incomplete terminal outcome must not expose raw "
                    "makespan"
                )
            if capped != float(episode_cap):
                raise ValueError(
                    "incomplete terminal outcome must use episode cap"
                )
        object.__setattr__(
            self,
            "terminal_capped_makespan",
            capped,
        )
        object.__setattr__(self, "episode_cap", episode_cap)
        object.__setattr__(
            self,
            "rollout_step_count",
            _integer(
                self.rollout_step_count,
                "rollout_step_count",
                minimum=1,
            ),
        )

        object.__setattr__(
            self,
            "physical_outcome_hash",
            _sha256(
                self.physical_outcome_hash,
                "physical_outcome_hash",
            ),
        )
        if not isinstance(self.fjsp_fallback_used, bool):
            raise ValueError("fjsp_fallback_used must be bool")
        object.__setattr__(
            self,
            "mapf_fallback_count",
            _integer(
                self.mapf_fallback_count,
                "mapf_fallback_count",
            ),
        )
        if self.accepted_for_atomic_commit is not True:
            raise ValueError(
                "Teacher branch must be accepted for atomic commit"
            )
        if self.late_completed is not False:
            raise ValueError("late completion cannot enter Teacher data")

        for field_name in (
            "process_deadline_audit",
            "fjsp_deadline_audit",
        ):
            audit = _mapping(getattr(self, field_name), field_name)
            if not audit:
                raise ValueError(f"{field_name} must not be empty")
            object.__setattr__(self, field_name, audit)
        invariants = _bool_mapping(
            self.physical_invariants,
            "physical_invariants",
        )
        failed = _string_tuple(
            self.failed_physical_invariants,
            "failed_physical_invariants",
            allow_empty=True,
        )
        actual_failed = tuple(
            sorted(name for name, passed in invariants.items() if not passed)
        )
        if failed != actual_failed or failed:
            raise ValueError(
                "all Teacher branch physical invariants must pass"
            )
        object.__setattr__(self, "physical_invariants", invariants)
        object.__setattr__(
            self,
            "failed_physical_invariants",
            failed,
        )

        for field_name in (
            "skyengine_commit",
            "mapf_commit",
            "fjsp_commit",
        ):
            object.__setattr__(
                self,
                field_name,
                _commit(getattr(self, field_name), field_name),
            )
        for field_name in (
            "skyengine_image_digest",
            "mapf_image_digest",
            "fjsp_image_digest",
        ):
            object.__setattr__(
                self,
                field_name,
                _image_digest(getattr(self, field_name), field_name),
            )

    @property
    def schema_version(self) -> str:
        return FLAT_ROOT_TEACHER_BRANCH_SCHEMA_VERSION

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "protocol_version": self.protocol_version,
            "protocol_sha256": self.protocol_sha256,
            "record_id": self.record_id,
            "counterfactual_group_id": self.counterfactual_group_id,
            "cluster_id": self.cluster_id,
            "seed_role": self.seed_role,
            "state_seed": self.state_seed,
            "rollout_seed": self.rollout_seed,
            "reserved_execution_seed": self.reserved_execution_seed,
            "solver_seed": self.solver_seed,
            "snapshot_hash": self.snapshot_hash,
            "snapshot_artifact_sha256": (
                self.snapshot_artifact_sha256
            ),
            "state_payload": _json_copy(
                self.state_payload,
                "state_payload",
            ),
            "state_payload_hash": self.state_payload_hash,
            "feature_schema_version": self.feature_schema_version,
            "feature_schema_sha256": self.feature_schema_sha256,
            "model_features": _json_copy(
                self.model_features,
                "model_features",
            ),
            "model_features_hash": self.model_features_hash,
            "event_type": self.event_type,
            "action_schema_version": self.action_schema_version,
            "action_schema_sha256": self.action_schema_sha256,
            "action_vocabulary": list(self.action_vocabulary),
            "legal_action_ids": list(self.legal_action_ids),
            "legal_action_mask": list(self.legal_action_mask),
            "action_id": self.action_id,
            "action_rank": self.action_rank,
            "fjsp_algorithm": self.fjsp_algorithm,
            "mapf_algorithm": self.mapf_algorithm,
            "profile_config_hash": self.profile_config_hash,
            "status": self.status,
            "horizon_type": self.horizon_type,
            "horizon_completed": self.horizon_completed,
            "terminal_done": self.terminal_done,
            "terminal_raw_makespan": self.terminal_raw_makespan,
            "terminal_capped_makespan": (
                self.terminal_capped_makespan
            ),
            "episode_cap": self.episode_cap,
            "rollout_step_count": self.rollout_step_count,
            "physical_outcome_hash": self.physical_outcome_hash,
            "fjsp_fallback_used": self.fjsp_fallback_used,
            "mapf_fallback_count": self.mapf_fallback_count,
            "accepted_for_atomic_commit": (
                self.accepted_for_atomic_commit
            ),
            "late_completed": self.late_completed,
            "process_deadline_audit": _json_copy(
                self.process_deadline_audit,
                "process_deadline_audit",
            ),
            "fjsp_deadline_audit": _json_copy(
                self.fjsp_deadline_audit,
                "fjsp_deadline_audit",
            ),
            "mapf_deadline_audits_hash": (
                self.mapf_deadline_audits_hash
            ),
            "physical_invariants": dict(self.physical_invariants),
            "failed_physical_invariants": list(
                self.failed_physical_invariants
            ),
            "skyengine_commit": self.skyengine_commit,
            "mapf_commit": self.mapf_commit,
            "fjsp_commit": self.fjsp_commit,
            "skyengine_image_digest": self.skyengine_image_digest,
            "mapf_image_digest": self.mapf_image_digest,
            "fjsp_image_digest": self.fjsp_image_digest,
            "profile_config_sha256": self.profile_config_sha256,
            "snapshot_source_sha256": self.snapshot_source_sha256,
            "fjsp_input_sha256": self.fjsp_input_sha256,
            "mapf_input_sha256": self.mapf_input_sha256,
            "source_run_sha256": self.source_run_sha256,
            "source_manifest_sha256": self.source_manifest_sha256,
        }

    @property
    def record_hash(self) -> str:
        return canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
    ) -> "FlatRootTeacherBranch":
        expected = set(cls.__dataclass_fields__) | {"schema_version"}
        data = _strict_mapping(
            value,
            expected,
            expected,
            "Flat Root Teacher branch",
        )
        schema_version = data.pop("schema_version")
        if schema_version != FLAT_ROOT_TEACHER_BRANCH_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported Teacher branch schema: {schema_version!r}"
            )
        return cls(**data)


@dataclass(frozen=True, kw_only=True)
class FlatRootTeacherGroup:
    protocol_sha256: str
    counterfactual_group_id: str
    cluster_id: str
    seed_role: str
    action_vocabulary: tuple[str, ...]
    ordered_action_costs: tuple[float, ...]
    optimal_action_ids: tuple[str, ...]
    teacher_selected_action_id: str
    fallback_action_id: str
    best_fixed_action_id: str
    top2_margin: float
    hard_policy_target: tuple[float, ...]
    tie_aware_policy_target: tuple[float, ...]
    soft_policy_target_tau10: tuple[float, ...]
    oracle_regrets: tuple[float, ...]
    safe_baseline_advantages: tuple[float, ...]
    best_fixed_advantages: tuple[float, ...]
    group_branch_hashes: tuple[str, ...]

    def __post_init__(self) -> None:
        for field_name in (
            "protocol_sha256",
            "counterfactual_group_id",
            "cluster_id",
        ):
            object.__setattr__(
                self,
                field_name,
                _sha256(getattr(self, field_name), field_name),
            )
        if self.seed_role not in SEED_ROLES:
            raise ValueError(f"unsupported seed_role: {self.seed_role!r}")
        vocabulary = _string_tuple(
            self.action_vocabulary,
            "action_vocabulary",
        )
        if vocabulary != FLAT_ROOT_ACTION_VOCABULARY:
            raise ValueError("unexpected Flat Root action vocabulary")
        object.__setattr__(self, "action_vocabulary", vocabulary)

        expected_length = len(vocabulary)
        numeric_fields = (
            "ordered_action_costs",
            "hard_policy_target",
            "tie_aware_policy_target",
            "soft_policy_target_tau10",
            "oracle_regrets",
            "safe_baseline_advantages",
            "best_fixed_advantages",
        )
        for field_name in numeric_fields:
            raw = tuple(getattr(self, field_name))
            if len(raw) != expected_length:
                raise ValueError(
                    f"{field_name} must contain one value per action"
                )
            normalized = tuple(
                _number(item, f"{field_name}[{index}]")
                for index, item in enumerate(raw)
            )
            object.__setattr__(self, field_name, normalized)

        optimal = _string_tuple(
            self.optimal_action_ids,
            "optimal_action_ids",
        )
        if not set(optimal).issubset(vocabulary):
            raise ValueError("optimal_action_ids contain unknown actions")
        object.__setattr__(self, "optimal_action_ids", optimal)
        if self.teacher_selected_action_id != optimal[0]:
            raise ValueError(
                "teacher selected action must use vocabulary tie-break"
            )
        if self.fallback_action_id != FALLBACK_ACTION_ID:
            raise ValueError("unexpected Teacher fallback action")
        if self.best_fixed_action_id != BEST_FIXED_ACTION_ID:
            raise ValueError("unexpected best fixed action")
        object.__setattr__(
            self,
            "top2_margin",
            _number(self.top2_margin, "top2_margin"),
        )
        hashes = tuple(
            _sha256(item, "group_branch_hashes")
            for item in self.group_branch_hashes
        )
        if len(hashes) != expected_length:
            raise ValueError(
                "group_branch_hashes must contain one hash per action"
            )
        object.__setattr__(self, "group_branch_hashes", hashes)

    @property
    def schema_version(self) -> str:
        return FLAT_ROOT_TEACHER_GROUP_SCHEMA_VERSION

    def _payload(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "protocol_sha256": self.protocol_sha256,
            "counterfactual_group_id": self.counterfactual_group_id,
            "cluster_id": self.cluster_id,
            "seed_role": self.seed_role,
            "action_vocabulary": list(self.action_vocabulary),
            "ordered_action_costs": list(self.ordered_action_costs),
            "optimal_action_ids": list(self.optimal_action_ids),
            "teacher_selected_action_id": (
                self.teacher_selected_action_id
            ),
            "fallback_action_id": self.fallback_action_id,
            "best_fixed_action_id": self.best_fixed_action_id,
            "top2_margin": self.top2_margin,
            "hard_policy_target": list(self.hard_policy_target),
            "tie_aware_policy_target": list(
                self.tie_aware_policy_target
            ),
            "soft_policy_target_tau10": list(
                self.soft_policy_target_tau10
            ),
            "oracle_regrets": list(self.oracle_regrets),
            "safe_baseline_advantages": list(
                self.safe_baseline_advantages
            ),
            "best_fixed_advantages": list(
                self.best_fixed_advantages
            ),
            "group_branch_hashes": list(self.group_branch_hashes),
        }

    @property
    def group_hash(self) -> str:
        return canonical_sha256(self._payload())

    def to_dict(self) -> dict:
        return {**self._payload(), "group_hash": self.group_hash}

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
    ) -> "FlatRootTeacherGroup":
        expected = set(cls.__dataclass_fields__) | {
            "schema_version",
            "group_hash",
        }
        data = _strict_mapping(
            value,
            expected,
            expected,
            "Flat Root Teacher group",
        )
        schema_version = data.pop("schema_version")
        if schema_version != FLAT_ROOT_TEACHER_GROUP_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported Teacher group schema: {schema_version!r}"
            )
        expected_hash = _sha256(data.pop("group_hash"), "group_hash")
        group = cls(**data)
        if group.group_hash != expected_hash:
            raise ValueError("Teacher group hash mismatch")
        return group


def validate_flat_root_feature_schema(
    schema: Mapping[str, Any],
) -> None:
    normalized = _mapping(schema, "feature schema")
    if normalized.get("schema_version") != FLAT_ROOT_FEATURE_SCHEMA_VERSION:
        raise ValueError("unexpected Flat Root feature schema version")
    if tuple(normalized.get("feature_order") or ()) != (
        FLAT_ROOT_MODEL_FEATURES
    ):
        raise ValueError("feature schema order does not match protocol")


def validate_flat_root_action_schema(
    schema: Mapping[str, Any],
) -> None:
    normalized = _mapping(schema, "action schema")
    if normalized.get("schema_version") != FLAT_ROOT_ACTION_SCHEMA_VERSION:
        raise ValueError("unexpected Flat Root action schema version")
    if tuple(normalized.get("action_vocabulary") or ()) != (
        FLAT_ROOT_ACTION_VOCABULARY
    ):
        raise ValueError("action schema vocabulary does not match protocol")
    if normalized.get("legal_mask_semantics") != "true_means_eligible":
        raise ValueError("unexpected legal action mask semantics")
    if normalized.get("fallback_action_id") != FALLBACK_ACTION_ID:
        raise ValueError("action schema fallback does not match protocol")
    if normalized.get("best_fixed_action_id") != BEST_FIXED_ACTION_ID:
        raise ValueError("action schema best fixed does not match protocol")


def _sequence_feature(
    features: Mapping[str, Any],
    name: str,
) -> Sequence[Any]:
    value = features.get(name)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"decision_state.features.{name} must be a list")
    return value


def build_flat_root_model_features(
    state_payload: Mapping[str, Any],
    instance_descriptors: Mapping[str, Any],
) -> dict[str, Any]:
    state = _mapping(state_payload, "state_payload")
    features = _mapping(
        state.get("features"),
        "state_payload.features",
    )
    context = _mapping(
        state.get("context"),
        "state_payload.context",
    )
    descriptors = _strict_mapping(
        instance_descriptors,
        {
            "num_jobs",
            "num_machines",
            "num_agv",
            "total_operation_count",
            "episode_cap",
        },
        {
            "num_jobs",
            "num_machines",
            "num_agv",
            "total_operation_count",
            "episode_cap",
        },
        "instance descriptors",
    )
    normalized_descriptors = {
        name: _integer(value, name, minimum=1)
        for name, value in descriptors.items()
    }
    total_operations = normalized_descriptors["total_operation_count"]
    episode_cap = normalized_descriptors["episode_cap"]
    num_agv = normalized_descriptors["num_agv"]

    branch_step = _integer(
        features.get("branch_step"),
        "branch_step",
    )
    earliest = _integer(
        features.get("earliest_allowed_step"),
        "earliest_allowed_step",
    )
    if branch_step < earliest:
        raise ValueError(
            "branch_step must not precede earliest_allowed_step"
        )
    if branch_step > episode_cap:
        raise ValueError("branch_step exceeds episode cap")

    counts = {
        "affected_operation": len(
            _sequence_feature(features, "affected_operations")
        ),
        "alternative_operation": len(
            _sequence_feature(features, "alternative_operations")
        ),
        "frozen_operation": len(
            _sequence_feature(features, "frozen_operations")
        ),
        "planned_failed_machine": len(
            _sequence_feature(features, "planned_on_failed_machine")
        ),
        "repair_scope": len(
            _sequence_feature(features, "repair_scope")
        ),
    }
    loaded = _integer(
        features.get("safe_switch_loaded_transport_count"),
        "safe_switch_loaded_transport_count",
    )
    if loaded > num_agv:
        raise ValueError("loaded transport count exceeds num_agv")
    critical = features.get("current_operation_on_critical_path")
    if not isinstance(critical, bool):
        raise ValueError(
            "current_operation_on_critical_path must be bool"
        )

    result = {
        "event_type": _nonempty(
            state.get("event_type"),
            "event_type",
        ),
        "topology": _nonempty(context.get("topology"), "topology"),
        "current_operation_on_critical_path": critical,
        "num_jobs": normalized_descriptors["num_jobs"],
        "num_machines": normalized_descriptors["num_machines"],
        "num_agv": num_agv,
        "total_operation_count": total_operations,
        "branch_step": branch_step,
        "branch_progress": branch_step / episode_cap,
        "decision_wait_steps": branch_step - earliest,
        "decision_wait_ratio": (
            (branch_step - earliest) / episode_cap
        ),
        "affected_operation_count": counts["affected_operation"],
        "affected_operation_ratio": (
            counts["affected_operation"] / total_operations
        ),
        "alternative_operation_count": counts[
            "alternative_operation"
        ],
        "alternative_operation_ratio": (
            counts["alternative_operation"] / total_operations
        ),
        "frozen_operation_count": counts["frozen_operation"],
        "frozen_operation_ratio": (
            counts["frozen_operation"] / total_operations
        ),
        "planned_failed_machine_count": counts[
            "planned_failed_machine"
        ],
        "planned_failed_machine_ratio": (
            counts["planned_failed_machine"] / total_operations
        ),
        "repair_scope_count": counts["repair_scope"],
        "repair_scope_ratio": (
            counts["repair_scope"] / total_operations
        ),
        "safe_switch_loaded_transport_count": loaded,
        "safe_switch_loaded_transport_ratio": loaded / num_agv,
    }
    if tuple(result) != FLAT_ROOT_MODEL_FEATURES:
        raise AssertionError("Flat Root model feature order drifted")
    return result


def _manifest_input_sha256(
    manifest: Mapping[str, Any],
    configured_path: str,
) -> str:
    records = manifest.get("inputs")
    if not isinstance(records, list):
        raise ValueError("run manifest is missing inputs")
    configured = str(configured_path)
    configured_name = Path(configured).name
    exact = [
        item
        for item in records
        if isinstance(item, Mapping)
        and (
            str(item.get("path")) == configured
            or str(item.get("path")).endswith(configured)
        )
    ]
    matches = exact or [
        item
        for item in records
        if isinstance(item, Mapping)
        and Path(str(item.get("path"))).name == configured_name
    ]
    if len(matches) != 1:
        raise ValueError(
            f"manifest input path is ambiguous or missing: "
            f"{configured_path}"
        )
    if matches[0].get("exists") is not True:
        raise ValueError(f"manifest input does not exist: {configured_path}")
    return _sha256(
        matches[0].get("sha256"),
        f"manifest input {configured_path}",
    )


def _required_mapping(
    value: Any,
    field_name: str,
) -> dict[str, Any]:
    normalized = _mapping(value, field_name)
    if not normalized:
        raise ValueError(f"{field_name} must not be empty")
    return normalized


def _effective_physical_invariants(row: Mapping[str, Any]) -> dict:
    invariants = _bool_mapping(
        row.get("physical_invariants"),
        "simulation row physical_invariants",
    )
    failed = row.get("failed_physical_invariants")
    if not isinstance(failed, list):
        raise ValueError(
            "simulation row failed_physical_invariants must be a list"
        )
    actual_failed = sorted(
        name for name, passed in invariants.items() if not passed
    )
    if failed != actual_failed:
        raise ValueError("simulation row physical invariant audit mismatch")
    return invariants


def flat_root_teacher_group_from_run(
    run_payload: Mapping[str, Any],
    run_manifest: Mapping[str, Any],
    *,
    protocol_sha256: str,
    feature_schema: Mapping[str, Any],
    feature_schema_sha256: str,
    action_schema: Mapping[str, Any],
    action_schema_sha256: str,
    instance_descriptors: Mapping[str, Any],
    reserved_execution_seed: int,
    mapf_commit: str,
    fjsp_commit: str,
    source_run_sha256: str,
    source_manifest_sha256: str,
    seed_role: str = TEACHER_PLANNING_ROLE,
) -> tuple[
    tuple[FlatRootTeacherBranch, ...],
    FlatRootTeacherGroup,
]:
    """Convert one complete Root MC run without inventing provenance."""

    run = _mapping(run_payload, "Root MC run")
    manifest = _mapping(run_manifest, "Root MC run manifest")
    if run.get("schema_version") != ROOT_RUN_SCHEMA_VERSION:
        raise ValueError("unsupported Root MC run schema")
    if run.get("gate_passed") is not True:
        raise ValueError("Root MC run gate did not pass")
    gate_checks = _required_mapping(run.get("gate_checks"), "gate_checks")
    if not all(value is True for value in gate_checks.values()):
        raise ValueError("Root MC run contains failed gate checks")
    if seed_role not in SEED_ROLES:
        raise ValueError(f"unsupported seed_role: {seed_role!r}")

    protocol_sha256 = _sha256(
        protocol_sha256,
        "protocol_sha256",
    )
    feature_schema_sha256 = _sha256(
        feature_schema_sha256,
        "feature_schema_sha256",
    )
    action_schema_sha256 = _sha256(
        action_schema_sha256,
        "action_schema_sha256",
    )
    validate_flat_root_feature_schema(feature_schema)
    validate_flat_root_action_schema(action_schema)

    git = _required_mapping(manifest.get("git"), "manifest.git")
    if git.get("dirty") is not False:
        raise ValueError("Teacher source manifest must use a clean worktree")
    skyengine_commit = _commit(
        git.get("commit"),
        "skyengine_commit",
    )
    images = _required_mapping(
        manifest.get("images"),
        "manifest.images",
    )
    for component in ("skyengine", "fjsp", "mapf"):
        _image_digest(
            images.get(component),
            f"manifest.images.{component}",
        )
    skyengine_image_digest = _image_digest(
        images["skyengine"],
        "skyengine_image_digest",
    )
    mapf_commit = _commit(mapf_commit, "mapf_commit")
    fjsp_commit = _commit(fjsp_commit, "fjsp_commit")
    source_commits = _required_mapping(
        manifest.get("source_commits"),
        "manifest.source_commits",
    )
    if _commit(
        source_commits.get("mapf"),
        "manifest.source_commits.mapf",
    ) != mapf_commit:
        raise ValueError("MAPF commit does not match source manifest")
    if _commit(
        source_commits.get("fjsp"),
        "manifest.source_commits.fjsp",
    ) != fjsp_commit:
        raise ValueError("FJSP commit does not match source manifest")
    source_run_sha256 = _sha256(
        source_run_sha256,
        "source_run_sha256",
    )
    source_manifest_sha256 = _sha256(
        source_manifest_sha256,
        "source_manifest_sha256",
    )

    config = _required_mapping(run.get("config"), "run config")
    if config.get("mapf_image_digest_override") is not None:
        raise ValueError(
            "Teacher source must not use MAPF image digest override"
        )
    expected_config = {
        "family": "j10",
        "severity": "high",
        "num_agv": 4,
        "max_steps": 1000,
        "due_factor": 1.1,
        "processing_time_preset": "moderate_variance",
        "baseline_profile": FALLBACK_ACTION_ID,
    }
    for field_name, expected in expected_config.items():
        if config.get(field_name) != expected:
            raise ValueError(
                f"run config {field_name} does not match protocol"
            )
    descriptor_values = _mapping(
        instance_descriptors,
        "instance_descriptors",
    )
    if descriptor_values.get("num_agv") != config["num_agv"]:
        raise ValueError("instance num_agv does not match run config")
    if descriptor_values.get("episode_cap") != config["max_steps"]:
        raise ValueError("instance episode_cap does not match run config")
    horizon_config = _required_mapping(
        config.get("rollout_horizon"),
        "run config rollout_horizon",
    )
    if horizon_config.get("type") != "terminal":
        raise ValueError("Teacher source must use terminal horizon")
    budget = _required_mapping(config.get("budget"), "run budget")
    expected_budget = {
        "wall_time_ms": 12000,
        "simulation_limit": 6,
        "commit_reserve_ms": 100,
        "cancellation_grace_ms": 100,
        "per_simulation_cap_ms": 10000,
    }
    if budget != expected_budget:
        raise ValueError("Root MC run budget does not match protocol")

    profiles = _required_mapping(config.get("profiles"), "profiles")
    if tuple(profiles) != FLAT_ROOT_ACTION_VOCABULARY:
        raise ValueError(
            "Root MC profile order does not match action schema"
        )
    state_seed = _integer(config.get("seed"), "state_seed")
    solver_seed = state_seed
    rollout_seed = _integer(
        config.get("planning_seed_base"),
        "planning_seed_base",
    )
    reserved_execution_seed = _integer(
        reserved_execution_seed,
        "reserved_execution_seed",
    )
    if rollout_seed == reserved_execution_seed:
        raise ValueError(
            "rollout and reserved execution seeds must differ"
        )

    state_payload = _mapping(
        run.get("decision_state"),
        "decision_state",
    )
    if state_payload.get("event_type") != "machine_breakdown":
        raise ValueError("Teacher source event must be machine_breakdown")
    state_context = _mapping(
        state_payload.get("context"),
        "decision_state.context",
    )
    state_features = _mapping(
        state_payload.get("features"),
        "decision_state.features",
    )
    if state_context.get("topology") != config.get("topology"):
        raise ValueError("state and run topology mismatch")
    if state_context.get("seed") != state_seed:
        raise ValueError("state and run seed mismatch")
    state_payload["context"] = {
        **state_context,
        "state_seed": state_seed,
        "instance_descriptors": _mapping(
            descriptor_values,
            "instance_descriptors",
        ),
    }
    model_features = build_flat_root_model_features(
        state_payload,
        descriptor_values,
    )
    state_payload_hash = canonical_sha256(state_payload)
    model_features_hash = canonical_sha256(model_features)

    fjsp_path = _nonempty(config.get("fjsp_path"), "fjsp_path")
    map_spec = _nonempty(config.get("map_spec"), "map_spec")
    map_path = map_spec.split("@", 1)[-1]
    profile_path = _nonempty(
        config.get("profile_config"),
        "profile_config",
    )
    snapshot_path = _nonempty(
        config.get("snapshot_artifact"),
        "snapshot_artifact",
    )
    fjsp_input_sha256 = _manifest_input_sha256(manifest, fjsp_path)
    mapf_input_sha256 = _manifest_input_sha256(manifest, map_path)
    profile_config_sha256 = _manifest_input_sha256(
        manifest,
        profile_path,
    )
    snapshot_source_sha256 = _manifest_input_sha256(
        manifest,
        snapshot_path,
    )
    snapshot_artifact_sha256 = _sha256(
        state_context.get("snapshot_artifact_sha256"),
        "snapshot_artifact_sha256",
    )
    if snapshot_source_sha256 != snapshot_artifact_sha256:
        raise ValueError("snapshot source hash mismatch")
    snapshot_hash = _sha256(
        state_context.get("snapshot_hash"),
        "snapshot_hash",
    )
    cluster_id = flat_root_cluster_id(
        family=config["family"],
        fjsp_input_sha256=fjsp_input_sha256,
        topology=config["topology"],
        mapf_input_sha256=mapf_input_sha256,
        state_seed=state_seed,
        snapshot_artifact_sha256=snapshot_artifact_sha256,
    )
    group_id = flat_root_counterfactual_group_id(
        cluster_id=cluster_id,
        seed_role=seed_role,
        rollout_seed=rollout_seed,
    )

    decision = _required_mapping(run.get("decision"), "decision")
    backend_config = _required_mapping(
        decision.get("backend_config"),
        "decision backend_config",
    )
    if (
        decision.get("backend_type") != "stratified_root_monte_carlo"
        or backend_config.get("type")
        != "stratified_root_monte_carlo"
        or backend_config.get("minimum_paired_rounds") != 1
    ):
        raise ValueError("Root MC backend does not match Teacher protocol")
    evaluations = decision.get("evaluations")
    if not isinstance(evaluations, list):
        raise ValueError("decision evaluations must be a list")
    evaluation_by_action = {
        item.get("action_id"): item
        for item in evaluations
        if isinstance(item, Mapping)
    }
    if set(evaluation_by_action) != set(FLAT_ROOT_ACTION_VOCABULARY):
        raise ValueError("decision does not contain all six actions")

    rows = run.get("simulation_rows")
    if not isinstance(rows, list):
        raise ValueError("simulation_rows must be a list")
    row_by_action = {
        item.get("solver"): item
        for item in rows
        if isinstance(item, Mapping)
    }
    if len(row_by_action) != len(rows):
        raise ValueError("simulation_rows contain duplicate solver branches")
    if set(row_by_action) != set(FLAT_ROOT_ACTION_VOCABULARY):
        raise ValueError("simulation_rows do not contain all six actions")

    branches = []
    for action_rank, action_id in enumerate(
        FLAT_ROOT_ACTION_VOCABULARY
    ):
        evaluation = _required_mapping(
            evaluation_by_action[action_id],
            f"evaluation {action_id}",
        )
        if (
            evaluation.get("completed_simulations") != 1
            or evaluation.get("paired_round_count") != 1
            or evaluation.get("partial_backup_count") != 0
        ):
            raise ValueError(
                f"evaluation {action_id} is not one complete stratum"
            )
        attempts = evaluation.get("simulation_attempts")
        if not isinstance(attempts, list) or len(attempts) != 1:
            raise ValueError(
                f"evaluation {action_id} must have exactly one attempt"
            )
        attempt = _required_mapping(
            attempts[0],
            f"attempt {action_id}",
        )
        if (
            attempt.get("action_id") != action_id
            or attempt.get("planning_seed") != rollout_seed
            or attempt.get("status") != "completed"
            or attempt.get("horizon_completed") is not True
            or attempt.get("accepted_for_backup") is not True
        ):
            raise ValueError(
                f"attempt {action_id} failed atomic Teacher semantics"
            )
        deadline = _required_mapping(
            attempt.get("deadline"),
            f"attempt {action_id} deadline",
        )
        completed_at_ns = _integer(
            attempt.get("completed_at_ns"),
            f"attempt {action_id} completed_at_ns",
        )
        hard_deadline_ns = _integer(
            deadline.get("hard_deadline_ns"),
            f"attempt {action_id} hard_deadline_ns",
        )
        late_completed = completed_at_ns > hard_deadline_ns
        if late_completed:
            raise ValueError(f"attempt {action_id} completed late")

        attempt_metadata = _required_mapping(
            attempt.get("metadata"),
            f"attempt {action_id} metadata",
        )
        process_audit = _required_mapping(
            attempt_metadata.get("process_audit"),
            f"attempt {action_id} process audit",
        )
        if process_audit.get("status") != "completed":
            raise ValueError(
                f"attempt {action_id} process did not complete"
            )
        row = _required_mapping(
            row_by_action[action_id],
            f"simulation row {action_id}",
        )
        if (
            row.get("seed") != solver_seed
            or row.get("snapshot_hash") != snapshot_hash
            or row.get("error") is not None
        ):
            raise ValueError(
                f"simulation row {action_id} provenance mismatch"
            )
        if row.get("target") != state_features:
            raise ValueError(
                f"simulation row {action_id} state target mismatch"
            )
        fork = _required_mapping(
            row.get("fork"),
            f"simulation row {action_id} fork",
        )
        if fork.get("exogenous_seed") != rollout_seed:
            raise ValueError(
                f"simulation row {action_id} rollout seed mismatch"
            )
        row_horizon = _required_mapping(
            row.get("rollout_horizon"),
            f"simulation row {action_id} horizon",
        )
        if (
            row_horizon.get("type") != "terminal"
            or row_horizon.get("completed") is not True
        ):
            raise ValueError(
                f"simulation row {action_id} horizon is incomplete"
            )
        profile = _required_mapping(
            profiles[action_id],
            f"profile {action_id}",
        )
        fjsp_profile = _required_mapping(
            profile.get("fjsp"),
            f"profile {action_id} FJSP",
        )
        mapf_profile = _required_mapping(
            profile.get("mapf"),
            f"profile {action_id} MAPF",
        )
        if (
            row.get("fjsp_algorithm") != fjsp_profile.get("algorithm")
            or row.get("mapf_algorithm")
            != mapf_profile.get("algorithm")
        ):
            raise ValueError(
                f"simulation row {action_id} algorithm mismatch"
            )
        activation = _required_mapping(
            row.get("profile_activation"),
            f"simulation row {action_id} profile activation",
        )
        if (
            activation.get("status") != "applied"
            or activation.get("solver_profile") != action_id
        ):
            raise ValueError(
                f"simulation row {action_id} profile was not applied"
            )

        cost = _number(
            row.get("capped_makespan"),
            f"simulation row {action_id} capped_makespan",
        )
        if (
            _number(
                row.get("rollout_value"),
                f"simulation row {action_id} rollout_value",
            )
            != cost
            or _number(
                attempt.get("cumulative_cost"),
                f"attempt {action_id} cumulative_cost",
            )
            != cost
        ):
            raise ValueError(
                f"simulation row {action_id} cost mismatch"
            )
        terminal_done = row.get("done")
        if not isinstance(terminal_done, bool):
            raise ValueError(
                f"simulation row {action_id} done must be bool"
            )
        raw_makespan = row.get("terminal_raw_makespan")
        rollout_step_count = _integer(
            row.get("rollout_step_count"),
            f"simulation row {action_id} rollout_step_count",
            minimum=1,
        )
        invariants = _effective_physical_invariants(row)
        fjsp_request = _required_mapping(
            row.get("fjsp_request_audit"),
            f"simulation row {action_id} FJSP request audit",
        )
        fjsp_deadline_audit = _required_mapping(
            fjsp_request.get("deadline_audit"),
            f"simulation row {action_id} FJSP deadline audit",
        )
        mapf_events = row.get("mapf_query_events")
        if not isinstance(mapf_events, list) or not mapf_events:
            raise ValueError(
                f"simulation row {action_id} has no MAPF audits"
            )
        mapf_audits = []
        for index, event in enumerate(mapf_events):
            event = _required_mapping(
                event,
                f"simulation row {action_id} MAPF event {index}",
            )
            mapf_audits.append(
                _required_mapping(
                    event.get("deadline_audit"),
                    f"simulation row {action_id} MAPF audit {index}",
                )
            )

        branch = FlatRootTeacherBranch(
            protocol_version=FLAT_ROOT_TEACHER_PROTOCOL_VERSION,
            protocol_sha256=protocol_sha256,
            record_id=_record_id(
                protocol_sha256=protocol_sha256,
                counterfactual_group_id=group_id,
                seed_role=seed_role,
                action_id=action_id,
            ),
            counterfactual_group_id=group_id,
            cluster_id=cluster_id,
            seed_role=seed_role,
            state_seed=state_seed,
            rollout_seed=rollout_seed,
            reserved_execution_seed=reserved_execution_seed,
            solver_seed=solver_seed,
            snapshot_hash=snapshot_hash,
            snapshot_artifact_sha256=snapshot_artifact_sha256,
            state_payload=state_payload,
            state_payload_hash=state_payload_hash,
            feature_schema_version=FLAT_ROOT_FEATURE_SCHEMA_VERSION,
            feature_schema_sha256=feature_schema_sha256,
            model_features=model_features,
            model_features_hash=model_features_hash,
            event_type="machine_breakdown",
            action_schema_version=FLAT_ROOT_ACTION_SCHEMA_VERSION,
            action_schema_sha256=action_schema_sha256,
            action_vocabulary=FLAT_ROOT_ACTION_VOCABULARY,
            legal_action_ids=FLAT_ROOT_ACTION_VOCABULARY,
            legal_action_mask=(True,) * len(
                FLAT_ROOT_ACTION_VOCABULARY
            ),
            action_id=action_id,
            action_rank=action_rank,
            fjsp_algorithm=fjsp_profile["algorithm"],
            mapf_algorithm=mapf_profile["algorithm"],
            profile_config_hash=canonical_sha256(profile),
            status="completed",
            horizon_type="terminal",
            horizon_completed=True,
            terminal_done=terminal_done,
            terminal_raw_makespan=raw_makespan,
            terminal_capped_makespan=cost,
            episode_cap=_integer(
                row.get("episode_cap"),
                f"simulation row {action_id} episode_cap",
                minimum=1,
            ),
            rollout_step_count=rollout_step_count,
            physical_outcome_hash=row.get("physical_outcome_hash"),
            fjsp_fallback_used=row.get("fjsp_fallback_used"),
            mapf_fallback_count=row.get("mapf_fallback_count"),
            accepted_for_atomic_commit=True,
            late_completed=False,
            process_deadline_audit=process_audit,
            fjsp_deadline_audit=fjsp_deadline_audit,
            mapf_deadline_audits_hash=canonical_sha256(mapf_audits),
            physical_invariants=invariants,
            failed_physical_invariants=tuple(
                row.get("failed_physical_invariants")
            ),
            skyengine_commit=skyengine_commit,
            mapf_commit=mapf_commit,
            fjsp_commit=fjsp_commit,
            skyengine_image_digest=skyengine_image_digest,
            mapf_image_digest=mapf_profile.get("image_digest"),
            fjsp_image_digest=fjsp_profile.get("image_digest"),
            profile_config_sha256=profile_config_sha256,
            snapshot_source_sha256=snapshot_source_sha256,
            fjsp_input_sha256=fjsp_input_sha256,
            mapf_input_sha256=mapf_input_sha256,
            source_run_sha256=source_run_sha256,
            source_manifest_sha256=source_manifest_sha256,
        )
        branches.append(branch)

    normalized, group = validate_flat_root_teacher_group(branches)
    selected_action = _required_mapping(
        decision.get("selected_action"),
        "decision selected_action",
    ).get("action_id")
    if selected_action != group.teacher_selected_action_id:
        raise ValueError("Root MC selected action does not match costs")
    return normalized, group


def validate_flat_root_teacher_group(
    branches: Sequence[FlatRootTeacherBranch],
) -> tuple[
    tuple[FlatRootTeacherBranch, ...],
    FlatRootTeacherGroup,
]:
    normalized = tuple(branches)
    if len(normalized) != len(FLAT_ROOT_ACTION_VOCABULARY):
        raise ValueError("Teacher group must contain exactly six branches")
    if not all(
        isinstance(item, FlatRootTeacherBranch) for item in normalized
    ):
        raise ValueError(
            "Teacher group must contain FlatRootTeacherBranch records"
        )
    by_action = {item.action_id: item for item in normalized}
    if len(by_action) != len(normalized):
        raise ValueError("Teacher group contains duplicate action branches")
    if set(by_action) != set(FLAT_ROOT_ACTION_VOCABULARY):
        raise ValueError("Teacher group action set is incomplete")
    ordered = tuple(
        by_action[action_id]
        for action_id in FLAT_ROOT_ACTION_VOCABULARY
    )

    signature_fields = (
        "protocol_sha256",
        "counterfactual_group_id",
        "cluster_id",
        "seed_role",
        "state_seed",
        "rollout_seed",
        "reserved_execution_seed",
        "solver_seed",
        "snapshot_hash",
        "snapshot_artifact_sha256",
        "state_payload_hash",
        "feature_schema_sha256",
        "model_features_hash",
        "action_schema_sha256",
        "action_vocabulary",
        "legal_action_ids",
        "legal_action_mask",
        "skyengine_commit",
        "mapf_commit",
        "fjsp_commit",
        "skyengine_image_digest",
        "profile_config_sha256",
        "snapshot_source_sha256",
        "fjsp_input_sha256",
        "mapf_input_sha256",
        "source_run_sha256",
        "source_manifest_sha256",
    )
    reference = ordered[0]
    for branch in ordered[1:]:
        mismatches = [
            field_name
            for field_name in signature_fields
            if getattr(branch, field_name)
            != getattr(reference, field_name)
        ]
        if mismatches:
            raise ValueError(
                "Teacher group branches disagree on: "
                + ", ".join(mismatches)
            )

    costs = tuple(
        branch.terminal_capped_makespan for branch in ordered
    )
    best_cost = min(costs)
    optimal = tuple(
        action_id
        for action_id, cost in zip(
            FLAT_ROOT_ACTION_VOCABULARY,
            costs,
        )
        if cost == best_cost
    )
    selected = optimal[0]
    fallback_cost = costs[
        FLAT_ROOT_ACTION_VOCABULARY.index(FALLBACK_ACTION_ID)
    ]
    best_fixed_cost = costs[
        FLAT_ROOT_ACTION_VOCABULARY.index(BEST_FIXED_ACTION_ID)
    ]
    hard = tuple(
        1.0 if action_id == selected else 0.0
        for action_id in FLAT_ROOT_ACTION_VOCABULARY
    )
    tie_probability = 1.0 / len(optimal)
    tie_aware = tuple(
        tie_probability if action_id in optimal else 0.0
        for action_id in FLAT_ROOT_ACTION_VOCABULARY
    )
    soft_unnormalized = tuple(
        math.exp(-(cost - best_cost) / 10.0) for cost in costs
    )
    soft_total = sum(soft_unnormalized)
    sorted_costs = sorted(costs)
    group = FlatRootTeacherGroup(
        protocol_sha256=reference.protocol_sha256,
        counterfactual_group_id=reference.counterfactual_group_id,
        cluster_id=reference.cluster_id,
        seed_role=reference.seed_role,
        action_vocabulary=FLAT_ROOT_ACTION_VOCABULARY,
        ordered_action_costs=costs,
        optimal_action_ids=optimal,
        teacher_selected_action_id=selected,
        fallback_action_id=FALLBACK_ACTION_ID,
        best_fixed_action_id=BEST_FIXED_ACTION_ID,
        top2_margin=sorted_costs[1] - sorted_costs[0],
        hard_policy_target=hard,
        tie_aware_policy_target=tie_aware,
        soft_policy_target_tau10=tuple(
            value / soft_total for value in soft_unnormalized
        ),
        oracle_regrets=tuple(cost - best_cost for cost in costs),
        safe_baseline_advantages=tuple(
            fallback_cost - cost for cost in costs
        ),
        best_fixed_advantages=tuple(
            best_fixed_cost - cost for cost in costs
        ),
        group_branch_hashes=tuple(
            branch.record_hash for branch in ordered
        ),
    )
    return ordered, group


def flat_root_teacher_group_to_transitions(
    branches: Sequence[FlatRootTeacherBranch],
) -> tuple[DecisionTransition, ...]:
    ordered, group = validate_flat_root_teacher_group(branches)
    transitions = []
    for index, branch in enumerate(ordered):
        transitions.append(
            DecisionTransition(
                decision_id=branch.record_id,
                counterfactual_group_id=(
                    branch.counterfactual_group_id
                ),
                cluster_id=branch.cluster_id,
                snapshot_hash=branch.snapshot_hash,
                event_type=branch.event_type,
                event_intensity=None,
                decision_state=branch.state_payload,
                feature_schema_hash=branch.feature_schema_sha256,
                action_vocabulary=branch.action_vocabulary,
                legal_action_ids=branch.legal_action_ids,
                legal_action_mask=branch.legal_action_mask,
                selected_action_id=branch.action_id,
                selected_solver_profile=branch.action_id,
                behavior_backend=(
                    "stratified_root_monte_carlo.teacher_branch"
                ),
                behavior_config_hash=branch.profile_config_hash,
                behavior_propensity=None,
                duration_steps=branch.rollout_step_count,
                cumulative_cost={
                    "capped_makespan": (
                        branch.terminal_capped_makespan
                    ),
                    "oracle_regret": group.oracle_regrets[index],
                    "safe_baseline_advantage": (
                        group.safe_baseline_advantages[index]
                    ),
                    "best_fixed_advantage": (
                        group.best_fixed_advantages[index]
                    ),
                },
                next_decision_state=None,
                terminal=True,
                terminal_makespan=(
                    branch.terminal_capped_makespan
                ),
                terminal_twt=None,
                terminal_otd=None,
                terminal_nervousness=None,
                physical_invariants=branch.physical_invariants,
                planning_seed=branch.rollout_seed,
                execution_seed=branch.reserved_execution_seed,
                code_commit=branch.skyengine_commit,
                container_digest=branch.skyengine_image_digest,
                input_artifact_hash=(
                    branch.snapshot_artifact_sha256
                ),
                metadata={
                    "teacher_branch_schema_version": (
                        branch.schema_version
                    ),
                    "teacher_branch_hash": branch.record_hash,
                    "teacher_group_schema_version": (
                        group.schema_version
                    ),
                    "teacher_group_hash": group.group_hash,
                    "seed_role": branch.seed_role,
                    "rollout_seed": branch.rollout_seed,
                    "reserved_execution_seed": (
                        branch.reserved_execution_seed
                    ),
                    "terminal_done": branch.terminal_done,
                    "mapf_commit": branch.mapf_commit,
                    "fjsp_commit": branch.fjsp_commit,
                    "mapf_image_digest": (
                        branch.mapf_image_digest
                    ),
                    "fjsp_image_digest": (
                        branch.fjsp_image_digest
                    ),
                    "source_run_sha256": (
                        branch.source_run_sha256
                    ),
                    "source_manifest_sha256": (
                        branch.source_manifest_sha256
                    ),
                },
            )
        )
    return tuple(transitions)


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def write_flat_root_teacher_group(
    output_dir: Path,
    branches: Sequence[FlatRootTeacherBranch],
) -> FlatRootTeacherGroup:
    output_dir = Path(output_dir)
    ordered, group = validate_flat_root_teacher_group(branches)
    transitions = flat_root_teacher_group_to_transitions(ordered)
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = (
        output_dir / TEACHER_BRANCHES_FILE,
        output_dir / TEACHER_GROUP_FILE,
        output_dir / TEACHER_TRANSITIONS_FILE,
    )
    existing = [path.name for path in targets if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite immutable Teacher files: "
            + ", ".join(existing)
        )
    branch_jsonl = "\n".join(
        json.dumps(
            branch.to_dict(),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        for branch in ordered
    ) + "\n"
    transition_jsonl = "\n".join(
        json.dumps(
            transition.to_dict(),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        for transition in transitions
    ) + "\n"
    _atomic_write_text(
        output_dir / TEACHER_BRANCHES_FILE,
        branch_jsonl,
    )
    write_json(output_dir / TEACHER_GROUP_FILE, group.to_dict())
    _atomic_write_text(
        output_dir / TEACHER_TRANSITIONS_FILE,
        transition_jsonl,
    )
    return group


def validate_flat_root_teacher_directory(
    directory: Path,
) -> tuple[
    tuple[FlatRootTeacherBranch, ...],
    FlatRootTeacherGroup,
    tuple[DecisionTransition, ...],
]:
    directory = Path(directory)
    branch_path = directory / TEACHER_BRANCHES_FILE
    group_path = directory / TEACHER_GROUP_FILE
    transition_path = directory / TEACHER_TRANSITIONS_FILE
    try:
        branch_lines = branch_path.read_text(
            encoding="utf-8"
        ).splitlines()
        transition_lines = transition_path.read_text(
            encoding="utf-8"
        ).splitlines()
    except OSError as exc:
        raise ValueError(
            f"cannot read Teacher directory: {directory}"
        ) from exc
    if not branch_lines or any(not line.strip() for line in branch_lines):
        raise ValueError("Teacher branch JSONL is empty or has blank lines")
    if not transition_lines or any(
        not line.strip() for line in transition_lines
    ):
        raise ValueError(
            "Teacher transition JSONL is empty or has blank lines"
        )
    try:
        branches = tuple(
            FlatRootTeacherBranch.from_dict(json.loads(line))
            for line in branch_lines
        )
        transitions = tuple(
            DecisionTransition.from_dict(json.loads(line))
            for line in transition_lines
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError("invalid Teacher JSONL") from exc
    ordered, expected_group = validate_flat_root_teacher_group(branches)
    actual_group = FlatRootTeacherGroup.from_dict(read_json(group_path))
    if actual_group.group_hash != expected_group.group_hash:
        raise ValueError("Teacher group summary does not match branches")
    expected_transitions = flat_root_teacher_group_to_transitions(ordered)
    if tuple(item.record_hash for item in transitions) != tuple(
        item.record_hash for item in expected_transitions
    ):
        raise ValueError("Teacher transitions do not match branches")
    return ordered, actual_group, transitions
