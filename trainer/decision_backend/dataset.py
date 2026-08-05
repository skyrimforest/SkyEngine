"""Immutable decision dataset construction and cluster-safe splitting."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contracts import (
    TRANSITION_SCHEMA_VERSION,
    DecisionTransition,
    _mapping,
    _nonempty,
    _sha256,
    _strict_mapping,
    _string_tuple,
    canonical_sha256,
    read_json,
    sha256_file,
    write_json,
)


SPLIT_SCHEMA_VERSION = "skycausal.decision-split-manifest.v1"
DATASET_SCHEMA_VERSION = "skycausal.decision-dataset-manifest.v1"

STANDARD_SPLITS = (
    "train",
    "development",
    "locked_validation",
    "cross_event_ood",
    "cross_family_ood",
    "cross_topology_ood",
)

TRANSITIONS_FILE = "transitions.jsonl"
SPLIT_MANIFEST_FILE = "split_manifest.json"
DATASET_MANIFEST_FILE = "dataset_manifest.json"


def _nonnegative_counts(
    value: Mapping[str, Any],
    field_name: str,
) -> dict[str, int]:
    normalized = _mapping(value, field_name)
    counts = {}
    for name, count in normalized.items():
        split_name = _nonempty(name, f"{field_name} split")
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
        ):
            raise ValueError(
                f"{field_name}.{split_name} must be a nonnegative int"
            )
        counts[split_name] = count
    return counts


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


@dataclass(frozen=True, kw_only=True)
class DatasetSplitManifest:
    strategy: str
    seed: int
    assignments: Mapping[str, str]
    split_record_counts: Mapping[str, int]
    split_cluster_counts: Mapping[str, int]
    locked_splits: tuple[str, ...] = ("locked_validation",)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "strategy", _nonempty(self.strategy, "strategy")
        )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an int")
        raw_assignments = _mapping(self.assignments, "assignments")
        if not raw_assignments:
            raise ValueError("assignments must not be empty")
        assignments = {}
        for cluster_id, split_name in raw_assignments.items():
            normalized_cluster = _nonempty(cluster_id, "cluster_id")
            normalized_split = _nonempty(split_name, "split name")
            if normalized_split not in STANDARD_SPLITS:
                raise ValueError(
                    f"unknown split name: {normalized_split!r}"
                )
            assignments[normalized_cluster] = normalized_split
        object.__setattr__(self, "assignments", assignments)

        record_counts = _nonnegative_counts(
            self.split_record_counts,
            "split_record_counts",
        )
        cluster_counts = _nonnegative_counts(
            self.split_cluster_counts,
            "split_cluster_counts",
        )
        used_splits = set(assignments.values())
        if set(record_counts) != used_splits:
            raise ValueError(
                "split_record_counts must cover exactly the assigned splits"
            )
        if set(cluster_counts) != used_splits:
            raise ValueError(
                "split_cluster_counts must cover exactly the assigned splits"
            )
        actual_cluster_counts = Counter(assignments.values())
        if dict(actual_cluster_counts) != cluster_counts:
            raise ValueError(
                "split_cluster_counts do not match assignments"
            )
        object.__setattr__(
            self, "split_record_counts", record_counts
        )
        object.__setattr__(
            self, "split_cluster_counts", cluster_counts
        )

        locked_splits = _string_tuple(
            self.locked_splits,
            "locked_splits",
            allow_empty=True,
        )
        unknown_locked = sorted(set(locked_splits) - used_splits)
        if unknown_locked:
            raise ValueError(
                "locked_splits are not assigned: "
                + ", ".join(unknown_locked)
            )
        object.__setattr__(self, "locked_splits", locked_splits)
        object.__setattr__(
            self, "metadata", _mapping(self.metadata, "metadata")
        )

    @property
    def schema_version(self) -> str:
        return SPLIT_SCHEMA_VERSION

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "strategy": self.strategy,
            "seed": self.seed,
            "assignments": dict(self.assignments),
            "split_record_counts": dict(self.split_record_counts),
            "split_cluster_counts": dict(self.split_cluster_counts),
            "locked_splits": list(self.locked_splits),
            "metadata": dict(self.metadata),
        }

    @property
    def manifest_hash(self) -> str:
        return canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
    ) -> "DatasetSplitManifest":
        expected = {
            "schema_version",
            "strategy",
            "seed",
            "assignments",
            "split_record_counts",
            "split_cluster_counts",
            "locked_splits",
            "metadata",
        }
        data = _strict_mapping(
            value,
            expected,
            expected - {"locked_splits", "metadata"},
            "dataset split manifest",
        )
        schema_version = data.pop(
            "schema_version",
            SPLIT_SCHEMA_VERSION,
        )
        if schema_version != SPLIT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported split schema: {schema_version!r}"
            )
        return cls(**data)


@dataclass(frozen=True, kw_only=True)
class DecisionDatasetManifest:
    dataset_id: str
    transition_schema_version: str
    record_count: int
    counterfactual_group_count: int
    cluster_count: int
    event_types: tuple[str, ...]
    feature_schema_hash: str
    action_vocabulary: tuple[str, ...]
    split_manifest_hash: str
    split_record_counts: Mapping[str, int]
    file_hashes: Mapping[str, str]
    source_artifacts: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "dataset_id", _sha256(self.dataset_id, "dataset_id")
        )
        if self.transition_schema_version != TRANSITION_SCHEMA_VERSION:
            raise ValueError(
                "transition_schema_version is not supported"
            )
        for field_name in (
            "record_count",
            "counterfactual_group_count",
            "cluster_count",
        ):
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(f"{field_name} must be a positive int")
        object.__setattr__(
            self,
            "event_types",
            _string_tuple(self.event_types, "event_types"),
        )
        object.__setattr__(
            self,
            "feature_schema_hash",
            _sha256(
                self.feature_schema_hash,
                "feature_schema_hash",
            ),
        )
        object.__setattr__(
            self,
            "action_vocabulary",
            _string_tuple(
                self.action_vocabulary,
                "action_vocabulary",
            ),
        )
        object.__setattr__(
            self,
            "split_manifest_hash",
            _sha256(
                self.split_manifest_hash,
                "split_manifest_hash",
            ),
        )
        split_record_counts = _nonnegative_counts(
            self.split_record_counts,
            "split_record_counts",
        )
        if sum(split_record_counts.values()) != self.record_count:
            raise ValueError(
                "split_record_counts must sum to record_count"
            )
        object.__setattr__(
            self,
            "split_record_counts",
            split_record_counts,
        )

        raw_hashes = _mapping(self.file_hashes, "file_hashes")
        file_hashes = {
            _nonempty(path, "dataset file path"): _sha256(
                digest,
                f"file_hashes.{path}",
            )
            for path, digest in raw_hashes.items()
        }
        required_files = {TRANSITIONS_FILE, SPLIT_MANIFEST_FILE}
        if set(file_hashes) != required_files:
            raise ValueError(
                "file_hashes must contain transitions and split manifest"
            )
        if file_hashes[TRANSITIONS_FILE] != self.dataset_id:
            raise ValueError(
                "dataset_id must match transitions.jsonl hash"
            )
        object.__setattr__(self, "file_hashes", file_hashes)

        raw_sources = _mapping(
            self.source_artifacts,
            "source_artifacts",
        )
        sources = {
            _nonempty(path, "source artifact path"): _sha256(
                digest,
                f"source_artifacts.{path}",
            )
            for path, digest in raw_sources.items()
        }
        object.__setattr__(self, "source_artifacts", sources)
        object.__setattr__(
            self, "metadata", _mapping(self.metadata, "metadata")
        )

    @property
    def schema_version(self) -> str:
        return DATASET_SCHEMA_VERSION

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "dataset_id": self.dataset_id,
            "transition_schema_version": (
                self.transition_schema_version
            ),
            "record_count": self.record_count,
            "counterfactual_group_count": (
                self.counterfactual_group_count
            ),
            "cluster_count": self.cluster_count,
            "event_types": list(self.event_types),
            "feature_schema_hash": self.feature_schema_hash,
            "action_vocabulary": list(self.action_vocabulary),
            "split_manifest_hash": self.split_manifest_hash,
            "split_record_counts": dict(self.split_record_counts),
            "file_hashes": dict(self.file_hashes),
            "source_artifacts": dict(self.source_artifacts),
            "metadata": dict(self.metadata),
        }

    @property
    def manifest_hash(self) -> str:
        return canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
    ) -> "DecisionDatasetManifest":
        expected = {
            "schema_version",
            "dataset_id",
            "transition_schema_version",
            "record_count",
            "counterfactual_group_count",
            "cluster_count",
            "event_types",
            "feature_schema_hash",
            "action_vocabulary",
            "split_manifest_hash",
            "split_record_counts",
            "file_hashes",
            "source_artifacts",
            "metadata",
        }
        data = _strict_mapping(
            value,
            expected,
            expected - {"source_artifacts", "metadata"},
            "decision dataset manifest",
        )
        schema_version = data.pop(
            "schema_version",
            DATASET_SCHEMA_VERSION,
        )
        if schema_version != DATASET_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported dataset schema: {schema_version!r}"
            )
        return cls(**data)


def validate_transitions(
    transitions: Sequence[DecisionTransition],
) -> tuple[DecisionTransition, ...]:
    normalized = tuple(transitions)
    if not normalized:
        raise ValueError("decision dataset must not be empty")
    if not all(
        isinstance(item, DecisionTransition) for item in normalized
    ):
        raise ValueError(
            "decision dataset must contain DecisionTransition records"
        )

    decision_ids = [item.decision_id for item in normalized]
    if len(decision_ids) != len(set(decision_ids)):
        raise ValueError("decision_id must be unique")

    feature_hashes = {
        item.feature_schema_hash for item in normalized
    }
    if len(feature_hashes) != 1:
        raise ValueError(
            "a dataset may contain only one feature schema"
        )
    vocabularies = {
        item.action_vocabulary for item in normalized
    }
    if len(vocabularies) != 1:
        raise ValueError(
            "a dataset may contain only one action vocabulary"
        )

    group_signatures = {}
    group_actions = defaultdict(set)
    snapshot_clusters = {}
    for item in normalized:
        failed_invariants = sorted(
            name
            for name, passed in item.physical_invariants.items()
            if not passed
        )
        if failed_invariants:
            raise ValueError(
                f"decision {item.decision_id} failed physical "
                f"invariants: {', '.join(failed_invariants)}"
            )

        state_hash = canonical_sha256(item.decision_state)
        signature = (
            item.cluster_id,
            item.snapshot_hash,
            item.event_type,
            item.feature_schema_hash,
            item.action_vocabulary,
            item.legal_action_ids,
            state_hash,
        )
        previous = group_signatures.setdefault(
            item.counterfactual_group_id,
            signature,
        )
        if previous != signature:
            raise ValueError(
                "counterfactual_group_id must identify one state, "
                "snapshot, cluster, and legal action set"
            )
        if (
            item.selected_action_id
            in group_actions[item.counterfactual_group_id]
        ):
            raise ValueError(
                "counterfactual group contains a duplicate action branch"
            )
        group_actions[item.counterfactual_group_id].add(
            item.selected_action_id
        )

        previous_cluster = snapshot_clusters.setdefault(
            item.snapshot_hash,
            item.cluster_id,
        )
        if previous_cluster != item.cluster_id:
            raise ValueError(
                "snapshot_hash must belong to exactly one cluster"
            )
    return normalized


def _allocate_cluster_counts(
    cluster_count: int,
    ratios: Mapping[str, float],
) -> dict[str, int]:
    if not isinstance(ratios, Mapping) or not ratios:
        raise ValueError("split ratios must not be empty")
    normalized = {}
    for split_name, ratio in ratios.items():
        name = _nonempty(split_name, "split name")
        if name not in STANDARD_SPLITS:
            raise ValueError(f"unknown split name: {name!r}")
        if isinstance(ratio, bool) or not isinstance(
            ratio,
            (int, float),
        ):
            raise ValueError(f"split ratio for {name} must be numeric")
        numeric_ratio = float(ratio)
        if not math.isfinite(numeric_ratio) or numeric_ratio <= 0:
            raise ValueError(
                f"split ratio for {name} must be positive"
            )
        normalized[name] = numeric_ratio

    if cluster_count < len(normalized):
        raise ValueError(
            "not enough clusters to populate every requested split"
        )
    total = sum(normalized.values())
    remaining = cluster_count - len(normalized)
    raw_extra = {
        name: remaining * ratio / total
        for name, ratio in normalized.items()
    }
    counts = {
        name: 1 + int(math.floor(extra))
        for name, extra in raw_extra.items()
    }
    undistributed = cluster_count - sum(counts.values())
    order = sorted(
        normalized,
        key=lambda name: (
            -(raw_extra[name] - math.floor(raw_extra[name])),
            name,
        ),
    )
    for name in order[:undistributed]:
        counts[name] += 1
    return counts


def build_cluster_split(
    transitions: Sequence[DecisionTransition],
    *,
    ratios: Mapping[str, float] | None = None,
    seed: int = 20260805,
    locked_splits: Sequence[str] = ("locked_validation",),
) -> DatasetSplitManifest:
    normalized = validate_transitions(transitions)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    ratios = ratios or {
        "train": 0.70,
        "development": 0.15,
        "locked_validation": 0.15,
    }
    cluster_ids = sorted({item.cluster_id for item in normalized})
    counts = _allocate_cluster_counts(len(cluster_ids), ratios)
    ordered_clusters = sorted(
        cluster_ids,
        key=lambda cluster_id: hashlib.sha256(
            f"{seed}:{cluster_id}".encode("utf-8")
        ).hexdigest(),
    )

    assignments = {}
    offset = 0
    for split_name in ratios:
        next_offset = offset + counts[split_name]
        for cluster_id in ordered_clusters[offset:next_offset]:
            assignments[cluster_id] = split_name
        offset = next_offset

    return build_explicit_split(
        normalized,
        assignments=assignments,
        seed=seed,
        strategy="cluster_hash_v1",
        locked_splits=locked_splits,
        metadata={"requested_ratios": dict(ratios)},
    )


def build_explicit_split(
    transitions: Sequence[DecisionTransition],
    *,
    assignments: Mapping[str, str],
    seed: int,
    strategy: str = "explicit_cluster_assignment_v1",
    locked_splits: Sequence[str] = ("locked_validation",),
    metadata: Mapping[str, Any] | None = None,
) -> DatasetSplitManifest:
    normalized = validate_transitions(transitions)
    normalized_assignments = _mapping(assignments, "assignments")
    clusters = {item.cluster_id for item in normalized}
    missing = sorted(clusters - set(normalized_assignments))
    extra = sorted(set(normalized_assignments) - clusters)
    if missing or extra:
        details = []
        if missing:
            details.append("missing=" + ",".join(missing))
        if extra:
            details.append("extra=" + ",".join(extra))
        raise ValueError(
            "split assignments must cover dataset clusters exactly: "
            + "; ".join(details)
        )

    record_counts = Counter(
        normalized_assignments[item.cluster_id]
        for item in normalized
    )
    cluster_counts = Counter(normalized_assignments.values())
    manifest = DatasetSplitManifest(
        strategy=strategy,
        seed=seed,
        assignments=normalized_assignments,
        split_record_counts=dict(record_counts),
        split_cluster_counts=dict(cluster_counts),
        locked_splits=tuple(locked_splits),
        metadata=metadata or {},
    )
    validate_split_manifest(normalized, manifest)
    return manifest


def validate_split_manifest(
    transitions: Sequence[DecisionTransition],
    split_manifest: DatasetSplitManifest,
) -> None:
    normalized = validate_transitions(transitions)
    if not isinstance(split_manifest, DatasetSplitManifest):
        raise ValueError(
            "split_manifest must be DatasetSplitManifest"
        )
    clusters = {item.cluster_id for item in normalized}
    if set(split_manifest.assignments) != clusters:
        raise ValueError(
            "split manifest must assign every dataset cluster exactly once"
        )

    actual_record_counts = Counter(
        split_manifest.assignments[item.cluster_id]
        for item in normalized
    )
    if dict(actual_record_counts) != dict(
        split_manifest.split_record_counts
    ):
        raise ValueError(
            "split record counts do not match dataset records"
        )

    group_splits = defaultdict(set)
    snapshot_splits = defaultdict(set)
    for item in normalized:
        split_name = split_manifest.assignments[item.cluster_id]
        group_splits[item.counterfactual_group_id].add(split_name)
        snapshot_splits[item.snapshot_hash].add(split_name)
    if any(len(splits) != 1 for splits in group_splits.values()):
        raise ValueError(
            "counterfactual groups must not cross dataset splits"
        )
    if any(len(splits) != 1 for splits in snapshot_splits.values()):
        raise ValueError("snapshots must not cross dataset splits")


def _load_transitions(path: Path) -> tuple[DecisionTransition, ...]:
    records = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read decision dataset: {path}") from exc
    if not lines:
        raise ValueError("transitions.jsonl must not be empty")
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(
                f"blank JSONL record at line {line_number}"
            )
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"invalid transition JSON at line {line_number}"
            ) from exc
        try:
            records.append(DecisionTransition.from_dict(value))
        except ValueError as exc:
            raise ValueError(
                f"invalid transition at line {line_number}: {exc}"
            ) from exc
    return validate_transitions(records)


def write_decision_dataset(
    output_dir: Path,
    transitions: Sequence[DecisionTransition],
    split_manifest: DatasetSplitManifest,
    *,
    source_artifacts: Mapping[str, str] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> DecisionDatasetManifest:
    output_dir = Path(output_dir)
    normalized = validate_transitions(transitions)
    validate_split_manifest(normalized, split_manifest)
    output_dir.mkdir(parents=True, exist_ok=True)

    targets = (
        output_dir / TRANSITIONS_FILE,
        output_dir / SPLIT_MANIFEST_FILE,
        output_dir / DATASET_MANIFEST_FILE,
    )
    existing = [path.name for path in targets if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite immutable dataset files: "
            + ", ".join(existing)
        )

    ordered = sorted(normalized, key=lambda item: item.decision_id)
    jsonl = "\n".join(
        json.dumps(
            item.to_dict(),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        for item in ordered
    ) + "\n"
    transitions_path = output_dir / TRANSITIONS_FILE
    split_path = output_dir / SPLIT_MANIFEST_FILE
    _atomic_write_text(transitions_path, jsonl)
    write_json(split_path, split_manifest.to_dict())

    dataset_id = sha256_file(transitions_path)
    manifest = DecisionDatasetManifest(
        dataset_id=dataset_id,
        transition_schema_version=TRANSITION_SCHEMA_VERSION,
        record_count=len(ordered),
        counterfactual_group_count=len(
            {item.counterfactual_group_id for item in ordered}
        ),
        cluster_count=len({item.cluster_id for item in ordered}),
        event_types=tuple(
            sorted({item.event_type for item in ordered})
        ),
        feature_schema_hash=ordered[0].feature_schema_hash,
        action_vocabulary=ordered[0].action_vocabulary,
        split_manifest_hash=split_manifest.manifest_hash,
        split_record_counts=split_manifest.split_record_counts,
        file_hashes={
            TRANSITIONS_FILE: dataset_id,
            SPLIT_MANIFEST_FILE: sha256_file(split_path),
        },
        source_artifacts=source_artifacts or {},
        metadata=metadata or {},
    )
    write_json(output_dir / DATASET_MANIFEST_FILE, manifest.to_dict())
    return manifest


def validate_dataset_directory(
    dataset_dir: Path,
) -> tuple[
    tuple[DecisionTransition, ...],
    DatasetSplitManifest,
    DecisionDatasetManifest,
]:
    dataset_dir = Path(dataset_dir)
    transitions_path = dataset_dir / TRANSITIONS_FILE
    split_path = dataset_dir / SPLIT_MANIFEST_FILE
    manifest_path = dataset_dir / DATASET_MANIFEST_FILE
    missing = [
        path.name
        for path in (transitions_path, split_path, manifest_path)
        if not path.is_file()
    ]
    if missing:
        raise ValueError(
            "dataset directory is missing: " + ", ".join(missing)
        )

    transitions = _load_transitions(transitions_path)
    split_manifest = DatasetSplitManifest.from_dict(
        read_json(split_path)
    )
    manifest = DecisionDatasetManifest.from_dict(
        read_json(manifest_path)
    )
    validate_split_manifest(transitions, split_manifest)

    actual_file_hashes = {
        TRANSITIONS_FILE: sha256_file(transitions_path),
        SPLIT_MANIFEST_FILE: sha256_file(split_path),
    }
    if actual_file_hashes != dict(manifest.file_hashes):
        raise ValueError("dataset file hash mismatch")
    if split_manifest.manifest_hash != manifest.split_manifest_hash:
        raise ValueError("split manifest canonical hash mismatch")
    if len(transitions) != manifest.record_count:
        raise ValueError("dataset record_count mismatch")
    if len(
        {item.counterfactual_group_id for item in transitions}
    ) != manifest.counterfactual_group_count:
        raise ValueError("counterfactual_group_count mismatch")
    if len(
        {item.cluster_id for item in transitions}
    ) != manifest.cluster_count:
        raise ValueError("cluster_count mismatch")
    if tuple(
        sorted({item.event_type for item in transitions})
    ) != manifest.event_types:
        raise ValueError("event_types mismatch")
    if (
        transitions[0].feature_schema_hash
        != manifest.feature_schema_hash
    ):
        raise ValueError("feature schema hash mismatch")
    if (
        transitions[0].action_vocabulary
        != manifest.action_vocabulary
    ):
        raise ValueError("action vocabulary mismatch")
    if dict(split_manifest.split_record_counts) != dict(
        manifest.split_record_counts
    ):
        raise ValueError("manifest split counts mismatch")
    return transitions, split_manifest, manifest
