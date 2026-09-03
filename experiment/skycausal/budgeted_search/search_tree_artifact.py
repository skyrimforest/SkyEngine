"""Deterministic, round-trippable budgeted search tree artifacts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from experiment.skycausal.solver_recipe import canonical_hash


SEARCH_TREE_SCHEMA_VERSION = "skycausal.budgeted-search-tree.v1"


@dataclass(frozen=True)
class SearchTreeNodeArtifact:
    node_id: str
    state_hash: str
    parent_id: str | None
    incoming_action_id: str | None
    depth: int
    visit_count: int
    value_sum: float
    mean_value: float | None
    terminal_evaluations: tuple[Mapping[str, Any], ...] = ()
    admission_status: str = "recorded_admitted"

    def __post_init__(self) -> None:
        if int(self.depth) < 0 or int(self.visit_count) < 0:
            raise ValueError("tree node depth/visits must not be negative")
        if not math.isfinite(float(self.value_sum)):
            raise ValueError("tree node value_sum must be finite")
        if self.mean_value is not None and not math.isfinite(
            float(self.mean_value)
        ):
            raise ValueError("tree node mean_value must be finite")
        object.__setattr__(self, "depth", int(self.depth))
        object.__setattr__(self, "visit_count", int(self.visit_count))
        object.__setattr__(self, "value_sum", float(self.value_sum))
        object.__setattr__(
            self,
            "mean_value",
            None if self.mean_value is None else float(self.mean_value),
        )
        object.__setattr__(
            self,
            "terminal_evaluations",
            tuple(dict(item) for item in self.terminal_evaluations),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "state_hash": self.state_hash,
            "parent_id": self.parent_id,
            "incoming_action_id": self.incoming_action_id,
            "depth": self.depth,
            "visit_count": self.visit_count,
            "value_sum": self.value_sum,
            "mean_value": self.mean_value,
            "terminal_evaluations": [
                dict(item) for item in self.terminal_evaluations
            ],
            "admission_status": self.admission_status,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
    ) -> "SearchTreeNodeArtifact":
        return cls(
            node_id=str(payload["node_id"]),
            state_hash=str(payload["state_hash"]),
            parent_id=payload.get("parent_id"),
            incoming_action_id=payload.get("incoming_action_id"),
            depth=int(payload["depth"]),
            visit_count=int(payload["visit_count"]),
            value_sum=float(payload["value_sum"]),
            mean_value=payload.get("mean_value"),
            terminal_evaluations=tuple(
                payload.get("terminal_evaluations") or ()
            ),
            admission_status=str(
                payload.get("admission_status", "recorded_admitted")
            ),
        )


@dataclass(frozen=True)
class SearchTreeArtifact:
    method: str
    root_state_hash: str
    seed: int
    exploration_constant: float | None
    nodes: tuple[SearchTreeNodeArtifact, ...]
    evaluated_path_ids: tuple[str, ...]
    schema_version: str = SEARCH_TREE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SEARCH_TREE_SCHEMA_VERSION:
            raise ValueError("unsupported search tree schema")
        nodes = tuple(sorted(self.nodes, key=lambda item: item.node_id))
        node_ids = [item.node_id for item in nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("search tree contains duplicate node ids")
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(
            self,
            "evaluated_path_ids",
            tuple(self.evaluated_path_ids),
        )
        object.__setattr__(self, "seed", int(self.seed))
        if self.exploration_constant is not None:
            value = float(self.exploration_constant)
            if value < 0 or not math.isfinite(value):
                raise ValueError(
                    "exploration_constant must be finite and non-negative"
                )
            object.__setattr__(self, "exploration_constant", value)

    def deterministic_signature(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "method": self.method,
            "root_state_hash": self.root_state_hash,
            "seed": self.seed,
            "exploration_constant": self.exploration_constant,
            "nodes": [item.to_dict() for item in self.nodes],
            "evaluated_path_ids": list(self.evaluated_path_ids),
        }

    @property
    def digest(self) -> str:
        return canonical_hash(self.deterministic_signature())

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.deterministic_signature(),
            "tree_digest": self.digest,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SearchTreeArtifact":
        artifact = cls(
            schema_version=str(payload.get("schema_version", "")),
            method=str(payload["method"]),
            root_state_hash=str(payload["root_state_hash"]),
            seed=int(payload["seed"]),
            exploration_constant=payload.get("exploration_constant"),
            nodes=tuple(
                SearchTreeNodeArtifact.from_dict(item)
                for item in payload.get("nodes") or ()
            ),
            evaluated_path_ids=tuple(payload["evaluated_path_ids"]),
        )
        if payload.get("tree_digest") not in {None, artifact.digest}:
            raise ValueError("search tree digest mismatch")
        return artifact


def node_id(
    *,
    root_state_hash: str,
    parent_id: str | None,
    action_id: str | None,
    path_id: str | None = None,
) -> str:
    return canonical_hash(
        {
            "root_state_hash": root_state_hash,
            "parent_id": parent_id,
            "action_id": action_id,
            "path_id": path_id,
        }
    )


def ordered_artifact_nodes(
    values: Sequence[SearchTreeNodeArtifact],
) -> tuple[SearchTreeNodeArtifact, ...]:
    return tuple(sorted(values, key=lambda item: item.node_id))
