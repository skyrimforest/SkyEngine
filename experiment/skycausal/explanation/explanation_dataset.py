"""Validated explanation dataset with deterministic semantic identity."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from experiment.skycausal.explanation.mechanism_trace import (
    BranchOutcome,
    CounterfactualExplanationResult,
    MechanismTrace,
    TemporalDifference,
)
from experiment.skycausal.solver_recipe import canonical_hash


EXPLANATION_DATASET_SCHEMA_VERSION = (
    "skycausal.counterfactual-explanation-dataset.v1"
)


def _branch(payload: Mapping[str, Any]) -> BranchOutcome:
    return BranchOutcome(
        schema_version=str(payload["schema_version"]),
        action_id=str(payload["action_id"]),
        status=str(payload["status"]),
        terminal_outcome=payload.get("terminal_outcome"),
        terminal_metrics=payload.get("terminal_metrics", {}),
        trajectory=tuple(payload.get("trajectory", ())),
        mechanism_checkpoints=tuple(
            payload.get("mechanism_checkpoints", ())
        ),
        cost=payload.get("cost", {}),
        root_unchanged=bool(payload.get("root_unchanged", False)),
        failure_reason=payload.get("failure_reason"),
    )


def _result(
    payload: Mapping[str, Any],
) -> CounterfactualExplanationResult:
    return CounterfactualExplanationResult(
        schema_version=str(payload["schema_version"]),
        explanation_id=str(payload["explanation_id"]),
        explanation_type=str(payload["explanation_type"]),
        context_id=str(payload["context_id"]),
        snapshot_hash=str(payload["snapshot_hash"]),
        tape_hash=str(payload["tape_hash"]),
        actual_action=payload["actual_action"],
        alternatives=tuple(payload.get("alternatives", ())),
        actual_outcome=payload.get("actual_outcome"),
        alternative_outcomes=payload.get("alternative_outcomes", {}),
        best_alternative_id=payload.get("best_alternative_id"),
        actual_advantage=payload.get("actual_advantage"),
        decision_regret=payload.get("decision_regret"),
        mechanism_traces=tuple(
            MechanismTrace(
                schema_version=str(item["schema_version"]),
                metric_name=str(item["metric_name"]),
                actual_value=float(item["actual_value"]),
                counterfactual_value=float(
                    item["counterfactual_value"]
                ),
                delta=float(item["delta"]),
                first_divergence_step=item.get(
                    "first_divergence_step"
                ),
                comparison_step=item.get("comparison_step"),
            )
            for item in payload.get("mechanism_traces", ())
        ),
        temporal_differences=tuple(
            TemporalDifference(
                schema_version=str(item["schema_version"]),
                relative_step=int(item["relative_step"]),
                values=item.get("values", {}),
            )
            for item in payload.get("temporal_differences", ())
        ),
        first_divergence_step=payload.get("first_divergence_step"),
        actual_branch=_branch(payload["actual_branch"]),
        alternative_branches={
            key: _branch(value)
            for key, value in payload.get(
                "alternative_branches",
                {},
            ).items()
        },
        provenance=payload.get("provenance", {}),
    )


@dataclass(frozen=True)
class CounterfactualExplanationDataset:
    records: tuple[CounterfactualExplanationResult, ...]
    metadata: Mapping[str, Any]
    schema_version: str = EXPLANATION_DATASET_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != EXPLANATION_DATASET_SCHEMA_VERSION:
            raise ValueError("unsupported explanation dataset schema")
        ordered = tuple(
            sorted(self.records, key=lambda item: item.explanation_id)
        )
        identifiers = [item.explanation_id for item in ordered]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("duplicate explanation identity")
        if not all(
            bool(item.provenance.get("root_unchanged"))
            for item in ordered
        ):
            raise ValueError("dataset contains root-mutating explanation")
        object.__setattr__(self, "records", ordered)
        object.__setattr__(
            self,
            "metadata",
            deepcopy(dict(self.metadata)),
        )

    @property
    def dataset_hash(self) -> str:
        return canonical_hash(
            {
                "schema_version": self.schema_version,
                "records": [
                    item.deterministic_payload()
                    for item in self.records
                ],
                "metadata": self.metadata,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "records": [item.to_dict() for item in self.records],
            "metadata": deepcopy(dict(self.metadata)),
            "dataset_hash": self.dataset_hash,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
    ) -> "CounterfactualExplanationDataset":
        dataset = cls(
            schema_version=str(payload["schema_version"]),
            records=tuple(
                _result(item)
                for item in payload.get("records", ())
            ),
            metadata=payload.get("metadata", {}),
        )
        expected = payload.get("dataset_hash")
        if (
            expected is not None
            and str(expected) != dataset.dataset_hash
        ):
            raise ValueError("explanation dataset hash mismatch")
        return dataset
