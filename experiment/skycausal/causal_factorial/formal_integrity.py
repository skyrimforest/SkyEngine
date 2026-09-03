"""Fail-closed independence and completeness audits for Phase 5D-Formal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from experiment.skycausal.causal_factorial.dataset import (
    FactorialCausalDataset,
)
from experiment.skycausal.causal_factorial.formal_tape_family import (
    FORMAL_TAPE_GENERATOR_ID,
    PILOT_TAPE_GENERATOR_ID,
    TAPE_FAMILY_QUOTAS,
)
from experiment.skycausal.causal_factorial.protocol import FactorialProtocol
from experiment.skycausal.solver_recipe import canonical_hash


FORMAL_INTEGRITY_SCHEMA_VERSION = "skycausal.phase5d-formal-integrity.v1"


def forbidden_development_identity(
    pilot_protocol: Mapping[str, Any],
    pilot_dataset: Mapping[str, Any],
) -> dict[str, Any]:
    states = pilot_protocol.get("states") or ()
    records = pilot_dataset.get("records") or ()
    payload = {
        "pilot_experiment_fingerprint": pilot_protocol.get(
            "experiment_fingerprint"
        ),
        "pilot_dataset_semantic_hash": pilot_dataset.get("semantic_hash"),
        "state_hashes": sorted(
            {
                str(state["state_hash"])
                for state in states
                if state.get("state_hash")
            }
        ),
        "workload_ids": sorted(
            {
                str(state["workload_id"])
                for state in states
                if state.get("workload_id")
            }
        ),
        "workload_families": sorted(
            {
                str(state["workload_family"])
                for state in states
                if state.get("workload_family")
            }
        ),
        "map_topology_hashes": sorted(
            {
                str(state["map_topology_hash"])
                for state in states
                if state.get("map_topology_hash")
            }
        ),
        "concrete_tape_hashes": sorted(
            {
                str(record["tape_hash"])
                for record in records
                if record.get("tape_hash")
            }
        ),
        "forbidden_source_prefixes": ["development:", "phase6-"],
        "pilot_tape_generator_id": PILOT_TAPE_GENERATOR_ID,
    }
    payload["identity_hash"] = canonical_hash(payload)
    return payload


@dataclass(frozen=True)
class FormalIntegrityAudit:
    checks: Mapping[str, bool]
    details: Mapping[str, Any]
    schema_version: str = FORMAL_INTEGRITY_SCHEMA_VERSION

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(self.checks.values())

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "checks": dict(sorted(self.checks.items())),
            "details": dict(self.details),
            "passed": self.passed,
        }


def audit_formal_manifests(
    *,
    state_manifest: Mapping[str, Any],
    tape_manifest: Mapping[str, Any],
    forbidden: Mapping[str, Any],
) -> FormalIntegrityAudit:
    states = tuple(state_manifest.get("states") or ())
    tape_records = tuple(tape_manifest.get("records") or ())
    state_ids = [str(state["state_id"]) for state in states]
    state_hashes = [str(state["state_hash"]) for state in states]
    workload_ids = [str(state["workload_id"]) for state in states]
    workload_families = {
        str(state["workload_family"]) for state in states
    }
    topology_families = {
        str(state["topology_family"]) for state in states
    }
    map_hashes = [str(state["map_topology_hash"]) for state in states]
    combinations = {
        (str(state["workload_id"]), str(state["map_topology_hash"]))
        for state in states
    }
    forbidden_state_hashes = set(forbidden.get("state_hashes") or ())
    forbidden_workloads = set(forbidden.get("workload_ids") or ())
    forbidden_maps = set(forbidden.get("map_topology_hashes") or ())
    forbidden_tapes = set(forbidden.get("concrete_tape_hashes") or ())
    tape_ids_by_state: dict[str, list[str]] = {}
    families_by_state: dict[str, dict[str, int]] = {}
    tape_hashes = []
    for record in tape_records:
        state_id = str(record["state_id"])
        tape_ids_by_state.setdefault(state_id, []).append(
            str(record["tape_id"])
        )
        family = str(record["tape_family"])
        family_counts = families_by_state.setdefault(state_id, {})
        family_counts[family] = family_counts.get(family, 0) + 1
        tape_hashes.append(str(record["tape_hash"]))
    expected_tape_ids = tuple(
        f"formal-tape-{index:02d}" for index in range(20)
    )
    checks = {
        "state_count_at_least_24": len(states) >= 24,
        "source_phase_is_formal": (
            state_manifest.get("source_phase") == "phase5d_formal"
            and all(
                str(state.get("source_phase")) == "phase5d_formal"
                for state in states
            )
        ),
        "state_ids_unique": len(state_ids) == len(set(state_ids)),
        "state_hashes_unique": len(state_hashes) == len(set(state_hashes)),
        "workload_map_combinations_unique": (
            len(combinations) == len(states)
        ),
        "new_workload_families": len(workload_families) >= 4,
        "new_topology_families": len(topology_families) >= 6,
        "no_pilot_state_hash": not (
            set(state_hashes) & forbidden_state_hashes
        ),
        "no_pilot_workload_identity": not (
            set(workload_ids) & forbidden_workloads
        ),
        "no_pilot_map_identity": not (set(map_hashes) & forbidden_maps),
        "no_phase6_source_id": all(
            not str(state["episode_id"]).startswith("phase6-")
            for state in states
        ),
        "no_failure_ratio_at_least_half": (
            2
            * sum(
                str(state["failure_class"]) == "no_failure"
                for state in states
            )
            >= len(states)
        ),
        "tape_generator_is_held_out": (
            tape_manifest.get("generator_id")
            == FORMAL_TAPE_GENERATOR_ID
            and tape_manifest.get("generator_id")
            != forbidden.get("pilot_tape_generator_id")
        ),
        "tape_state_coverage_exact": (
            set(tape_ids_by_state) == set(state_ids)
        ),
        "twenty_shared_tape_ids": (
            bool(tape_ids_by_state)
            and all(
                tuple(sorted(ids)) == expected_tape_ids
                for ids in tape_ids_by_state.values()
            )
        ),
        "tape_family_quotas_exact": (
            bool(families_by_state)
            and all(
                counts == TAPE_FAMILY_QUOTAS
                for counts in families_by_state.values()
            )
        ),
        "state_local_tape_hashes_unique": (
            len(tape_hashes) == len(set(tape_hashes))
        ),
        "no_concrete_pilot_tape_reuse": not (
            set(tape_hashes) & forbidden_tapes
        ),
    }
    details = {
        "state_count": len(states),
        "no_failure_state_count": sum(
            str(state["failure_class"]) == "no_failure"
            for state in states
        ),
        "workload_families": sorted(workload_families),
        "topology_families": sorted(topology_families),
        "state_strata": sorted(
            {str(state["state_stratum"]) for state in states}
        ),
        "tape_record_count": len(tape_records),
        "tape_family_counts": dict(
            sorted(
                (
                    family,
                    sum(
                        str(record["tape_family"]) == family
                        for record in tape_records
                    ),
                )
                for family in TAPE_FAMILY_QUOTAS
            )
        ),
    }
    return FormalIntegrityAudit(checks=checks, details=details)


def audit_formal_outcomes(
    dataset: FactorialCausalDataset,
    *,
    protocol: FactorialProtocol,
) -> FormalIntegrityAudit:
    records = dataset.records
    state_ids = {state.state_id for state in protocol.states}
    tape_ids_by_state = {
        state_id: {tape_id for tape_id, _tape in tapes}
        for state_id, tapes in protocol.tapes_by_state.items()
    }
    recipe_ids = {
        configuration.recipe.recipe_id
        for configuration in protocol.configurations
    }
    counts: dict[tuple[str, str], set[str]] = {}
    for record in records:
        counts.setdefault(
            (record.state_id, record.tape_id),
            set(),
        ).add(record.recipe_id)
    expected_pairs = {
        (state_id, tape_id)
        for state_id, tape_ids in tape_ids_by_state.items()
        for tape_id in tape_ids
    }
    checks = {
        "minimum_2880_records": len(records) >= 2880,
        "exact_protocol_record_count": (
            len(records)
            == len(state_ids)
            * len(next(iter(tape_ids_by_state.values())))
            * len(recipe_ids)
        ),
        "all_terminal": all(record.valid_terminal for record in records),
        "all_roots_unchanged": all(
            record.root_unchanged for record in records
        ),
        "only_formal_test_split": {
            record.source_split for record in records
        }
        == {"formal_test"},
        "state_coverage_exact": {
            record.state_id for record in records
        }
        == state_ids,
        "state_tape_pairs_exact": set(counts) == expected_pairs,
        "six_cells_per_pair": all(
            cells == recipe_ids for cells in counts.values()
        ),
        "uniform_cold_only": {
            record.initialization_mode for record in records
        }
        == {"uniform_cold"},
    }
    details = {
        "record_count": len(records),
        "state_count": len(state_ids),
        "state_tape_pair_count": len(counts),
        "configuration_count": len(recipe_ids),
        "invalid_count": sum(
            not record.valid_terminal for record in records
        ),
        "root_mutation_count": sum(
            not record.root_unchanged for record in records
        ),
    }
    return FormalIntegrityAudit(checks=checks, details=details)

