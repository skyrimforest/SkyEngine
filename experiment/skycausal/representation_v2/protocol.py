"""Frozen P0 inventory protocol for Structured State Representation V2."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any

from experiment.skycausal.phase76b.protocol import PHASE76B_DEFAULT_OUTPUT
from experiment.skycausal.phase77.protocol import PHASE77_DEFAULT_OUTPUT
from experiment.skycausal.solver_recipe import canonical_hash


REPRESENTATION_V2_P0_SCHEMA_VERSION = (
    "skycausal.representation-v2-p0-protocol.v1"
)
REPRESENTATION_V2_SPEC_SHA256 = (
    "f37f2099e7b4d70ee2075f2da83975c6f68e5cbecc51cbb4a6cc41754c6c6b73"
)
REPRESENTATION_V2_SPEC = Path(
    "/Users/bytedance/Library/Application Support/Trae CN/User/"
    "workspaceStorage/a93fe614dc86096e2612229416159715/"
    "long-text/6a7edb596f79a4019e42568f/msykbkcd-ukpn/"
    "# FJSP+MAP....txt"
)
REPRESENTATION_V2_P0_OUTPUT = (
    PHASE76B_DEFAULT_OUTPUT.parent
    / "representation_v2_p0_inventory_20260818"
)
REPRESENTATION_V2_P0_CASE_COUNT = 15


def spec_sha256() -> str:
    if REPRESENTATION_V2_SPEC.is_file():
        observed = sha256(REPRESENTATION_V2_SPEC.read_bytes()).hexdigest()
        if observed != REPRESENTATION_V2_SPEC_SHA256:
            raise ValueError("Representation V2 specification drifted")
    return REPRESENTATION_V2_SPEC_SHA256


def protocol_payload() -> dict[str, Any]:
    payload = {
        "schema_version": REPRESENTATION_V2_P0_SCHEMA_VERSION,
        "spec_sha256": spec_sha256(),
        "phase": "P0_RAW_STATE_INVENTORY",
        "scientific_question": (
            "Which decision-relevant semantic state is present in the "
            "simulator but summarized away by the Phase 7.6B R0 features?"
        ),
        "source_artifacts": {
            "phase76b_root_directory": str(
                PHASE76B_DEFAULT_OUTPUT / "roots"
            ),
            "phase76b_root_manifest": str(
                PHASE76B_DEFAULT_OUTPUT
                / "phase76b_root_manifest.json"
            ),
            "phase77_root_diagnosis": str(
                PHASE77_DEFAULT_OUTPUT
                / "phase77_root_diagnosis_table.json"
            ),
            "phase77_nearest_neighbors": str(
                PHASE77_DEFAULT_OUTPUT
                / "phase77_nearest_neighbor_analysis.json"
            ),
            "population_split": "development",
            "root_count": 180,
            "shared_root_manifest_index_read": True,
            "confirmation_root_payloads_read": False,
            "confirmation_outcomes_read": False,
        },
        "r0_definition": {
            "actual_phase76b_input": (
                "static aggregates extracted from FormalWorkload and "
                "FormalTopology at episode initialization"
            ),
            "not_the_phase76b_input": (
                "monitoring StateFeatureVector over dynamic windows"
            ),
            "feature_groups": [
                "A_workload",
                "B_precedence",
                "C_machine",
                "D_transport",
                "E_topology",
                "F_interaction",
                "categorical",
            ],
        },
        "inventory_contract": {
            "inspect_source_definitions": True,
            "validate_against_frozen_root_artifacts": True,
            "simulator_transition_calls": 0,
            "new_root_generation": False,
            "new_future_generation": False,
            "state_exporter_implementation": False,
        },
        "case_study": {
            "pair_count": REPRESENTATION_V2_P0_CASE_COUNT,
            "selection": (
                "lowest R0 feature distance among unique undirected "
                "Phase 7.7 nearest-neighbor contradictions at 1%; ties "
                "ordered by larger bidirectional cross-regret then IDs"
            ),
            "selection_uses_confirmation": False,
            "raw_evidence_domains": [
                "production_structure",
                "processing_time_matrix",
                "job_release_due_priority",
                "machine_state",
                "transfer_state",
                "agv_state",
                "map_topology",
                "solver_runtime_state",
            ],
        },
        "future_firewall": {
            "future_may_define_label_not_input": True,
            "branch_outcomes_are_label_side_only": True,
            "exogenous_tape_is_forbidden_input": True,
            "rng_state_is_replay_infrastructure_not_semantic_input": True,
            "wall_clock_is_telemetry_not_semantic_input": True,
        },
        "authorized_outputs": [
            "representation_v2_p0_protocol.json",
            "state_inventory.json",
            "state_inventory.md",
            "feature_manifest.json",
            "aliasing_case_studies.json",
            "REPRESENTATION_V2_P0_AUDIT.md",
        ],
        "forbidden": [
            "structured_state_exporter_implementation",
            "R1_training",
            "R2_training",
            "R3_training",
            "R4_training",
            "R5_training",
            "new_simulator_matrix",
            "new_roots",
            "new_futures",
            "new_selector",
            "new_features_in_model",
            "confirmation_selection",
            "phase8",
            "gnn",
            "transformer",
            "mcts",
            "dynamic_reselection",
            "rl",
            "ppo",
            "grpo",
        ],
        "stop_after": "REPRESENTATION_V2_P0_AUDIT.md",
    }
    payload["protocol_fingerprint"] = canonical_hash(payload)
    return payload
