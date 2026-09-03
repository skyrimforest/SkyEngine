"""Frozen scientific protocol for Phase 5D-Formal."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping

from experiment.skycausal.causal_factorial.formal_tape_family import (
    FORMAL_TAPE_GENERATOR_ID,
    PILOT_TAPE_GENERATOR_ID,
    TAPE_FAMILY_QUOTAS,
)
from experiment.skycausal.causal_factorial.protocol import FactorialProtocol
from experiment.skycausal.solver_recipe import canonical_hash


FORMAL_PROTOCOL_SCHEMA_VERSION = "skycausal.phase5d-formal-protocol.v1"
FORMAL_BOOTSTRAP_SEED = 51029
FORMAL_BOOTSTRAP_SAMPLES = 4000
PRACTICAL_ADVANTAGE_THRESHOLD = 2.0
PROBE_TAPE_COUNTS = (1, 2, 4, 8, 12)
CONTINUITY_STATE_COUNT = 12

PROBE_GATE_THRESHOLDS = {
    "best_configuration_recovery": 0.85,
    "effect_sign_accuracy": 0.90,
    "interaction_sign_accuracy": 0.85,
}


@dataclass(frozen=True)
class FormalCausalProtocol:
    factorial_protocol: FactorialProtocol
    state_manifest: Mapping[str, Any]
    tape_manifest: Mapping[str, Any]
    forbidden_development: Mapping[str, Any]
    source_hashes: Mapping[str, str]
    bootstrap_seed: int = FORMAL_BOOTSTRAP_SEED
    bootstrap_samples: int = FORMAL_BOOTSTRAP_SAMPLES
    practical_advantage_threshold: float = PRACTICAL_ADVANTAGE_THRESHOLD
    schema_version: str = FORMAL_PROTOCOL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FORMAL_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported Phase 5D-Formal protocol schema")
        if self.factorial_protocol.run_kind != "formal":
            raise ValueError("formal protocol requires run_kind=formal")
        if len(self.factorial_protocol.states) < 24:
            raise ValueError("formal protocol requires at least 24 states")
        if int(self.bootstrap_samples) < 1000:
            raise ValueError("formal bootstrap requires at least 1000 samples")
        if float(self.practical_advantage_threshold) != 2.0:
            raise ValueError("formal practical threshold is frozen at 2")
        if self.state_manifest.get("source_phase") != "phase5d_formal":
            raise ValueError("formal state manifest has invalid source phase")
        if (
            self.tape_manifest.get("generator_id")
            != FORMAL_TAPE_GENERATOR_ID
        ):
            raise ValueError("formal Tape generator identity mismatch")
        if (
            self.tape_manifest.get("pilot_generator_forbidden")
            != PILOT_TAPE_GENERATOR_ID
        ):
            raise ValueError("pilot Tape generator exclusion is missing")
        quotas = self.tape_manifest.get("family_quotas_per_state") or {}
        if quotas != TAPE_FAMILY_QUOTAS:
            raise ValueError("formal Tape-family quotas are not frozen")

    @property
    def fingerprint(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "factorial_protocol": self.factorial_protocol.to_dict(),
            "factorial_protocol_hash": self.factorial_protocol.fingerprint,
            "state_manifest_hash": self.state_manifest["manifest_hash"],
            "formal_state_provider_hash": self.state_manifest[
                "provider_hash"
            ],
            "tape_manifest_hash": self.tape_manifest["manifest_hash"],
            "tape_family_generator_hash": self.tape_manifest[
                "generator_fingerprint"
            ],
            "forbidden_development": deepcopy(
                dict(self.forbidden_development)
            ),
            "source_hashes": dict(sorted(self.source_hashes.items())),
            "frozen_estimand": {
                "causal_scope": "simulator_conditional",
                "factor_space": (
                    "Greedy x {Nearest,Hungarian,Urgency} x "
                    "{ReservationA*,Liveness}"
                ),
                "fjsp_factor_status": "GATED",
                "initialization": "uniform_cold",
                "intervention_horizon": 50,
                "continuation": "KEEP_TO_TERMINAL",
                "outcome": "terminal_makespan",
                "effect_coding": "orthogonal_helmert",
                "effect_sign": "control_cost_minus_treatment_cost",
                "interaction_sign": "positive_lower_cost_synergy",
            },
            "formal_scale": {
                "minimum_states": 24,
                "tapes_per_state": 20,
                "factorial_cells": 6,
                "minimum_terminal_outcomes": 2880,
                "minimum_no_failure_fraction": 0.5,
            },
            "analysis": {
                "statistical_unit": "state",
                "bootstrap_seed": int(self.bootstrap_seed),
                "bootstrap_samples": int(self.bootstrap_samples),
                "practical_advantage_threshold": float(
                    self.practical_advantage_threshold
                ),
                "probe_tape_counts": list(PROBE_TAPE_COUNTS),
                "continuity_state_count": CONTINUITY_STATE_COUNT,
                "probe_gate_thresholds": dict(
                    sorted(PROBE_GATE_THRESHOLDS.items())
                ),
                "group_splits": [
                    "leave_one_workload_family_out",
                    "leave_one_topology_family_out",
                ],
            },
            "forbidden_work": [
                "causal_uct",
                "mcts_tree_policy_modification",
                "phase6_controller_tuning",
                "phase7",
                "learned_policy_or_value",
            ],
        }

