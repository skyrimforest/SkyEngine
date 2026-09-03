"""Frozen protocol for the bounded Phase 7.5 pilot."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from experiment.skycausal.phase6.controller.invocation_policy import (
    InvocationKind,
)
from experiment.skycausal.phase7.protocol import (
    CURRENT_RECIPE_ID,
    PHASE7_SEARCH_HORIZON_STEPS,
    PHASE7_TERMINAL_MAX_STEPS,
)
from experiment.skycausal.solver_recipe import canonical_hash


PHASE75_PROTOCOL_SCHEMA_VERSION = "skycausal.phase75-protocol.v1"
PHASE75_SPEC_SHA256 = (
    "05a66fb2c6cb5ccb9251a04af98816c6eb97b8600ab98f0d08d1e4e4ed5917ea"
)
PHASE75_SOURCE_PHASE7_FINGERPRINT = (
    "e745291d881723b45226a0593ef4ad1fc712fb57aab344d0a512fe01a11ecb13"
)
PHASE75_SOURCE_RECORDS_SEMANTIC_HASH = (
    "30830d98a5dc691bf719781d9b78c26b6acc062a69125e7bd90f5b7842f0c178"
)
PHASE75_SEARCH_HORIZON_STEPS = PHASE7_SEARCH_HORIZON_STEPS
PHASE75_TERMINAL_MAX_STEPS = PHASE7_TERMINAL_MAX_STEPS
PHASE75_PRACTICAL_THRESHOLD = 0.03
PHASE75_SENSITIVITY_THRESHOLD = 0.05
PHASE75_PILOT_WALL_SECONDS = 30 * 60
PHASE75_PILOT_SIMULATED_STEPS = 250_000
PHASE75_PILOT_ARTIFACT_BYTES = 1_000_000_000
PHASE75_PILOT_MAX_WORKERS = 6
PHASE75_PILOT_HASH_SEED = 11
PHASE75_REPLAY_HASH_SEED = 29
PHASE75_REPLAY_OPPORTUNITY_ROOTS = 2
PHASE75_REPLAY_DEPTH2_ROOTS = 2
PHASE75_REPLAY_CONTROL_PAIRS = (
    (
        "phase7-small_sparse-wide_open-tape-0-no_failure",
        "phase75_root_once_exact_d1",
    ),
    (
        "phase7-small_sparse-asymmetric_placement-"
        "tape-1-combined_transport_recovery",
        "phase75_p30_exact_d1",
    ),
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PHASE7_RESULT_ROOT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase7_paper_grade_v2_20260815"
)
PHASE75_DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase75_mechanism_pilot_20260816"
)
PHASE75_SPEC = Path(
    "/Users/bytedance/Library/Application Support/Trae CN/User/"
    "workspaceStorage/a93fe614dc86096e2612229416159715/"
    "long-text/6a7edb596f79a4019e42568f/msvzmnk9-9hyn/"
    "# Phase 7.....txt"
)

_PILOT_EPISODE_IDS = (
    "phase7-small_sparse-wide_open-tape-0-no_failure",
    (
        "phase7-small_sparse-asymmetric_placement-"
        "tape-1-combined_transport_recovery"
    ),
    "phase7-medium_balanced-single_bottleneck-tape-0-no_failure",
    (
        "phase7-medium_balanced-central_hub-"
        "tape-1-processing_variation"
    ),
    "phase7-deep_chain-dual_corridor-tape-0-no_failure",
    "phase7-deep_chain-long_haul-tape-1-transport_obstacle",
    "phase7-burst_priority-asymmetric_placement-tape-0-no_failure",
    "phase7-burst_priority-wide_open-tape-1-processing_variation",
    "phase7-staggered_flow-central_hub-tape-0-no_failure",
    (
        "phase7-staggered_flow-single_bottleneck-"
        "tape-1-processing_variation"
    ),
    "phase7-transport_intensive-long_haul-tape-0-no_failure",
    (
        "phase7-transport_intensive-dual_corridor-"
        "tape-1-future_agv_recovery"
    ),
)


@dataclass(frozen=True)
class Phase75PolicyConfig:
    """Exact Depth-1 controls with a frozen invocation schedule."""

    policy_id: str
    schedule: str
    invocation: InvocationKind
    search_method: str | None
    rollout_budget: int | None
    periodic_steps: int = 30
    search_seed: int = 42
    search_depth: int = 1
    initial_recipe_mode: str = "current"
    runtime_semantics: str = "warm_keep_cold_switch"

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy_id", str(self.policy_id))
        object.__setattr__(self, "schedule", str(self.schedule))
        object.__setattr__(
            self,
            "invocation",
            InvocationKind(self.invocation),
        )
        if self.schedule not in {
            "never",
            "root_once",
            "step30_once",
            "root_plus_p30",
            "p30",
        }:
            raise ValueError(f"unknown Phase 7.5 schedule: {self.schedule}")
        if self.schedule == "never":
            if self.search_method is not None or self.rollout_budget is not None:
                raise ValueError("never policy must not search")
        elif self.search_method != "mcts" or self.rollout_budget != 8:
            raise ValueError("Phase 7.5 exact Depth-1 uses the B=8 slot")
        if self.search_depth != 1:
            raise ValueError("Phase 7.5 control policies are Depth-1")
        if self.initial_recipe_mode not in {"current", "context_best_fixed"}:
            raise ValueError("unknown initial recipe mode")

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "schedule": self.schedule,
            "invocation": self.invocation.value,
            "search_method": self.search_method,
            "rollout_budget": self.rollout_budget,
            "periodic_steps": self.periodic_steps,
            "search_seed": self.search_seed,
            "search_depth": self.search_depth,
            "initial_recipe_mode": self.initial_recipe_mode,
            "runtime_semantics": self.runtime_semantics,
        }


def phase75_pilot_episode_ids() -> tuple[str, ...]:
    return _PILOT_EPISODE_IDS


def phase75_pilot_policies() -> tuple[Phase75PolicyConfig, ...]:
    return (
        Phase75PolicyConfig(
            "phase75_context_best_fixed",
            "never",
            InvocationKind.NEVER,
            None,
            None,
            initial_recipe_mode="context_best_fixed",
        ),
        Phase75PolicyConfig(
            "phase75_root_once_exact_d1",
            "root_once",
            InvocationKind.ONCE,
            "mcts",
            8,
        ),
        Phase75PolicyConfig(
            "phase75_step30_once_exact_d1",
            "step30_once",
            InvocationKind.PERIODIC,
            "mcts",
            8,
        ),
        Phase75PolicyConfig(
            "phase75_root_plus_p30_exact_d1",
            "root_plus_p30",
            InvocationKind.ONCE,
            "mcts",
            8,
        ),
        Phase75PolicyConfig(
            "phase75_p30_exact_d1",
            "p30",
            InvocationKind.PERIODIC,
            "mcts",
            8,
        ),
    )


def phase75_spec_sha256() -> str:
    if PHASE75_SPEC.is_file():
        observed = sha256(PHASE75_SPEC.read_bytes()).hexdigest()
        if observed != PHASE75_SPEC_SHA256:
            raise ValueError("the authorized Phase 7.5 specification drifted")
    return PHASE75_SPEC_SHA256


def protocol_payload() -> dict[str, Any]:
    payload = {
        "schema_version": PHASE75_PROTOCOL_SCHEMA_VERSION,
        "spec_sha256": phase75_spec_sha256(),
        "source_phase7_fingerprint": PHASE75_SOURCE_PHASE7_FINGERPRINT,
        "source_records_semantic_hash": (
            PHASE75_SOURCE_RECORDS_SEMANTIC_HASH
        ),
        "pilot_episode_ids": list(phase75_pilot_episode_ids()),
        "pilot_policies": [
            policy.to_dict() for policy in phase75_pilot_policies()
        ],
        "current_recipe_id": CURRENT_RECIPE_ID,
        "search_horizon_steps": PHASE75_SEARCH_HORIZON_STEPS,
        "terminal_max_steps": PHASE75_TERMINAL_MAX_STEPS,
        "practical_threshold": PHASE75_PRACTICAL_THRESHOLD,
        "sensitivity_threshold": PHASE75_SENSITIVITY_THRESHOLD,
        "hard_limits": {
            "wall_seconds": PHASE75_PILOT_WALL_SECONDS,
            "simulated_steps": PHASE75_PILOT_SIMULATED_STEPS,
            "artifact_bytes": PHASE75_PILOT_ARTIFACT_BYTES,
            "max_workers": PHASE75_PILOT_MAX_WORKERS,
        },
        "replay": {
            "hash_seed": PHASE75_REPLAY_HASH_SEED,
            "reverse_execution_order": True,
            "opportunity_root_count": (
                PHASE75_REPLAY_OPPORTUNITY_ROOTS
            ),
            "depth2_root_count": PHASE75_REPLAY_DEPTH2_ROOTS,
            "control_pairs": [
                list(item) for item in PHASE75_REPLAY_CONTROL_PAIRS
            ],
            "selection_uses_outcomes": False,
        },
        "stop_after": "PHASE7_5_PILOT_REPORT.md",
        "forbidden": [
            "stage2",
            "phase8",
            "learned_trigger",
            "learned_value",
            "grpo",
            "rl",
            "mcts_rescue",
        ],
    }
    payload["protocol_fingerprint"] = canonical_hash(payload)
    return payload
