"""Frozen protocol for Phase 7.5A root-headroom closure."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any

from experiment.skycausal.phase7.protocol import (
    PHASE7_SEARCH_HORIZON_STEPS,
    PHASE7_TERMINAL_MAX_STEPS,
)
from experiment.skycausal.phase75.protocol import (
    PHASE75_SOURCE_PHASE7_FINGERPRINT,
    PHASE75_SOURCE_RECORDS_SEMANTIC_HASH,
)
from experiment.skycausal.solver_recipe import canonical_hash


PHASE75A_PROTOCOL_SCHEMA_VERSION = "skycausal.phase75a-protocol.v1"
PHASE75A_SPEC_SHA256 = (
    "eb3d98b45d93c9d11ee23b56a6f0ced55cb2a0ef56b9c13a3fc673130eb6aa3a"
)
PHASE75A_SOURCE_PHASE75_FINGERPRINT = (
    "8b2400e0f1eba1a20ba4422f5e773e517d681c3fb27ede592786c21b8887f8f3"
)
PHASE75A_PRACTICAL_THRESHOLD = 0.03
PHASE75A_SENSITIVITY_THRESHOLD = 0.05
PHASE75A_BOOTSTRAP_SEED = 75017
PHASE75A_BOOTSTRAP_SAMPLES = 10_000
PHASE75A_HASH_SEED = 11
PHASE75A_REPLAY_HASH_SEED = 29
PHASE75A_MAX_PROJECTED_WALL_SECONDS = 2 * 60 * 60
PHASE75A_MAX_PROJECTED_ARTIFACT_BYTES = 10_000_000_000
PHASE75A_WORKERS = 1
PHASE75A_SEARCH_HORIZON_STEPS = PHASE7_SEARCH_HORIZON_STEPS
PHASE75A_TERMINAL_MAX_STEPS = PHASE7_TERMINAL_MAX_STEPS

REPO_ROOT = Path(__file__).resolve().parents[3]
PHASE7_RESULT_ROOT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase7_paper_grade_v2_20260815"
)
PHASE75_RESULT_ROOT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase75_mechanism_pilot_20260816"
)
PHASE75A_DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/"
    "phase75a_root_headroom_closure_20260817"
)
PHASE75A_SPEC = Path(
    "/Users/bytedance/Library/Application Support/Trae CN/User/"
    "workspaceStorage/a93fe614dc86096e2612229416159715/"
    "long-text/6a7edb596f79a4019e42568f/msw2j3v0-s3hw/"
    "# Phase 7.....txt"
)

PHASE75A_MISSING_PILOT_EPISODE_ID = (
    "phase7-transport_intensive-dual_corridor-"
    "tape-1-future_agv_recovery"
)

PHASE75A_CALIBRATION_EPISODE_IDS = (
    "phase7-small_sparse-single_bottleneck-tape-1-combined_transport_recovery",
    "phase7-medium_balanced-wide_open-tape-1-future_agv_recovery",
    "phase7-deep_chain-central_hub-tape-1-future_agv_recovery",
    "phase7-burst_priority-dual_corridor-tape-1-transport_obstacle",
    "phase7-transport_intensive-central_hub-tape-1-transport_obstacle",
)

PHASE75A_REPLAY_EPISODE_IDS = (
    "phase7-small_sparse-wide_open-tape-0-no_failure",
    "phase7-medium_balanced-single_bottleneck-tape-1-processing_variation",
    "phase7-deep_chain-long_haul-tape-1-transport_obstacle",
    "phase7-burst_priority-asymmetric_placement-tape-0-no_failure",
    "phase7-staggered_flow-central_hub-tape-1-processing_variation",
    (
        "phase7-transport_intensive-dual_corridor-"
        "tape-1-future_agv_recovery"
    ),
)


def phase75a_spec_sha256() -> str:
    if PHASE75A_SPEC.is_file():
        observed = sha256(PHASE75A_SPEC.read_bytes()).hexdigest()
        if observed != PHASE75A_SPEC_SHA256:
            raise ValueError("the authorized Phase 7.5A specification drifted")
    return PHASE75A_SPEC_SHA256


def protocol_payload() -> dict[str, Any]:
    payload = {
        "schema_version": PHASE75A_PROTOCOL_SCHEMA_VERSION,
        "spec_sha256": phase75a_spec_sha256(),
        "source_phase7_fingerprint": (
            PHASE75_SOURCE_PHASE7_FINGERPRINT
        ),
        "source_phase7_records_semantic_hash": (
            PHASE75_SOURCE_RECORDS_SEMANTIC_HASH
        ),
        "source_phase75_fingerprint": (
            PHASE75A_SOURCE_PHASE75_FINGERPRINT
        ),
        "research_question": (
            "Does one exact root solver selection provide at least "
            "3% realizable headroom over Context-Best Fixed?"
        ),
        "practical_threshold": PHASE75A_PRACTICAL_THRESHOLD,
        "sensitivity_threshold": PHASE75A_SENSITIVITY_THRESHOLD,
        "bootstrap": {
            "seed": PHASE75A_BOOTSTRAP_SEED,
            "samples": PHASE75A_BOOTSTRAP_SAMPLES,
            "unit": "episode",
            "statistic": "simple_arithmetic_mean",
        },
        "root_policy": {
            "policy_id": "phase75_root_once_exact_d1",
            "candidate_action_count": 4,
            "search_depth": 1,
            "search_horizon_steps": (
                PHASE75A_SEARCH_HORIZON_STEPS
            ),
            "terminal_max_steps": PHASE75A_TERMINAL_MAX_STEPS,
            "continuation": "warm_KEEP_to_terminal",
            "initial_recipe_mode": "current",
        },
        "context_best_policy_id": "context_best_fixed",
        "missing_pilot_episode_id": (
            PHASE75A_MISSING_PILOT_EPISODE_ID
        ),
        "calibration_episode_ids": list(
            PHASE75A_CALIBRATION_EPISODE_IDS
        ),
        "replay": {
            "hash_seed": PHASE75A_REPLAY_HASH_SEED,
            "reverse_episode_order": True,
            "reverse_action_order": True,
            "episode_ids": list(PHASE75A_REPLAY_EPISODE_IDS),
            "selection_uses_root_outcomes": False,
        },
        "compute_guardrail": {
            "max_projected_wall_seconds": (
                PHASE75A_MAX_PROJECTED_WALL_SECONDS
            ),
            "max_projected_artifact_bytes": (
                PHASE75A_MAX_PROJECTED_ARTIFACT_BYTES
            ),
            "workers": PHASE75A_WORKERS,
            "calibration_root_count": (
                1 + len(PHASE75A_CALIBRATION_EPISODE_IDS)
            ),
        },
        "stop_after": "PHASE7_5A_ROOT_HEADROOM_CLOSURE_AUDIT.md",
        "forbidden": [
            "full_phase75_stage2",
            "phase8",
            "learned_trigger",
            "learned_value",
            "grpo",
            "ppo",
            "rl",
            "mcts_rescue",
            "depth3",
            "depth2_tuning",
            "new_solvers",
        ],
    }
    payload["protocol_fingerprint"] = canonical_hash(payload)
    return payload
