"""Frozen protocol for the Phase 7.6 multi-future pilot."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any

from experiment.skycausal.phase6.benchmark.protocol import (
    OPTIMIZATION_RECIPE_IDS,
)
from experiment.skycausal.phase7.protocol import (
    CURRENT_RECIPE_ID,
    PHASE7_SEARCH_HORIZON_STEPS,
    PHASE7_TERMINAL_MAX_STEPS,
)
from experiment.skycausal.solver_recipe import canonical_hash


PHASE76_PROTOCOL_SCHEMA_VERSION = "skycausal.phase76-protocol.v1"
PHASE76_SPEC_SHA256 = (
    "5d53536750c2116ee10c5415c274b981e35ebbd399f2d6269ba046c403a1dc2c"
)
PHASE76_SOURCE_PHASE75A_PROTOCOL = (
    "2ec4f6da5ac8b5520461c0e68706baeb404c0789ab8cccb0ca805746bd683b0f"
)
PHASE76_PILOT_CONTEXTS = 36
PHASE76_DEV_K_OPTIONS = (4, 6, 8)
PHASE76_HELD_FUTURES = 2
PHASE76_INITIAL_DEV_FUTURES = 4
PHASE76_PRECISION_ROOT_RATE = 0.80
PHASE76_PRECISION_SE_FRACTION = 0.01
PHASE76_PRACTICAL_TIE_FRACTION = 0.01
PHASE76_MAX_PROJECTED_WALL_SECONDS = 4 * 60 * 60
PHASE76_MAX_PROJECTED_ARTIFACT_BYTES = 10_000_000_000
PHASE76_MAX_WORKERS = 6
PHASE76_PROJECTION_SAFETY_FACTOR = 1.25
PHASE76_HASH_SEED = 11
PHASE76_REPLAY_HASH_SEED = 29
PHASE76_BOOTSTRAP_SEED = 76029
PHASE76_BOOTSTRAP_SAMPLES = 10_000
PHASE76_MIN_WINNER_STABILITY = 0.50
PHASE76_SEARCH_HORIZON_STEPS = PHASE7_SEARCH_HORIZON_STEPS
PHASE76_TERMINAL_MAX_STEPS = PHASE7_TERMINAL_MAX_STEPS

WORKLOAD_FAMILIES = (
    "small_sparse",
    "medium_balanced",
    "deep_chain",
    "burst_priority",
    "staggered_flow",
    "transport_intensive",
)
TOPOLOGY_FAMILIES = (
    "wide_open",
    "single_bottleneck",
    "dual_corridor",
    "asymmetric_placement",
    "central_hub",
    "long_haul",
)
FUTURE_FAMILY_WEIGHTS = {
    "no_failure": 0.50,
    "processing_variation": 0.25,
    "transport_obstacle": 1.0 / 12.0,
    "future_agv_recovery": 1.0 / 12.0,
    "combined_transport_recovery": 1.0 / 12.0,
}
PHASE76_CALIBRATION_CONTEXT_INDICES = (0, 7, 14, 21, 28, 35)

REPO_ROOT = Path(__file__).resolve().parents[3]
PHASE76_DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase76_root_selection_pilot_20260817"
)
PHASE76_SPEC = Path(
    "/Users/bytedance/Library/Application Support/Trae CN/User/"
    "workspaceStorage/a93fe614dc86096e2612229416159715/"
    "long-text/6a7edb596f79a4019e42568f/mswkbt3l-2a7i/"
    "# Phase 7.....txt"
)


def phase76_spec_sha256() -> str:
    if PHASE76_SPEC.is_file():
        observed = sha256(PHASE76_SPEC.read_bytes()).hexdigest()
        if observed != PHASE76_SPEC_SHA256:
            raise ValueError("the authorized Phase 7.6 specification drifted")
    return PHASE76_SPEC_SHA256


def protocol_payload() -> dict[str, Any]:
    payload = {
        "schema_version": PHASE76_PROTOCOL_SCHEMA_VERSION,
        "spec_sha256": phase76_spec_sha256(),
        "source_phase75a_protocol_fingerprint": (
            PHASE76_SOURCE_PHASE75A_PROTOCOL
        ),
        "phase7_episode_use": {
            "hypothesis_and_compute_estimate_only": True,
            "training": False,
            "tuning": False,
            "final_test": False,
        },
        "pilot": {
            "context_count": PHASE76_PILOT_CONTEXTS,
            "workload_families": list(WORKLOAD_FAMILIES),
            "topology_families": list(TOPOLOGY_FAMILIES),
            "contexts_per_cell": 1,
            "development_future_prefixes": list(
                PHASE76_DEV_K_OPTIONS
            ),
            "initial_development_futures": (
                PHASE76_INITIAL_DEV_FUTURES
            ),
            "held_futures": PHASE76_HELD_FUTURES,
            "statistical_unit": "root_context",
        },
        "candidate_contract": {
            "initial_recipe_id": CURRENT_RECIPE_ID,
            "recipe_ids": list(OPTIMIZATION_RECIPE_IDS),
            "action_count": 4,
            "search_depth": 1,
            "search_horizon_steps": (
                PHASE76_SEARCH_HORIZON_STEPS
            ),
            "terminal_max_steps": PHASE76_TERMINAL_MAX_STEPS,
            "continuation": "warm_KEEP_to_terminal",
        },
        "adaptive_k": {
            "options": list(PHASE76_DEV_K_OPTIONS),
            "select_smallest_passing": True,
            "root_pass_rate": PHASE76_PRECISION_ROOT_RATE,
            "top2_margin_mc_se_fraction_of_root_mean": (
                PHASE76_PRECISION_SE_FRACTION
            ),
            "max_k_failure_verdict": (
                "EXPECTED_Q_LABEL_STABILITY=WEAK"
            ),
        },
        "future_distribution": {
            "generator_id": "phase76-mixed-future-v1",
            "weights": dict(FUTURE_FAMILY_WEIGHTS),
            "development_seed_namespace": "phase76-dev-future-v1",
            "held_seed_namespace": "phase76-held-future-v1",
            "global_exact_quota_assignment": True,
        },
        "bootstrap": {
            "samples": PHASE76_BOOTSTRAP_SAMPLES,
            "seed": PHASE76_BOOTSTRAP_SEED,
            "unit": "root_context",
            "statistic": "simple_arithmetic_mean",
        },
        "compute_guardrail": {
            "max_projected_wall_seconds": (
                PHASE76_MAX_PROJECTED_WALL_SECONDS
            ),
            "max_projected_artifact_bytes": (
                PHASE76_MAX_PROJECTED_ARTIFACT_BYTES
            ),
            "max_workers": PHASE76_MAX_WORKERS,
            "projection_safety_factor": (
                PHASE76_PROJECTION_SAFETY_FACTOR
            ),
            "calibration": {
                "context_indices": list(
                    PHASE76_CALIBRATION_CONTEXT_INDICES
                ),
                "split": "development",
                "future_index": 0,
                "selection_uses_outcomes": False,
            },
        },
        "stable_headroom_gate": {
            "mean_held_relative_gain_strictly_positive": True,
            "minimum_global_winner_stability": (
                PHASE76_MIN_WINNER_STABILITY
            ),
            "completion_regression_allowed": 0,
        },
        "replay": {
            "minimum_root_future_cases": 12,
            "hash_seed": PHASE76_REPLAY_HASH_SEED,
            "reverse_action_order": True,
            "reverse_task_order": True,
            "selection": (
                "12 lowest canonical identity hashes among evaluated "
                "root-future cases"
            ),
            "selection_uses_outcomes": False,
        },
        "practical_tie_fraction": PHASE76_PRACTICAL_TIE_FRACTION,
        "stop_after": "PHASE7_6_PILOT_AUDIT.md",
        "full_development_authorized": False,
        "phase8_authorized": False,
        "forbidden": [
            "phase8",
            "dynamic_reselection",
            "learned_trigger",
            "mcts_rescue",
            "depth2_main_method",
            "depth3",
            "rl",
            "ppo",
            "grpo",
            "new_solver_family",
        ],
    }
    payload["protocol_fingerprint"] = canonical_hash(payload)
    return payload
