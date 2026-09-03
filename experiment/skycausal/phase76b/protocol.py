"""Frozen protocol for Phase 7.6B decision-stable root selection."""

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
from experiment.skycausal.phase76.protocol import (
    FUTURE_FAMILY_WEIGHTS,
    TOPOLOGY_FAMILIES,
    WORKLOAD_FAMILIES,
)
from experiment.skycausal.solver_recipe import canonical_hash


PHASE76B_PROTOCOL_SCHEMA_VERSION = "skycausal.phase76b-protocol.v1"
PHASE76B_SPEC_SHA256 = (
    "dc374c73d678764f5bdc72c8914c7e66523d119348470659df7e1e701147a94a"
)
PHASE76B_SOURCE_PHASE76_PROTOCOL = (
    "c81171664a45625e482a72fc4b313e22889d1db4fce10708a520c70dda893252"
)

PHASE76B_ROOT_COUNT = 216
PHASE76B_ROOTS_PER_CELL = 6
PHASE76B_DEVELOPMENT_ROOTS_PER_CELL = 5
PHASE76B_CONFIRMATION_ROOTS_PER_CELL = 1
PHASE76B_DEVELOPMENT_ROOT_COUNT = 180
PHASE76B_CONFIRMATION_ROOT_COUNT = 36
PHASE76B_K_DEV = 8
PHASE76B_K_EVAL = 4
PHASE76B_ACTION_COUNT = 4

# The specification's 7,488 count omits 180*4*4 development-evaluation
# actions required by Sections 10, 17, 25, and 45.
PHASE76B_SPEC_REPORTED_ACTION_EVALUATIONS = 7_488
PHASE76B_CANONICAL_ROOT_FUTURES = (
    PHASE76B_ROOT_COUNT * (PHASE76B_K_DEV + PHASE76B_K_EVAL)
)
PHASE76B_CANONICAL_ACTION_EVALUATIONS = (
    PHASE76B_CANONICAL_ROOT_FUTURES * PHASE76B_ACTION_COUNT
)

PHASE76B_PRACTICAL_TIE_FRACTIONS = (0.0, 0.01, 0.03)
PHASE76B_PRIMARY_PRACTICAL_TIE_FRACTION = 0.01
PHASE76B_BOOTSTRAP_SEED = 76_200_029
PHASE76B_BOOTSTRAP_SAMPLES = 10_000
PHASE76B_HASH_SEED = 11
PHASE76B_REPLAY_HASH_SEED = 29
PHASE76B_REPLAY_CASE_COUNT = 12
PHASE76B_MAX_WORKERS = 6
PHASE76B_PROJECTION_SAFETY_FACTOR = 1.25
PHASE76B_PREREG_MAX_PROJECTED_WALL_SECONDS = 4 * 60 * 60
PHASE76B_PROJECT_MAX_PROJECTED_WALL_SECONDS = 2 * 60 * 60
PHASE76B_MAX_PROJECTED_ARTIFACT_BYTES = 10_000_000_000
PHASE76B_SEARCH_HORIZON_STEPS = PHASE7_SEARCH_HORIZON_STEPS
PHASE76B_TERMINAL_MAX_STEPS = PHASE7_TERMINAL_MAX_STEPS

PHASE76B_DEVELOPMENT_SLOTS = (0, 1, 2, 3, 4)
PHASE76B_CONFIRMATION_SLOT = 5
PHASE76B_FEATURE_SETS = ("F0", "F1", "F2", "F3", "F4")

REPO_ROOT = Path(__file__).resolve().parents[3]
PHASE76B_DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/"
    "phase76b_decision_stable_root_selection_20260817"
)
PHASE76B_SPEC = Path(
    "/Users/bytedance/Library/Application Support/Trae CN/User/"
    "workspaceStorage/a93fe614dc86096e2612229416159715/"
    "long-text/6a7edb596f79a4019e42568f/mswp3wv0-sc06/"
    "# Phase 7.....txt"
)


def phase76b_spec_sha256() -> str:
    if PHASE76B_SPEC.is_file():
        observed = sha256(PHASE76B_SPEC.read_bytes()).hexdigest()
        if observed != PHASE76B_SPEC_SHA256:
            raise ValueError("the authorized Phase 7.6B specification drifted")
    return PHASE76B_SPEC_SHA256


def protocol_payload() -> dict[str, Any]:
    payload = {
        "schema_version": PHASE76B_PROTOCOL_SCHEMA_VERSION,
        "spec_sha256": phase76b_spec_sha256(),
        "source_phase76_protocol_fingerprint": (
            PHASE76B_SOURCE_PHASE76_PROTOCOL
        ),
        "scientific_target": (
            "low expected decision regret without unique-winner stability"
        ),
        "phase76_hard_label_verdict_preserved": (
            "EXPECTED_Q_LABEL_STABILITY=WEAK"
        ),
        "dataset": {
            "root_count": PHASE76B_ROOT_COUNT,
            "workload_families": list(WORKLOAD_FAMILIES),
            "topology_families": list(TOPOLOGY_FAMILIES),
            "roots_per_cell": PHASE76B_ROOTS_PER_CELL,
            "development_slots": list(PHASE76B_DEVELOPMENT_SLOTS),
            "confirmation_slot": PHASE76B_CONFIRMATION_SLOT,
            "development_root_count": PHASE76B_DEVELOPMENT_ROOT_COUNT,
            "confirmation_root_count": PHASE76B_CONFIRMATION_ROOT_COUNT,
            "split_frozen_before_outcomes": True,
        },
        "future_contract": {
            "development_futures_per_root": PHASE76B_K_DEV,
            "evaluation_futures_per_root": PHASE76B_K_EVAL,
            "weights": dict(FUTURE_FAMILY_WEIGHTS),
            "development_namespace": "phase76b-dev-future-v1",
            "evaluation_namespace": "phase76b-eval-future-v1",
            "future_namespaces_disjoint": True,
            "future_observables_are_model_features": False,
        },
        "candidate_contract": {
            "initial_recipe_id": CURRENT_RECIPE_ID,
            "recipe_ids": list(OPTIMIZATION_RECIPE_IDS),
            "action_count": PHASE76B_ACTION_COUNT,
            "search_depth": 1,
            "search_horizon_steps": PHASE76B_SEARCH_HORIZON_STEPS,
            "terminal_max_steps": PHASE76B_TERMINAL_MAX_STEPS,
            "continuation": "warm_KEEP_to_terminal",
        },
        "evaluation_count_reconciliation": {
            "spec_reported_action_evaluations": (
                PHASE76B_SPEC_REPORTED_ACTION_EVALUATIONS
            ),
            "canonical_root_future_count": (
                PHASE76B_CANONICAL_ROOT_FUTURES
            ),
            "canonical_action_evaluations": (
                PHASE76B_CANONICAL_ACTION_EVALUATIONS
            ),
            "omitted_in_spec_arithmetic": (
                "180 development roots * 4 evaluation futures * 4 actions"
            ),
            "resolution": (
                "include development evaluation futures because they are "
                "required by Sections 10, 17, 25, and 45"
            ),
        },
        "target": {
            "development_expected_q_futures": PHASE76B_K_DEV,
            "delta_reference": (
                "workload-best action refit from Phase 7.6B development roots"
            ),
            "practical_tie_fractions": list(
                PHASE76B_PRACTICAL_TIE_FRACTIONS
            ),
            "unique_winner_required": False,
            "adaptive_k_used": False,
        },
        "cross_validation": {
            "fold_count": 5,
            "fold_assignment": "development context_slot 0..4",
            "validation_contract": (
                "one unseen independent root per workload-topology cell "
                "in every fold"
            ),
            "root_group_integrity": True,
            "hyperparameter_metric": (
                "development-expected-Q decision regret only"
            ),
            "evaluation_futures_used_for_tuning": False,
        },
        "models": {
            "implementation": "deterministic in-repository NumPy",
            "pairwise_tie_handling": (
                "ignore pairs with absolute mean-Q difference below "
                "1% of the lower pair cost"
            ),
            "ridge_alpha_grid": [0.0, 0.01, 0.1, 1.0, 10.0],
            "gbdt_grid": {
                "max_depth": [2, 3],
                "estimators": [40, 80],
                "learning_rate": [0.05, 0.1],
                "min_leaf": [5, 10],
            },
            "pairwise_l2_grid": [0.01, 0.1, 1.0],
            "mlp_grid": {
                "hidden_width": [16, 32],
                "learning_rate": [0.001, 0.005],
                "hidden_layers": [1],
                "epochs": [300],
                "l2": [0.001],
            },
            "feature_sets": list(PHASE76B_FEATURE_SETS),
            "simplicity_gate": {
                "lookup_vs_gbdt_headroom_capture_pp": 10.0,
                "closed_loop_gain_fraction": 0.005,
            },
        },
        "development_success_gate": {
            "mean_gain_vs_context_best_strictly_positive": True,
            "completion_regression_allowed": 0,
            "minimum_headroom_capture": 0.50,
            "ci_must_not_demonstrate_material_harm": True,
        },
        "confirmation_gate": {
            "mean_gain_strictly_positive": True,
            "completion_regression_allowed": 0,
            "minimum_headroom_capture": 0.50,
            "selector_must_be_frozen_before_outcomes": True,
        },
        "bootstrap": {
            "samples": PHASE76B_BOOTSTRAP_SAMPLES,
            "seed": PHASE76B_BOOTSTRAP_SEED,
            "unit": "root_context",
        },
        "compute_guardrail": {
            "prereg_max_projected_wall_seconds": (
                PHASE76B_PREREG_MAX_PROJECTED_WALL_SECONDS
            ),
            "project_max_projected_wall_seconds": (
                PHASE76B_PROJECT_MAX_PROJECTED_WALL_SECONDS
            ),
            "effective_max_projected_wall_seconds": min(
                PHASE76B_PREREG_MAX_PROJECTED_WALL_SECONDS,
                PHASE76B_PROJECT_MAX_PROJECTED_WALL_SECONDS,
            ),
            "max_projected_artifact_bytes": (
                PHASE76B_MAX_PROJECTED_ARTIFACT_BYTES
            ),
            "max_workers": PHASE76B_MAX_WORKERS,
            "projection_safety_factor": (
                PHASE76B_PROJECTION_SAFETY_FACTOR
            ),
            "calibration_selection": (
                "development context_slot=0 in every workload-topology cell; "
                "future split=development,index=0"
            ),
            "selection_uses_outcomes": False,
        },
        "confirmation_lock": {
            "outcomes_forbidden_before": (
                "phase76b_frozen_selector.json atomic commit"
            ),
            "metadata_and_root_artifacts_allowed_before": True,
        },
        "replay": {
            "case_count": PHASE76B_REPLAY_CASE_COUNT,
            "hash_seed": PHASE76B_REPLAY_HASH_SEED,
            "reverse_root_order": True,
            "reverse_action_order": True,
            "selection": (
                "12 lowest canonical identity hashes among canonical "
                "root-future outcomes"
            ),
            "selection_uses_outcomes": False,
        },
        "full_phase76b_authorized": True,
        "phase8_outcomes_authorized": False,
        "stop_after": (
            "PHASE7_6B_DECISION_STABLE_ROOT_SELECTION_AUDIT.md"
        ),
        "forbidden": [
            "phase8_outcomes",
            "model_change_after_confirmation",
            "increase_k",
            "dynamic_reselection",
            "learned_trigger",
            "mcts",
            "depth2",
            "depth3",
            "rl",
            "ppo",
            "grpo",
            "transformer",
            "gnn",
            "graph_transformer",
            "large_language_model",
        ],
    }
    payload["protocol_fingerprint"] = canonical_hash(payload)
    return payload
