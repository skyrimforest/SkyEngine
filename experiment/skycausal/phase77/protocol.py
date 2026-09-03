"""Frozen artifact-only protocol for Phase 7.7."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any

from experiment.skycausal.phase76b.protocol import (
    PHASE76B_DEFAULT_OUTPUT,
    PHASE76B_FEATURE_SETS,
)
from experiment.skycausal.solver_recipe import canonical_hash


PHASE77_SCHEMA_VERSION = "skycausal.phase77-protocol.v1"
PHASE77_SPEC_SHA256 = (
    "13286bc0b5edbf5183f222fe63fd06b64677e4cf7300bb6c46353d1ad4021025"
)
PHASE77_SPEC = Path(
    "/Users/bytedance/Library/Application Support/Trae CN/User/"
    "workspaceStorage/a93fe614dc86096e2612229416159715/"
    "long-text/6a7edb596f79a4019e42568f/mswvq21e-dt5k/"
    "# Phase 7.....txt"
)
PHASE77_DEFAULT_OUTPUT = (
    PHASE76B_DEFAULT_OUTPUT.parent
    / "phase77_observability_selective_override_20260817"
)

PHASE77_ROOT_COUNT = 180
PHASE77_FOLDS = 5
PHASE77_DECILES = 10
PHASE77_COVERAGES = (1.0, 0.75, 0.50, 0.30, 0.20, 0.10, 0.05, 0.0)
PHASE77_BOOTSTRAP_SAMPLES = 10_000
PHASE77_BOOTSTRAP_SEED = 77_000_029
PHASE77_NN_K = 5
PHASE77_DIAGNOSTIC_RIDGE_ALPHA = 1.0
PHASE77_HIGH_CONFIDENCE_COVERAGE = 0.20
PHASE77_MATERIAL_OPPORTUNITY_FRACTIONS = (0.01, 0.03)
PHASE77_PRACTICAL_TIE_FRACTIONS = (0.01, 0.03)
PHASE77_TOLERANCE = 1e-9


def spec_sha256() -> str:
    if PHASE77_SPEC.is_file():
        observed = sha256(PHASE77_SPEC.read_bytes()).hexdigest()
        if observed != PHASE77_SPEC_SHA256:
            raise ValueError("authorized Phase 7.7 specification drifted")
    return PHASE77_SPEC_SHA256


def protocol_payload() -> dict[str, Any]:
    payload = {
        "schema_version": PHASE77_SCHEMA_VERSION,
        "spec_sha256": spec_sha256(),
        "purpose": (
            "artifact-only diagnosis of confidence/policy versus "
            "observability/representation bottlenecks"
        ),
        "input_contract": {
            "source_phase": "Phase 7.6B",
            "population_split": "development",
            "root_count": PHASE77_ROOT_COUNT,
            "confirmation_roots_used": False,
            "development_kdev_used": True,
            "development_keval_used": True,
            "new_simulator_outcomes": False,
        },
        "model_contract": {
            "policy": "Phase 7.6B selected ridge",
            "prediction_mode": (
                "deterministically reconstructed five-fold OOF predictions"
            ),
            "fold_key": "context_slot",
            "fold_count": PHASE77_FOLDS,
            "ridge_config": {"alpha": 0.0, "feature_set": "F4"},
            "predicted_cost_semantics": (
                "OOF predicted DeltaQ relative-score units after inverse "
                "target standardization; action differences are estimable"
            ),
            "new_selector_training": False,
        },
        "gain_calibration": {
            "deciles": PHASE77_DECILES,
            "ordering": (
                "predicted_override_gain ascending then context_id"
            ),
            "positive_rule": {
                "decile_mean_spearman_at_least": 0.50,
                "top_three_deciles_mean_exceeds_bottom_three": True,
                "top_decile_positive_rate_exceeds_bottom_decile": True,
            },
        },
        "coverage_gain": {
            "coverages": list(PHASE77_COVERAGES),
            "threshold_fit": (
                "within each validation fold, quantile threshold is fit "
                "from OOF predicted gains in the other four folds"
            ),
            "threshold_outcome_blind": True,
            "one_hundred_percent": "current OOF learned selector",
            "zero_percent": "Context-Best",
            "selective_signal_rule": {
                "maximum_coverage": 0.50,
                "minimum_gain_improvement_fraction_vs_100pct": 0.005,
                "harmful_override_rate_must_decrease": True,
            },
        },
        "opportunity": {
            "concentration_fractions": [0.05, 0.10, 0.20, 0.30, 0.50],
            "positive_oracle_headroom_only": True,
            "material_opportunity_fractions": list(
                PHASE77_MATERIAL_OPPORTUNITY_FRACTIONS
            ),
        },
        "nearest_neighbor": {
            "feature_set": "F4",
            "standardization_population": (
                "180 development roots only"
            ),
            "distance": "root-mean-square standardized Euclidean",
            "neighbors": PHASE77_NN_K,
            "contradiction": (
                "the two Expected-Q actions are outside each other's "
                "epsilon practical-optimal action sets"
            ),
            "material_aliasing_rule": {
                "contradiction_rate_at_1pct_at_least": 0.20,
                "p90_relative_cross_regret_at_least": 0.01,
            },
            "strong_aliasing_rule": {
                "contradiction_rate_at_1pct_at_least": 0.30,
                "p90_relative_cross_regret_at_least": 0.03,
            },
        },
        "observability": {
            "diagnostic_model": "per-action ridge",
            "ridge_alpha": PHASE77_DIAGNOSTIC_RIDGE_ALPHA,
            "fold_key": "context_slot",
            "targets": "Kdev DeltaQ versus Context-Best",
            "feature_sets": list(PHASE76B_FEATURE_SETS),
            "low_explained_variance_threshold": 0.20,
            "high_confidence_coverage": (
                PHASE77_HIGH_CONFIDENCE_COVERAGE
            ),
            "policy_claim_authorized": False,
        },
        "route_rules": {
            "selective_go": (
                "any cross-fitted coverage <=50% improves mean gain by "
                ">=0.5pp versus 100% and lowers harmful override rate"
            ),
            "large_missed_opportunity_mass": (
                "missed-opportunity regret contribution is >=30% of "
                "positive oracle headroom at the 1% opportunity threshold"
            ),
            "representation_bottleneck": (
                "strong aliasing and F4 aggregate cross-fitted R2 <0.20"
            ),
            "material_representation_issue": (
                "material aliasing or F4 aggregate cross-fitted R2 <0.20"
            ),
            "route_77c": (
                "selective_go and material representation issue and "
                "large missed-opportunity mass"
            ),
            "route_77a": "selective_go otherwise",
            "route_77b": (
                "not selective_go and representation bottleneck"
            ),
            "route_77d": "all remaining cases",
        },
        "bootstrap": {
            "samples": PHASE77_BOOTSTRAP_SAMPLES,
            "seed": PHASE77_BOOTSTRAP_SEED,
            "unit": "root_context",
        },
        "forbidden": [
            "confirmation_threshold_selection",
            "confirmation_feature_selection",
            "confirmation_policy_selection",
            "new_simulator_matrix",
            "new_roots",
            "new_futures",
            "new_selector",
            "new_feature",
            "phase8",
            "gbdt_tuning",
            "larger_mlp",
            "transformer",
            "gnn",
            "learned_trigger",
            "dynamic_reselection",
            "mcts",
            "depth2",
            "depth3",
            "rl",
            "ppo",
            "grpo",
        ],
        "stop_after": (
            "PHASE7_7_OBSERVABILITY_SELECTIVE_OVERRIDE_AUDIT.md"
        ),
    }
    payload["protocol_fingerprint"] = canonical_hash(payload)
    return payload
