"""Frozen Phase 4 dynamic-FJSP recipe and external admission evidence."""

from __future__ import annotations

from experiment.skycausal.candidate_admission import ExternalSolverGate
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
    SolverRecipe,
)


PHASE4_CP_SAT_IMAGE_DIGEST = (
    "sha256:"
    "56e8c4c529bc33e110e27b5d84b4b032"
    "46375355223dac2863a7ff12433e75c4"
)


def phase4_online_fjsp_recipe(
    *,
    service_url: str = "http://localhost:18120",
    seed: int = 42,
    budget_ms: int = 1000,
) -> SolverRecipe:
    return SolverRecipe(
        "recipe.online_nearest_resastar",
        "fjsp.online_fjsp",
        "assigner.nearest",
        "mapf.reservation_astar",
        {
            "algorithm": "cp_sat",
            "service_url": service_url,
            "config": {
                "num_workers": 1,
                "seed": int(seed),
                "time_limit": float(budget_ms) / 1000.0,
            },
            "timeout": (
                float(budget_ms + 1000) / 1000.0
            ),
        },
        {},
        {"seed": int(seed), "max_time": 128},
    )


def phase4_online_fjsp_gate() -> ExternalSolverGate:
    return ExternalSolverGate(
        artifact_digest=PHASE4_CP_SAT_IMAGE_DIGEST,
        request_id_supported=True,
        session_id_supported=True,
        explicit_seed=True,
        hard_deadline=True,
        structured_failure=True,
        branch_isolated=True,
        snapshot_reconstruction=True,
        same_input_replay_validated=True,
        quiescent_snapshot_required=True,
    )


def phase4_candidate_allowlist(
    *,
    service_url: str = "http://localhost:18120",
) -> ResearchCandidateAllowlist:
    return ResearchCandidateAllowlist(
        recipes=(
            *ResearchCandidateAllowlist.phase3_default().recipes,
            phase4_online_fjsp_recipe(service_url=service_url),
        )
    )
