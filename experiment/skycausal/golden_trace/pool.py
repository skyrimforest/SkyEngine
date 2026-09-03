"""Round-1 golden-trace recipe pool (pre-registered 2026-08-26).

Expansion over ``phase3_default`` so that all three recipe dimensions
(FJSP / assigner / MAPF) vary, using only solvers with frozen admission
evidence:

- three additional in-process assigners (fifo, greedy, load_balance);
- three recipes crossing in-process ``mapf.astar`` (masked out by the
  admission policy in dynamic-failure episodes by design);
- the Phase-4 frozen online CP-SAT recipe (``fjsp.online_fjsp``) with its
  fully validated external gate.

External shadow-tier solvers (fjsp.de/pso, mapf.lacam/pibt/...) stay out
of this pool: they have no frozen gate evidence (see the pre-registration
document, section 4).
"""

from __future__ import annotations

from experiment.skycausal.sequential.dynamic_fjsp import (
    phase4_online_fjsp_gate,
    phase4_online_fjsp_recipe,
)
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
    SolverRecipe,
)

_FJSP = "fjsp.greedy"
_MAPF_RESASTAR = "mapf.reservation_astar"
_MAPF_ASTAR = "mapf.astar"
_FJSP_CONFIG = {"priority_rule": "SPT"}
_MAPF_RESASTAR_CONFIG = {"seed": 42, "max_time": 128}
_MAPF_ASTAR_CONFIG = {"random_seed": 42}


def _extra_assigner_recipes() -> tuple[SolverRecipe, ...]:
    rows = (
        ("recipe.greedy_fifo_resastar", "assigner.fifo"),
        ("recipe.greedy_greedyassign_resastar", "assigner.greedy"),
        (
            "recipe.greedy_load_balance_resastar",
            "assigner.load_balance",
        ),
    )
    return tuple(
        SolverRecipe(
            recipe_id,
            _FJSP,
            assigner_id,
            _MAPF_RESASTAR,
            _FJSP_CONFIG,
            {},
            _MAPF_RESASTAR_CONFIG,
        )
        for recipe_id, assigner_id in rows
    )


def _extra_mapf_recipes() -> tuple[SolverRecipe, ...]:
    """Intentionally empty for round 1.

    In-process ``mapf.astar`` recipes were probed and rejected on
    2026-08-26: cold switches succeed but mid-episode execution dies with
    TransitionStatus.NO_PATH (plain A* has no reservation table and
    cannot resolve multi-AGV conflicts mid-flight). Evidence: pilot
    traces t00/t01/t03 of golden_trace_pilot_uniform. Revisit only via
    the shadow-tier external MAPF services (needs M-C0 gate evidence).
    """

    return ()


def golden_trace_round1_recipes(
    *,
    service_url: str = "http://localhost:18120",
) -> tuple[SolverRecipe, ...]:
    """15 recipes; a plain tuple because the closed-loop controller takes
    any recipe sequence and the 12-cap on ResearchCandidateAllowlist is a
    search-breadth bound that does not apply to a collection pool."""

    return (
        *ResearchCandidateAllowlist.phase3_default().recipes,
        *_extra_assigner_recipes(),
        *_extra_mapf_recipes(),
        phase4_online_fjsp_recipe(service_url=service_url),
    )


def golden_trace_external_gates() -> dict[str, object]:
    """Frozen Phase-4 gate evidence for the online CP-SAT solver."""

    return {"fjsp.online_fjsp": phase4_online_fjsp_gate()}
