"""M-C0 operator-combination contract (V0 frozen pool + V1 grammar).

Delivers the three T1 artifacts required by the simplified master design
(research/20260826_总体设计精简版.md, milestone T1):

  1. the action-space contract itself: dimensions, allowed values,
     parameter profiles, legality rules and safe-switch boundaries;
  2. candidate generation for V1 (open combination grammar synthesised
     from the runtime solver catalog) while V0 stays the frozen
     12-recipe pool that round-1 was collected with;
  3. the switching-cost table C_switch with measured wall-clock columns
     and the default G-layer parameters (lambda, tau, disruption).

The contract is frozen as a versioned, hash-chained JSON artifact; the
legality mask itself is NOT reimplemented here — it remains the frozen
SequentialAdmissionPolicy plus the CP-SAT no-loaded-transport boundary
from the golden-trace collector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from statistics import mean
from typing import Any

from experiment.skycausal.golden_trace.pool import (
    golden_trace_round1_recipes,
)
from experiment.skycausal.runtime_solver_catalog import (
    runtime_solver_entries,
)
from experiment.skycausal.solver_recipe import (
    SolverRecipe,
    canonical_hash,
)

CONTRACT_SCHEMA = "skycausal.operator-combination-contract.v1"

# default G-layer parameters; tau/lambda are E3 sensitivity targets and
# must stay configurable, never hardcoded at call sites
DEFAULT_LAMBDA_STEPS_PER_MS = 0.001
DEFAULT_TAU_STEPS = 1.0
DEFAULT_DISRUPTION_STEPS = 2.0
DEFAULT_LCB_Z = 1.0

_V1_FJSP_DIMENSION = "fjsp.greedy"  # V1 stays in-process; externals are
# admitted only through their frozen gates (CP-SAT via online_fjsp)


@dataclass(frozen=True)
class SwitchingCostTable:
    """C_switch in makespan-step equivalents.

    cost = lambda_steps_per_ms * switch_wallclock_ms
           + disruption_steps(cold start of the target recipe)
    """

    lambda_steps_per_ms: float = DEFAULT_LAMBDA_STEPS_PER_MS
    disruption_steps: float = DEFAULT_DISRUPTION_STEPS
    measured_switch_ms_by_recipe: dict[str, float] = field(
        default_factory=dict
    )

    def switch_cost(
        self,
        *,
        target_recipe_id: str,
        switch_wallclock_ms: float | None = None,
    ) -> float:
        wallclock = (
            switch_wallclock_ms
            if switch_wallclock_ms is not None
            else self.measured_switch_ms_by_recipe.get(
                target_recipe_id, 0.0
            )
        )
        return (
            self.lambda_steps_per_ms * float(wallclock)
            + self.disruption_steps
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lambda_steps_per_ms": self.lambda_steps_per_ms,
            "disruption_steps": self.disruption_steps,
            "measured_switch_ms_by_recipe": (
                dict(self.measured_switch_ms_by_recipe)
            ),
        }


def v1_candidate_recipes(
    *,
    max_assigners: int = 6,
) -> tuple[SolverRecipe, ...]:
    """Open-grammar synthesis (V1): cross the in-process dimensions.

    Deliberately conservative for the first V1 cut: the FJSP dimension
    stays ``fjsp.greedy`` plus the gated online CP-SAT recipe; assigners
    and MAPF variants are crossed from the runtime catalog. External
    shadow-tier solvers (de/pso, lacam/pibt/...) are excluded until
    their M-C0 gate evidence exists.
    """

    entries = runtime_solver_entries()
    assigners = sorted(
        entry.solver_id
        for entry in entries
        if entry.solver_id.startswith("assigner.")
        and entry.solver_id
        not in {"assigner.nn", "assigner.random"}
    )[:max_assigners]
    mapfs = [
        ("mapf.reservation_astar", {"seed": 42, "max_time": 128}),
        ("mapf.liveness_guard", {"random_seed": 42}),
    ]
    recipes = []
    for assigner in assigners:
        for mapf_id, mapf_config in mapfs:
            recipes.append(
                SolverRecipe(
                    f"recipe.v1_{assigner.split('.')[1]}_"
                    f"{mapf_id.split('.')[1]}",
                    _V1_FJSP_DIMENSION,
                    assigner,
                    mapf_id,
                    {"priority_rule": "SPT"},
                    {},
                    mapf_config,
                )
            )
    return tuple(recipes)


def build_contract(
    *,
    cost_table: SwitchingCostTable | None = None,
    v1_recipes: tuple[SolverRecipe, ...] | None = None,
) -> dict[str, Any]:
    v0 = golden_trace_round1_recipes()
    v1 = v1_candidate_recipes() if v1_recipes is None else v1_recipes
    contract = {
        "schema_version": CONTRACT_SCHEMA,
        "v0_frozen_pool": {
            "semantics": (
                "adaptive selection inside the frozen 12-recipe pool "
                "round-1 was collected with (same fingerprint basis)"
            ),
            "recipe_ids": [recipe.recipe_id for recipe in v0],
            "recipe_hashes": [
                recipe.recipe_hash for recipe in v0
            ],
        },
        "v1_open_grammar": {
            "semantics": (
                "in-process dimension crossing; externals only via "
                "frozen gates; shadow-tier excluded"
            ),
            "dimensions": {
                "fjsp": [_V1_FJSP_DIMENSION, "fjsp.online_fjsp*"],
                "assigner": [
                    recipe.assigner_solver_id for recipe in v1
                ],
                "mapf": sorted(
                    {recipe.mapf_solver_id for recipe in v1}
                ),
            },
            "recipe_ids": [recipe.recipe_id for recipe in v1],
        },
        "legality_mask": {
            "primary": (
                "sequential.SequentialAdmissionPolicy (fail-closed, "
                "catalog-capability based)"
            ),
            "state_boundary": (
                "fjsp.online_fjsp switch-in requires "
                "no_loaded_transport (golden-trace collector mask)"
            ),
            "excluded": (
                "mapf.astar (mid-episode NO_PATH evidence), "
                "assigner.nn/random, all shadow-tier manifests"
            ),
        },
        "switching_cost": (
            cost_table.to_dict()
            if cost_table is not None
            else SwitchingCostTable().to_dict()
        ),
        "decision_rule_defaults": {
            "rule": "switch iff LCB(G) > tau",
            "G": "Delta - lambda*C_switch",
            "lcb_z": DEFAULT_LCB_Z,
            "tau_steps": DEFAULT_TAU_STEPS,
            "hysteresis": "trigger_policy.py cooldown/hysteresis",
        },
    }
    contract["contract_hash"] = canonical_hash(contract)
    return contract


def freeze_contract(
    output: Path,
    *,
    cost_table: SwitchingCostTable | None = None,
) -> dict[str, Any]:
    contract = build_contract(cost_table=cost_table)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(contract, indent=2, sort_keys=True) + "\n"
    (output / "contract.json").write_text(payload, encoding="utf-8")
    return contract


def measure_switch_costs(
    *,
    spec,
    catalog,
    recipes: tuple[SolverRecipe, ...],
    baseline_recipe_id: str = "recipe.greedy_nearest_liveness",
    repeats: int = 3,
) -> dict[str, float]:
    """Probe wall-clock switch cost per target recipe from a root.

    Uses the transition engine's own switch_runtime_ms accounting on a
    cloned branch; the parent env is never mutated.
    """

    from time import perf_counter

    from experiment.skycausal.phase7.protocol import (
        materialize_episode,
    )
    from experiment.skycausal.sequential.orchestration_action import (
        OrchestrationAction,
    )
    from experiment.skycausal.sequential.transition import (
        TransitionEngine,
    )

    baseline = {
        recipe.recipe_id: recipe
        for recipe in recipes
    }[baseline_recipe_id]
    env, tape, root, _identity = materialize_episode(
        spec, catalog=catalog, active_recipe=baseline
    )
    engine = TransitionEngine(env_template=env, catalog=catalog)
    measured: dict[str, list[float]] = {}
    for _ in range(int(repeats)):
        for recipe in recipes:
            if recipe.recipe_id == baseline_recipe_id:
                continue
            started = perf_counter()
            result = engine.transition(
                root,
                OrchestrationAction.switch(recipe),
                execution_steps=1,
                exogenous_tape=tape,
            )
            wall_ms = (perf_counter() - started) * 1000.0
            if result.status.value in {"INFEASIBLE", "STALE_STATE"}:
                continue
            measured.setdefault(recipe.recipe_id, []).append(
                max(wall_ms, result.switch_runtime_ms)
            )
    return {
        recipe_id: round(mean(values), 1)
        for recipe_id, values in sorted(measured.items())
    }
