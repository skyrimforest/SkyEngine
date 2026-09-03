"""CLI: run a budgeted racing search demo (M-C1 V1).

Builds a live environment from a factory config, freezes the decision root,
generates deterministic future tapes, and runs the breadth-first candidate
competition with per-round elimination and top-K branch maintenance.

Outputs into --output:
    racing_result.json    full machine-readable result (incl. tree payload)
    racing_report.md      human-readable report with the search tree
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment.skycausal.budgeted_search.budget import SearchBudget
from experiment.skycausal.budgeted_search.racing import (
    BudgetedRacingSearch,
    RacingConfig,
    RacingRound,
    racing_tree_payload,
    render_racing_report,
)
from experiment.skycausal.counterfactual_evaluation import RecipeRuntime
from experiment.skycausal.phase76.futures import materialize_future
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.transition import TransitionEngine
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
)
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    REPO_ROOT / "dataset/minimal/factory/tiny_online.json"
)


def parse_rounds(spec: str) -> tuple[RacingRound, ...]:
    """Parse 'H:tapes:keep,H:tapes:keep,...' into a round schedule."""
    rounds = []
    for chunk in spec.split(","):
        horizon, tapes, keep = chunk.split(":")
        rounds.append(
            RacingRound(
                horizon=int(horizon),
                new_tapes=int(tapes),
                keep=int(keep),
            )
        )
    return tuple(rounds)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="factory config json (default: tiny_online)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT
        / "experiment/skycausal/results/racing_demo",
    )
    parser.add_argument(
        "--rounds",
        type=str,
        default="20:2:4,60:2:3,120:2:2,200:2:1",
        help="schedule H:new_tapes:keep, comma separated",
    )
    parser.add_argument("--branches", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wall-clock-ms", type=float, default=120000.0)
    parser.add_argument(
        "--candidates",
        type=str,
        default="",
        help="comma separated recipe ids from phase3 default allowlist; "
        "default: all recipes + KEEP",
    )
    return parser.parse_args()


def main() -> dict:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    env = create_env_from_config(
        config, mapf_algorithm="reservation_astar"
    )
    env.reset(seed=args.seed)

    catalog = SolverCatalog.from_runtime_factories()
    allowlist = ResearchCandidateAllowlist.phase3_default()
    recipes = allowlist.recipes
    active_recipe = next(
        recipe
        for recipe in recipes
        if recipe.recipe_id == "recipe.greedy_nearest_liveness"
    )
    if args.candidates:
        wanted = {
            item for item in args.candidates.split(",") if item
        }
        candidate_recipes = [
            recipe
            for recipe in recipes
            if recipe.recipe_id in wanted
        ]
    else:
        candidate_recipes = list(recipes)

    runtime = RecipeRuntime(active_recipe, catalog=catalog)
    actions = [
        ("keep-current", OrchestrationAction.keep()),
    ] + [
        (
            recipe.recipe_id,
            OrchestrationAction.switch(recipe),
        )
        for recipe in candidate_recipes
        if recipe.recipe_id != active_recipe.recipe_id
    ]

    tapes = []
    tape_count = sum(round_.new_tapes for round_ in parse_rounds(
        args.rounds
    ))
    for index in range(tape_count):
        tape, _record = materialize_future(
            env,
            context_id="racing-demo",
            split="development",
            future_index=index,
            family="no_failure",
        )
        tapes.append((f"tape{index:02d}", tape))

    engine = TransitionEngine(env_template=env, catalog=catalog)
    search = BudgetedRacingSearch(engine)
    result = search.search(
        env_snapshot=env.export_snapshot(),
        active_recipe=active_recipe,
        runtime_snapshot=runtime.export_snapshot(),
        physical_step=0,
        tapes=tapes,
        actions=actions,
        config=RacingConfig(
            rounds=parse_rounds(args.rounds),
            final_branches=args.branches,
        ),
        budget=SearchBudget(
            max_transition_calls=None,
            max_simulated_steps=None,
            max_rollouts=None,
            wall_clock_ms=args.wall_clock_ms,
        ),
    )

    args.output.mkdir(parents=True, exist_ok=True)
    payload = racing_tree_payload(result)
    payload["actions"] = [action_id for action_id, _ in actions]
    payload["semantic_hash"] = result.semantic_hash()
    (args.output / "racing_result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output / "racing_report.md").write_text(
        render_racing_report(result), encoding="utf-8"
    )
    print(render_racing_report(result))
    return payload


if __name__ == "__main__":
    main()
