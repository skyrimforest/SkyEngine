"""Budgeted Racing (M-C1 V1) contract tests."""

import json

import pytest

from experiment.skycausal.budgeted_search.budget import SearchBudget
from experiment.skycausal.budgeted_search.racing import (
    BudgetedRacingSearch,
    RacingConfig,
    RacingRound,
    render_racing_report,
    racing_tree_payload,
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

from test.skycausal.test_source_contract_propagation import (
    _config,
    _job,
)

SEED = 7


def _make_setup():
    config = _config(
        [
            _job(0, due=60, priority=2),
            _job(1, due=80, priority=1),
        ]
    )
    env = create_env_from_config(
        config, mapf_algorithm="reservation_astar"
    )
    env.reset(seed=SEED)
    catalog = SolverCatalog.from_runtime_factories()
    recipes = ResearchCandidateAllowlist.phase3_default().recipes
    active = next(
        recipe
        for recipe in recipes
        if recipe.recipe_id == "recipe.greedy_nearest_liveness"
    )
    runtime = RecipeRuntime(active, catalog=catalog)
    tapes = []
    for index in range(3):
        tape, _ = materialize_future(
            env,
            context_id="racing-test",
            split="development",
            future_index=index,
            family="no_failure",
        )
        tapes.append((f"tape{index:02d}", tape))
    engine = TransitionEngine(env_template=env, catalog=catalog)
    actions = [
        ("keep-current", OrchestrationAction.keep()),
        (
            "recipe.greedy_hungarian_resastar",
            OrchestrationAction.switch(
                next(
                    recipe
                    for recipe in recipes
                    if recipe.recipe_id
                    == "recipe.greedy_hungarian_resastar"
                )
            ),
        ),
    ]
    return env, active, runtime, tapes, engine, actions


def _run(config: RacingConfig, budget: SearchBudget):
    env, active, runtime, tapes, engine, actions = _make_setup()
    search = BudgetedRacingSearch(engine)
    return search.search(
        env_snapshot=env.export_snapshot(),
        active_recipe=active,
        runtime_snapshot=runtime.export_snapshot(),
        physical_step=0,
        tapes=tapes,
        actions=actions,
        config=config,
        budget=budget,
    )


def test_rounds_eliminate_and_rank_deterministically():
    config = RacingConfig(
        rounds=(
            RacingRound(horizon=15, new_tapes=1, keep=2),
            RacingRound(horizon=30, new_tapes=1, keep=1),
            RacingRound(horizon=60, new_tapes=1, keep=1),
        ),
        final_branches=2,
    )
    first = _run(config, SearchBudget(wall_clock_ms=120000.0))
    second = _run(config, SearchBudget(wall_clock_ms=120000.0))

    assert first.semantic_hash() == second.semantic_hash()
    assert first.stop_reason in {
        "schedule_complete",
        "all_terminal",
        "budget_exhausted",
    }
    assert len(first.ranking) == 2
    assert [row["rank"] for row in first.ranking] == [1, 2]
    # round records: survivors shrink monotonically
    keeps = [round_["survivors"] for round_ in first.rounds]
    assert all(
        len(later) <= len(earlier)
        for earlier, later in zip(keeps, keeps[1:])
    )


def test_branch_count_never_exceeds_candidates_times_tapes():
    config = RacingConfig(
        rounds=(
            RacingRound(horizon=10, new_tapes=2, keep=2),
            RacingRound(horizon=25, new_tapes=1, keep=1),
        ),
        final_branches=2,
    )
    result = _run(config, SearchBudget(wall_clock_ms=120000.0))
    assert result.accounting["branch_count"] <= 2 * 3
    assert len(result.top_branches) <= config.final_branches


def test_uniform_horizon_within_round():
    """All branch costs in a round share one horizon (fair comparison)."""
    config = RacingConfig(
        rounds=(RacingRound(horizon=20, new_tapes=2, keep=2),),
        final_branches=2,
    )
    result = _run(config, SearchBudget(wall_clock_ms=120000.0))
    round_ = result.rounds[0]
    assert round_["horizon"] == 20
    for candidate in round_["candidates"]:
        # censored branches cost horizon + penalty; terminal branches
        # cost a real makespan which must not exceed the horizon-based
        # censor bound in a one-round run that ends at 20
        assert candidate["mean_cost"] >= 0.0
        assert set(candidate["branch_statuses"]) == {
            "RUNNING",
            "TERMINAL",
            "ERROR",
        }


def test_wall_clock_budget_stops_search():
    config = RacingConfig(
        rounds=(
            RacingRound(horizon=20, new_tapes=2, keep=2),
            RacingRound(horizon=50, new_tapes=1, keep=1),
            RacingRound(horizon=120, new_tapes=1, keep=1),
        ),
        final_branches=2,
    )
    result = _run(config, SearchBudget(wall_clock_ms=1.0))
    # an exhausted budget must never produce fabricated evaluations
    assert result.stop_reason == "budget_exhausted"
    payload = racing_tree_payload(result)
    assert payload["stop_reason"] == "budget_exhausted"


def test_invalid_schedule_rejected():
    with pytest.raises(ValueError, match="strictly increase"):
        RacingConfig(
            rounds=(
                RacingRound(horizon=20, new_tapes=1, keep=1),
                RacingRound(horizon=20, new_tapes=1, keep=1),
            )
        )
    with pytest.raises(ValueError):
        RacingConfig(rounds=(), final_branches=1)


def test_report_and_payload_are_complete():
    config = RacingConfig(
        rounds=(
            RacingRound(horizon=15, new_tapes=2, keep=2),
            RacingRound(horizon=40, new_tapes=1, keep=1),
        ),
        final_branches=2,
    )
    result = _run(config, SearchBudget(wall_clock_ms=120000.0))
    report = render_racing_report(result)
    assert "Budgeted Racing Search Report" in report
    assert "ROOT" in report
    assert "keep-current" in report
    assert "ELIMINATED" in report or "SURVIVOR" in report

    payload = racing_tree_payload(result)
    encoded = json.dumps(payload, sort_keys=True)
    assert "ranking" in encoded
    assert "top_branches" in encoded
    assert "rounds" in encoded
