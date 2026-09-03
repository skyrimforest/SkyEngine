from experiment.skycausal.candidate_admission import CandidateGenerator
from experiment.skycausal.counterfactual_evaluation import RolloutConfig
from experiment.skycausal.root_search import (
    RootSearch,
    WinnerApplicability,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from test.env_test.test_exception_injector import wait_actions
from test.skycausal.phase3_helpers import (
    make_tiny_online_env,
    processing_tape,
    three_recipe_allowlist,
)


def test_same_snapshot_and_tape_repeat_with_same_winner():
    env = make_tiny_online_env()
    tape = processing_tape(env)
    catalog = SolverCatalog.from_runtime_factories()
    search = RootSearch(catalog=catalog)
    config = RolloutConfig.truncated(8)

    first = search.search(
        env,
        candidate_generator=CandidateGenerator(
            three_recipe_allowlist()
        ),
        exogenous_tape=tape,
        rollout_config=config,
    )
    second = search.search(
        env,
        candidate_generator=CandidateGenerator(
            three_recipe_allowlist()
        ),
        exogenous_tape=tape,
        rollout_config=config,
    )

    assert first.deterministic_signature() == (
        second.deterministic_signature()
    )
    assert first.winner.recipe.recipe_id == (
        "recipe.greedy_nearest_resastar"
    )
    assert first.to_markdown_table().endswith(
        "Winner: recipe.greedy_nearest_resastar"
    )


def test_winner_can_be_reinstantiated_and_stale_root_is_detected():
    env = make_tiny_online_env()
    catalog = SolverCatalog.from_runtime_factories()
    result = RootSearch(catalog=catalog).search(
        env,
        candidate_generator=CandidateGenerator(
            three_recipe_allowlist()
        ),
        exogenous_tape=processing_tape(env),
        rollout_config=RolloutConfig.truncated(5),
    )

    runtime = result.winner.instantiate(catalog)
    assert [adapter.solver_id for adapter in runtime.adapters] == list(
        result.winner.recipe.solver_ids
    )
    assert result.winner.check_applicability(env) is (
        WinnerApplicability.APPLICABLE
    )

    env.step(wait_actions())
    assert result.winner.check_applicability(env) is (
        WinnerApplicability.STALE_ROOT
    )
