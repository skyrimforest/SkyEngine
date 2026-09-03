from experiment.skycausal.counterfactual_evaluation import (
    BranchCertifier,
    CounterfactualRolloutEvaluator,
    RolloutConfig,
    RolloutStatus,
    terminal_makespan,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
)
from test.skycausal.phase3_helpers import (
    make_tiny_online_env,
    processing_tape,
)


def test_terminal_makespan_falls_back_from_zero_completion_telemetry():
    assert terminal_makespan(
        {"completed_makespan": 0},
        timeline=79,
    ) == 79.0
    assert terminal_makespan(
        {"completed_makespan": 73},
        timeline=79,
    ) == 73.0


def _baseline_and_liveness():
    recipes = ResearchCandidateAllowlist.phase3_default().recipes
    return recipes[0], recipes[-1]


def _certifications(env, root_snapshot, recipes, catalog):
    certifier = BranchCertifier()
    return {
        recipe.recipe_id: certifier.certify(
            env_template=env,
            root_snapshot=root_snapshot,
            recipe=recipe,
            catalog=catalog,
        )
        for recipe in recipes
    }


def test_terminal_rollout_reports_real_completed_makespan():
    env = make_tiny_online_env()
    root_snapshot = env.export_snapshot()
    recipes = _baseline_and_liveness()
    catalog = SolverCatalog.from_runtime_factories()

    evaluations = CounterfactualRolloutEvaluator(
        env_template=env,
        catalog=catalog,
    ).evaluate(
        root_snapshot=root_snapshot,
        exogenous_tape=processing_tape(env),
        recipes=recipes,
        rollout_config=RolloutConfig.terminal(max_steps=120),
        certifications=_certifications(
            env,
            root_snapshot,
            recipes,
            catalog,
        ),
    )

    assert [item.rollout_status for item in evaluations] == [
        RolloutStatus.TERMINAL_SUCCESS,
        RolloutStatus.TERMINAL_SUCCESS,
    ]
    assert [item.score for item in evaluations] == [72.0, 75.0]
    assert all(
        item.score == item.metrics["completed_makespan"]
        for item in evaluations
    )


def test_truncated_rollout_uses_explainable_partial_score():
    env = make_tiny_online_env()
    root_snapshot = env.export_snapshot()
    recipes = _baseline_and_liveness()
    catalog = SolverCatalog.from_runtime_factories()

    evaluations = CounterfactualRolloutEvaluator(
        env_template=env,
        catalog=catalog,
    ).evaluate(
        root_snapshot=root_snapshot,
        exogenous_tape=processing_tape(env),
        recipes=recipes,
        rollout_config=RolloutConfig.truncated(5),
        certifications=_certifications(
            env,
            root_snapshot,
            recipes,
            catalog,
        ),
    )

    assert all(
        item.rollout_status is RolloutStatus.HORIZON_REACHED
        for item in evaluations
    )
    assert [item.score for item in evaluations] == [178.4, 178.7]
    assert all(
        sum(item.diagnostics["score_components"].values())
        == item.score
        for item in evaluations
    )
    assert all(item.solver_runtime_ms >= 0 for item in evaluations)
    assert all(item.rollout_runtime_ms >= 0 for item in evaluations)
