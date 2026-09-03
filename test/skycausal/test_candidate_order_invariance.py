from experiment.skycausal.counterfactual_evaluation import (
    BranchCertifier,
    CounterfactualRolloutEvaluator,
    RolloutConfig,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from test.skycausal.phase3_helpers import (
    make_tiny_online_env,
    processing_tape,
    three_recipe_allowlist,
)


def test_candidate_evaluation_order_does_not_change_branch_result():
    env = make_tiny_online_env()
    root_snapshot = env.export_snapshot()
    tape = processing_tape(
        env,
        exception_events=(
            {
                "step_offset": 3,
                "type": "machine_breakdown",
                "machine_id": 0,
                "duration_steps": 2,
            },
            {
                "step_offset": 6,
                "type": "agv_breakdown",
                "agv_id": 0,
                "duration_steps": 2,
            },
        ),
    )
    recipes = three_recipe_allowlist().recipes
    catalog = SolverCatalog.from_runtime_factories()
    certifier = BranchCertifier()
    certifications = {
        recipe.recipe_id: certifier.certify(
            env_template=env,
            root_snapshot=root_snapshot,
            recipe=recipe,
            catalog=catalog,
        )
        for recipe in recipes
    }
    evaluator = CounterfactualRolloutEvaluator(
        env_template=env,
        catalog=catalog,
    )
    config = RolloutConfig.truncated(8)

    forward = evaluator.evaluate(
        root_snapshot=root_snapshot,
        exogenous_tape=tape,
        recipes=recipes,
        rollout_config=config,
        certifications=certifications,
    )
    reverse = evaluator.evaluate(
        root_snapshot=root_snapshot,
        exogenous_tape=tape,
        recipes=tuple(reversed(recipes)),
        rollout_config=config,
        certifications=certifications,
    )
    forward_by_id = {
        item.recipe_id: item.deterministic_signature()
        for item in forward
    }
    reverse_by_id = {
        item.recipe_id: item.deterministic_signature()
        for item in reverse
    }

    assert forward_by_id == reverse_by_id
