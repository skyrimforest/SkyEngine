from experiment.skycausal.monitoring.search_opportunity import (
    SearchOpportunityDetector,
    TriggerContext,
    TriggerThresholds,
)
from experiment.skycausal.monitoring.trigger_policy import TriggerPolicy
from test.skycausal.phase4e_helpers import feature_vector


def _high_progress_drop(step):
    return feature_vector(
        step,
        progress={
            "operation_progress_drop": 1.0,
            "job_progress_drop": 1.0,
            "transport_progress_drop": 1.0,
        },
    )


def test_optimization_trigger_respects_cooldown():
    detector = SearchOpportunityDetector(
        TriggerThresholds(
            opportunity_threshold=0.5,
            release_threshold=0.3,
            weights={"progress_drop": 1.0},
        )
    )
    policy = TriggerPolicy(detector=detector, cooldown_steps=10)
    context = TriggerContext(active_recipe_id="recipe.current")

    first = policy.evaluate(_high_progress_drop(20), context=context)
    second = policy.evaluate(_high_progress_drop(25), context=context)
    third = policy.evaluate(_high_progress_drop(30), context=context)

    assert first.trigger
    assert not second.trigger
    assert second.reasons == ("cooldown_active",)
    assert third.trigger
