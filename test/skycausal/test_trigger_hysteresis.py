from experiment.skycausal.monitoring.search_opportunity import (
    SearchOpportunityDetector,
    TriggerContext,
    TriggerThresholds,
)
from experiment.skycausal.monitoring.trigger_policy import TriggerPolicy
from test.skycausal.phase4e_helpers import feature_vector


def _drop(step, value):
    return feature_vector(
        step,
        progress={
            "operation_progress_drop": value,
            "job_progress_drop": 0.0,
            "transport_progress_drop": 0.0,
        },
    )


def test_trigger_uses_lower_release_threshold_while_latched():
    detector = SearchOpportunityDetector(
        TriggerThresholds(
            opportunity_threshold=0.6,
            release_threshold=0.3,
            progress_drop_scale=1.0,
            weights={"progress_drop": 1.0},
        )
    )
    policy = TriggerPolicy(detector=detector, cooldown_steps=0)
    context = TriggerContext(active_recipe_id="recipe.current")

    high = policy.evaluate(_drop(10, 0.8), context=context)
    middle = policy.evaluate(_drop(20, 0.4), context=context)
    low = policy.evaluate(_drop(30, 0.2), context=context)

    assert high.trigger
    assert middle.trigger
    assert not low.trigger
