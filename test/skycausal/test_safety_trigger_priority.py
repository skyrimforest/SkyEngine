from experiment.skycausal.monitoring.search_opportunity import (
    TriggerContext,
    TriggerKind,
)
from experiment.skycausal.monitoring.trigger_policy import TriggerPolicy
from test.skycausal.phase4e_helpers import feature_vector


def test_safety_trigger_bypasses_optimization_cooldown():
    policy = TriggerPolicy(cooldown_steps=100)
    features = feature_vector(10)
    normal = TriggerContext(active_recipe_id="recipe.current")
    policy._last_trigger_step = 9

    decision = policy.evaluate(
        features,
        context=TriggerContext(
            active_recipe_id="recipe.current",
            keep_admitted=False,
            runtime_valid=False,
        ),
    )

    assert decision.trigger
    assert decision.trigger_kind is TriggerKind.SAFETY
    assert decision.cooldown_bypassed
    assert "keep_not_admitted" in decision.reasons
    assert "runtime_invalid" in decision.reasons
