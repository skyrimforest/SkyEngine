from experiment.skycausal.monitoring.search_opportunity import (
    SearchOpportunityDetector,
    TriggerContext,
)
from test.skycausal.phase4e_helpers import feature_vector


def test_trigger_decision_is_deterministic():
    features = feature_vector(
        20,
        transport={"agv_wait_ratio": 0.7},
        traffic={
            "repeated_wait_streak": 6,
            "agv_local_density": 0.8,
            "maximum_edge_share": 0.7,
        },
        progress={"transport_progress_drop": 0.8},
    )
    detector = SearchOpportunityDetector()
    context = TriggerContext(active_recipe_id="recipe.current")

    first = detector.evaluate(features, context=context)
    second = detector.evaluate(features, context=context)

    assert first.deterministic_signature() == second.deterministic_signature()
    assert first.digest == second.digest
