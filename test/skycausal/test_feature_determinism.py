from dataclasses import replace

from experiment.skycausal.monitoring.feature_extractor import (
    StateFeatureExtractor,
)
from experiment.skycausal.monitoring.feature_schema import StateFeatureVector
from test.skycausal.phase4e_helpers import monitoring_window, state_sample


def test_feature_vector_is_deterministic_and_round_trips():
    previous = (
        state_sample(0, operations_completed=0),
        state_sample(5, operations_completed=2),
    )
    current = (
        state_sample(5, operations_completed=2),
        state_sample(
            10,
            positions=((2, 1), (3, 1)),
            tasked=(True, True),
            operations_completed=3,
            pending=1,
        ),
    )
    window = monitoring_window(current, previous)

    first = StateFeatureExtractor().extract(window)
    second = StateFeatureExtractor().extract(window)
    latency_variant = StateFeatureExtractor().extract(
        monitoring_window(
            tuple(
                replace(sample, decision_runtime_ms=999.0)
                for sample in current
            ),
            previous,
        )
    )
    restored = StateFeatureVector.from_dict(first.to_dict())

    assert (
        first.digest
        == second.digest
        == latency_variant.digest
        == restored.digest
    )
    assert first.to_dict() == second.to_dict()
    assert first.to_dict() == latency_variant.to_dict()
