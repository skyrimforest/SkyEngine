import pytest

from experiment.skycausal.monitoring.progress_metrics import progress_features
from test.skycausal.phase4e_helpers import state_sample


def test_progress_features_compare_current_and_previous_windows():
    previous = (
        state_sample(0, operations_completed=0),
        state_sample(10, operations_completed=4),
    )
    current = (
        state_sample(10, operations_completed=4),
        state_sample(20, operations_completed=5),
    )

    values, availability = progress_features(current, previous)

    assert values["previous_operations_completed_per_step"] == 0.4
    assert values["operations_completed_per_step"] == 0.1
    assert values["operation_progress_drop"] == pytest.approx(0.75)
    assert availability["progress.operation_progress_drop"]
