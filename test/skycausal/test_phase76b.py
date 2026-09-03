from collections import Counter

import pytest

from experiment.skycausal.phase7.protocol import phase7_workloads
from experiment.skycausal.phase76.contexts import phase76_pilot_contexts
from experiment.skycausal.phase76b.contexts import phase76b_contexts
from experiment.skycausal.phase76b.features import (
    extract_phase76b_features,
    feature_schema_payload,
)
from experiment.skycausal.phase76b.futures import family_assignments
from experiment.skycausal.phase76b.model_core import (
    fit_model,
    predict_model,
)
from experiment.skycausal.phase76b.protocol import (
    PHASE76B_CANONICAL_ACTION_EVALUATIONS,
    PHASE76B_SPEC_REPORTED_ACTION_EVALUATIONS,
    protocol_payload,
)
from experiment.skycausal.phase76b.runner import _confirmation_lock
import numpy as np


def test_phase76b_preserves_old_no_go_and_corrects_evaluation_count():
    protocol = protocol_payload()
    assert (
        protocol["phase76_hard_label_verdict_preserved"]
        == "EXPECTED_Q_LABEL_STABILITY=WEAK"
    )
    assert PHASE76B_SPEC_REPORTED_ACTION_EVALUATIONS == 7_488
    assert PHASE76B_CANONICAL_ACTION_EVALUATIONS == 10_368
    assert protocol["phase8_outcomes_authorized"] is False


def test_phase76b_context_matrix_is_independent_and_balanced():
    contexts = phase76b_contexts()
    assert len(contexts) == 216
    assert Counter(item.population_split for item in contexts) == {
        "development": 180,
        "confirmation": 36,
    }
    assert set(
        Counter(
            (item.workload_family, item.topology.family)
            for item in contexts
        ).values()
    ) == {6}
    hashes = {item.workload.structure_hash for item in contexts}
    assert len(hashes) == 216
    assert not hashes & {
        item.structure_hash for item in phase7_workloads()
    }
    assert not hashes & {
        item.workload.structure_hash for item in phase76_pilot_contexts()
    }


def test_phase76b_future_quotas_are_exact_by_population_and_split():
    contexts = phase76b_contexts()
    assignments = family_assignments(contexts)
    for population, root_count in (
        ("development", 180),
        ("confirmation", 36),
    ):
        population_ids = {
            item.context_id
            for item in contexts
            if item.population_split == population
        }
        for split, count in (("development", 8), ("evaluation", 4)):
            observed = Counter(
                family
                for (context_id, item_split, _index), family
                in assignments.items()
                if context_id in population_ids and item_split == split
            )
            assert observed == {
                "no_failure": root_count * count // 2,
                "processing_variation": root_count * count // 4,
                "transport_obstacle": root_count * count // 12,
                "future_agv_recovery": root_count * count // 12,
                "combined_transport_recovery": root_count * count // 12,
            }


def test_phase76b_feature_schema_matches_extractor():
    context = phase76b_contexts()[0]
    schema = feature_schema_payload()
    features = extract_phase76b_features(
        context.workload,
        context.topology,
    )
    for group, names in schema["groups"].items():
        assert sorted(features[group]) == sorted(names)
    assert "tape_family" not in str(features)


def test_phase76b_confirmation_stays_locked_without_selector(tmp_path):
    with pytest.raises(RuntimeError, match="locked"):
        _confirmation_lock(tmp_path)


@pytest.mark.parametrize(
    ("kind", "config"),
    [
        ("ridge", {"alpha": 0.01}),
        (
            "gbdt",
            {
                "max_depth": 2,
                "estimators": 20,
                "learning_rate": 0.1,
                "min_leaf": 2,
            },
        ),
        (
            "mlp",
            {
                "hidden_width": 8,
                "learning_rate": 0.005,
                "epochs": 100,
                "l2": 0.001,
            },
        ),
    ],
)
def test_phase76b_regressors_learn_simple_order(kind, config):
    x = np.asarray([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    y = x[:, 0] * 2.0
    model = fit_model(
        kind=kind,
        x=x,
        y=y,
        config=config,
        seed=7,
    )
    prediction = predict_model(model, x)
    assert prediction[-1] > prediction[0]


def test_phase76b_pairwise_model_orders_expensive_action_higher():
    differences = np.asarray([[1.0], [2.0], [3.0], [4.0]])
    model = fit_model(
        kind="pairwise",
        x=np.zeros((4, 1)),
        y=np.zeros(4),
        config={"l2": 0.01},
        pair_differences=differences,
    )
    prediction = predict_model(
        model,
        np.asarray([[0.0], [1.0]]),
    )
    assert prediction[1] > prediction[0]
