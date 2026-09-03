"""F1a+F1b feature-layer contract tests.

Validates the modular extraction contract from FEATURE_V2_DESIGN.md:
determinism, permutation invariance (inherited from canonical ordering),
t=0 delta semantics, R0 auxiliary availability, budget truncation, and
no-pooling guarantees (entity token shapes).
"""

import copy

import numpy as np

from experiment.skycausal.representation_v2.exporter import (
    export_root_observation,
)
from experiment.skycausal.representation_v2.features import (
    D_AGV,
    D_MACHINE,
    D_OP,
    D_TASK,
    ExtractContext,
    extract_features,
    scalar_summary,
)
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)

from test.skycausal.test_source_contract_propagation import (
    _config,
    _job,
)


def _make_observation():
    config = _config(
        [
            _job(0, arrival=2, due=90, priority=3, name="F Job 0"),
            _job(1, arrival=0, due=150, priority=1, name="F Job 1"),
        ]
    )
    env = create_env_from_config(config)
    env.reset(seed=5)
    return export_root_observation(env.export_snapshot())


def test_entity_token_shapes_and_no_pooling():
    observation = _make_observation()
    bundle = extract_features(observation)
    assert bundle.op_tokens.shape == (4, D_OP)
    assert bundle.machine_tokens.shape == (3, D_MACHINE)
    assert bundle.agv_tokens.shape == (2, D_AGV)
    assert bundle.task_tokens.shape == (0, D_TASK)
    assert bundle.truncation == {
        "op_tokens": 0,
        "machine_tokens": 0,
        "agv_tokens": 0,
        "task_tokens": 0,
    }
    masks = bundle.padding_masks()
    assert masks["op_tokens"].tolist() == [True] * 4


def test_static_context_and_graph_invariants():
    observation = _make_observation()
    ctx = ExtractContext(
        workload_family="small_sparse",
        topology_family="wide_open",
    )
    bundle = extract_features(observation, ctx)
    assert bundle.static_context["workload_family"] == "small_sparse"
    assert bundle.static_context["operation_count"] == 4
    assert bundle.static_context["machine_count"] == 3
    invariants = bundle.graph_structure["invariants"]
    assert invariants["precedence_edge_count"] == 2
    assert invariants["compatibility_edge_count"] == 8
    assert invariants["assignment_edge_count"] == 0


def test_operation_tokens_carry_entity_metadata():
    observation = _make_observation()
    bundle = extract_features(observation)
    # due/priority landed in distinct token rows after P1a propagation:
    # job 1 has priority 1, job 0 has priority 3; priority_norm occupies
    # column 8 of the 29-dim token (after 4 status + 4 duration/slack cols)
    priority_column = bundle.op_tokens[:, 8]
    assert sorted(priority_column.tolist()) == [0.3333333333333333] * 2 + [
        1.0
    ] * 2
    # critical-path flag is column 12; a critical path always exists
    critical_column = bundle.op_tokens[:, 12]
    assert critical_column.sum() >= 1.0


def test_delta_invalid_at_first_decision_point():
    observation = _make_observation()
    bundle = extract_features(
        observation, ExtractContext(decision_index=0)
    )
    assert bundle.delta["valid"] is False
    assert all(
        value == 0.0 for value in bundle.delta["values"].values()
    )
    assert bundle.delta["current"] == scalar_summary(
        observation.payload
    )


def test_delta_valid_against_previous_summary():
    observation = _make_observation()
    previous = scalar_summary(observation.payload)
    advanced = copy.deepcopy(observation.payload)
    node = advanced["production_graph"]["operation_nodes"][0]
    node["status"] = "PROCESSING"
    from experiment.skycausal.representation_v2.exporter import (
        RootObservation,
    )

    advanced_observation = RootObservation(payload=advanced)
    ctx = ExtractContext(
        decision_index=1, previous_scalar_summary=previous
    )
    bundle = extract_features(advanced_observation, ctx)
    assert bundle.delta["valid"] is True


def test_deterministic_and_permutation_invariant():
    observation = _make_observation()
    baseline = extract_features(observation)
    assert baseline.semantic_hash() == extract_features(
        observation
    ).semantic_hash()

    # Permutation invariance is a chain-level contract: permute the raw
    # snapshot BEFORE export; the exporter canonicalizes entity order and
    # the feature layer must then produce a byte-identical bundle.
    config = _config(
        [
            _job(0, arrival=2, due=90, priority=3, name="F Job 0"),
            _job(1, arrival=0, due=150, priority=1, name="F Job 1"),
        ]
    )
    env = create_env_from_config(config)
    env.reset(seed=5)
    snapshot = env.export_snapshot()
    pogema = snapshot["pogema_env"]
    pogema["jobs"] = list(reversed(pogema["jobs"]))
    pogema["machines"] = list(reversed(pogema["machines"]))
    for job in pogema["jobs"]:
        if getattr(job, "ops", None):
            job.ops = list(reversed(job.ops))
    variant_observation = export_root_observation(snapshot)
    variant = extract_features(variant_observation)
    assert variant.semantic_hash() == baseline.semantic_hash()


def test_aggregation_features_require_formal_spec():
    observation = _make_observation()
    bundle = extract_features(observation)
    assert bundle.aggregation_features == {
        "available": False,
        "vector": None,
    }

    from experiment.skycausal.causal_factorial.formal_provider import (
        FormalTopology,
        FormalWorkload,
        formal_topologies,
        formal_workloads,
    )

    workload = formal_workloads()[0]
    topology = formal_topologies()[0]
    ctx = ExtractContext(
        formal_workload=FormalWorkload(
            workload.family, workload.jobs
        ),
        formal_topology=FormalTopology(
            topology.family,
            topology.width,
            topology.height,
            topology.machine_positions,
            topology.agv_positions,
            topology.zones,
        ),
    )
    bundle = extract_features(observation, ctx)
    assert bundle.aggregation_features["available"] is True
    vector = bundle.aggregation_features["vector"]
    assert "A_workload" in vector or "features" in vector


def test_budget_truncation_is_deterministic_and_counted():
    observation = _make_observation()
    import experiment.skycausal.representation_v2.features as fv2

    original = fv2.MAX_OPS
    fv2.MAX_OPS = 2
    try:
        bundle = extract_features(observation)
        assert bundle.op_tokens.shape == (2, D_OP)
        assert bundle.truncation["op_tokens"] == 2
        assert extract_features(observation).semantic_hash() == (
            bundle.semantic_hash()
        )
    finally:
        fv2.MAX_OPS = original
