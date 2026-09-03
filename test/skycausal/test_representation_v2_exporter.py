"""P1b StructuredStateExporter contract tests.

Covers the L3 validation layer from REPRESENTATION_V2_P1_DESIGN.md:
domain completeness, forbidden-domain firewall, determinism/idempotency,
permutation invariance, and t=0 availability semantics.
"""

import copy
import json

import numpy as np

from experiment.skycausal.representation_v2.exporter import (
    STRUCTURED_STATE_SCHEMA_VERSION,
    ExportBudget,
    export_root_observation,
)
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)

from test.skycausal.test_source_contract_propagation import (
    _agvs,
    _config,
    _job,
    _topology,
)


def _same(a, b):
    """Numpy-safe deep equality for snapshot comparison."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(
            _same(a[key], b[key]) for key in a
        )
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(
            _same(x, y) for x, y in zip(a, b)
        )
    if hasattr(a, "__dict__") and hasattr(b, "__dict__"):
        return _same(vars(a), vars(b))
    return a == b

EXPECTED_DOMAINS = (
    "global_context",
    "production_graph",
    "transport_graph",
    "agv_mapf",
    "mapf_interaction",
    "control_context",
    "temporal_context",
)

FORBIDDEN_KEY_SUBSTRINGS = (
    "random_state",
    "rng_state",
    "wall_time",
    "perf_counter",
    "exogenous",
    "tape",
)


def _make_env():
    config = _config(
        [
            _job(0, arrival=2, due=90, priority=3, name="Export Job 0"),
            _job(1, arrival=0, due=150, priority=1, name="Export Job 1"),
        ]
    )
    env = create_env_from_config(config)
    env.reset(seed=3)
    return env


def _recursive_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _recursive_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _recursive_keys(item)


def test_domains_and_schema_version():
    env = _make_env()
    observation = export_root_observation(env.export_snapshot())
    payload = observation.payload
    assert payload["schema_version"] == STRUCTURED_STATE_SCHEMA_VERSION
    for domain in EXPECTED_DOMAINS:
        assert domain in payload
    # canonical json is valid, sorted, finite
    encoded = observation.canonical_json()
    assert json.loads(encoded) == json.loads(encoded)
    assert encoded == json.dumps(
        json.loads(encoded), sort_keys=True, ensure_ascii=True,
        separators=(",", ":"),
    )


def test_firewall_excludes_rng_and_future():
    env = _make_env()
    snapshot = env.export_snapshot()
    # the source snapshot legitimately carries RNG state...
    assert "python_random_state" in snapshot
    assert "numpy_random_state" in snapshot
    assert "grid_rng_state" in snapshot["pogema_env"]["grid_state"]
    observation = export_root_observation(snapshot)
    # ...but the exported observation must not
    keys = list(_recursive_keys(observation.payload))
    for key in keys:
        for pattern in FORBIDDEN_KEY_SUBSTRINGS:
            assert pattern not in key.lower(), key


def test_deterministic_and_idempotent_and_side_effect_free():
    env = _make_env()
    snapshot = env.export_snapshot()
    snapshot_copy = copy.deepcopy(snapshot)
    first = export_root_observation(snapshot)
    second = export_root_observation(snapshot)
    assert first.semantic_hash() == second.semantic_hash()
    # export must not mutate the input snapshot
    assert _same(snapshot, snapshot_copy)


def test_permutation_invariance():
    env = _make_env()
    snapshot = env.export_snapshot()
    baseline = export_root_observation(snapshot)

    shuffled = copy.deepcopy(snapshot)
    pogema = shuffled["pogema_env"]
    pogema["jobs"] = list(reversed(pogema["jobs"]))
    pogema["machines"] = list(reversed(pogema["machines"]))
    for job in pogema["jobs"]:
        if getattr(job, "ops", None):
            job.ops = list(reversed(job.ops))
    variant = export_root_observation(shuffled)

    assert variant.semantic_hash() == baseline.semantic_hash()


def test_t0_runtime_domains_are_empty_containers():
    env = _make_env()
    observation = export_root_observation(env.export_snapshot())
    assert observation.payload["global_context"]["timestamp_sim"] == 0
    interaction = observation.payload["mapf_interaction"]
    # empty containers, not null and not synthesized data
    assert interaction["paths"] == {}
    assert interaction["assigned_goals"] == {}
    assert interaction["counters"] == {}
    availability = observation.availability()
    assert availability == {
        "mapf_interaction": False,
        "temporal_context": True,  # machine history projection exists
    }


def test_propagated_metadata_visible_in_export():
    env = _make_env()
    observation = export_root_observation(env.export_snapshot())
    jobs = observation.payload["production_graph"]["job_context"]
    assert [(job["release"], job["due"], job["priority"]) for job in jobs] == [
        (2.0, 90.0, 3),
        (0.0, 150.0, 1),
    ]
    for node in observation.payload["production_graph"]["operation_nodes"]:
        parent = jobs[node["identity"]["job_id"]]
        assert node["metadata"]["due"] == parent["due"]
        assert node["metadata"]["priority"] == parent["priority"]
    # edges are explicit and entity-level
    edges = observation.payload["production_graph"]["edges"]
    assert len(edges["precedence"]) == 2
    assert len(edges["compatibility"]) == 8  # 2 jobs x 2 ops x 2 options
    assert edges["assignment"] == []  # nothing assigned at t=0


def test_export_budget_enforced():
    env = _make_env()
    snapshot = env.export_snapshot()
    assert export_root_observation(snapshot) is not None
    tiny_budget = ExportBudget(max_bytes=8)
    try:
        export_root_observation(snapshot, budget=tiny_budget)
    except ValueError as error:
        assert "exceeds export budget" in str(error)
    else:
        raise AssertionError("budget violation was not rejected")
