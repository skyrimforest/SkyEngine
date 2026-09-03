from __future__ import annotations

from contextlib import redirect_stdout
import io

import pytest

from experiment.skycausal.causal_factorial.continuity_effect import (
    estimate_continuity_effect,
)
from experiment.skycausal.causal_factorial.dataset import (
    FactorialCausalDataset,
    FactorialCausalRecord,
)
from experiment.skycausal.causal_factorial.factorial_recipe import (
    analysis_factorial_configurations,
)
from experiment.skycausal.causal_factorial.formal_analysis import (
    analyze_formal_dataset,
)
from experiment.skycausal.causal_factorial.formal_integrity import (
    audit_formal_outcomes,
)
from experiment.skycausal.causal_factorial.formal_protocol import (
    FormalCausalProtocol,
)
from experiment.skycausal.causal_factorial.formal_provider import (
    FormalCausalStateProvider,
    formal_state_definitions,
)
from experiment.skycausal.causal_factorial.formal_tape_family import (
    AGV_TARGET_SCHEDULE,
    FORMAL_TAPE_GENERATOR_ID,
    PILOT_TAPE_GENERATOR_ID,
    TAPE_FAMILY_QUOTAS,
    state_formal_tapes,
)
from experiment.skycausal.causal_factorial.heterogeneity import (
    state_aware_oracle_analysis,
)
from experiment.skycausal.causal_factorial.interaction import (
    held_out_tape_interaction_utility,
)
from experiment.skycausal.causal_factorial.probe_gate import (
    few_tape_recovery,
    probe_cell_ablation,
)
from experiment.skycausal.causal_factorial.protocol import (
    FactorialProtocol,
    FactorialStateSpec,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


def _active_configuration():
    return next(
        configuration
        for configuration in analysis_factorial_configurations()
        if configuration.assigner_level == "nearest"
        and configuration.mapf_level == "liveness_guard"
    )


def _dummy_protocol(
    *,
    state_count: int = 24,
    tape_count: int = 20,
    no_failure_count: int = 24,
) -> FactorialProtocol:
    states = tuple(
        FactorialStateSpec(
            state_id=f"formal-state-{index:02d}",
            state_hash=f"state-hash-{index:02d}",
            runtime_hash=f"runtime-hash-{index:02d}",
            workload_id=f"formal-workload-{index:02d}",
            workload_family=f"workload-family-{index % 4}",
            map_topology_hash=f"map-hash-{index % 6}",
            source_split="formal_test",
            state_stratum=f"stratum-{index % 12}",
            failure_class=(
                "no_failure"
                if index < no_failure_count
                else "failure_recovery"
            ),
            source_policy="formal_generation",
            source_episode_id=f"phase5d-formal-{index:02d}",
            source_step=8,
            feature_vector={"index": float(index)},
        )
        for index in range(state_count)
    )
    tapes = tuple(
        (
            f"formal-tape-{index:02d}",
            ExogenousTape(strict_processing_times=True),
        )
        for index in range(tape_count)
    )
    return FactorialProtocol(
        run_kind="formal",
        states=states,
        tapes_by_state={state.state_id: tapes for state in states},
        configurations=analysis_factorial_configurations(),
    )


def _formal_records(
    *,
    state_count: int = 4,
    tape_count: int = 20,
) -> tuple[FactorialCausalRecord, ...]:
    configurations = analysis_factorial_configurations()
    patterns = (
        {
            ("nearest", "reservation_astar"): 100.0,
            ("nearest", "liveness_guard"): 98.0,
            ("hungarian", "reservation_astar"): 90.0,
            ("hungarian", "liveness_guard"): 80.0,
            ("urgency", "reservation_astar"): 96.0,
            ("urgency", "liveness_guard"): 94.0,
        },
        {
            ("nearest", "reservation_astar"): 80.0,
            ("nearest", "liveness_guard"): 84.0,
            ("hungarian", "reservation_astar"): 86.0,
            ("hungarian", "liveness_guard"): 92.0,
            ("urgency", "reservation_astar"): 78.0,
            ("urgency", "liveness_guard"): 74.0,
        },
        {
            ("nearest", "reservation_astar"): 95.0,
            ("nearest", "liveness_guard"): 87.0,
            ("hungarian", "reservation_astar"): 89.0,
            ("hungarian", "liveness_guard"): 86.0,
            ("urgency", "reservation_astar"): 92.0,
            ("urgency", "liveness_guard"): 93.0,
        },
        {
            ("nearest", "reservation_astar"): 88.0,
            ("nearest", "liveness_guard"): 91.0,
            ("hungarian", "reservation_astar"): 83.0,
            ("hungarian", "liveness_guard"): 89.0,
            ("urgency", "reservation_astar"): 85.0,
            ("urgency", "liveness_guard"): 82.0,
        },
    )
    records = []
    for state_index in range(state_count):
        costs = patterns[state_index % len(patterns)]
        for tape_index in range(tape_count):
            tape_shift = (tape_index % 5 - 2) * 0.25
            for configuration in configurations:
                cell = (
                    configuration.assigner_level,
                    configuration.mapf_level,
                )
                records.append(
                    FactorialCausalRecord(
                        state_id=f"formal-state-{state_index:02d}",
                        state_hash=f"state-hash-{state_index:02d}",
                        runtime_hash=f"runtime-{state_index:02d}",
                        workload_id=f"formal-workload-{state_index:02d}",
                        workload_family=f"family-{state_index % 2}",
                        map_topology_hash=f"map-{state_index % 3}",
                        source_split="formal_test",
                        state_stratum=f"stratum-{state_index}",
                        tape_id=f"formal-tape-{tape_index:02d}",
                        tape_hash=(
                            f"tape-hash-{state_index:02d}-{tape_index:02d}"
                        ),
                        recipe_id=configuration.recipe.recipe_id,
                        recipe_hash=configuration.recipe.recipe_hash,
                        fjsp_level=configuration.fjsp_level,
                        assigner_level=configuration.assigner_level,
                        mapf_level=configuration.mapf_level,
                        initialization_mode="uniform_cold",
                        terminal_makespan=costs[cell] + tape_shift,
                        transition_count=2,
                        simulated_steps=80 + tape_index,
                        fallback_count=0,
                        terminal_status="TERMINAL",
                        root_unchanged=True,
                        trajectory_hash=(
                            f"trajectory-{state_index}-{tape_index}-"
                            f"{configuration.recipe.recipe_id}"
                        ),
                        feature_vector={"state_index": float(state_index)},
                    )
                )
    return tuple(records)


def test_formal_provider_excludes_development_states():
    definitions = formal_state_definitions()
    assert len(definitions) == 24
    assert len({definition.state_id for definition in definitions}) == 24
    assert all(
        definition.identity()["source_phase"] == "phase5d_formal"
        for definition in definitions
    )
    assert all(
        not definition.episode_id.startswith("phase6-")
        for definition in definitions
    )
    assert len({item.workload.family for item in definitions}) == 4
    assert len({item.topology.family for item in definitions}) == 6


def test_formal_provider_materializes_post_recovery_without_active_failure():
    definition = next(
        item
        for item in formal_state_definitions()
        if item.state_stratum == "post_machine_recovery"
    )
    provider = FormalCausalStateProvider(
        catalog=SolverCatalog.from_runtime_factories(),
        active_recipe=_active_configuration().recipe,
        definitions=(definition,),
    )
    with redirect_stdout(io.StringIO()):
        state = provider.materialize_all()[0]
    branch = state.env_template.clone_from_snapshot(
        state.root.env_snapshot
    )
    assert state.state_spec.source_split == "formal_test"
    assert state.state_spec.failure_class == "failure_recovery"
    assert all(
        str(machine.status).upper() not in {"DOWN", "BROKEN"}
        for machine in branch.pogema_env.machines
    )


def test_formal_minimum_state_count():
    with pytest.raises(ValueError, match="formal requires"):
        _dummy_protocol(state_count=23)


def test_formal_minimum_tape_count():
    with pytest.raises(ValueError, match="formal requires"):
        _dummy_protocol(tape_count=19)


def test_formal_no_failure_ratio():
    with pytest.raises(ValueError, match="at least 50% no-failure"):
        _dummy_protocol(no_failure_count=11)


def test_formal_new_tape_family_has_frozen_quota():
    provider = FormalCausalStateProvider(
        catalog=SolverCatalog.from_runtime_factories(),
        active_recipe=_active_configuration().recipe,
        definitions=(formal_state_definitions()[0],),
    )
    with redirect_stdout(io.StringIO()):
        state = provider.materialize_all()[0]
    tapes, records = state_formal_tapes(state)
    counts = {}
    for record in records:
        counts[record.tape_family] = counts.get(record.tape_family, 0) + 1
    assert len(tapes) == 20
    assert counts == TAPE_FAMILY_QUOTAS
    assert any(tape.exception_events for _tape_id, tape in tapes)
    assert tuple(
        tape.exception_events[0]["agv_id"]
        for _tape_id, tape in tapes[12:16]
    ) == AGV_TARGET_SCHEDULE
    assert tuple(
        tape.exception_events[0]["agv_id"]
        for _tape_id, tape in tapes[16:20]
    ) == AGV_TARGET_SCHEDULE


def test_formal_complete_factorial_cells_and_same_tape_pairing():
    records = _formal_records()
    grouped = {}
    for record in records:
        key = record.state_id, record.tape_id
        grouped.setdefault(key, []).append(record)
    assert all(len(rows) == 6 for rows in grouped.values())
    assert all(
        len({row.tape_hash for row in rows}) == 1
        for rows in grouped.values()
    )


def test_formal_factor_and_tape_order_invariance():
    records = _formal_records(state_count=2, tape_count=4)
    first = FactorialCausalDataset.from_records(
        records,
        protocol_hash="formal-protocol",
    )
    second = FactorialCausalDataset.from_records(
        tuple(reversed(records)),
        protocol_hash="formal-protocol",
    )
    assert first.semantic_hash == second.semantic_hash
    assert first.to_dict() == second.to_dict()


def test_state_aware_advantage_is_state_level():
    result = state_aware_oracle_analysis(_formal_records())
    assert result.best_recipe_diversity >= 2
    assert result.mean_advantage > 0
    assert len(result.state_advantages) == 4


def test_interaction_generalization_reports_held_out_tapes():
    result = held_out_tape_interaction_utility(_formal_records())
    assert result.held_out_folds == 80
    assert result.interaction_mae < result.additive_mae
    assert (
        result.interaction_best_recovery
        >= result.additive_best_recovery
    )


def test_probe_recovery_uses_non_prefix_subsets():
    result = few_tape_recovery(
        _formal_records(),
        seed=51029,
        maximum_subsets=20,
    )
    rows = {row["tape_count"]: row for row in result["rows"]}
    assert rows[1]["subset_count"] == 20
    assert rows[2]["subset_count"] == 20
    assert result["subset_policy"]["prefix_only"] is False


def test_probe_cell_ablation_reports_branch_and_step_cost():
    result = probe_cell_ablation(
        _formal_records(),
        seed=51029,
        maximum_subsets=8,
    )
    assert {row["cell_count"] for row in result["rows"]} == {
        2,
        3,
        4,
        5,
        6,
    }
    assert all(
        row["branch_count"] == row["cell_count"] * row["tape_count"]
        for row in result["rows"]
    )
    assert all(
        row["mean_simulated_steps"]["mean"] > 0
        for row in result["rows"]
    )


def test_continuity_formal_uses_exact_warm_cold_pairs():
    configuration = _active_configuration()
    cold = next(
        record
        for record in _formal_records(state_count=1, tape_count=1)
        if record.recipe_id == configuration.recipe.recipe_id
    )
    warm = FactorialCausalRecord.from_dict(
        {
            **cold.to_dict(),
            "initialization_mode": "warm_keep",
            "terminal_makespan": cold.terminal_makespan - 3.0,
        }
    )
    result = estimate_continuity_effect(
        [cold, warm],
        state_id=cold.state_id,
        recipe_id=cold.recipe_id,
    )
    assert result.mean_effect == 3.0


def test_formal_fail_closed_on_incomplete_outcomes():
    protocol = _dummy_protocol()
    records = _formal_records(state_count=4, tape_count=20)
    dataset = FactorialCausalDataset.from_records(
        records[:-1],
        protocol_hash=protocol.fingerprint,
    )
    audit = audit_formal_outcomes(dataset, protocol=protocol)
    assert not audit.passed
    assert not audit.checks["minimum_2880_records"]


def test_formal_dataset_roundtrip():
    dataset = FactorialCausalDataset.from_records(
        _formal_records(state_count=2, tape_count=2),
        protocol_hash="formal-protocol",
        metadata={"run_kind": "formal"},
    )
    restored = FactorialCausalDataset.from_dict(dataset.to_dict())
    assert restored.semantic_hash == dataset.semantic_hash
    assert restored.to_dict() == dataset.to_dict()


def test_formal_analysis_routes_complete_synthetic_dataset():
    factorial_protocol = _dummy_protocol()
    state_manifest = {
        "schema_version": "skycausal.phase5d-formal-state-manifest.v1",
        "provider_hash": "synthetic-provider",
        "source_phase": "phase5d_formal",
        "state_count": 24,
        "states": [
            {
                "state_id": state.state_id,
                "source_phase": "phase5d_formal",
                "episode_id": state.source_episode_id,
                "workload_id": state.workload_id,
                "workload_family": state.workload_family,
                "workload_structure_hash": f"workload-{index % 4}",
                "topology_family": f"topology-{index % 6}",
                "map_topology_hash": state.map_topology_hash,
                "state_stratum": state.state_stratum,
                "failure_class": state.failure_class,
                "state_hash": state.state_hash,
                "feature_vector": state.feature_vector,
            }
            for index, state in enumerate(factorial_protocol.states)
        ],
    }
    state_manifest["manifest_hash"] = canonical_hash(state_manifest)
    family_by_index = (
        ["processing_variation"] * 8
        + ["transport_obstacle"] * 4
        + ["future_agv_recovery"] * 4
        + ["combined_transport_recovery"] * 4
    )
    tape_manifest = {
        "schema_version": "skycausal.phase5d-formal-tape-manifest.v1",
        "generator_id": FORMAL_TAPE_GENERATOR_ID,
        "generator_fingerprint": "synthetic-tape-generator",
        "pilot_generator_forbidden": PILOT_TAPE_GENERATOR_ID,
        "family_quotas_per_state": TAPE_FAMILY_QUOTAS,
        "records": [
            {
                "state_id": state.state_id,
                "tape_id": f"formal-tape-{tape_index:02d}",
                "tape_family": family_by_index[tape_index],
                "tape_hash": (
                    f"tape-hash-{state_index:02d}-{tape_index:02d}"
                ),
            }
            for state_index, state in enumerate(factorial_protocol.states)
            for tape_index in range(20)
        ],
    }
    tape_manifest["manifest_hash"] = canonical_hash(tape_manifest)
    protocol = FormalCausalProtocol(
        factorial_protocol=factorial_protocol,
        state_manifest=state_manifest,
        tape_manifest=tape_manifest,
        forbidden_development={},
        source_hashes={},
        bootstrap_samples=1000,
    )
    records = _formal_records(state_count=24, tape_count=20)
    dataset = FactorialCausalDataset.from_records(
        records,
        protocol_hash=protocol.fingerprint,
        metadata={"run_kind": "formal"},
    )
    active_recipe = _active_configuration().recipe.recipe_id
    warm_records = []
    continuity_states = {
        f"formal-state-{index:02d}" for index in range(12)
    }
    for record in records:
        if (
            record.state_id in continuity_states
            and record.recipe_id == active_recipe
        ):
            warm_records.append(
                FactorialCausalRecord.from_dict(
                    {
                        **record.to_dict(),
                        "initialization_mode": "warm_keep",
                        "terminal_makespan": (
                            record.terminal_makespan - 3.0
                        ),
                    }
                )
            )
    warm_dataset = FactorialCausalDataset.from_records(
        warm_records,
        protocol_hash=protocol.fingerprint,
        metadata={"run_kind": "formal", "dataset_kind": "warm"},
    )
    analyses = analyze_formal_dataset(
        dataset,
        warm_dataset=warm_dataset,
        protocol=protocol,
    )
    assert analyses["formal_analysis"]["record_count"] == 2880
    assert analyses["continuity_effects"]["state_count"] == 12
    assert analyses["formal_report"]["causal_uct_authorized"] is False
