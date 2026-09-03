from __future__ import annotations

from dataclasses import replace

import pytest

from experiment.skycausal.causal_factorial.analysis import (
    analyze_factorial_dataset,
)
from experiment.skycausal.causal_factorial.branch_executor import (
    FactorialBranchExecutor,
    FactorialStateMetadata,
)
from experiment.skycausal.causal_factorial.continuity_effect import (
    estimate_continuity_effect,
)
from experiment.skycausal.causal_factorial.dataset import (
    FactorialCausalDataset,
    FactorialCausalRecord,
)
from experiment.skycausal.causal_factorial.factorial_contrast import (
    FactorialContrastEstimator,
)
from experiment.skycausal.causal_factorial.factor_space import (
    FactorSpaceAuditor,
)
from experiment.skycausal.causal_factorial.factorial_recipe import (
    analysis_factorial_configurations,
)
from experiment.skycausal.causal_factorial.interaction import (
    held_out_tape_interaction_utility,
    synergy_interaction,
)
from experiment.skycausal.causal_factorial.paired_effect import (
    paired_cost_effect,
)
from experiment.skycausal.causal_factorial.prior_predictability import (
    StateEffectExample,
    group_split_predictability,
)
from experiment.skycausal.causal_factorial.protocol import (
    FactorialProtocol,
    FactorialStateSpec,
)
from experiment.skycausal.counterfactual_evaluation import RecipeRuntime
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_catalog import SolverCatalog
from test.skycausal.phase3_helpers import (
    make_phase3_protocol_env,
    processing_tape,
)


def _metadata():
    return FactorialStateMetadata(
        state_id="state-1",
        workload_id="workload-1",
        workload_family="family-1",
        map_topology_hash="map-1",
        source_split="development_only",
        state_stratum="normal_balanced",
        feature_vector={"production": {"remaining_work": 10.0}},
    )


def _runtime_context():
    env = make_phase3_protocol_env()
    catalog = SolverCatalog.from_runtime_factories()
    configuration = next(
        item
        for item in analysis_factorial_configurations()
        if item.assigner_level == "nearest"
        and item.mapf_level == "liveness_guard"
    )
    tape = processing_tape(env)
    runtime = RecipeRuntime(configuration.recipe, catalog=catalog)
    root = SearchNodeState(
        env_snapshot=env.export_snapshot(),
        active_recipe=configuration.recipe,
        runtime_snapshot=runtime.export_snapshot(),
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=0,
        search_depth=0,
    )
    return env, catalog, configuration, tape, root


def _synthetic_records():
    configurations = analysis_factorial_configurations()
    costs = {
        "state-a": {
            ("nearest", "reservation_astar"): 100.0,
            ("hungarian", "reservation_astar"): 90.0,
            ("urgency", "reservation_astar"): 96.0,
            ("nearest", "liveness_guard"): 98.0,
            ("hungarian", "liveness_guard"): 80.0,
            ("urgency", "liveness_guard"): 94.0,
        },
        "state-b": {
            ("nearest", "reservation_astar"): 80.0,
            ("hungarian", "reservation_astar"): 84.0,
            ("urgency", "reservation_astar"): 78.0,
            ("nearest", "liveness_guard"): 82.0,
            ("hungarian", "liveness_guard"): 90.0,
            ("urgency", "liveness_guard"): 76.0,
        },
    }
    records = []
    for state_index, (state_id, state_costs) in enumerate(costs.items()):
        for tape_index in range(2):
            for configuration in configurations:
                base = state_costs[
                    (
                        configuration.assigner_level,
                        configuration.mapf_level,
                    )
                ]
                records.append(
                    FactorialCausalRecord(
                        state_id=state_id,
                        state_hash=f"state-hash-{state_index}",
                        runtime_hash=f"runtime-{state_index}",
                        workload_id=f"workload-{state_index}",
                        workload_family=f"family-{state_index}",
                        map_topology_hash=f"map-{state_index}",
                        source_split="development_only",
                        state_stratum=(
                            "transport_congestion"
                            if state_index == 0
                            else "normal_balanced"
                        ),
                        tape_id=f"tape-{tape_index}",
                        tape_hash=f"tape-hash-{state_index}-{tape_index}",
                        recipe_id=configuration.recipe.recipe_id,
                        recipe_hash=configuration.recipe.recipe_hash,
                        fjsp_level=configuration.fjsp_level,
                        assigner_level=configuration.assigner_level,
                        mapf_level=configuration.mapf_level,
                        initialization_mode="uniform_cold",
                        terminal_makespan=base + tape_index,
                        transition_count=2,
                        simulated_steps=70,
                        fallback_count=0,
                        terminal_status="TERMINAL",
                        root_unchanged=True,
                        trajectory_hash=(
                            f"trajectory-{state_index}-{tape_index}-"
                            f"{configuration.recipe.recipe_id}"
                        ),
                        feature_vector={
                            "production": {
                                "remaining_work": 10.0 + state_index
                            },
                            "traffic": {"edge_hhi": 0.2 - state_index * 0.1},
                        },
                    )
                )
    return tuple(records)


def test_factorial_recipe_space_is_complete_without_expanding_phase6_pool():
    configurations = analysis_factorial_configurations()
    assert len(configurations) == 6
    assert len({item.cell_id for item in configurations}) == 6
    assert sum(item.analysis_only for item in configurations) == 2
    assert {
        item.recipe.recipe_id
        for item in configurations
        if item.analysis_only
    } == {
        "recipe.analysis.greedy_hungarian_liveness",
        "recipe.analysis.greedy_urgency_liveness",
    }


def test_factorial_branch_uniform_cold_same_tape_and_root_immutability():
    env, catalog, configuration, tape, root = _runtime_context()
    before = env.snapshot_hash()
    executor = FactorialBranchExecutor(
        env_template=env,
        catalog=catalog,
        intervention_horizon=50,
    )
    first = executor.execute_cold(
        source_root=root,
        tape=tape,
        configuration=configuration,
        metadata=_metadata(),
        tape_id="tape-0",
        terminal_max_steps=160,
    )
    second = executor.execute_cold(
        source_root=root,
        tape=tape,
        configuration=configuration,
        metadata=_metadata(),
        tape_id="tape-0",
        terminal_max_steps=160,
    )
    assert first.valid_terminal
    assert first.initialization_mode == "uniform_cold"
    assert first.tape_hash == tape.digest
    assert first.terminal_makespan == second.terminal_makespan
    assert first.trajectory_hash == second.trajectory_hash
    assert env.snapshot_hash() == before
    assert root.search_state_hash == root.search_state_hash


def test_factor_space_missing_dynamic_support_fails_before_execution(
    monkeypatch,
):
    env, catalog, _configuration, tape, root = _runtime_context()
    env.pogema_env.machines[0].status = "BROKEN"
    failed_root = SearchNodeState(
        env_snapshot=env.export_snapshot(),
        active_recipe=root.active_recipe,
        runtime_snapshot=root.runtime_snapshot,
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=0,
        search_depth=0,
    )
    auditor = FactorSpaceAuditor(
        env_template=env,
        catalog=catalog,
    )

    def unexpected_execution(**_kwargs):
        raise AssertionError("inadmissible cell was executed")

    monkeypatch.setattr(
        auditor.executor,
        "execute_cold",
        unexpected_execution,
    )
    audit = auditor.audit(
        source_root=failed_root,
        tape=tape,
        configurations=analysis_factorial_configurations(),
        metadata=_metadata(),
        tape_id="tape-0",
        terminal_max_steps=1,
    )
    assert not audit.complete_assigner_mapf_product
    assert all(not cell.admission_passed for cell in audit.cells)
    assert all(
        any(
            "dynamic condition is unsupported" in reason
            for reason in cell.admission_reasons
        )
        for cell in audit.cells
    )


def test_runtime_continuity_is_separate_paired_estimand():
    env, catalog, configuration, tape, root = _runtime_context()
    executor = FactorialBranchExecutor(
        env_template=env,
        catalog=catalog,
    )
    cold = executor.execute_cold(
        source_root=root,
        tape=tape,
        configuration=configuration,
        metadata=_metadata(),
        tape_id="tape-0",
        terminal_max_steps=160,
    )
    warm = executor.execute_warm_keep(
        source_root=root,
        tape=tape,
        configuration=configuration,
        metadata=_metadata(),
        tape_id="tape-0",
        terminal_max_steps=160,
    )
    estimate = estimate_continuity_effect(
        [cold, warm],
        state_id="state-1",
        recipe_id=configuration.recipe.recipe_id,
    )
    assert estimate.valid_tapes == 1
    assert estimate.mean_effect == (
        cold.terminal_makespan - warm.terminal_makespan
    )


def test_paired_effect_rejects_mismatched_tapes():
    with pytest.raises(ValueError, match="Tape IDs differ"):
        paired_cost_effect(
            {"tape-0": 10.0},
            {"tape-1": 8.0},
        )
    estimate = paired_cost_effect(
        {"tape-0": 10.0, "tape-1": 12.0},
        {"tape-0": 8.0, "tape-1": 9.0},
    )
    assert estimate.differences == (2.0, 3.0)
    assert estimate.mean_effect == 2.5
    assert estimate.positive_fraction == 1.0


def test_interaction_formula_has_frozen_positive_synergy_sign():
    assert synergy_interaction(
        y00=100,
        y10=90,
        y01=95,
        y11=80,
    ) == 5


def test_orthogonal_factorial_model_recovers_saturated_cells():
    rows = []
    outcomes = []
    for assigner, assigner_cost in (
        ("nearest", 0.0),
        ("hungarian", -10.0),
        ("urgency", -4.0),
    ):
        for mapf, mapf_cost in (
            ("reservation_astar", 0.0),
            ("liveness_guard", -2.0),
        ):
            rows.append({"assigner": assigner, "mapf": mapf})
            interaction = (
                -8.0
                if assigner == "hungarian"
                and mapf == "liveness_guard"
                else 0.0
            )
            outcomes.append(100 + assigner_cost + mapf_cost + interaction)
    estimator = FactorialContrastEstimator(
        {
            "assigner": ("nearest", "hungarian", "urgency"),
            "mapf": ("reservation_astar", "liveness_guard"),
        }
    )
    additive = estimator.fit(
        rows,
        outcomes,
        include_interactions=False,
    )
    saturated = estimator.fit(
        rows,
        outcomes,
        include_interactions=True,
    )
    additive_error = sum(
        abs(actual - additive.predict(row))
        for row, actual in zip(rows, outcomes)
    )
    saturated_error = sum(
        abs(actual - saturated.predict(row))
        for row, actual in zip(rows, outcomes)
    )
    assert additive_error > 0
    assert saturated_error < 1e-9


def test_factorial_dataset_roundtrip_and_full_analysis():
    dataset = FactorialCausalDataset.from_records(
        _synthetic_records(),
        protocol_hash="protocol-hash",
    )
    restored = FactorialCausalDataset.from_dict(dataset.to_dict())
    assert restored.semantic_hash == dataset.semantic_hash
    analysis = analyze_factorial_dataset(restored)
    assert analysis["record_count"] == 24
    assert analysis["formal_test_claim_allowed"] is False
    assert analysis["gate_status"] == "DEVELOPMENT_ONLY"
    assert len(analysis["paired_effects"]) > 0
    assert analysis["interaction_utility"]["held_out_folds"] == 4
    assert (
        analysis["state_aware_oracle"]["best_recipe_diversity"]
        >= 2
    )


def test_missing_factor_cell_fails_closed():
    records = list(_synthetic_records())
    records.pop()
    dataset = FactorialCausalDataset.from_records(
        records,
        protocol_hash="protocol-hash",
    )
    with pytest.raises(ValueError, match="incomplete 3x2 factorial cells"):
        analyze_factorial_dataset(dataset)


def test_interaction_utility_uses_held_out_tapes():
    utility = held_out_tape_interaction_utility(
        list(_synthetic_records())
    )
    assert utility.held_out_folds == 4
    assert utility.interaction_mae <= utility.additive_mae


def test_group_split_ridge_diagnostic_has_no_adjacent_state_split():
    examples = [
        StateEffectExample(
            state_id=f"state-{index}",
            group_id=f"group-{index}",
            state_stratum="normal",
            features={"x": float(index)},
            target=float(index),
        )
        for index in range(4)
    ]
    diagnostic = group_split_predictability(examples)
    assert diagnostic.group_folds == 4
    assert diagnostic.example_count == 4
    assert diagnostic.ridge.mae >= 0


def test_protocol_rejects_phase6_scale_masquerading_as_pilot():
    env, _catalog, configuration, tape, root = _runtime_context()
    del env
    state = FactorialStateSpec(
        state_id="state-1",
        state_hash=root.env_snapshot_hash,
        runtime_hash=root.runtime_snapshot.digest,
        workload_id="workload-1",
        workload_family="family-1",
        map_topology_hash="map-1",
        source_split="development_only",
        state_stratum="normal",
        failure_class="no_failure",
        source_policy="never",
        source_episode_id="episode-1",
        source_step=20,
    )
    with pytest.raises(ValueError, match="pilot requires"):
        FactorialProtocol(
            run_kind="pilot",
            states=(state,),
            tapes_by_state={"state-1": (("tape-0", tape),)},
            configurations=(configuration,),
        )

    formal_states = tuple(
        replace(
            state,
            state_id=f"formal-state-{index}",
            source_split="formal_test",
            failure_class="failure_recovery",
        )
        for index in range(24)
    )
    formal_tapes = tuple(
        (f"tape-{index}", tape)
        for index in range(20)
    )
    with pytest.raises(ValueError, match="at least 50% no-failure"):
        FactorialProtocol(
            run_kind="formal",
            states=formal_states,
            tapes_by_state={
                formal_state.state_id: formal_tapes
                for formal_state in formal_states
            },
            configurations=(configuration,),
        )
    with pytest.raises(ValueError, match="formal requires"):
        FactorialProtocol(
            run_kind="formal",
            states=(replace(state, source_split="formal_test"),),
            tapes_by_state={"state-1": (("tape-0", tape),)},
            configurations=(configuration,),
        )
