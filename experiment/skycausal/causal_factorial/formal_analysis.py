"""Formal held-out generalization analysis and scientific gate routing."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import math
from typing import Any, Mapping, Sequence

import numpy as np

from experiment.skycausal.causal_factorial.analysis import (
    _effect_values,
    analyze_factorial_dataset,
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
from experiment.skycausal.causal_factorial.factorial_recipe import (
    ASSIGNER_LEVELS,
    MAPF_LEVELS,
)
from experiment.skycausal.causal_factorial.formal_protocol import (
    FormalCausalProtocol,
)
from experiment.skycausal.causal_factorial.heterogeneity import (
    state_aware_oracle_analysis,
)
from experiment.skycausal.causal_factorial.interaction import (
    held_out_tape_interaction_utility,
)
from experiment.skycausal.causal_factorial.prior_predictability import (
    StateEffectExample,
    group_split_predictability,
)
from experiment.skycausal.causal_factorial.probe_gate import (
    few_tape_recovery,
    probe_cell_ablation,
    probe_gate_verdict,
)
from experiment.skycausal.solver_recipe import canonical_hash


FORMAL_ANALYSIS_SCHEMA_VERSION = "skycausal.phase5d-formal-analysis.v1"


def _state_metadata(
    state_manifest: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    return {
        str(state["state_id"]): dict(state)
        for state in state_manifest.get("states") or ()
    }


def _tape_families(
    tape_manifest: Mapping[str, Any],
) -> dict[tuple[str, str], str]:
    return {
        (str(record["state_id"]), str(record["tape_id"])): str(
            record["tape_family"]
        )
        for record in tape_manifest.get("records") or ()
    }


def _state_tape_cells(
    records: Sequence[FactorialCausalRecord],
) -> dict[tuple[str, str], dict[tuple[str, str], float]]:
    grouped: dict[
        tuple[str, str],
        dict[tuple[str, str], float],
    ] = defaultdict(dict)
    for record in records:
        if not record.valid_terminal or record.terminal_makespan is None:
            raise ValueError("formal analysis requires terminal outcomes")
        grouped[(record.state_id, record.tape_id)][
            (record.assigner_level, record.mapf_level)
        ] = float(record.terminal_makespan)
    for key, cells in grouped.items():
        if len(cells) != 6:
            raise ValueError(f"incomplete factorial vector: {key}")
    return dict(grouped)


def _effect_observations(
    records: Sequence[FactorialCausalRecord],
) -> dict[tuple[str, str, str], float]:
    result = {}
    for (state_id, tape_id), cells in sorted(
        _state_tape_cells(records).items()
    ):
        for effect_name, value in _effect_values(cells).items():
            result[(state_id, tape_id, effect_name)] = float(value)
    return result


def _distribution(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    if len(array) == 0:
        raise ValueError("distribution summary requires values")
    positive = int(np.sum(array > 1e-9))
    negative = int(np.sum(array < -1e-9))
    zero = len(array) - positive - negative
    return {
        "count": len(array),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "std": float(np.std(array)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "positive_count": positive,
        "negative_count": negative,
        "zero_count": zero,
        "positive_fraction": positive / len(array),
        "negative_fraction": negative / len(array),
        "zero_fraction": zero / len(array),
    }


def _tape_family_effects(
    records: Sequence[FactorialCausalRecord],
    *,
    tape_manifest: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, float]]]:
    family_by_tape = _tape_families(tape_manifest)
    observations = _effect_observations(records)
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for (state_id, tape_id, effect_name), value in observations.items():
        family = family_by_tape[(state_id, tape_id)]
        grouped[(state_id, effect_name, family)].append(value)
    state_effect_family_means = {
        key: float(np.mean(values)) for key, values in grouped.items()
    }
    state_records: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    global_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (state_id, effect_name, family), value in sorted(
        state_effect_family_means.items()
    ):
        state_records[(state_id, effect_name)][family] = value
        global_groups[(effect_name, family)].append(value)
    payload = {
        "schema_version": "skycausal.phase5d-formal-tape-effects.v1",
        "statistical_unit": "state",
        "state_effect_family_means": [
            {
                "state_id": state_id,
                "effect_name": effect_name,
                "tape_family_means": dict(sorted(families.items())),
            }
            for (state_id, effect_name), families in sorted(
                state_records.items()
            )
        ],
        "global_effect_family_distributions": [
            {
                "effect_name": effect_name,
                "tape_family": family,
                **_distribution(values),
            }
            for (effect_name, family), values in sorted(
                global_groups.items()
            )
        ],
    }
    payload["analysis_hash"] = canonical_hash(payload)
    return payload, dict(state_records)


def _winner_entropy(counts: Mapping[str, int]) -> tuple[float, float]:
    total = sum(counts.values())
    probabilities = [
        value / total for value in counts.values() if value > 0
    ]
    entropy = -sum(value * math.log(value) for value in probabilities)
    normalized = (
        entropy / math.log(len(counts)) if len(counts) > 1 else 0.0
    )
    return float(entropy), float(normalized)


def _hierarchical_oracle_bootstrap(
    records: Sequence[FactorialCausalRecord],
    *,
    global_recipe: str,
    state_recipes: Mapping[str, str],
    samples: int,
    seed: int,
) -> dict[str, float]:
    differences: dict[str, list[float]] = defaultdict(list)
    by_key = {
        (record.state_id, record.tape_id, record.recipe_id): float(
            record.terminal_makespan
        )
        for record in records
        if record.valid_terminal and record.terminal_makespan is not None
    }
    tape_ids_by_state: dict[str, set[str]] = defaultdict(set)
    for state_id, tape_id, _recipe_id in by_key:
        tape_ids_by_state[state_id].add(tape_id)
    for state_id, tape_ids in tape_ids_by_state.items():
        best = state_recipes[state_id]
        differences[state_id] = [
            by_key[(state_id, tape_id, global_recipe)]
            - by_key[(state_id, tape_id, best)]
            for tape_id in sorted(tape_ids)
        ]
    state_ids = sorted(differences)
    rng = np.random.default_rng(int(seed))
    estimates = []
    for _ in range(int(samples)):
        selected_states = rng.integers(0, len(state_ids), len(state_ids))
        state_means = []
        for state_index in selected_states:
            values = np.asarray(
                differences[state_ids[int(state_index)]],
                dtype=float,
            )
            selected_tapes = rng.integers(0, len(values), len(values))
            state_means.append(float(np.mean(values[selected_tapes])))
        estimates.append(float(np.mean(state_means)))
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {
        "bootstrap_samples": int(samples),
        "bootstrap_seed": int(seed),
        "low": float(low),
        "high": float(high),
    }


def _state_aware_analysis(
    records: Sequence[FactorialCausalRecord],
    *,
    protocol: FormalCausalProtocol,
) -> dict[str, Any]:
    oracle = state_aware_oracle_analysis(
        records,
        bootstrap_samples=protocol.bootstrap_samples,
        bootstrap_seed=protocol.bootstrap_seed,
    )
    counts = oracle.best_recipe_counts
    entropy, normalized_entropy = _winner_entropy(counts)
    practical = {
        state_id: advantage
        for state_id, advantage in oracle.state_advantages.items()
        if advantage >= protocol.practical_advantage_threshold
    }
    hierarchical = _hierarchical_oracle_bootstrap(
        records,
        global_recipe=oracle.global_best_recipe,
        state_recipes=oracle.state_best_recipes,
        samples=protocol.bootstrap_samples,
        seed=protocol.bootstrap_seed + 1,
    )
    payload = {
        **oracle.to_dict(),
        "winner_entropy": entropy,
        "winner_entropy_normalized": normalized_entropy,
        "global_best_share": (
            counts.get(oracle.global_best_recipe, 0)
            / len(oracle.state_best_recipes)
        ),
        "practical_threshold": protocol.practical_advantage_threshold,
        "practically_nonzero_states": dict(sorted(practical.items())),
        "practically_nonzero_fraction": (
            len(practical) / len(oracle.state_advantages)
        ),
        "hierarchical_bootstrap": hierarchical,
    }
    payload["analysis_hash"] = canonical_hash(payload)
    return payload


def _factor_row(record: FactorialCausalRecord) -> dict[str, str]:
    return {
        "assigner": record.assigner_level,
        "mapf": record.mapf_level,
    }


def _top_two(costs: Mapping[str, float]) -> set[str]:
    return set(
        sorted(costs, key=lambda key: (float(costs[key]), key))[:2]
    )


def _interaction_top2_recovery(
    records: Sequence[FactorialCausalRecord],
) -> dict[str, float]:
    by_state: dict[str, list[FactorialCausalRecord]] = defaultdict(list)
    for record in records:
        by_state[record.state_id].append(record)
    estimator = FactorialContrastEstimator(
        {
            "assigner": ASSIGNER_LEVELS,
            "mapf": MAPF_LEVELS,
        }
    )
    additive = []
    interaction = []
    for state_records in by_state.values():
        tape_ids = sorted({record.tape_id for record in state_records})
        for held_out in tape_ids:
            training = [
                record
                for record in state_records
                if record.tape_id != held_out
            ]
            testing = [
                record
                for record in state_records
                if record.tape_id == held_out
            ]
            rows = [_factor_row(record) for record in training]
            outcomes = [
                float(record.terminal_makespan) for record in training
            ]
            additive_model = estimator.fit(
                rows,
                outcomes,
                include_interactions=False,
            )
            interaction_model = estimator.fit(
                rows,
                outcomes,
                include_interactions=True,
            )
            actual = {
                record.recipe_id: float(record.terminal_makespan)
                for record in testing
            }
            additive_prediction = {
                record.recipe_id: additive_model.predict(
                    _factor_row(record)
                )
                for record in testing
            }
            interaction_prediction = {
                record.recipe_id: interaction_model.predict(
                    _factor_row(record)
                )
                for record in testing
            }
            actual_top = _top_two(actual)
            additive.append(
                len(actual_top & _top_two(additive_prediction)) / 2.0
            )
            interaction.append(
                len(actual_top & _top_two(interaction_prediction)) / 2.0
            )
    return {
        "additive_top2_recovery": float(np.mean(additive)),
        "interaction_top2_recovery": float(np.mean(interaction)),
    }


def _interaction_analysis(
    records: Sequence[FactorialCausalRecord],
) -> dict[str, Any]:
    aggregate = held_out_tape_interaction_utility(records).to_dict()
    by_state: dict[str, list[FactorialCausalRecord]] = defaultdict(list)
    for record in records:
        by_state[record.state_id].append(record)
    state_metrics = {
        state_id: held_out_tape_interaction_utility(state_records).to_dict()
        for state_id, state_records in sorted(by_state.items())
    }
    wins = {
        state_id: (
            row["interaction_mae"] < row["additive_mae"]
            and row["interaction_best_recovery"]
            > row["additive_best_recovery"]
        )
        for state_id, row in state_metrics.items()
    }
    payload = {
        **aggregate,
        **_interaction_top2_recovery(records),
        "state_metrics": state_metrics,
        "state_win_count": sum(wins.values()),
        "state_win_fraction": sum(wins.values()) / len(wins),
        "state_wins": dict(sorted(wins.items())),
    }
    payload["analysis_hash"] = canonical_hash(payload)
    return payload


def _sign_grouping(
    effects: Sequence[Mapping[str, Any]],
    *,
    state_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    metadata = _state_metadata(state_manifest)
    dimensions = {
        "workload_family": "workload_family",
        "topology_family": "topology_family",
        "state_stratum": "state_stratum",
    }
    result = {}
    for output_name, field in dimensions.items():
        grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
        for effect in effects:
            grouped[
                (
                    str(effect["effect_name"]),
                    str(metadata[str(effect["state_id"])][field]),
                )
            ].append(float(effect["mean_effect"]))
        result[output_name] = [
            {
                "effect_name": effect_name,
                "group": group,
                **_distribution(values),
            }
            for (effect_name, group), values in sorted(grouped.items())
        ]
    return result


def _group_predictability(
    effects: Sequence[Mapping[str, Any]],
    *,
    state_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    metadata = _state_metadata(state_manifest)
    by_effect = defaultdict(list)
    for effect in effects:
        by_effect[str(effect["effect_name"])].append(effect)
    result = {}
    for split_name, group_field in (
        ("leave_one_workload_family_out", "workload_family"),
        ("leave_one_topology_family_out", "topology_family"),
    ):
        split = {}
        for effect_name, rows in sorted(by_effect.items()):
            examples = [
                StateEffectExample(
                    state_id=str(row["state_id"]),
                    group_id=str(
                        metadata[str(row["state_id"])][group_field]
                    ),
                    state_stratum=str(
                        metadata[str(row["state_id"])]["state_stratum"]
                    ),
                    features=metadata[str(row["state_id"])][
                        "feature_vector"
                    ],
                    target=float(row["mean_effect"]),
                )
                for row in rows
            ]
            split[effect_name] = group_split_predictability(
                examples
            ).to_dict()
        result[split_name] = split
    return result


def _continuity_analysis(
    cold_records: Sequence[FactorialCausalRecord],
    warm_dataset: FactorialCausalDataset,
    *,
    tape_manifest: Mapping[str, Any],
    component_effects: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    family_by_tape = _tape_families(tape_manifest)
    cold_index = {
        (record.state_id, record.tape_id, record.recipe_id): record
        for record in cold_records
    }
    by_state: dict[str, list[FactorialCausalRecord]] = defaultdict(list)
    family_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for warm in warm_dataset.records:
        cold = cold_index.get(
            (warm.state_id, warm.tape_id, warm.recipe_id)
        )
        if cold is None:
            raise ValueError("missing cold continuity pair")
        by_state[warm.state_id].extend((cold, warm))
        family = family_by_tape[(warm.state_id, warm.tape_id)]
        family_values[(warm.state_id, family)].append(
            float(cold.terminal_makespan)
            - float(warm.terminal_makespan)
        )
    state_rows = []
    for state_id, records in sorted(by_state.items()):
        recipe_ids = {record.recipe_id for record in records}
        if len(recipe_ids) != 1:
            raise ValueError("continuity state contains multiple recipes")
        recipe_id = next(iter(recipe_ids))
        estimate = estimate_continuity_effect(
            records,
            state_id=state_id,
            recipe_id=recipe_id,
        )
        state_rows.append(
            {
                "state_id": state_id,
                "recipe_id": recipe_id,
                **estimate.to_dict(),
                "tape_family_means": {
                    family: float(np.mean(values))
                    for (candidate_state, family), values in sorted(
                        family_values.items()
                    )
                    if candidate_state == state_id
                },
            }
        )
    state_means = [float(row["mean_effect"]) for row in state_rows]
    component_magnitudes = [
        abs(float(effect["mean_effect"]))
        for effect in component_effects
        if str(effect["effect_type"]) in {"main", "interaction"}
    ]
    non_negligible = [
        value for value in state_means if abs(value) >= 2.0
    ]
    if non_negligible:
        relevance = "MUST_MODEL_CONTINUITY"
    else:
        relevance = "CONTINUITY_NEGLIGIBLE"
    payload = {
        "schema_version": "skycausal.phase5d-formal-continuity.v1",
        "state_count": len(state_rows),
        "state_effects": state_rows,
        "distribution": _distribution(state_means),
        "sign_reversal": (
            any(value > 1e-9 for value in state_means)
            and any(value < -1e-9 for value in state_means)
        ),
        "non_negligible_threshold": 2.0,
        "non_negligible_fraction": len(non_negligible) / len(state_means),
        "mean_absolute_continuity_effect": float(
            np.mean(np.abs(state_means))
        ),
        "mean_absolute_component_effect": float(
            np.mean(component_magnitudes)
        ),
        "operational_prior_recommendation": relevance,
    }
    payload["analysis_hash"] = canonical_hash(payload)
    return payload


def _formal_gates(
    *,
    state_aware: Mapping[str, Any],
    interaction: Mapping[str, Any],
    probe: Mapping[str, Any],
    continuity: Mapping[str, Any],
) -> dict[str, Any]:
    gate_a = (
        float(state_aware["mean_advantage"]) > 0
        and float(state_aware["bootstrap_low"]) > 0
        and int(state_aware["best_recipe_diversity"]) >= 2
        and float(state_aware["practically_nonzero_fraction"]) >= 0.20
    )
    gate_b = (
        float(interaction["interaction_mae"])
        < float(interaction["additive_mae"])
        and float(interaction["interaction_best_recovery"])
        > float(interaction["additive_best_recovery"])
        and float(interaction["state_win_fraction"]) >= 0.60
    )
    gate_c = probe["status"] in {
        "2_PROBE_CANDIDATE",
        "4_PROBE_CANDIDATE",
    } and probe.get("minimum_usable_probe") is not None
    gate_d = continuity["operational_prior_recommendation"] in {
        "MUST_MODEL_CONTINUITY",
        "CONTINUITY_NEGLIGIBLE",
    }
    if gate_a and gate_b and gate_c:
        verdict = (
            "2_PROBE_CAUSAL_PRIOR_GO"
            if probe["status"] == "2_PROBE_CANDIDATE"
            else "4_PROBE_CAUSAL_PRIOR_GO"
        )
    elif gate_a and not gate_b and gate_c:
        verdict = "MAIN_EFFECT_ONLY_GO"
    else:
        verdict = "CAUSAL_SEARCH_PRIOR_NO_GO"
    return {
        "gate_a_state_aware": "PASS" if gate_a else "FAIL",
        "gate_b_interaction": "PASS" if gate_b else "FAIL",
        "gate_c_probe": "PASS" if gate_c else "FAIL",
        "gate_d_operational_relevance": "PASS" if gate_d else "FAIL",
        "scientific_verdict": verdict,
        "causal_uct_authorized": False,
        "next_phase_requires_separate_approval": verdict
        != "CAUSAL_SEARCH_PRIOR_NO_GO",
    }


def analyze_formal_dataset(
    dataset: FactorialCausalDataset,
    *,
    warm_dataset: FactorialCausalDataset,
    protocol: FormalCausalProtocol,
) -> dict[str, dict[str, Any]]:
    if dataset.protocol_hash != protocol.fingerprint:
        raise ValueError("formal dataset/protocol fingerprint mismatch")
    if warm_dataset.protocol_hash != protocol.fingerprint:
        raise ValueError("warm dataset/protocol fingerprint mismatch")
    base = analyze_factorial_dataset(dataset)
    if base.get("gate_status") != "FORMAL_READY_FOR_GATE_EVALUATION":
        raise ValueError("base factorial analysis is not formal-ready")
    tape_effects, family_means = _tape_family_effects(
        dataset.records,
        tape_manifest=protocol.tape_manifest,
    )
    paired_effects = []
    for effect in base["paired_effects"]:
        enriched = deepcopy(effect)
        enriched["tape_family_stratified_mean"] = dict(
            sorted(
                family_means[
                    (str(effect["state_id"]), str(effect["effect_name"]))
                ].items()
            )
        )
        paired_effects.append(enriched)
    state_aware = _state_aware_analysis(
        dataset.records,
        protocol=protocol,
    )
    interaction = _interaction_analysis(dataset.records)
    few_tape = few_tape_recovery(
        dataset.records,
        seed=protocol.bootstrap_seed,
    )
    cell_ablation = probe_cell_ablation(
        dataset.records,
        seed=protocol.bootstrap_seed,
    )
    probe_verdict = probe_gate_verdict(few_tape, cell_ablation)
    continuity = _continuity_analysis(
        dataset.records,
        warm_dataset,
        tape_manifest=protocol.tape_manifest,
        component_effects=paired_effects,
    )
    offline = {
        "schema_version": "skycausal.phase5d-formal-offline-prior.v1",
        "effect_predictability": _group_predictability(
            paired_effects,
            state_manifest=protocol.state_manifest,
        ),
        "development_status": "OFFLINE_PRIOR_CLOSED",
    }
    offline["analysis_hash"] = canonical_hash(offline)
    sign_groups = _sign_grouping(
        paired_effects,
        state_manifest=protocol.state_manifest,
    )
    gates = _formal_gates(
        state_aware=state_aware,
        interaction=interaction,
        probe=probe_verdict,
        continuity=continuity,
    )
    formal_analysis = {
        "schema_version": FORMAL_ANALYSIS_SCHEMA_VERSION,
        "formal_protocol_fingerprint": protocol.fingerprint,
        "dataset_semantic_hash": dataset.semantic_hash,
        "warm_dataset_semantic_hash": warm_dataset.semantic_hash,
        "record_count": len(dataset.records),
        "statistical_unit": "state",
        "base_analysis_hash": base["analysis_hash"],
        "state_aware_advantage_hash": state_aware["analysis_hash"],
        "interaction_utility_hash": interaction["analysis_hash"],
        "tape_family_effect_hash": tape_effects["analysis_hash"],
        "few_tape_hash": few_tape["analysis_hash"],
        "probe_cell_hash": cell_ablation["analysis_hash"],
        "continuity_hash": continuity["analysis_hash"],
        "offline_predictability_hash": offline["analysis_hash"],
        "sign_grouping": sign_groups,
        "gates": gates,
        "stop_boundary": [
            "do_not_implement_causal_uct",
            "do_not_modify_mcts",
            "do_not_start_phase7",
        ],
    }
    formal_analysis["analysis_hash"] = canonical_hash(formal_analysis)
    report = {
        "schema_version": "skycausal.phase5d-formal-report.v1",
        "formal_protocol_fingerprint": protocol.fingerprint,
        "dataset_semantic_hash": dataset.semantic_hash,
        "formal_analysis_hash": formal_analysis["analysis_hash"],
        "global_best_recipe": state_aware["global_best_recipe"],
        "best_recipe_diversity": state_aware[
            "best_recipe_diversity"
        ],
        "state_aware_mean_advantage": state_aware["mean_advantage"],
        "state_aware_ci": [
            state_aware["bootstrap_low"],
            state_aware["bootstrap_high"],
        ],
        "interaction_mae_improvement": interaction[
            "mae_improvement"
        ],
        "interaction_best_recovery_change": (
            interaction["interaction_best_recovery"]
            - interaction["additive_best_recovery"]
        ),
        "probe_status": probe_verdict["status"],
        "minimum_usable_probe": probe_verdict[
            "minimum_usable_probe"
        ],
        "continuity_recommendation": continuity[
            "operational_prior_recommendation"
        ],
        **gates,
    }
    report["report_hash"] = canonical_hash(report)
    return {
        "paired_effects": {
            "schema_version": "skycausal.phase5d-formal-effects.v1",
            "dataset_semantic_hash": dataset.semantic_hash,
            "records": paired_effects,
            "analysis_hash": canonical_hash(paired_effects),
        },
        "tape_family_effects": tape_effects,
        "state_aware_advantage": state_aware,
        "interaction_utility": interaction,
        "tape_efficiency": few_tape,
        "probe_cell_ablation": cell_ablation,
        "probe_gate": probe_verdict,
        "continuity_effects": continuity,
        "offline_predictability": offline,
        "formal_analysis": formal_analysis,
        "formal_report": report,
    }

