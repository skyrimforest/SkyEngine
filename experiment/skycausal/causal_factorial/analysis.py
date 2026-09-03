"""End-to-end analysis over canonical factorial outcome records."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from experiment.skycausal.causal_factorial.dataset import (
    FactorialCausalDataset,
    FactorialCausalRecord,
    FactorialEffectRecord,
)
from experiment.skycausal.causal_factorial.heterogeneity import (
    effect_sign_reversals,
    state_aware_oracle_analysis,
)
from experiment.skycausal.causal_factorial.interaction import (
    held_out_tape_interaction_utility,
    synergy_interaction,
)
from experiment.skycausal.causal_factorial.paired_effect import (
    estimate_paired_effect,
)
from experiment.skycausal.causal_factorial.prior_predictability import (
    StateEffectExample,
    group_split_predictability,
)
from experiment.skycausal.causal_factorial.tape_stability import (
    TapeEffectObservation,
    tape_recovery_diagnostic,
)
from experiment.skycausal.solver_recipe import canonical_hash


def _cell_key(record: FactorialCausalRecord) -> tuple[str, str]:
    return record.assigner_level, record.mapf_level


def _effect_values(
    cells: dict[tuple[str, str], float],
) -> dict[str, float]:
    required = {
        (assigner, mapf)
        for assigner in ("nearest", "hungarian", "urgency")
        for mapf in ("reservation_astar", "liveness_guard")
    }
    missing = required - set(cells)
    if missing:
        raise ValueError(f"incomplete 3x2 factorial cells: {sorted(missing)}")
    result = {}
    for assigner in ("hungarian", "urgency"):
        local = [
            cells[("nearest", mapf)] - cells[(assigner, mapf)]
            for mapf in ("reservation_astar", "liveness_guard")
        ]
        result[f"main:assigner:nearest_to_{assigner}"] = float(
            np.mean(local)
        )
        for mapf, value in zip(
            ("reservation_astar", "liveness_guard"),
            local,
        ):
            result[
                f"local:assigner:nearest_to_{assigner}|mapf={mapf}"
            ] = float(value)
    mapf_local = [
        cells[(assigner, "reservation_astar")]
        - cells[(assigner, "liveness_guard")]
        for assigner in ("nearest", "hungarian", "urgency")
    ]
    result["main:mapf:reservation_astar_to_liveness_guard"] = float(
        np.mean(mapf_local)
    )
    for assigner, value in zip(
        ("nearest", "hungarian", "urgency"),
        mapf_local,
    ):
        result[
            "local:mapf:reservation_astar_to_liveness_guard"
            f"|assigner={assigner}"
        ] = float(value)
    for assigner in ("hungarian", "urgency"):
        result[
            f"interaction:assigner={assigner}*mapf=liveness_guard"
        ] = synergy_interaction(
            y00=cells[("nearest", "reservation_astar")],
            y10=cells[(assigner, "reservation_astar")],
            y01=cells[("nearest", "liveness_guard")],
            y11=cells[(assigner, "liveness_guard")],
        )
    return result


def _paired_effects(
    records: list[FactorialCausalRecord],
) -> tuple[
    tuple[FactorialEffectRecord, ...],
    tuple[TapeEffectObservation, ...],
]:
    cells_by_state_tape: dict[
        tuple[str, str],
        dict[tuple[str, str], float],
    ] = defaultdict(dict)
    for record in records:
        if not record.valid_terminal:
            continue
        assert record.terminal_makespan is not None
        key = record.state_id, record.tape_id
        cell = _cell_key(record)
        if cell in cells_by_state_tape[key]:
            raise ValueError(
                f"duplicate factorial cell for {key!r}/{cell!r}"
            )
        cells_by_state_tape[key][cell] = float(record.terminal_makespan)

    observations = []
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (state_id, tape_id), cells in sorted(cells_by_state_tape.items()):
        effects = _effect_values(cells)
        for effect_name, value in sorted(effects.items()):
            grouped[(state_id, effect_name)].append(value)
            observations.append(
                TapeEffectObservation(
                    state_id=state_id,
                    effect_name=effect_name,
                    tape_id=tape_id,
                    effect=value,
                )
            )
    effect_records = []
    for (state_id, effect_name), values in sorted(grouped.items()):
        estimate = estimate_paired_effect(
            values,
            bootstrap_seed=int(
                canonical_hash(
                    {"state": state_id, "effect": effect_name}
                )[:8],
                16,
            ),
        )
        effect_records.append(
            estimate.to_record(
                state_id=state_id,
                effect_name=effect_name,
                effect_type=effect_name.split(":", 1)[0],
            )
        )
    return tuple(effect_records), tuple(observations)


def _cell_means(
    records: list[FactorialCausalRecord],
) -> dict[str, dict[str, float]]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for record in records:
        if record.valid_terminal and record.terminal_makespan is not None:
            grouped[(record.state_id, record.cell_id)].append(
                float(record.terminal_makespan)
            )
    result: dict[str, dict[str, float]] = defaultdict(dict)
    for (state_id, cell_id), values in sorted(grouped.items()):
        result[state_id][cell_id] = float(np.mean(values))
    return {
        state_id: dict(sorted(values.items()))
        for state_id, values in sorted(result.items())
    }


def _stratum_effects(
    effect_records: tuple[FactorialEffectRecord, ...],
    records: list[FactorialCausalRecord],
) -> dict[str, dict[str, float]]:
    stratum_by_state = {
        record.state_id: record.state_stratum
        for record in records
    }
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for record in effect_records:
        grouped[
            (stratum_by_state[record.state_id], record.effect_name)
        ].append(record.mean_effect)
    result: dict[str, dict[str, float]] = defaultdict(dict)
    for (stratum, effect_name), values in sorted(grouped.items()):
        result[stratum][effect_name] = float(np.mean(values))
    return {
        stratum: dict(sorted(values.items()))
        for stratum, values in sorted(result.items())
    }


def _predictability(
    effect_records: tuple[FactorialEffectRecord, ...],
    records: list[FactorialCausalRecord],
) -> dict[str, Any]:
    provenance = {}
    for record in records:
        provenance.setdefault(
            record.state_id,
            {
                "group_id": (
                    f"{record.workload_family}:"
                    f"{record.map_topology_hash}"
                ),
                "stratum": record.state_stratum,
                "features": record.feature_vector,
            },
        )
    by_effect: dict[str, list[StateEffectExample]] = defaultdict(list)
    for effect in effect_records:
        state = provenance[effect.state_id]
        by_effect[effect.effect_name].append(
            StateEffectExample(
                state_id=effect.state_id,
                group_id=state["group_id"],
                state_stratum=state["stratum"],
                features=state["features"],
                target=effect.mean_effect,
            )
        )
    result = {}
    for effect_name, examples in sorted(by_effect.items()):
        if len({example.group_id for example in examples}) < 2:
            result[effect_name] = {
                "status": "NOT_EVALUATED",
                "reason": "fewer than two workload/topology groups",
            }
            continue
        result[effect_name] = {
            "status": "EVALUATED",
            **group_split_predictability(examples).to_dict(),
        }
    return result


def analyze_factorial_dataset(
    dataset: FactorialCausalDataset,
) -> dict[str, Any]:
    records = list(dataset.records)
    invalid = [record for record in records if not record.valid_terminal]
    effects, observations = _paired_effects(records)
    source_splits = sorted({record.source_split for record in records})
    analysis = {
        "schema_version": "skycausal.factorial-analysis.v1",
        "dataset_semantic_hash": dataset.semantic_hash,
        "record_count": len(records),
        "valid_terminal_count": len(records) - len(invalid),
        "invalid_terminal_count": len(invalid),
        "source_splits": source_splits,
        "formal_test_claim_allowed": source_splits == ["formal_test"],
        "cell_means": _cell_means(records),
        "paired_effects": [record.to_dict() for record in effects],
        "state_stratum_effects": _stratum_effects(effects, records),
        "sign_reversals": effect_sign_reversals(effects),
    }
    if invalid:
        analysis["gate_status"] = "FAIL_INVALID_TERMINAL_OUTCOMES"
        analysis["invalid_outcomes"] = [
            {
                "state_id": record.state_id,
                "tape_id": record.tape_id,
                "recipe_id": record.recipe_id,
                "terminal_status": record.terminal_status,
            }
            for record in invalid
        ]
        return analysis

    analysis["state_aware_oracle"] = state_aware_oracle_analysis(
        records
    ).to_dict()
    tape_counts = tuple(
        count
        for count in (2, 4, 8, 12, 20)
        if count <= len({record.tape_id for record in records})
    )
    analysis["tape_recovery"] = [
        row.to_dict()
        for row in tape_recovery_diagnostic(
            observations,
            records=records,
            tape_counts=tape_counts,
        )
    ]
    tape_count_by_state = {
        state_id: len(
            {
                record.tape_id
                for record in records
                if record.state_id == state_id
            }
        )
        for state_id in {record.state_id for record in records}
    }
    if tape_count_by_state and min(tape_count_by_state.values()) >= 2:
        analysis["interaction_utility"] = (
            held_out_tape_interaction_utility(records).to_dict()
        )
    else:
        analysis["interaction_utility"] = {
            "status": "NOT_EVALUATED",
            "reason": "requires at least two complete Tapes per state",
        }
    analysis["prior_predictability"] = _predictability(effects, records)
    analysis["gate_status"] = (
        "DEVELOPMENT_ONLY"
        if source_splits != ["formal_test"]
        else "FORMAL_READY_FOR_GATE_EVALUATION"
    )
    analysis["analysis_hash"] = canonical_hash(analysis)
    return analysis
