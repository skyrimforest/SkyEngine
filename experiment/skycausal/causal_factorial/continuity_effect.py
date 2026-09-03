"""Warm-runtime continuity effects, separate from component effects."""

from __future__ import annotations

from experiment.skycausal.causal_factorial.dataset import (
    FactorialCausalRecord,
)
from experiment.skycausal.causal_factorial.paired_effect import (
    PairedEffectEstimate,
    estimate_paired_effect,
)


def estimate_continuity_effect(
    records: tuple[FactorialCausalRecord, ...] | list[FactorialCausalRecord],
    *,
    state_id: str,
    recipe_id: str,
    bootstrap_seed: int = 0,
) -> PairedEffectEstimate:
    """Return cold-restart cost minus warm-KEEP cost on paired Tapes."""

    selected = [
        record
        for record in records
        if record.state_id == state_id
        and record.recipe_id == recipe_id
        and record.valid_terminal
    ]
    warm = {
        record.tape_id: float(record.terminal_makespan)
        for record in selected
        if record.initialization_mode == "warm_keep"
        and record.terminal_makespan is not None
    }
    cold = {
        record.tape_id: float(record.terminal_makespan)
        for record in selected
        if record.initialization_mode == "uniform_cold"
        and record.terminal_makespan is not None
    }
    if set(warm) != set(cold):
        raise ValueError(
            "continuity effect requires identical warm/cold Tape IDs"
        )
    if not warm:
        raise ValueError("no paired warm/cold continuity outcomes")
    return estimate_paired_effect(
        [
            cold[tape_id] - warm[tape_id]
            for tape_id in sorted(warm)
        ],
        bootstrap_seed=bootstrap_seed,
    )
