"""Held-out ExogenousTape families for Phase 5D-Formal."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Mapping

from experiment.skycausal.causal_factorial.formal_provider import (
    MaterializedFormalState,
)
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


FORMAL_TAPE_SCHEMA_VERSION = "skycausal.phase5d-formal-tapes.v1"
FORMAL_TAPE_GENERATOR_ID = "phase5d-formal-mixed-future-v1"
PILOT_TAPE_GENERATOR_ID = "phase5d-processing-perturbation-v1"

TAPE_FAMILY_QUOTAS = {
    "processing_variation": 8,
    "transport_obstacle": 4,
    "future_agv_recovery": 4,
    "combined_transport_recovery": 4,
}
AGV_TARGET_SCHEDULE = (0, 1, 2, 1)


@dataclass(frozen=True)
class FormalTapeRecord:
    state_id: str
    tape_id: str
    tape_family: str
    tape_hash: str
    exception_event_count: int
    processing_entry_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "tape_id": self.tape_id,
            "tape_family": self.tape_family,
            "tape_hash": self.tape_hash,
            "exception_event_count": self.exception_event_count,
            "processing_entry_count": self.processing_entry_count,
        }


def formal_tape_family_fingerprint() -> str:
    return canonical_hash(
        {
            "schema_version": FORMAL_TAPE_SCHEMA_VERSION,
            "generator_id": FORMAL_TAPE_GENERATOR_ID,
            "pilot_generator_forbidden": PILOT_TAPE_GENERATOR_ID,
            "family_quotas": dict(sorted(TAPE_FAMILY_QUOTAS.items())),
            "processing_factor_range": [0.72, 1.28],
            "transport_event": "temporary_obstacle",
            "failure_event": "agv_breakdown_with_recovery",
            "combined_event": "agv_breakdown_plus_temporary_obstacle",
            "agv_target_schedule": list(AGV_TARGET_SCHEDULE),
        }
    )


def _base_processing_entries(
    state: MaterializedFormalState,
) -> tuple[tuple[int, int, int, float], ...]:
    branch = state.env_template.clone_from_snapshot(
        state.root.env_snapshot
    )
    entries = []
    for job in branch.pogema_env.jobs:
        for operation in job.ops:
            options = operation.machine_options_with_time or [
                (machine_id, operation.proc_time)
                for machine_id in operation.machine_options
            ]
            for machine_id, value in options:
                entries.append(
                    (
                        int(job.job_id),
                        int(operation.op_id),
                        int(machine_id),
                        float(value),
                    )
                )
    return tuple(sorted(entries))


def _processing_times(
    entries: tuple[tuple[int, int, int, float], ...],
    *,
    state_id: str,
    tape_index: int,
    family: str,
) -> tuple[dict[str, Any], ...]:
    seed = int(
        canonical_hash(
            {
                "generator": FORMAL_TAPE_GENERATOR_ID,
                "state_id": state_id,
                "tape_index": int(tape_index),
                "family": family,
            }
        )[:16],
        16,
    )
    rng = random.Random(seed)
    job_shift = {
        job_id: rng.uniform(0.88, 1.12)
        for job_id in {entry[0] for entry in entries}
    }
    machine_shift = {
        machine_id: rng.uniform(0.86, 1.14)
        for machine_id in {entry[2] for entry in entries}
    }
    rows = []
    for job_id, op_id, machine_id, base_value in entries:
        if tape_index == 0:
            # Keep the low-variance reference state-local as well; otherwise
            # identical workloads on different maps share a concrete digest.
            factor = rng.uniform(0.995, 1.005)
        else:
            local = rng.uniform(0.82, 1.18)
            factor = local * job_shift[job_id] * machine_shift[machine_id]
            factor = min(1.28, max(0.72, factor))
        rows.append(
            {
                "job_id": job_id,
                "op_id": op_id,
                "machine_id": machine_id,
                "value": float(base_value * factor),
            }
        )
    return tuple(rows)


def _obstacle_candidates(
    state: MaterializedFormalState,
) -> tuple[tuple[int, int], ...]:
    branch = state.env_template.clone_from_snapshot(
        state.root.env_snapshot
    )
    penv = branch.pogema_env
    injector = branch.exception_injector
    grid = penv.grid.obstacles
    occupied = {tuple(position) for position in penv.grid.positions_xy}
    machines = {tuple(machine.location) for machine in penv.machines}
    center = ((grid.shape[0] - 1) / 2.0, (grid.shape[1] - 1) / 2.0)
    candidates = []
    for x in range(grid.shape[0]):
        for y in range(grid.shape[1]):
            cell = (x, y)
            if not injector._is_playable_map_cell(penv, cell):
                continue
            if int(grid[cell]) != 0:
                continue
            if cell in occupied or cell in machines:
                continue
            if not injector._preserves_connectivity(grid, cell):
                continue
            distance = abs(x - center[0]) + abs(y - center[1])
            candidates.append((distance, x, y))
    if len(candidates) < 8:
        raise RuntimeError(
            f"{state.definition.state_id} has too few obstacle candidates"
        )
    ordered = sorted(candidates)
    # Spread selected cells through the ranked list instead of concentrating
    # every disturbance at the geometric center.
    stride = max(1, len(ordered) // 12)
    selected = [ordered[index] for index in range(0, len(ordered), stride)]
    return tuple((x, y) for _distance, x, y in selected[:12])


def _family_for_index(index: int) -> str:
    if 0 <= index < 8:
        return "processing_variation"
    if index < 12:
        return "transport_obstacle"
    if index < 16:
        return "future_agv_recovery"
    if index < 20:
        return "combined_transport_recovery"
    raise ValueError("formal Tape index must be in [0, 19]")


def _events(
    state: MaterializedFormalState,
    *,
    tape_index: int,
    family: str,
    obstacle_cells: tuple[tuple[int, int], ...],
) -> tuple[dict[str, Any], ...]:
    local = tape_index % 4
    if family == "processing_variation":
        return ()
    if family == "transport_obstacle":
        return (
            {
                "step_offset": 14 + 7 * local,
                "type": "temporary_obstacle",
                "cell": list(obstacle_cells[local]),
                "duration_steps": 6 + local,
                "reason": "formal_transport_variation",
            },
        )
    agv_count = len(state.definition.topology.agv_positions)
    if agv_count < max(AGV_TARGET_SCHEDULE) + 1:
        raise RuntimeError(
            f"{state.definition.state_id} has too few AGVs for formal Tapes"
        )
    agv_event = {
        "step_offset": 12 + 8 * local,
        "type": "agv_breakdown",
        "agv_id": AGV_TARGET_SCHEDULE[local],
        "duration_steps": 4 + local,
        "reason": "formal_future_agv_disturbance",
    }
    if family == "future_agv_recovery":
        return (agv_event,)
    if family == "combined_transport_recovery":
        return (
            agv_event,
            {
                "step_offset": 22 + 8 * local,
                "type": "temporary_obstacle",
                "cell": list(obstacle_cells[4 + local]),
                "duration_steps": 7 + local,
                "reason": "formal_combined_transport_disturbance",
            },
        )
    raise ValueError(f"unknown formal Tape family: {family}")


def state_formal_tapes(
    state: MaterializedFormalState,
    *,
    count: int = 20,
) -> tuple[
    tuple[tuple[str, ExogenousTape], ...],
    tuple[FormalTapeRecord, ...],
]:
    if int(count) != 20:
        raise ValueError("Phase 5D-Formal freezes exactly 20 Tapes/state")
    entries = _base_processing_entries(state)
    obstacle_cells = _obstacle_candidates(state)
    tapes = []
    records = []
    for index in range(20):
        tape_id = f"formal-tape-{index:02d}"
        family = _family_for_index(index)
        events = _events(
            state,
            tape_index=index,
            family=family,
            obstacle_cells=obstacle_cells,
        )
        tape = ExogenousTape(
            exception_events=events,
            processing_times=_processing_times(
                entries,
                state_id=state.definition.state_id,
                tape_index=index,
                family=family,
            ),
            strict_processing_times=True,
        )
        tapes.append((tape_id, tape))
        records.append(
            FormalTapeRecord(
                state_id=state.definition.state_id,
                tape_id=tape_id,
                tape_family=family,
                tape_hash=tape.digest,
                exception_event_count=len(events),
                processing_entry_count=len(tape.processing_times),
            )
        )
    return tuple(tapes), tuple(records)


def formal_tape_manifest(
    states: tuple[MaterializedFormalState, ...],
    tapes_by_state: Mapping[
        str,
        tuple[tuple[str, ExogenousTape], ...],
    ],
    records: tuple[FormalTapeRecord, ...],
) -> dict[str, Any]:
    family_counts = {}
    for record in records:
        family_counts[record.tape_family] = (
            family_counts.get(record.tape_family, 0) + 1
        )
    payload = {
        "schema_version": "skycausal.phase5d-formal-tape-manifest.v1",
        "generator_schema_version": FORMAL_TAPE_SCHEMA_VERSION,
        "generator_id": FORMAL_TAPE_GENERATOR_ID,
        "generator_fingerprint": formal_tape_family_fingerprint(),
        "pilot_generator_forbidden": PILOT_TAPE_GENERATOR_ID,
        "state_count": len(states),
        "tape_count_per_state": 20,
        "family_quotas_per_state": dict(
            sorted(TAPE_FAMILY_QUOTAS.items())
        ),
        "family_counts": dict(sorted(family_counts.items())),
        "records": [
            record.to_dict()
            for record in sorted(
                records,
                key=lambda item: (item.state_id, item.tape_id),
            )
        ],
        "paired_tape_ids": {
            state_id: [tape_id for tape_id, _tape in tapes]
            for state_id, tapes in sorted(tapes_by_state.items())
        },
    }
    payload["manifest_hash"] = canonical_hash(payload)
    return payload
