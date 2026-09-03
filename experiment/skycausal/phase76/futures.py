"""Frozen multi-future generator for Phase 7.6."""

from __future__ import annotations

from copy import deepcopy
import random
from typing import Any, Mapping, Sequence

from experiment.skycausal.phase76.contexts import Phase76ContextSpec
from experiment.skycausal.phase76.protocol import (
    FUTURE_FAMILY_WEIGHTS,
    PHASE76_DEV_K_OPTIONS,
    PHASE76_HELD_FUTURES,
)
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


PHASE76_FUTURE_SCHEMA_VERSION = "skycausal.phase76-future.v1"
PHASE76_FUTURE_GENERATOR_ID = "phase76-mixed-future-v1"
DEV_NAMESPACE = "phase76-dev-future-v1"
HELD_NAMESPACE = "phase76-held-future-v1"


def future_distribution_payload() -> dict[str, Any]:
    payload = {
        "schema_version": "skycausal.phase76-future-distribution.v1",
        "generator_id": PHASE76_FUTURE_GENERATOR_ID,
        "weights": dict(FUTURE_FAMILY_WEIGHTS),
        "assignment": {
            "method": (
                "canonical-hash ordering with exact global quotas "
                "inside each two-future layer"
            ),
            "development_layers": [[0, 1, 2, 3], [4, 5], [6, 7]],
            "held_layers": [[0, 1]],
            "nested_prefixes": list(PHASE76_DEV_K_OPTIONS),
        },
        "processing_variation": {
            "no_failure_factor": [0.995, 1.005],
            "other_family_factor": [0.80, 1.20],
            "strict_processing_times": True,
        },
        "transport_obstacle": {
            "step_offset": 18,
            "duration_steps": 7,
            "cell_selection": (
                "seeded among the 12 nearest connectivity-preserving "
                "playable cells to map center"
            ),
        },
        "future_agv_recovery": {
            "step_offset": 16,
            "duration_steps": 5,
            "agv_selection": "seeded among nonzero AGV ids",
        },
        "combined_transport_recovery": {
            "agv_step_offset": 16,
            "agv_duration_steps": 5,
            "obstacle_step_offset": 26,
            "obstacle_duration_steps": 8,
        },
        "seed_namespaces": {
            "development": DEV_NAMESPACE,
            "held": HELD_NAMESPACE,
        },
        "online_observability": {
            "family_known_at_root": False,
            "future_id_known_at_root": False,
            "allowed_as_model_feature": False,
        },
    }
    payload["distribution_hash"] = canonical_hash(payload)
    return payload


def _family_quota(total: int) -> list[str]:
    counts = {
        family: round(total * weight)
        for family, weight in FUTURE_FAMILY_WEIGHTS.items()
    }
    if sum(counts.values()) != total:
        raise RuntimeError(f"future quotas do not sum to {total}: {counts}")
    return [
        family
        for family in sorted(counts)
        for _ in range(counts[family])
    ]


def _layer_assignments(
    contexts: Sequence[Phase76ContextSpec],
    *,
    split: str,
    indices: Sequence[int],
) -> dict[tuple[str, int], str]:
    namespace = DEV_NAMESPACE if split == "development" else HELD_NAMESPACE
    positions = [
        (context.context_id, index)
        for context in contexts
        for index in indices
    ]
    positions.sort(
        key=lambda item: canonical_hash(
            {
                "namespace": namespace,
                "context_id": item[0],
                "future_index": item[1],
                "assignment": "exact-global-quota",
            }
        )
    )
    families = _family_quota(len(positions))
    return dict(zip(positions, families))


def family_assignments(
    contexts: Sequence[Phase76ContextSpec],
) -> dict[tuple[str, str, int], str]:
    result = {}
    for split, layers in (
        ("development", ((0, 1, 2, 3), (4, 5), (6, 7))),
        ("held", ((0, 1),)),
    ):
        for indices in layers:
            for (context_id, index), family in _layer_assignments(
                contexts,
                split=split,
                indices=indices,
            ).items():
                result[(context_id, split, index)] = family
    return result


def _seed(context_id: str, split: str, index: int) -> int:
    namespace = DEV_NAMESPACE if split == "development" else HELD_NAMESPACE
    return int(
        canonical_hash(
            {
                "namespace": namespace,
                "context_id": context_id,
                "future_index": index,
            }
        )[:16],
        16,
    ) % (2**31 - 1)


def _processing_entries(env, *, family: str, seed: int):
    rng = random.Random(seed)
    rows = []
    for job in env.pogema_env.jobs:
        for operation in job.ops:
            options = operation.machine_options_with_time or [
                (machine_id, operation.proc_time)
                for machine_id in operation.machine_options
            ]
            for machine_id, value in options:
                factor = (
                    rng.uniform(0.995, 1.005)
                    if family == "no_failure"
                    else rng.uniform(0.80, 1.20)
                )
                rows.append(
                    {
                        "job_id": int(job.job_id),
                        "op_id": int(operation.op_id),
                        "machine_id": int(machine_id),
                        "value": float(value) * factor,
                    }
                )
    return tuple(rows)


def _obstacle_cell(env, *, seed: int) -> tuple[int, int]:
    penv = env.pogema_env
    injector = env.exception_injector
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
            if int(grid[cell]) != 0 or cell in occupied or cell in machines:
                continue
            if not injector._preserves_connectivity(grid, cell):
                continue
            distance = abs(x - center[0]) + abs(y - center[1])
            candidates.append((distance, x, y))
    if not candidates:
        raise RuntimeError("Phase 7.6 future has no obstacle candidate")
    nearest = sorted(candidates)[: min(12, len(candidates))]
    _distance, x, y = nearest[seed % len(nearest)]
    return int(x), int(y)


def _exception_events(env, *, family: str, seed: int):
    if family in {"no_failure", "processing_variation"}:
        return ()
    obstacle = _obstacle_cell(env, seed=seed)
    if family == "transport_obstacle":
        return (
            {
                "step_offset": 18,
                "type": "temporary_obstacle",
                "cell": list(obstacle),
                "duration_steps": 7,
                "reason": "phase76_transport_obstacle",
            },
        )
    agv_count = int(env.pogema_env.grid_config.num_agents)
    agv_id = 1 + (seed % max(1, agv_count - 1))
    agv = {
        "step_offset": 16,
        "type": "agv_breakdown",
        "agv_id": agv_id,
        "duration_steps": 5,
        "reason": "phase76_future_agv_recovery",
    }
    if family == "future_agv_recovery":
        return (agv,)
    if family == "combined_transport_recovery":
        return (
            agv,
            {
                "step_offset": 26,
                "type": "temporary_obstacle",
                "cell": list(obstacle),
                "duration_steps": 8,
                "reason": "phase76_combined_transport_recovery",
            },
        )
    raise ValueError(f"unknown Phase 7.6 future family: {family}")


def materialize_future(
    env,
    *,
    context_id: str,
    split: str,
    future_index: int,
    family: str,
) -> tuple[ExogenousTape, dict[str, Any]]:
    seed = _seed(context_id, split, future_index)
    tape = ExogenousTape(
        exception_events=_exception_events(
            env,
            family=family,
            seed=seed,
        ),
        processing_times=_processing_entries(
            env,
            family=family,
            seed=seed,
        ),
        strict_processing_times=True,
    )
    future_id = (
        f"{context_id}-{split}-future-{future_index:02d}"
    )
    record = {
        "schema_version": PHASE76_FUTURE_SCHEMA_VERSION,
        "future_id": future_id,
        "context_id": context_id,
        "split": split,
        "future_index": future_index,
        "seed_namespace": (
            DEV_NAMESPACE if split == "development" else HELD_NAMESPACE
        ),
        "generation_seed": seed,
        "tape_family": family,
        "tape_hash": tape.digest,
        "tape_offset": 0,
        "processing_entry_count": len(tape.processing_times),
        "exception_event_count": len(tape.exception_events),
        "tape": tape.to_dict(),
    }
    record["future_hash"] = canonical_hash(record)
    return tape, record


def expected_future_count() -> int:
    return max(PHASE76_DEV_K_OPTIONS) + PHASE76_HELD_FUTURES
