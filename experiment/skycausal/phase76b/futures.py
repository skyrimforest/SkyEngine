"""Frozen development/evaluation future generator for Phase 7.6B."""

from __future__ import annotations

from typing import Any, Sequence

from experiment.skycausal.phase76.futures import (
    _exception_events,
    _processing_entries,
)
from experiment.skycausal.phase76b.contexts import Phase76BContextSpec
from experiment.skycausal.phase76b.protocol import (
    FUTURE_FAMILY_WEIGHTS,
    PHASE76B_K_DEV,
    PHASE76B_K_EVAL,
)
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


PHASE76B_FUTURE_SCHEMA_VERSION = "skycausal.phase76b-future.v1"
PHASE76B_FUTURE_GENERATOR_ID = "phase76b-mixed-future-v1"
DEV_NAMESPACE = "phase76b-dev-future-v1"
EVAL_NAMESPACE = "phase76b-eval-future-v1"


def future_distribution_payload() -> dict[str, Any]:
    payload = {
        "schema_version": "skycausal.phase76b-future-distribution.v1",
        "generator_id": PHASE76B_FUTURE_GENERATOR_ID,
        "weights": dict(FUTURE_FAMILY_WEIGHTS),
        "assignment": {
            "method": (
                "canonical-hash ordering with exact global quotas "
                "independently inside development and evaluation splits"
            ),
            "development_indices": list(range(PHASE76B_K_DEV)),
            "evaluation_indices": list(range(PHASE76B_K_EVAL)),
        },
        "event_contract": {
            "processing_variation": [0.80, 1.20],
            "no_failure_processing_variation": [0.995, 1.005],
            "transport_obstacle_step_offset": 18,
            "future_agv_recovery_step_offset": 16,
            "combined_obstacle_step_offset": 26,
        },
        "seed_namespaces": {
            "development": DEV_NAMESPACE,
            "evaluation": EVAL_NAMESPACE,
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


def _namespace(split: str) -> str:
    if split == "development":
        return DEV_NAMESPACE
    if split == "evaluation":
        return EVAL_NAMESPACE
    raise ValueError("Phase 7.6B future split must be development/evaluation")


def family_assignments(
    contexts: Sequence[Phase76BContextSpec],
) -> dict[tuple[str, str, int], str]:
    result = {}
    populations = sorted(
        {context.population_split for context in contexts}
    )
    for population in populations:
        population_contexts = [
            context
            for context in contexts
            if context.population_split == population
        ]
        for split, count in (
            ("development", PHASE76B_K_DEV),
            ("evaluation", PHASE76B_K_EVAL),
        ):
            namespace = _namespace(split)
            positions = [
                (context.context_id, index)
                for context in population_contexts
                for index in range(count)
            ]
            positions.sort(
                key=lambda item: canonical_hash(
                    {
                        "namespace": namespace,
                        "population": population,
                        "context_id": item[0],
                        "future_index": item[1],
                        "assignment": "exact-population-quota",
                    }
                )
            )
            families = _family_quota(len(positions))
            for (context_id, index), family in zip(positions, families):
                result[(context_id, split, index)] = family
    return result


def _seed(context_id: str, split: str, index: int) -> int:
    return int(
        canonical_hash(
            {
                "namespace": _namespace(split),
                "context_id": context_id,
                "future_index": index,
            }
        )[:16],
        16,
    ) % (2**31 - 1)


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
    future_id = f"{context_id}-{split}-future-{future_index:02d}"
    record = {
        "schema_version": PHASE76B_FUTURE_SCHEMA_VERSION,
        "future_id": future_id,
        "context_id": context_id,
        "split": split,
        "future_index": future_index,
        "seed_namespace": _namespace(split),
        "generation_seed": seed,
        "tape_family": family,
        "tape_hash": tape.digest,
        "tape_offset": 0,
        "processing_entry_count": len(tape.processing_times),
        "exception_event_count": len(tape.exception_events),
        "tape": tape.to_dict(),
    }
    record["future_identity_hash"] = canonical_hash(
        {
            key: value
            for key, value in record.items()
            if key != "tape"
        }
    )
    return tape, record
