"""Independent Phase 7.6B root-context generator."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import random
from typing import Any, Mapping

import numpy as np

from experiment.skycausal.causal_factorial.formal_provider import (
    FormalTopology,
    FormalWorkload,
    formal_topologies,
)
from experiment.skycausal.counterfactual_evaluation import (
    RecipeRuntime,
    preserve_process_rng,
)
from experiment.skycausal.phase7.protocol import (
    WORKLOAD_SCALE,
    phase7_workloads,
)
from experiment.skycausal.phase76.contexts import phase76_pilot_contexts
from experiment.skycausal.phase76b.protocol import (
    PHASE76B_CONFIRMATION_SLOT,
    PHASE76B_DEVELOPMENT_SLOTS,
    PHASE76B_ROOT_COUNT,
    PHASE76B_ROOTS_PER_CELL,
    PHASE76B_TERMINAL_MAX_STEPS,
    TOPOLOGY_FAMILIES,
    WORKLOAD_FAMILIES,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_recipe import SolverRecipe, canonical_hash
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)


PHASE76B_CONTEXT_SCHEMA_VERSION = "skycausal.phase76b-context.v1"
PHASE76B_WORKLOAD_GENERATOR_ID = "phase76b-independent-workload-v1"
PHASE76B_ROOT_SEED_NAMESPACE = "phase76b-root-context-v1"


@dataclass(frozen=True)
class Phase76BContextSpec:
    context_index: int
    cell_index: int
    context_slot: int
    population_split: str
    workload_family: str
    topology: FormalTopology
    workload: FormalWorkload
    generation_seed: int
    environment_seed: int

    @property
    def context_id(self) -> str:
        return (
            f"phase76b-{self.workload_family}-{self.topology.family}-"
            f"context-{self.context_slot:02d}"
        )

    @property
    def workload_id(self) -> str:
        return f"{self.context_id}-workload"

    def identity(self) -> dict[str, Any]:
        return {
            "schema_version": PHASE76B_CONTEXT_SCHEMA_VERSION,
            "source_split": "phase76b",
            "population_split": self.population_split,
            "context_index": self.context_index,
            "cell_index": self.cell_index,
            "context_slot": self.context_slot,
            "context_id": self.context_id,
            "workload_id": self.workload_id,
            "workload_family": self.workload_family,
            "workload_scale": WORKLOAD_SCALE[self.workload_family],
            "workload_structure_hash": self.workload.structure_hash,
            "topology_family": self.topology.family,
            "topology_hash": self.topology.topology_hash,
            "generation_seed": self.generation_seed,
            "environment_seed": self.environment_seed,
            "workload_generator_id": PHASE76B_WORKLOAD_GENERATOR_ID,
            "root_seed_namespace": PHASE76B_ROOT_SEED_NAMESPACE,
        }


def _seed(payload: Mapping[str, Any]) -> int:
    return int(canonical_hash(payload)[:16], 16) % (2**31 - 1)


def _independent_workload(
    base: FormalWorkload,
    *,
    topology_family: str,
    context_slot: int,
) -> tuple[FormalWorkload, int]:
    seed = _seed(
        {
            "namespace": PHASE76B_ROOT_SEED_NAMESPACE,
            "workload_family": base.family,
            "topology_family": topology_family,
            "context_slot": context_slot,
        }
    )
    rng = random.Random(seed)
    jobs = deepcopy(list(base.jobs))
    for job_index, job in enumerate(jobs):
        arrival_jitter = rng.choice((-2, -1, 0, 1, 2, 3))
        job["arrival_time"] = max(
            0,
            int(job.get("arrival_time", 0)) + arrival_jitter,
        )
        due_scale = rng.uniform(0.90, 1.12)
        job["due_time"] = max(
            job["arrival_time"] + 20,
            int(round(float(job.get("due_time", 200)) * due_scale)),
        )
        priority = int(job.get("priority", 1))
        if rng.random() < 0.45:
            priority += rng.choice((-1, 1))
        job["priority"] = max(1, min(3, priority))
        job["name"] = (
            f"Phase 7.6B {base.family} Root {context_slot} "
            f"Job {job_index}"
        )
        for operation_index, operation in enumerate(job["operations"]):
            varied = []
            for machine_id, value in operation[
                "machine_options_with_time"
            ]:
                factor = rng.uniform(0.76, 1.24)
                varied.append(
                    [int(machine_id), round(float(value) * factor, 6)]
                )
            operation["machine_options_with_time"] = varied
            operation["name"] = (
                f"{operation['name']}-phase76b-{context_slot}-"
                f"{operation_index}"
            )
    workload = FormalWorkload(base.family, tuple(jobs))
    if workload.structure_hash == base.structure_hash:
        raise RuntimeError("Phase 7.6B workload generator reused its base")
    return workload, seed


def phase76b_contexts() -> tuple[Phase76BContextSpec, ...]:
    workloads = {item.family: item for item in phase7_workloads()}
    topologies = {item.family: item for item in formal_topologies()}
    contexts = []
    context_index = 0
    cell_index = 0
    for workload_family in WORKLOAD_FAMILIES:
        for topology_family in TOPOLOGY_FAMILIES:
            for context_slot in range(PHASE76B_ROOTS_PER_CELL):
                workload, generation_seed = _independent_workload(
                    workloads[workload_family],
                    topology_family=topology_family,
                    context_slot=context_slot,
                )
                environment_seed = _seed(
                    {
                        "namespace": PHASE76B_ROOT_SEED_NAMESPACE,
                        "context_index": context_index,
                        "context_slot": context_slot,
                        "workload_hash": workload.structure_hash,
                        "topology_hash": topologies[
                            topology_family
                        ].topology_hash,
                    }
                )
                population_split = (
                    "development"
                    if context_slot in PHASE76B_DEVELOPMENT_SLOTS
                    else "confirmation"
                )
                contexts.append(
                    Phase76BContextSpec(
                        context_index=context_index,
                        cell_index=cell_index,
                        context_slot=context_slot,
                        population_split=population_split,
                        workload_family=workload_family,
                        topology=topologies[topology_family],
                        workload=workload,
                        generation_seed=generation_seed,
                        environment_seed=environment_seed,
                    )
                )
                context_index += 1
            cell_index += 1
    if len(contexts) != PHASE76B_ROOT_COUNT:
        raise RuntimeError("Phase 7.6B requires exactly 216 contexts")
    if sum(
        item.population_split == "confirmation" for item in contexts
    ) != 36:
        raise RuntimeError("Phase 7.6B confirmation split drift")
    if any(
        item.context_slot != PHASE76B_CONFIRMATION_SLOT
        for item in contexts
        if item.population_split == "confirmation"
    ):
        raise RuntimeError("Phase 7.6B confirmation slot drift")
    structure_hashes = {item.workload.structure_hash for item in contexts}
    if len(structure_hashes) != len(contexts):
        raise RuntimeError("Phase 7.6B workload structures are not unique")
    phase7_hashes = {item.structure_hash for item in phase7_workloads()}
    phase76_hashes = {
        item.workload.structure_hash for item in phase76_pilot_contexts()
    }
    if structure_hashes & phase7_hashes:
        raise RuntimeError("Phase 7.6B reused a Phase 7/7.5 workload")
    if structure_hashes & phase76_hashes:
        raise RuntimeError("Phase 7.6B reused a Phase 7.6 pilot workload")
    return tuple(contexts)


def context_config(spec: Phase76BContextSpec) -> dict[str, Any]:
    topology = spec.topology
    return {
        "id": spec.workload_id,
        "name": f"Phase 7.6B Root {spec.context_index:03d}",
        "version": "1.0.0",
        "topology": topology.topology_dict(),
        "agvs": [
            {
                "id": index,
                "name": f"Phase 7.6B AGV {index}",
                "initialLocation": list(position),
                "velocity": 1.0,
                "capacity": 1,
                "status": "IDLE",
            }
            for index, position in enumerate(topology.agv_positions)
        ],
        "jobs": {"job_list": deepcopy(list(spec.workload.jobs))},
        "simulation_control": {
            "max_steps": PHASE76B_TERMINAL_MAX_STEPS,
            "step_interval_seconds": 0.0,
        },
        "exception_config": {
            "enabled": False,
            "preset": "no_event",
        },
    }


def materialize_context(
    spec: Phase76BContextSpec,
    *,
    catalog,
    active_recipe: SolverRecipe,
):
    config = context_config(spec)
    with preserve_process_rng():
        random.seed(spec.environment_seed)
        np.random.seed(spec.environment_seed)
        env = create_env_from_config(
            deepcopy(config),
            mapf_algorithm="reservation_astar",
        )
        env.reset(seed=spec.environment_seed)
        env.exception_injector.set_exogenous_seed(spec.environment_seed)
        runtime = RecipeRuntime(active_recipe, catalog=catalog)
        runtime_snapshot = runtime.export_snapshot()
        snapshot = env.export_snapshot()
    return env, snapshot, runtime_snapshot, config


def root_for_tape(
    *,
    env_snapshot: Any,
    active_recipe: SolverRecipe,
    runtime_snapshot: Any,
    tape_hash: str,
) -> SearchNodeState:
    return SearchNodeState(
        env_snapshot=env_snapshot,
        active_recipe=active_recipe,
        runtime_snapshot=runtime_snapshot,
        tape_hash=tape_hash,
        tape_offset=0,
        physical_step=0,
        search_depth=0,
    )
