"""Independent development root contexts for the Phase 7.6 pilot."""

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
from experiment.skycausal.phase76.protocol import (
    PHASE76_TERMINAL_MAX_STEPS,
    TOPOLOGY_FAMILIES,
    WORKLOAD_FAMILIES,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_recipe import SolverRecipe, canonical_hash
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)


PHASE76_CONTEXT_SCHEMA_VERSION = "skycausal.phase76-context.v1"
PHASE76_WORKLOAD_GENERATOR_ID = "phase76-independent-workload-v1"
PHASE76_ROOT_SEED_NAMESPACE = "phase76-root-context-v1"


@dataclass(frozen=True)
class Phase76ContextSpec:
    context_index: int
    workload_family: str
    topology: FormalTopology
    workload: FormalWorkload
    generation_seed: int
    environment_seed: int

    @property
    def context_id(self) -> str:
        return (
            f"phase76-pilot-{self.workload_family}-"
            f"{self.topology.family}-context-00"
        )

    @property
    def workload_id(self) -> str:
        return f"{self.context_id}-workload"

    def identity(self) -> dict[str, Any]:
        return {
            "schema_version": PHASE76_CONTEXT_SCHEMA_VERSION,
            "source_split": "phase76_development_pilot",
            "context_index": self.context_index,
            "context_id": self.context_id,
            "workload_id": self.workload_id,
            "workload_family": self.workload_family,
            "workload_scale": WORKLOAD_SCALE[self.workload_family],
            "workload_structure_hash": self.workload.structure_hash,
            "topology_family": self.topology.family,
            "topology_hash": self.topology.topology_hash,
            "generation_seed": self.generation_seed,
            "environment_seed": self.environment_seed,
            "workload_generator_id": PHASE76_WORKLOAD_GENERATOR_ID,
            "root_seed_namespace": PHASE76_ROOT_SEED_NAMESPACE,
        }


def _seed(payload: Mapping[str, Any]) -> int:
    return int(canonical_hash(payload)[:16], 16) % (2**31 - 1)


def _independent_workload(
    base: FormalWorkload,
    *,
    topology_family: str,
) -> tuple[FormalWorkload, int]:
    seed = _seed(
        {
            "namespace": PHASE76_ROOT_SEED_NAMESPACE,
            "workload_family": base.family,
            "topology_family": topology_family,
            "context_slot": 0,
        }
    )
    rng = random.Random(seed)
    jobs = deepcopy(list(base.jobs))
    for job_index, job in enumerate(jobs):
        arrival_jitter = rng.choice((-1, 0, 1, 2))
        job["arrival_time"] = max(
            0,
            int(job.get("arrival_time", 0)) + arrival_jitter,
        )
        job["due_time"] = max(
            job["arrival_time"] + 20,
            int(round(float(job.get("due_time", 200)) * rng.uniform(0.94, 1.08))),
        )
        priority = int(job.get("priority", 1))
        if rng.random() < 0.35:
            priority = max(1, min(3, priority + rng.choice((-1, 1))))
        job["priority"] = priority
        job["name"] = f"Phase 7.6 {base.family} Job {job_index}"
        for operation_index, operation in enumerate(job["operations"]):
            options = operation["machine_options_with_time"]
            varied = []
            for machine_id, value in options:
                factor = rng.uniform(0.82, 1.18)
                varied.append(
                    [int(machine_id), round(float(value) * factor, 6)]
                )
            operation["machine_options_with_time"] = varied
            operation["name"] = (
                f"{operation['name']}-dev-{operation_index}"
            )
    workload = FormalWorkload(base.family, tuple(jobs))
    if workload.structure_hash == base.structure_hash:
        raise RuntimeError("Phase 7.6 workload generator reused its base")
    return workload, seed


def phase76_pilot_contexts() -> tuple[Phase76ContextSpec, ...]:
    workloads = {
        item.family: item for item in phase7_workloads()
    }
    topologies = {
        item.family: item for item in formal_topologies()
    }
    contexts = []
    index = 0
    for workload_family in WORKLOAD_FAMILIES:
        for topology_family in TOPOLOGY_FAMILIES:
            workload, generation_seed = _independent_workload(
                workloads[workload_family],
                topology_family=topology_family,
            )
            environment_seed = _seed(
                {
                    "namespace": PHASE76_ROOT_SEED_NAMESPACE,
                    "context_index": index,
                    "workload_hash": workload.structure_hash,
                    "topology_hash": topologies[
                        topology_family
                    ].topology_hash,
                }
            )
            contexts.append(
                Phase76ContextSpec(
                    context_index=index,
                    workload_family=workload_family,
                    topology=topologies[topology_family],
                    workload=workload,
                    generation_seed=generation_seed,
                    environment_seed=environment_seed,
                )
            )
            index += 1
    if len(contexts) != 36:
        raise RuntimeError("Phase 7.6 pilot requires exactly 36 contexts")
    structure_hashes = {
        item.workload.structure_hash for item in contexts
    }
    if len(structure_hashes) != len(contexts):
        raise RuntimeError("Phase 7.6 root workload instances are not unique")
    phase7_hashes = {
        item.structure_hash for item in phase7_workloads()
    }
    if structure_hashes & phase7_hashes:
        raise RuntimeError("Phase 7.6 reused a Phase 7 workload instance")
    return tuple(contexts)


def context_config(spec: Phase76ContextSpec) -> dict[str, Any]:
    topology = spec.topology
    return {
        "id": spec.workload_id,
        "name": f"Phase 7.6 Pilot {spec.context_index:02d}",
        "version": "1.0.0",
        "topology": topology.topology_dict(),
        "agvs": [
            {
                "id": index,
                "name": f"Phase 7.6 AGV {index}",
                "initialLocation": list(position),
                "velocity": 1.0,
                "capacity": 1,
                "status": "IDLE",
            }
            for index, position in enumerate(topology.agv_positions)
        ],
        "jobs": {"job_list": deepcopy(list(spec.workload.jobs))},
        "simulation_control": {
            "max_steps": PHASE76_TERMINAL_MAX_STEPS,
            "step_interval_seconds": 0.0,
        },
        "exception_config": {
            "enabled": False,
            "preset": "no_event",
        },
    }


def materialize_context(
    spec: Phase76ContextSpec,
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
