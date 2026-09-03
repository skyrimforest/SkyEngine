"""Held-out state provider for Phase 5D-Formal."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
import random
from typing import Any, Mapping

import numpy as np

from experiment.skycausal.causal_factorial.protocol import (
    FactorialStateSpec,
)
from experiment.skycausal.counterfactual_evaluation import (
    RecipeRuntime,
    preserve_process_rng,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.transition import (
    TransitionEngine,
    TransitionStatus,
)
from experiment.skycausal.solver_recipe import SolverRecipe, canonical_hash
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


FORMAL_PROVIDER_SCHEMA_VERSION = "skycausal.phase5d-formal-provider.v1"
FORMAL_SOURCE_PHASE = "phase5d_formal"
FORMAL_TERMINAL_MAX_STEPS = 420

FORMAL_STATE_STRATA = (
    "normal_balanced",
    "high_machine_utilization",
    "transport_heavy",
    "corridor_congestion",
    "route_concentrated_efficient",
    "machine_starvation",
    "machine_blocking",
    "queue_imbalance",
    "transport_backlog",
    "late_stage",
    "post_agv_recovery",
    "post_machine_recovery",
)


@dataclass(frozen=True)
class FormalTopology:
    family: str
    width: int
    height: int
    machine_positions: tuple[tuple[int, int], ...]
    agv_positions: tuple[tuple[int, int], ...]
    zones: tuple[Mapping[str, Any], ...] = ()

    def topology_dict(self) -> dict[str, Any]:
        machines = {
            f"machine-{index}": {
                "id": f"machine-{index}",
                "name": f"Formal Machine {index}",
                "location": list(position),
                "size": [1, 1],
                "status": "IDLE",
            }
            for index, position in enumerate(self.machine_positions)
        }
        return {
            "gridWidth": int(self.width),
            "gridHeight": int(self.height),
            "zones": deepcopy(list(self.zones)),
            "machines": machines,
            "waypoints": {},
        }

    @property
    def topology_hash(self) -> str:
        return canonical_hash(self.topology_dict())


@dataclass(frozen=True)
class FormalWorkload:
    family: str
    jobs: tuple[Mapping[str, Any], ...]

    @property
    def structure_hash(self) -> str:
        return canonical_hash({"job_list": deepcopy(list(self.jobs))})

    @property
    def operation_count(self) -> int:
        return sum(len(job["operations"]) for job in self.jobs)


@dataclass(frozen=True)
class FormalStateDefinition:
    state_index: int
    topology: FormalTopology
    workload: FormalWorkload
    state_stratum: str
    source_step: int
    environment_seed: int
    source_recovery_event: Mapping[str, Any] | None = None

    @property
    def workload_id(self) -> str:
        return (
            f"formal-{self.workload.family}-on-{self.topology.family}"
        )

    @property
    def episode_id(self) -> str:
        return f"phase5d-formal-{self.state_index:02d}"

    @property
    def state_id(self) -> str:
        return (
            f"formal:{self.topology.family}:{self.workload.family}:"
            f"step{self.source_step}"
        )

    @property
    def failure_class(self) -> str:
        return (
            "failure_recovery"
            if self.source_recovery_event is not None
            else "no_failure"
        )

    @property
    def definition_hash(self) -> str:
        return canonical_hash(self.identity())

    def identity(self) -> dict[str, Any]:
        return {
            "state_index": self.state_index,
            "state_id": self.state_id,
            "source_phase": FORMAL_SOURCE_PHASE,
            "episode_id": self.episode_id,
            "workload_id": self.workload_id,
            "workload_family": self.workload.family,
            "workload_structure_hash": self.workload.structure_hash,
            "topology_family": self.topology.family,
            "map_topology_hash": self.topology.topology_hash,
            "state_stratum": self.state_stratum,
            "failure_class": self.failure_class,
            "source_step": self.source_step,
            "environment_seed": self.environment_seed,
            "source_recovery_event": (
                None
                if self.source_recovery_event is None
                else deepcopy(dict(self.source_recovery_event))
            ),
            "terminal_max_steps": FORMAL_TERMINAL_MAX_STEPS,
        }


@dataclass
class MaterializedFormalState:
    definition: FormalStateDefinition
    env_template: Any
    root: SearchNodeState
    state_spec: FactorialStateSpec
    config: Mapping[str, Any]

    def manifest_record(self) -> dict[str, Any]:
        return {
            **self.definition.identity(),
            "definition_hash": self.definition.definition_hash,
            "state_hash": self.root.env_snapshot_hash,
            "runtime_hash": (
                self.root.runtime_snapshot.digest
                if self.root.runtime_snapshot is not None
                else None
            ),
            "search_state_hash": self.root.search_state_hash,
            "active_recipe_id": (
                self.root.active_recipe.recipe_id
                if self.root.active_recipe is not None
                else None
            ),
            "active_recipe_hash": (
                self.root.active_recipe.recipe_hash
                if self.root.active_recipe is not None
                else None
            ),
            "feature_vector": deepcopy(
                dict(self.state_spec.feature_vector)
            ),
        }


def _zone(
    zone_id: str,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
) -> dict[str, Any]:
    return {
        "id": zone_id,
        "type": "obstacle",
        "area": {"x": x, "y": y, "w": width, "h": height},
    }


def formal_topologies() -> tuple[FormalTopology, ...]:
    return (
        FormalTopology(
            "wide_open",
            12,
            12,
            ((2, 2), (9, 2), (6, 9)),
            ((2, 9), (9, 9), (6, 5)),
        ),
        FormalTopology(
            "single_bottleneck",
            13,
            13,
            ((2, 2), (10, 3), (10, 10)),
            ((2, 10), (6, 5), (6, 7)),
            (
                _zone("pinch-west", x=6, y=0, width=1, height=5),
                _zone("pinch-east", x=6, y=8, width=1, height=5),
            ),
        ),
        FormalTopology(
            "dual_corridor",
            14,
            14,
            ((2, 2), (11, 3), (11, 11)),
            ((2, 11), (6, 4), (6, 9)),
            (
                _zone("dual-a", x=7, y=0, width=1, height=4),
                _zone("dual-b", x=7, y=5, width=1, height=4),
                _zone("dual-c", x=7, y=10, width=1, height=4),
            ),
        ),
        FormalTopology(
            "asymmetric_placement",
            13,
            13,
            ((2, 2), (3, 10), (10, 9)),
            ((10, 2), (6, 6), (9, 11)),
            (
                _zone("asym-vertical", x=5, y=2, width=1, height=7),
                _zone("asym-horizontal", x=5, y=8, width=4, height=1),
            ),
        ),
        FormalTopology(
            "central_hub",
            14,
            14,
            ((2, 2), (11, 2), (7, 11)),
            ((2, 11), (11, 11), (7, 4)),
            (
                _zone("hub-core", x=5, y=5, width=4, height=4),
            ),
        ),
        FormalTopology(
            "long_haul",
            18,
            18,
            ((2, 2), (15, 3), (15, 15)),
            ((2, 15), (8, 8), (3, 9)),
            (
                _zone("haul-north", x=8, y=2, width=1, height=5),
                _zone("haul-south", x=8, y=10, width=1, height=5),
            ),
        ),
    )


def _operation(
    name: str,
    options: tuple[tuple[int, float], ...],
) -> dict[str, Any]:
    return {
        "name": name,
        "machine_options_with_time": [
            [int(machine_id), float(value)]
            for machine_id, value in options
        ],
    }


def _job(
    job_id: int,
    operations: tuple[dict[str, Any], ...],
    *,
    arrival: int = 0,
    due: int = 200,
    priority: int = 1,
) -> dict[str, Any]:
    return {
        "job_id": int(job_id),
        "name": f"Formal Job {job_id}",
        "operations": deepcopy(list(operations)),
        "arrival_time": int(arrival),
        "due_time": int(due),
        "priority": int(priority),
    }


def formal_workloads() -> tuple[FormalWorkload, ...]:
    deep_chain = tuple(
        _job(
            job_id,
            (
                _operation("cut", ((0, 5 + job_id), (1, 7 + job_id))),
                _operation("mill", ((1, 4 + job_id), (2, 6 + job_id))),
                _operation("drill", ((2, 5), (0, 8 + job_id))),
                _operation("finish", ((0, 4), (2, 7))),
            ),
            due=210,
            priority=1 + (job_id % 2),
        )
        for job_id in range(3)
    )
    burst_priority = tuple(
        _job(
            job_id,
            (
                _operation("burst-a", ((job_id % 3, 4 + job_id % 2), ((job_id + 1) % 3, 7))),
                _operation("burst-b", (((job_id + 2) % 3, 5), (job_id % 3, 8))),
                _operation("burst-c", (((job_id + 1) % 3, 4), ((job_id + 2) % 3, 6))),
            ),
            due=150 + 8 * job_id,
            priority=3 if job_id in {0, 3} else 1,
        )
        for job_id in range(5)
    )
    staggered_flow = tuple(
        _job(
            job_id,
            (
                _operation("arrival-a", ((0, 6), (2, 8))),
                _operation("arrival-b", ((2, 4 + job_id), (1, 6))),
                _operation("arrival-c", ((1, 5), (0, 7))),
            ),
            arrival=4 * job_id,
            due=190 + 10 * job_id,
            priority=1 + (job_id == 3),
        )
        for job_id in range(4)
    )
    transport_intensive = tuple(
        _job(
            job_id,
            tuple(
                _operation(
                    f"haul-{op_id}",
                    (
                        ((job_id + op_id) % 3, 3 + (op_id % 2)),
                        ((job_id + op_id + 1) % 3, 6 + (job_id % 2)),
                    ),
                )
                for op_id in range(5)
            ),
            due=240,
            priority=2 if job_id % 2 else 1,
        )
        for job_id in range(4)
    )
    return (
        FormalWorkload("deep_chain", deep_chain),
        FormalWorkload("burst_priority", burst_priority),
        FormalWorkload("staggered_flow", staggered_flow),
        FormalWorkload("transport_intensive", transport_intensive),
    )


def _source_step(stratum: str) -> int:
    return {
        "normal_balanced": 6,
        "high_machine_utilization": 14,
        "transport_heavy": 10,
        "corridor_congestion": 12,
        "route_concentrated_efficient": 8,
        "machine_starvation": 6,
        "machine_blocking": 14,
        "queue_imbalance": 10,
        "transport_backlog": 12,
        "late_stage": 24,
        "post_agv_recovery": 8,
        "post_machine_recovery": 8,
    }[stratum]


def formal_state_definitions() -> tuple[FormalStateDefinition, ...]:
    definitions = []
    index = 0
    for topology in formal_topologies():
        for workload in formal_workloads():
            stratum = FORMAL_STATE_STRATA[index % len(FORMAL_STATE_STRATA)]
            recovery_event = None
            if stratum == "post_agv_recovery":
                recovery_event = {
                    "type": "agv_breakdown",
                    "agv_id": index % len(topology.agv_positions),
                    "duration_steps": 4,
                }
            elif stratum == "post_machine_recovery":
                recovery_event = {
                    "type": "machine_breakdown",
                    "machine_id": index % len(topology.machine_positions),
                    "duration_steps": 5,
                }
            definitions.append(
                FormalStateDefinition(
                    state_index=index,
                    topology=topology,
                    workload=workload,
                    state_stratum=stratum,
                    source_step=_source_step(stratum),
                    environment_seed=9100 + 37 * index,
                    source_recovery_event=recovery_event,
                )
            )
            index += 1
    if len(definitions) != 24:
        raise RuntimeError("formal provider must define exactly 24 states")
    return tuple(definitions)


def _config(definition: FormalStateDefinition) -> dict[str, Any]:
    topology = definition.topology
    return {
        "id": definition.workload_id,
        "name": f"Phase 5D Formal {definition.state_index:02d}",
        "version": "1.0.0",
        "topology": topology.topology_dict(),
        "agvs": [
            {
                "id": index,
                "name": f"Formal AGV {index}",
                "initialLocation": list(position),
                "velocity": 1.0,
                "capacity": 1,
                "status": "IDLE",
            }
            for index, position in enumerate(topology.agv_positions)
        ],
        "jobs": {
            "job_list": deepcopy(list(definition.workload.jobs)),
        },
        "simulation_control": {
            "max_steps": FORMAL_TERMINAL_MAX_STEPS,
            "step_interval_seconds": 0.0,
        },
        "exception_config": {
            "enabled": False,
            "preset": "no_event",
        },
    }


def _processing_tape(env) -> ExogenousTape:
    processing = []
    for job in env.pogema_env.jobs:
        for operation in job.ops:
            options = operation.machine_options_with_time or [
                (machine_id, operation.proc_time)
                for machine_id in operation.machine_options
            ]
            for machine_id, value in options:
                processing.append(
                    {
                        "job_id": int(job.job_id),
                        "op_id": int(operation.op_id),
                        "machine_id": int(machine_id),
                        "value": float(value),
                    }
                )
    return ExogenousTape(
        processing_times=tuple(processing),
        strict_processing_times=True,
    )


def _post_recovery_snapshot(
    env_template,
    root: SearchNodeState,
    event: Mapping[str, Any],
) -> SearchNodeState:
    branch = env_template.clone_from_snapshot(root.env_snapshot)
    step = int(branch.env_timeline)
    injection = branch.exception_injector.inject_manual(
        branch.pogema_env,
        step,
        dict(event),
    )
    if injection.get("status") != "ok":
        raise RuntimeError(
            f"formal recovery source event was not applied: {injection}"
        )
    cleared = branch.exception_injector.clear_manual(
        branch.pogema_env,
        step,
        {"type": event["type"]},
    )
    if not cleared.get("cleared"):
        raise RuntimeError("formal recovery source event was not cleared")
    return SearchNodeState(
        env_snapshot=branch.export_snapshot(),
        active_recipe=root.active_recipe,
        runtime_snapshot=root.runtime_snapshot,
        tape_hash=root.tape_hash,
        tape_offset=root.tape_offset,
        physical_step=root.physical_step,
        search_depth=0,
    )


def _feature_vector(
    definition: FormalStateDefinition,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    topology = definition.topology
    jobs = definition.workload.jobs
    durations = [
        float(value)
        for job in jobs
        for operation in job["operations"]
        for _machine_id, value in operation["machine_options_with_time"]
    ]
    total_cells = max(topology.width, topology.height) ** 2
    blocked_cells = sum(
        int(zone["area"]["w"]) * int(zone["area"]["h"])
        for zone in topology.zones
    )
    machine_distances = [
        abs(left[0] - right[0]) + abs(left[1] - right[1])
        for left_index, left in enumerate(topology.machine_positions)
        for right in topology.machine_positions[left_index + 1 :]
    ]
    strata = {
        name: name == definition.state_stratum
        for name in FORMAL_STATE_STRATA
    }
    return {
        "generation": {
            "source_step": float(definition.source_step),
            "post_recovery": definition.source_recovery_event is not None,
        },
        "workload": {
            "job_count": float(len(jobs)),
            "operation_count": float(definition.workload.operation_count),
            "mean_processing_time": float(np.mean(durations)),
            "processing_time_std": float(np.std(durations)),
            "mean_arrival_time": float(
                np.mean([job["arrival_time"] for job in jobs])
            ),
            "priority_max": float(max(job["priority"] for job in jobs)),
        },
        "topology": {
            "grid_cells": float(total_cells),
            "obstacle_ratio": float(blocked_cells / total_cells),
            "machine_count": float(len(topology.machine_positions)),
            "agv_count": float(len(topology.agv_positions)),
            "mean_machine_distance": float(np.mean(machine_distances)),
        },
        "stratum": strata,
        "config_hash_prefix": float(
            int(canonical_hash(config)[:8], 16) / 0xFFFFFFFF
        ),
    }


class FormalCausalStateProvider:
    """Build formal states without reading Phase 5D/6 development snapshots."""

    def __init__(
        self,
        *,
        catalog,
        active_recipe: SolverRecipe,
        definitions: tuple[FormalStateDefinition, ...] | None = None,
    ):
        self.catalog = catalog
        self.active_recipe = active_recipe
        self.definitions = definitions or formal_state_definitions()
        if not self.definitions:
            raise ValueError("formal provider requires state definitions")

    @property
    def provider_hash(self) -> str:
        return canonical_hash(
            {
                "schema_version": FORMAL_PROVIDER_SCHEMA_VERSION,
                "source_phase": FORMAL_SOURCE_PHASE,
                "definitions": [
                    definition.identity()
                    for definition in self.definitions
                ],
                "active_recipe_hash": self.active_recipe.recipe_hash,
            }
        )

    def materialize(
        self,
        definition: FormalStateDefinition,
    ) -> MaterializedFormalState:
        config = _config(definition)
        with preserve_process_rng():
            random.seed(definition.environment_seed)
            np.random.seed(definition.environment_seed)
            env = create_env_from_config(
                deepcopy(config),
                mapf_algorithm="reservation_astar",
            )
            env.reset(seed=definition.environment_seed)
            env.exception_injector.set_exogenous_seed(
                definition.environment_seed
            )
            source_tape = _processing_tape(env)
            runtime = RecipeRuntime(
                self.active_recipe,
                catalog=self.catalog,
            )
            initial_root = SearchNodeState(
                env_snapshot=env.export_snapshot(),
                active_recipe=self.active_recipe,
                runtime_snapshot=runtime.export_snapshot(),
                tape_hash=source_tape.digest,
                tape_offset=0,
                physical_step=int(env.env_timeline),
                search_depth=0,
            )
            transition = TransitionEngine(
                env_template=env,
                catalog=self.catalog,
            ).transition(
                initial_root,
                OrchestrationAction.keep(),
                execution_steps=definition.source_step,
                exogenous_tape=source_tape,
            )
        if (
            transition.status is not TransitionStatus.SUCCESS
            or transition.child_state is None
        ):
            raise RuntimeError(
                "formal source state did not remain non-terminal: "
                f"{definition.state_id}: {transition.status.value} "
                f"{transition.failure_reason}"
            )
        root = transition.child_state
        if definition.source_recovery_event is not None:
            root = _post_recovery_snapshot(
                env,
                root,
                definition.source_recovery_event,
            )
        if root.active_recipe is None or root.runtime_snapshot is None:
            raise RuntimeError("formal source root lacks warm runtime")
        branch = env.clone_from_snapshot(root.env_snapshot)
        if any(
            str(machine.status).upper() in {"DOWN", "BROKEN"}
            for machine in branch.pogema_env.machines
        ):
            raise RuntimeError("formal root contains active machine failure")
        features = _feature_vector(definition, config)
        state_spec = FactorialStateSpec(
            state_id=definition.state_id,
            state_hash=root.env_snapshot_hash,
            runtime_hash=root.runtime_snapshot.digest,
            workload_id=definition.workload_id,
            workload_family=definition.workload.family,
            map_topology_hash=definition.topology.topology_hash,
            source_split="formal_test",
            state_stratum=definition.state_stratum,
            failure_class=definition.failure_class,
            source_policy="formal_generation_nearest_liveness",
            source_episode_id=definition.episode_id,
            source_step=definition.source_step,
            feature_vector=features,
        )
        return MaterializedFormalState(
            definition=definition,
            env_template=env,
            root=root,
            state_spec=state_spec,
            config=deepcopy(config),
        )

    def materialize_all(self) -> tuple[MaterializedFormalState, ...]:
        return tuple(
            self.materialize(definition)
            for definition in self.definitions
        )

    def manifest(
        self,
        states: tuple[MaterializedFormalState, ...],
    ) -> dict[str, Any]:
        records = [
            state.manifest_record()
            for state in sorted(
                states,
                key=lambda item: item.definition.state_index,
            )
        ]
        payload = {
            "schema_version": "skycausal.phase5d-formal-state-manifest.v1",
            "provider_schema_version": FORMAL_PROVIDER_SCHEMA_VERSION,
            "provider_hash": self.provider_hash,
            "source_phase": FORMAL_SOURCE_PHASE,
            "state_count": len(records),
            "states": records,
        }
        payload["manifest_hash"] = canonical_hash(payload)
        return payload
