"""Frozen paper-grade Phase 7 episodes, methods, and baselines."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
from typing import Any, Mapping

import numpy as np

from experiment.skycausal.causal_factorial.formal_provider import (
    FORMAL_TERMINAL_MAX_STEPS,
    FormalTopology,
    FormalWorkload,
    formal_topologies,
    formal_workloads,
)
from experiment.skycausal.counterfactual_evaluation import (
    RecipeRuntime,
    preserve_process_rng,
)
from experiment.skycausal.phase6.benchmark.protocol import (
    OPTIMIZATION_RECIPE_IDS,
    optimization_recipes as phase6_optimization_recipes,
)
from experiment.skycausal.phase6.controller.invocation_policy import (
    InvocationKind,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_recipe import SolverRecipe, canonical_hash
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


PHASE7_PROTOCOL_SCHEMA_VERSION = "skycausal.phase7-protocol.v2"
PHASE7_EPISODE_SCHEMA_VERSION = "skycausal.phase7-episode-spec.v1"
PHASE7_TAPE_GENERATOR_ID = "phase7-paper-mixed-future-v1"
PHASE7_WORKLOAD_GENERATOR_ID = "phase7-six-workload-v1"
PHASE7_MAP_GENERATOR_ID = "phase5d-formal-topology-v1"
PHASE7_PROPOSED_POLICY_ID = "periodic30_mcts_b8"
PHASE7_EPISODE_COUNT = 72
PHASE7_POLICY_COUNT = 13
PHASE7_BOOTSTRAP_SEED = 71029
PHASE7_BOOTSTRAP_SAMPLES = 10000
PHASE7_MONITOR_WINDOW_STEPS = 10
PHASE7_DECISION_INTERVAL_STEPS = 10
PHASE7_SEARCH_HORIZON_STEPS = 50
PHASE7_TERMINAL_MAX_STEPS = max(520, FORMAL_TERMINAL_MAX_STEPS)
PHASE7_MCTS_EXPLORATION_CONSTANT = 4.0
PHASE7_MCTS_ROOT_SELECTION = "mean_value"

REPO_ROOT = Path(__file__).resolve().parents[3]
DEVELOPMENT_FACTORIAL_DATASET = (
    REPO_ROOT
    / "experiment/skycausal/results/"
    "phase5d_factorial_causal_pilot_20260814/raw_outcomes.json"
)

CURRENT_RECIPE_ID = "recipe.greedy_nearest_liveness"
DEVELOPMENT_CONTEXT_BY_SCALE = {
    "small": "workload-small-sparse",
    "medium": "workload-medium-balanced",
    "large": "workload-large-corridor-pilot",
}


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
    due: int = 180,
    priority: int = 1,
) -> dict[str, Any]:
    return {
        "job_id": int(job_id),
        "name": f"Phase 7 Job {job_id}",
        "operations": deepcopy(list(operations)),
        "arrival_time": int(arrival),
        "due_time": int(due),
        "priority": int(priority),
    }


def phase7_workloads() -> tuple[FormalWorkload, ...]:
    small_sparse = FormalWorkload(
        "small_sparse",
        (
            _job(
                0,
                (
                    _operation("sparse-cut", ((0, 4), (1, 6))),
                    _operation("sparse-finish", ((2, 5), (0, 7))),
                ),
                due=100,
            ),
            _job(
                1,
                (
                    _operation("sparse-mill", ((1, 5), (2, 7))),
                    _operation("sparse-pack", ((0, 4), (2, 6))),
                ),
                arrival=3,
                due=110,
                priority=2,
            ),
        ),
    )
    medium_balanced = FormalWorkload(
        "medium_balanced",
        tuple(
            _job(
                job_id,
                (
                    _operation(
                        "balanced-a",
                        ((job_id % 3, 5), ((job_id + 1) % 3, 7)),
                    ),
                    _operation(
                        "balanced-b",
                        (((job_id + 1) % 3, 4), ((job_id + 2) % 3, 6)),
                    ),
                    _operation(
                        "balanced-c",
                        (((job_id + 2) % 3, 5), (job_id % 3, 7)),
                    ),
                ),
                due=170 + 5 * job_id,
                priority=1 + (job_id % 2),
            )
            for job_id in range(4)
        ),
    )
    return (
        small_sparse,
        medium_balanced,
        *formal_workloads(),
    )


WORKLOAD_SCALE = {
    "small_sparse": "small",
    "medium_balanced": "medium",
    "deep_chain": "medium",
    "burst_priority": "large",
    "staggered_flow": "medium",
    "transport_intensive": "large",
}


@dataclass(frozen=True)
class Phase7TapeProfile:
    tape_id: str
    tape_family: str
    failure_class: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tape_id": self.tape_id,
            "tape_family": self.tape_family,
            "failure_class": self.failure_class,
        }


@dataclass(frozen=True)
class Phase7EpisodeSpec:
    episode_index: int
    topology: FormalTopology
    workload: FormalWorkload
    tape_profile: Phase7TapeProfile
    environment_seed: int

    @property
    def episode_id(self) -> str:
        return (
            f"phase7-{self.workload.family}-{self.topology.family}-"
            f"{self.tape_profile.tape_id}"
        )

    @property
    def workload_id(self) -> str:
        return (
            f"phase7-{self.workload.family}-on-{self.topology.family}"
        )

    @property
    def workload_scale(self) -> str:
        return WORKLOAD_SCALE[self.workload.family]

    @property
    def state_category(self) -> str:
        return (
            f"{self.workload_scale}:{self.workload.family}:"
            f"{self.topology.family}:{self.tape_profile.tape_family}"
        )

    def identity(self) -> dict[str, Any]:
        return {
            "schema_version": PHASE7_EPISODE_SCHEMA_VERSION,
            "episode_index": self.episode_index,
            "episode_id": self.episode_id,
            "source_split": "phase7_formal_test",
            "workload_id": self.workload_id,
            "workload_family": self.workload.family,
            "workload_scale": self.workload_scale,
            "workload_structure_hash": self.workload.structure_hash,
            "topology_family": self.topology.family,
            "map_topology_hash": self.topology.topology_hash,
            "tape_profile": self.tape_profile.to_dict(),
            "environment_seed": self.environment_seed,
            "terminal_max_steps": PHASE7_TERMINAL_MAX_STEPS,
        }


@dataclass(frozen=True)
class Phase7PolicyConfig:
    policy_id: str
    invocation: InvocationKind
    search_method: str | None
    rollout_budget: int | None
    periodic_steps: int = 30
    search_seed: int = 42
    search_depth: int = 2
    initial_recipe_mode: str = "current"
    runtime_semantics: str = "warm_keep_cold_switch"
    study_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy_id", str(self.policy_id))
        object.__setattr__(self, "invocation", InvocationKind(self.invocation))
        method = (
            None
            if self.search_method is None
            else str(self.search_method).lower()
        )
        if method not in {None, "uniform", "random", "mcts"}:
            raise ValueError(f"unsupported Phase 7 search method: {method}")
        if self.invocation is InvocationKind.NEVER:
            if method is not None or self.rollout_budget is not None:
                raise ValueError("fixed Phase 7 policy must not search")
        else:
            if method is None or self.rollout_budget is None:
                raise ValueError("searching Phase 7 policy needs a budget")
            if int(self.rollout_budget) <= 0:
                raise ValueError("rollout budget must be positive")
        if int(self.search_depth) not in {1, 2}:
            raise ValueError("Phase 7 supports only Depth-1/Depth-2")
        if self.initial_recipe_mode not in {
            "current",
            "best_fixed",
            "context_best_fixed",
        }:
            raise ValueError("unknown initial recipe mode")
        if self.runtime_semantics not in {
            "warm_keep_cold_switch",
            "cold_reselection_at_search",
        }:
            raise ValueError("unknown runtime semantics")
        object.__setattr__(self, "search_method", method)
        object.__setattr__(
            self,
            "rollout_budget",
            (
                None
                if self.rollout_budget is None
                else int(self.rollout_budget)
            ),
        )
        object.__setattr__(self, "periodic_steps", int(self.periodic_steps))
        object.__setattr__(self, "search_seed", int(self.search_seed))
        object.__setattr__(self, "search_depth", int(self.search_depth))
        object.__setattr__(
            self,
            "study_tags",
            tuple(sorted(str(item) for item in self.study_tags)),
        )

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "invocation": self.invocation.value,
            "search_method": self.search_method,
            "rollout_budget": self.rollout_budget,
            "periodic_steps": self.periodic_steps,
            "search_seed": self.search_seed,
            "search_depth": self.search_depth,
            "initial_recipe_mode": self.initial_recipe_mode,
            "runtime_semantics": self.runtime_semantics,
            "study_tags": list(self.study_tags),
        }


def _context_disturbance_assignments() -> dict[str, str]:
    context_ids = [
        f"{workload.family}|{topology.family}"
        for workload in phase7_workloads()
        for topology in formal_topologies()
    ]
    ordered = sorted(
        context_ids,
        key=lambda item: canonical_hash(
            {
                "generator": PHASE7_TAPE_GENERATOR_ID,
                "context": item,
            }
        ),
    )
    families = (
        ["processing_variation"] * 18
        + ["transport_obstacle"] * 6
        + ["future_agv_recovery"] * 6
        + ["combined_transport_recovery"] * 6
    )
    return dict(zip(ordered, families))


def phase7_episode_specs() -> tuple[Phase7EpisodeSpec, ...]:
    disturbance_by_context = _context_disturbance_assignments()
    specs = []
    index = 0
    for workload in phase7_workloads():
        for topology in formal_topologies():
            context_id = f"{workload.family}|{topology.family}"
            families = (
                "no_failure",
                disturbance_by_context[context_id],
            )
            for slot, family in enumerate(families):
                failure_class = (
                    "failure_recovery"
                    if family in {
                        "future_agv_recovery",
                        "combined_transport_recovery",
                    }
                    else "no_failure"
                )
                specs.append(
                    Phase7EpisodeSpec(
                        episode_index=index,
                        topology=topology,
                        workload=workload,
                        tape_profile=Phase7TapeProfile(
                            tape_id=f"tape-{slot}-{family}",
                            tape_family=family,
                            failure_class=failure_class,
                        ),
                        environment_seed=17000 + 53 * index,
                    )
                )
                index += 1
    if len(specs) != PHASE7_EPISODE_COUNT:
        raise RuntimeError("Phase 7 must define exactly 72 episodes")
    return tuple(specs)


def phase7_policy_matrix() -> tuple[Phase7PolicyConfig, ...]:
    policies = (
        Phase7PolicyConfig(
            "never_current",
            InvocationKind.NEVER,
            None,
            None,
            study_tags=("frequency", "main", "no_failure"),
        ),
        Phase7PolicyConfig(
            "best_fixed",
            InvocationKind.NEVER,
            None,
            None,
            initial_recipe_mode="best_fixed",
            study_tags=("depth", "main", "no_failure"),
        ),
        Phase7PolicyConfig(
            "context_best_fixed",
            InvocationKind.NEVER,
            None,
            None,
            initial_recipe_mode="context_best_fixed",
            study_tags=("main",),
        ),
        Phase7PolicyConfig(
            "one_shot_mcts_b8",
            InvocationKind.ONCE,
            "mcts",
            8,
            study_tags=("depth",),
        ),
        Phase7PolicyConfig(
            "periodic30_depth1_mcts_b8",
            InvocationKind.PERIODIC,
            "mcts",
            8,
            search_depth=1,
            study_tags=("depth",),
        ),
        Phase7PolicyConfig(
            "periodic30_uniform_b8",
            InvocationKind.PERIODIC,
            "uniform",
            8,
            study_tags=("backend", "depth", "main"),
        ),
        Phase7PolicyConfig(
            PHASE7_PROPOSED_POLICY_ID,
            InvocationKind.PERIODIC,
            "mcts",
            8,
            study_tags=(
                "backend",
                "continuity",
                "depth",
                "frequency",
                "main",
                "no_failure",
                "proposed",
            ),
        ),
        Phase7PolicyConfig(
            "always_mcts_b8",
            InvocationKind.ALWAYS,
            "mcts",
            8,
            study_tags=("depth", "frequency", "main", "no_failure"),
        ),
        Phase7PolicyConfig(
            "periodic30_random_b8",
            InvocationKind.PERIODIC,
            "random",
            8,
            study_tags=("backend",),
        ),
        Phase7PolicyConfig(
            "periodic10_mcts_b8",
            InvocationKind.PERIODIC,
            "mcts",
            8,
            periodic_steps=10,
            study_tags=("frequency",),
        ),
        Phase7PolicyConfig(
            "periodic20_mcts_b8",
            InvocationKind.PERIODIC,
            "mcts",
            8,
            periodic_steps=20,
            study_tags=("frequency",),
        ),
        Phase7PolicyConfig(
            "periodic40_mcts_b8",
            InvocationKind.PERIODIC,
            "mcts",
            8,
            periodic_steps=40,
            study_tags=("frequency",),
        ),
        Phase7PolicyConfig(
            "periodic30_stateless_mcts_b8",
            InvocationKind.PERIODIC,
            "mcts",
            8,
            runtime_semantics="cold_reselection_at_search",
            study_tags=("continuity",),
        ),
    )
    if len(policies) != PHASE7_POLICY_COUNT:
        raise RuntimeError("Phase 7 must define exactly 13 policies")
    if next(
        policy
        for policy in policies
        if policy.policy_id == PHASE7_PROPOSED_POLICY_ID
    ).periodic_steps != 30:
        raise RuntimeError("the proposed Phase 7 period must remain 30")
    return policies


def optimization_recipes() -> tuple[SolverRecipe, ...]:
    recipes = phase6_optimization_recipes()
    if tuple(item.recipe_id for item in recipes) != OPTIMIZATION_RECIPE_IDS:
        raise RuntimeError("Phase 7 candidate recipe pool drifted")
    return recipes


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def development_baseline_selection() -> dict[str, Any]:
    payload = json.loads(
        DEVELOPMENT_FACTORIAL_DATASET.read_text(encoding="utf-8")
    )
    records = [
        row
        for row in payload["records"]
        if row["recipe_id"] in OPTIMIZATION_RECIPE_IDS
    ]
    if not records or any(
        row["source_split"] != "development_only" for row in records
    ):
        raise RuntimeError("fixed baselines require development-only records")

    def ranked(rows):
        by_recipe = {}
        for recipe_id in OPTIMIZATION_RECIPE_IDS:
            values = [
                float(row["terminal_makespan"])
                for row in rows
                if row["recipe_id"] == recipe_id
            ]
            if not values:
                raise RuntimeError(
                    f"development baseline lacks {recipe_id}"
                )
            by_recipe[recipe_id] = mean(values)
        return [
            {
                "recipe_id": recipe_id,
                "mean_terminal_makespan": score,
            }
            for recipe_id, score in sorted(
                by_recipe.items(),
                key=lambda item: (item[1], item[0]),
            )
        ]

    global_ranking = ranked(records)
    context_rankings = {}
    for workload_id in sorted({row["workload_id"] for row in records}):
        context_rankings[workload_id] = ranked(
            [row for row in records if row["workload_id"] == workload_id]
        )
    best_by_development_context = {
        workload_id: ranking[0]["recipe_id"]
        for workload_id, ranking in context_rankings.items()
    }
    best_by_phase7_workload = {
        workload.family: best_by_development_context[
            DEVELOPMENT_CONTEXT_BY_SCALE[WORKLOAD_SCALE[workload.family]]
        ]
        for workload in phase7_workloads()
    }
    result = {
        "schema_version": "skycausal.phase7-baseline-selection.v1",
        "selection_split": "development_only",
        "formal_outcomes_used": False,
        "source_path": str(
            DEVELOPMENT_FACTORIAL_DATASET.relative_to(REPO_ROOT)
        ),
        "source_sha256": _sha256(DEVELOPMENT_FACTORIAL_DATASET),
        "source_semantic_hash": payload["semantic_hash"],
        "candidate_recipe_ids": list(OPTIMIZATION_RECIPE_IDS),
        "global_ranking": global_ranking,
        "global_best_recipe_id": global_ranking[0]["recipe_id"],
        "development_context_rankings": context_rankings,
        "development_context_by_scale": dict(
            sorted(DEVELOPMENT_CONTEXT_BY_SCALE.items())
        ),
        "phase7_context_feature": "workload_family_static_scale",
        "phase7_context_best_recipe_by_workload": dict(
            sorted(best_by_phase7_workload.items())
        ),
        "online_state_features_used": [],
    }
    result["selection_hash"] = canonical_hash(result)
    return result


def initial_recipe_id(
    policy: Phase7PolicyConfig,
    spec: Phase7EpisodeSpec,
    baseline_selection: Mapping[str, Any],
) -> str:
    if policy.initial_recipe_mode == "current":
        return CURRENT_RECIPE_ID
    if policy.initial_recipe_mode == "best_fixed":
        return str(baseline_selection["global_best_recipe_id"])
    return str(
        baseline_selection["phase7_context_best_recipe_by_workload"][
            spec.workload.family
        ]
    )


def _config(spec: Phase7EpisodeSpec) -> dict[str, Any]:
    topology = spec.topology
    return {
        "id": spec.workload_id,
        "name": f"Phase 7 {spec.episode_index:02d}",
        "version": "1.0.0",
        "topology": topology.topology_dict(),
        "agvs": [
            {
                "id": index,
                "name": f"Phase 7 AGV {index}",
                "initialLocation": list(position),
                "velocity": 1.0,
                "capacity": 1,
                "status": "IDLE",
            }
            for index, position in enumerate(topology.agv_positions)
        ],
        "jobs": {"job_list": deepcopy(list(spec.workload.jobs))},
        "simulation_control": {
            "max_steps": PHASE7_TERMINAL_MAX_STEPS,
            "step_interval_seconds": 0.0,
        },
        "exception_config": {
            "enabled": False,
            "preset": "no_event",
        },
    }


def _processing_entries(env, spec: Phase7EpisodeSpec):
    seed = int(
        canonical_hash(
            {
                "generator": PHASE7_TAPE_GENERATOR_ID,
                "episode_id": spec.episode_id,
                "family": spec.tape_profile.tape_family,
            }
        )[:16],
        16,
    )
    rng = random.Random(seed)
    family = spec.tape_profile.tape_family
    rows = []
    for job in env.pogema_env.jobs:
        for operation in job.ops:
            options = operation.machine_options_with_time or [
                (machine_id, operation.proc_time)
                for machine_id in operation.machine_options
            ]
            for machine_id, value in options:
                if family == "no_failure":
                    factor = rng.uniform(0.995, 1.005)
                else:
                    factor = rng.uniform(0.80, 1.20)
                rows.append(
                    {
                        "job_id": int(job.job_id),
                        "op_id": int(operation.op_id),
                        "machine_id": int(machine_id),
                        "value": float(value) * factor,
                    }
                )
    return tuple(rows)


def _obstacle_cell(env, spec: Phase7EpisodeSpec) -> tuple[int, int]:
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
        raise RuntimeError(f"{spec.episode_id} has no obstacle candidate")
    ordered = sorted(candidates)
    index = int(canonical_hash(spec.identity())[:8], 16) % min(
        12,
        len(ordered),
    )
    _distance, x, y = ordered[index]
    return int(x), int(y)


def _exception_events(env, spec: Phase7EpisodeSpec):
    family = spec.tape_profile.tape_family
    if family in {"no_failure", "processing_variation"}:
        return ()
    obstacle = _obstacle_cell(env, spec)
    if family == "transport_obstacle":
        return (
            {
                "step_offset": 18,
                "type": "temporary_obstacle",
                "cell": list(obstacle),
                "duration_steps": 7,
                "reason": "phase7_transport_obstacle",
            },
        )
    agv_id = 1 + (
        int(canonical_hash(spec.episode_id)[:8], 16)
        % (len(spec.topology.agv_positions) - 1)
    )
    agv = {
        "step_offset": 16,
        "type": "agv_breakdown",
        "agv_id": agv_id,
        "duration_steps": 5,
        "reason": "phase7_future_agv_recovery",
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
                "reason": "phase7_combined_transport_recovery",
            },
        )
    raise ValueError(f"unknown Phase 7 Tape family: {family}")


def materialize_episode(
    spec: Phase7EpisodeSpec,
    *,
    catalog,
    active_recipe: SolverRecipe,
):
    with preserve_process_rng():
        random.seed(spec.environment_seed)
        np.random.seed(spec.environment_seed)
        config = _config(spec)
        env = create_env_from_config(
            deepcopy(config),
            mapf_algorithm="reservation_astar",
        )
        env.reset(seed=spec.environment_seed)
        env.exception_injector.set_exogenous_seed(spec.environment_seed)
        tape = ExogenousTape(
            exception_events=_exception_events(env, spec),
            processing_times=_processing_entries(env, spec),
            strict_processing_times=True,
        )
        runtime = RecipeRuntime(active_recipe, catalog=catalog)
        root = SearchNodeState(
            env_snapshot=env.export_snapshot(),
            active_recipe=active_recipe,
            runtime_snapshot=runtime.export_snapshot(),
            tape_hash=tape.digest,
            tape_offset=0,
            physical_step=int(env.env_timeline),
            search_depth=0,
        )
    identity = {
        **spec.identity(),
        "workload_generator_id": PHASE7_WORKLOAD_GENERATOR_ID,
        "map_generator_id": PHASE7_MAP_GENERATOR_ID,
        "tape_generator_id": PHASE7_TAPE_GENERATOR_ID,
        "initial_physical_snapshot_hash": root.env_snapshot_hash,
        "canonical_initial_runtime_hash": root.runtime_snapshot.digest,
        "canonical_initial_recipe_id": active_recipe.recipe_id,
        "tape_hash": tape.digest,
        "exception_events": deepcopy(list(tape.exception_events)),
        "processing_entry_count": len(tape.processing_times),
    }
    identity["episode_identity_hash"] = canonical_hash(identity)
    return env, tape, root, identity


def replay_episode_ids() -> tuple[str, ...]:
    workloads = phase7_workloads()
    topologies = formal_topologies()
    workload_index = {
        workload.family: index
        for index, workload in enumerate(workloads)
    }
    topology_index = {
        topology.family: index
        for index, topology in enumerate(topologies)
    }
    by_context = {}
    for spec in phase7_episode_specs():
        key = (spec.workload.family, spec.topology.family)
        by_context.setdefault(key, []).append(spec)
    selected = []
    for key, specs in sorted(by_context.items()):
        workload_id, topology_id = key
        row = workload_index[workload_id]
        column = topology_index[topology_id]
        if (column - row) % 6 not in {0, 1, 2, 3}:
            continue
        wanted_family = (
            next(
                spec.tape_profile.tape_family
                for spec in specs
                if spec.tape_profile.tape_family != "no_failure"
            )
            if (row + column) % 2 == 0
            else "no_failure"
        )
        selected.append(
            next(
                spec.episode_id
                for spec in specs
                if spec.tape_profile.tape_family == wanted_family
            )
        )
    selected_specs = [
        spec
        for spec in phase7_episode_specs()
        if spec.episode_id in set(selected)
    ]
    workload_counts = {
        workload.family: sum(
            spec.workload.family == workload.family
            for spec in selected_specs
        )
        for workload in workloads
    }
    topology_counts = {
        topology.family: sum(
            spec.topology.family == topology.family
            for spec in selected_specs
        )
        for topology in topologies
    }
    tape_families = {
        spec.tape_profile.tape_family for spec in selected_specs
    }
    if (
        len(selected) != 24
        or set(workload_counts.values()) != {4}
        or set(topology_counts.values()) != {4}
        or tape_families
        != {
            "no_failure",
            "processing_variation",
            "transport_obstacle",
            "future_agv_recovery",
            "combined_transport_recovery",
        }
    ):
        raise RuntimeError("Phase 7 replay subset lost stratified coverage")
    return tuple(sorted(selected))


def protocol_core() -> dict[str, Any]:
    specs = phase7_episode_specs()
    policies = phase7_policy_matrix()
    family_counts = {}
    for spec in specs:
        family = spec.tape_profile.tape_family
        family_counts[family] = family_counts.get(family, 0) + 1
    return {
        "schema_version": PHASE7_PROTOCOL_SCHEMA_VERSION,
        "run_kind": "paper_grade_formal_test",
        "episode_count": len(specs),
        "policy_count": len(policies),
        "expected_row_count": len(specs) * len(policies),
        "workload_families": [
            item.family for item in phase7_workloads()
        ],
        "topology_families": [
            item.family for item in formal_topologies()
        ],
        "tape_family_counts": dict(sorted(family_counts.items())),
        "no_failure_episode_count": sum(
            item.tape_profile.failure_class == "no_failure"
            for item in specs
        ),
        "optimization_recipe_ids": list(OPTIMIZATION_RECIPE_IDS),
        "proposed_policy_id": PHASE7_PROPOSED_POLICY_ID,
        "frozen_method": {
            "invocation": "periodic",
            "periodic_steps": 30,
            "search_method": "mcts",
            "rollout_budget": 8,
            "search_depth": 2,
            "search_horizon_steps": PHASE7_SEARCH_HORIZON_STEPS,
            "leaf_evaluation": "terminal",
            "mcts_exploration_constant": (
                PHASE7_MCTS_EXPLORATION_CONSTANT
            ),
            "mcts_root_selection": PHASE7_MCTS_ROOT_SELECTION,
            "commit": "first_action_only",
            "runtime_semantics": "warm_keep_cold_switch",
        },
        "controller": {
            "monitor_window_steps": PHASE7_MONITOR_WINDOW_STEPS,
            "decision_interval_steps": PHASE7_DECISION_INTERVAL_STEPS,
            "terminal_max_steps": PHASE7_TERMINAL_MAX_STEPS,
            "objective": "terminal_makespan_with_explicit_censoring",
            "nonterminal_outcome": {
                "terminal_makespan": None,
                "closed_loop_cost_field": "evaluation_makespan",
                "penalty": (
                    "initial_step + terminal_max_steps + 1000"
                ),
                "reporting": (
                    "completion_rate_and_terminal_only_makespan"
                ),
            },
        },
        "statistics": {
            "closed_loop_unit": "episode",
            "causal_unit": "state",
            "aggregate": "arithmetic_mean",
            "primary_comparison_metric": (
                "penalized_closed_loop_cost"
            ),
            "terminal_metric": (
                "completion_rate_and_terminal_only_makespan"
            ),
            "bootstrap_seed": PHASE7_BOOTSTRAP_SEED,
            "bootstrap_samples": PHASE7_BOOTSTRAP_SAMPLES,
        },
        "replay_episode_ids": list(replay_episode_ids()),
        "forbidden_work": [
            "causal_uct",
            "learned_trigger",
            "reinforcement_learning",
            "neural_value",
            "depth3_main_method",
            "new_online_search_algorithm",
            "phase8",
        ],
    }
