"""Frozen Phase 6 episodes and policy matrix."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import random
from typing import Any

import numpy as np

from experiment.skycausal.counterfactual_evaluation import (
    RecipeRuntime,
    preserve_process_rng,
)
from experiment.skycausal.phase5a.workloads import (
    Phase5WorkloadSpec,
    phase5_workloads,
)
from experiment.skycausal.phase6.controller.invocation_policy import (
    InvocationKind,
)
from experiment.skycausal.phase6.controller.online_controller import (
    OnlinePolicyConfig,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
    SolverRecipe,
    canonical_hash,
)
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


PHASE6_PROTOCOL_SCHEMA_VERSION = "skycausal.phase6-protocol.v1"
MONITOR_WINDOW_STEPS = 10
DECISION_INTERVAL_STEPS = 10
SEARCH_HORIZON_STEPS = 50
MCTS_EXPLORATION_CONSTANT = 4.0
MCTS_ROOT_SELECTION = "mean_value"
OPTIMIZATION_RECIPE_IDS = (
    "recipe.greedy_nearest_liveness",
    "recipe.greedy_nearest_resastar",
    "recipe.greedy_hungarian_resastar",
    "recipe.greedy_urgency_resastar",
)


@dataclass(frozen=True)
class TapeProfile:
    tape_id: str
    failure_class: str
    processing_profile: str
    exception_events: tuple[dict[str, Any], ...] = ()


TAPE_PROFILES = (
    TapeProfile("nf_baseline", "no_failure", "baseline"),
    TapeProfile("nf_machine0_slow", "no_failure", "machine0_slow"),
    TapeProfile("nf_machine1_slow", "no_failure", "machine1_slow"),
    TapeProfile("nf_job_mix", "no_failure", "job_mix"),
    TapeProfile(
        "failure_agv_early",
        "failure_recovery",
        "baseline",
        (
            {
                "step_offset": 25,
                "type": "agv_breakdown",
                "agv_id": 0,
                "duration_steps": 5,
            },
        ),
    ),
    TapeProfile(
        "failure_agv_late",
        "failure_recovery",
        "job_mix",
        (
            {
                "step_offset": 45,
                "type": "agv_breakdown",
                "agv_id": 1,
                "duration_steps": 6,
            },
        ),
    ),
    TapeProfile(
        "failure_machine_early",
        "failure_recovery",
        "baseline",
        (
            {
                "step_offset": 25,
                "type": "machine_breakdown",
                "machine_id": 0,
                "duration_steps": 12,
            },
        ),
    ),
    TapeProfile(
        "failure_combined_late",
        "failure_recovery",
        "machine1_slow",
        (
            {
                "step_offset": 35,
                "type": "machine_breakdown",
                "machine_id": 1,
                "duration_steps": 12,
            },
            {
                "step_offset": 50,
                "type": "agv_breakdown",
                "agv_id": 0,
                "duration_steps": 5,
            },
        ),
    ),
)


@dataclass(frozen=True)
class Phase6EpisodeSpec:
    episode_id: str
    workload: Phase5WorkloadSpec
    tape_profile: TapeProfile
    environment_seed: int

    @property
    def state_category(self) -> str:
        return f"{self.workload.family}:{self.tape_profile.tape_id}"

    def identity(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "workload": self.workload.identity_dict(),
            "tape_id": self.tape_profile.tape_id,
            "failure_class": self.tape_profile.failure_class,
            "processing_profile": self.tape_profile.processing_profile,
            "exception_events": deepcopy(
                list(self.tape_profile.exception_events)
            ),
            "environment_seed": self.environment_seed,
        }


def formal_episodes(repo_root) -> tuple[Phase6EpisodeSpec, ...]:
    episodes = []
    for workload_index, workload in enumerate(phase5_workloads(repo_root)):
        for tape_index, profile in enumerate(TAPE_PROFILES):
            episodes.append(
                Phase6EpisodeSpec(
                    episode_id=(
                        f"phase6-{workload.scale}-{profile.tape_id}"
                    ),
                    workload=workload,
                    tape_profile=profile,
                    environment_seed=4200 + 100 * workload_index + tape_index,
                )
            )
    return tuple(episodes)


def policy_matrix() -> tuple[OnlinePolicyConfig, ...]:
    policies = [
        OnlinePolicyConfig(
            "never",
            InvocationKind.NEVER,
            None,
            None,
        )
    ]
    for budget in (4, 8, 16):
        policies.extend(
            (
                OnlinePolicyConfig(
                    f"periodic20_uniform_b{budget}",
                    InvocationKind.PERIODIC,
                    "uniform",
                    budget,
                    periodic_steps=20,
                ),
                OnlinePolicyConfig(
                    f"periodic20_mcts_b{budget}",
                    InvocationKind.PERIODIC,
                    "mcts",
                    budget,
                    periodic_steps=20,
                ),
            )
        )
    for budget in (8, 16):
        policies.extend(
            (
                OnlinePolicyConfig(
                    f"rule_trigger_mcts_b{budget}",
                    InvocationKind.RULE_TRIGGER_V1,
                    "mcts",
                    budget,
                ),
                OnlinePolicyConfig(
                    f"always_mcts_b{budget}",
                    InvocationKind.ALWAYS,
                    "mcts",
                    budget,
                ),
            )
        )
    for period in (10, 30, 40):
        policies.append(
            OnlinePolicyConfig(
                f"periodic{period}_mcts_b8",
                InvocationKind.PERIODIC,
                "mcts",
                8,
                periodic_steps=period,
            )
        )
    result = tuple(policies)
    if len(result) != 14:
        raise RuntimeError("Phase 6 policy matrix must contain 14 policies")
    return result


def oracle_policy() -> OnlinePolicyConfig:
    return OnlinePolicyConfig(
        "always_exact_depth2",
        InvocationKind.ALWAYS,
        "exact",
        None,
    )


def oracle_subset_ids() -> tuple[str, ...]:
    return (
        "phase6-small-nf_baseline",
        "phase6-medium-nf_machine0_slow",
        "phase6-large_pilot-nf_job_mix",
        "phase6-large_pilot-failure_combined_late",
    )


def optimization_recipes() -> tuple[SolverRecipe, ...]:
    by_id = {
        recipe.recipe_id: recipe
        for recipe in ResearchCandidateAllowlist.phase3_default().recipes
    }
    return tuple(by_id[recipe_id] for recipe_id in OPTIMIZATION_RECIPE_IDS)


def _processing_factor(
    profile: str,
    *,
    job_id: int,
    machine_id: int,
) -> float:
    if profile == "baseline":
        return 1.0
    if profile == "machine0_slow":
        return 1.25 if machine_id == 0 else 1.0
    if profile == "machine1_slow":
        return 1.25 if machine_id == 1 else 1.0
    if profile == "job_mix":
        return 1.15 if job_id % 2 else 0.9
    raise ValueError(f"unknown processing profile: {profile}")


def processing_tape(env, profile: TapeProfile) -> ExogenousTape:
    processing_times = []
    for job in env.pogema_env.jobs:
        for operation in job.ops:
            options = operation.machine_options_with_time or [
                (machine_id, operation.proc_time)
                for machine_id in operation.machine_options
            ]
            for machine_id, value in options:
                processing_times.append(
                    {
                        "job_id": int(job.job_id),
                        "op_id": int(operation.op_id),
                        "machine_id": int(machine_id),
                        "value": float(value)
                        * _processing_factor(
                            profile.processing_profile,
                            job_id=int(job.job_id),
                            machine_id=int(machine_id),
                        ),
                    }
                )
    return ExogenousTape(
        exception_events=profile.exception_events,
        processing_times=tuple(processing_times),
        strict_processing_times=True,
    )


def materialize_episode(
    spec: Phase6EpisodeSpec,
    *,
    catalog,
    active_recipe: SolverRecipe,
):
    with preserve_process_rng():
        random.seed(spec.environment_seed)
        np.random.seed(spec.environment_seed)
        env = create_env_from_config(
            deepcopy(spec.workload.config),
            mapf_algorithm="reservation_astar",
        )
        env.reset(seed=spec.environment_seed)
        env.exception_injector.set_exogenous_seed(spec.environment_seed)
        tape = processing_tape(env, spec.tape_profile)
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
        "workload_hash": spec.workload.workload_hash,
        "initial_physical_snapshot_hash": root.env_snapshot_hash,
        "initial_runtime_hash": root.runtime_snapshot.digest,
        "tape_hash": tape.digest,
        "active_recipe_hash": active_recipe.recipe_hash,
        "map_topology_hash": canonical_hash(
            spec.workload.config["topology"]
        ),
    }
    identity["episode_identity_hash"] = canonical_hash(identity)
    return env, tape, root, identity


def protocol_signature(repo_root) -> dict[str, Any]:
    episodes = formal_episodes(repo_root)
    policies = policy_matrix()
    return {
        "schema_version": PHASE6_PROTOCOL_SCHEMA_VERSION,
        "episodes": [item.identity() for item in episodes],
        "policies": [item.to_dict() for item in policies],
        "oracle_subset_ids": list(oracle_subset_ids()),
        "frozen_config": {
            "monitor_window_steps": MONITOR_WINDOW_STEPS,
            "decision_interval_steps": DECISION_INTERVAL_STEPS,
            "search_horizon_steps": SEARCH_HORIZON_STEPS,
            "trigger_opportunity_threshold": 0.4,
            "trigger_release_threshold": 0.24,
            "trigger_cooldown_steps": 20,
            "mcts_depth": 2,
            "mcts_exploration_constant": MCTS_EXPLORATION_CONSTANT,
            "mcts_root_selection": MCTS_ROOT_SELECTION,
            "leaf_evaluation": "terminal",
        },
        "episode_count": len(episodes),
        "no_failure_episode_count": sum(
            item.tape_profile.failure_class == "no_failure"
            for item in episodes
        ),
        "policy_count": len(policies),
        "optimization_recipe_ids": list(OPTIMIZATION_RECIPE_IDS),
    }
