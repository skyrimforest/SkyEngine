import json
from pathlib import Path

from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
)
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)
from sky_executor.grid_factory.factory.snapshot import ExogenousTape
from test.env_test.test_exception_injector import make_env


REPO_ROOT = Path(__file__).resolve().parents[2]


def make_tiny_online_env():
    config_path = (
        REPO_ROOT / "dataset/minimal/factory/tiny_online.json"
    )
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    env = create_env_from_config(
        config,
        mapf_algorithm="reservation_astar",
    )
    env.reset(seed=42)
    return env


def make_phase3_env():
    grid = [
        [1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 1],
    ]
    env = make_env(
        [],
        grid=grid,
        num_agents=2,
        machine_positions=[(1, 1), (5, 5)],
        custom_jobs=[
            [([0, 1], 3), ([1, 0], 2)],
            [([1, 0], 2), ([0, 1], 3)],
            [([0, 1], 2), ([1, 0], 2)],
        ],
    )
    env.reset(seed=7)
    return env


def make_phase3_protocol_env():
    config_path = (
        REPO_ROOT
        / "experiment/skycausal/protocols/phase3_multi_factory_v0.json"
    )
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    env = create_env_from_config(
        config,
        mapf_algorithm="reservation_astar",
    )
    env.reset(seed=42)
    return env


def processing_tape(env, *, exception_events=()):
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
                        "value": float(value),
                    }
                )
    return ExogenousTape(
        exception_events=tuple(exception_events),
        processing_times=tuple(processing_times),
        strict_processing_times=True,
    )


def advance_to_midstate(env, steps=3):
    coordinator = Coordinator(
        job_solver="greedy",
        assigner="nearest",
        route_solver="reservation_astar",
        job_solver_kwargs={"priority_rule": "SPT"},
        route_solver_kwargs={"seed": 42, "max_time": 128},
    )
    observation = env.observe()
    for _ in range(steps):
        actions = coordinator.decide(observation)
        observation, _rewards, terminations, _truncations, _info = (
            env.step(actions)
        )
        if terminations.get("job_done", False):
            break
    return observation


def three_recipe_allowlist():
    recipes = ResearchCandidateAllowlist.phase3_default().recipes
    return ResearchCandidateAllowlist(
        recipes=(recipes[0], recipes[3], recipes[-1])
    )
