import hashlib
import json
import pickle
from copy import deepcopy
from pathlib import Path

import pytest

from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)
from sky_executor.grid_factory.factory.snapshot import (
    EXOGENOUS_TAPE_SCHEMA_VERSION,
    ExogenousTape,
    SnapshotValidationError,
)


MINIMAL_CONFIG = (
    Path(__file__).parents[2]
    / "dataset"
    / "minimal"
    / "factory"
    / "tiny_online.json"
)


def _coordinator():
    return Coordinator(
        job_solver="greedy",
        route_solver="reservation_astar",
        assigner="nearest",
    )


def _environment():
    with MINIMAL_CONFIG.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    config["processing_time_config"] = {
        "enabled": True,
        "random_seed": 91,
        "default_distribution": {
            "dist": "multiplier_uniform",
            "low": 0.5,
            "high": 1.5,
        },
    }
    return create_env_from_config(config, mapf_algorithm="astar")


def _digest(value) -> str:
    return hashlib.sha256(
        pickle.dumps(value, protocol=4)
    ).hexdigest()


def _task_signature(task):
    if task is None:
        return None
    return (
        int(task.task_id),
        int(task.job_id),
        int(task.op_id),
        tuple(task.source) if task.source is not None else None,
        (
            tuple(task.destination)
            if task.destination is not None
            else None
        ),
        float(task.pickup_time),
        float(task.finish_time),
    )


def _action_signature(actions):
    assignments = actions["assign_actions"]["assignments"]
    return {
        "agent_actions": tuple(actions["agent_actions"]),
        "assignments": tuple(
            (int(agent_id), _task_signature(task))
            for agent_id, task in sorted(assignments.items())
        ),
        "job_action_hash": _digest(actions["job_actions"]),
    }


def _run_trace(env, coordinator, steps=20):
    observation = env.observe()
    trace = []
    for _ in range(steps):
        actions = coordinator.decide(observation)
        action_signature = _action_signature(actions)
        (
            observation,
            rewards,
            terminations,
            truncations,
            info,
        ) = env.step(actions)
        snapshot = env.export_snapshot(coordinator=coordinator)
        trace.append(
            {
                "step": int(env.env_timeline),
                "actions": action_signature,
                "events": deepcopy(info["events"]),
                "rewards": deepcopy(rewards),
                "terminations": deepcopy(terminations),
                "truncations": deepcopy(truncations),
                "metrics": deepcopy(info["metrics"]),
                "snapshot_hash": env.snapshot_hash(snapshot),
            }
        )
    return trace


def _tape():
    processing_times = []
    values = {
        (0, 0, 0): 17,
        (0, 0, 1): 19,
        (0, 1, 0): 14,
        (0, 1, 1): 13,
        (0, 2, 0): 11,
    }
    for (job_id, op_id, machine_id), value in values.items():
        processing_times.append(
            {
                "job_id": job_id,
                "op_id": op_id,
                "machine_id": machine_id,
                "value": value,
            }
        )
    return ExogenousTape(
        schema_version=EXOGENOUS_TAPE_SCHEMA_VERSION,
        exception_events=(
            {
                "step_offset": 3,
                "type": "machine_breakdown",
                "machine_id": 0,
                "duration_steps": 3,
                "reason": "phase1-tape",
            },
            {
                "step_offset": 11,
                "type": "agv_breakdown",
                "agv_id": 0,
                "duration_steps": 2,
                "reason": "phase1-tape",
            },
        ),
        processing_times=tuple(processing_times),
    )


def test_snapshot_replay_is_identical_for_twenty_steps():
    env = _environment()
    observation, _ = env.reset(seed=42)
    coordinator = _coordinator()

    for _ in range(5):
        actions = coordinator.decide(observation)
        observation, *_ = env.step(actions)

    runtime_state = {
        "pending_insert_request_ids": ["insert-17"],
        "current_combo": {
            "job_solver": "greedy",
            "assigner": "nearest",
            "route_solver": "reservation_astar",
        },
    }
    branch_point = env.export_snapshot(
        coordinator=coordinator,
        runtime_state=runtime_state,
    )
    branch_hash = env.snapshot_hash(branch_point)
    tape = _tape()

    env.import_snapshot(branch_point, coordinator=coordinator)
    env.apply_exogenous_tape(tape)
    first = _run_trace(env, coordinator)

    env.import_snapshot(branch_point, coordinator=coordinator)
    env.apply_exogenous_tape(tape.to_dict())
    second = _run_trace(env, coordinator)

    cloned_coordinator = _coordinator()
    cloned_env = env.clone_from_snapshot(
        branch_point,
        coordinator=cloned_coordinator,
    )
    cloned_env.apply_exogenous_tape(tape)
    cloned = _run_trace(cloned_env, cloned_coordinator)

    assert first == second == cloned
    assert env.snapshot_hash(branch_point) == branch_hash
    assert branch_point["runtime_state"] == runtime_state
    assert tape.digest == ExogenousTape.from_dict(tape.to_dict()).digest
    json_round_trip = json.loads(
        json.dumps(tape.to_dict(), sort_keys=True)
    )
    assert tape.digest == ExogenousTape.from_dict(json_round_trip).digest

    event_types = {
        event["type"]
        for row in first
        for event in row["events"]
    }
    assert "machine_breakdown" in event_types
    assert "agv_breakdown" in event_types
    assert not event_types - {
        "machine_breakdown",
        "machine_recovery",
        "agv_breakdown",
        "agv_recovery",
    }
    first_operation = env.pogema_env.jobs[0].ops[0]
    assert first_operation.sampled_proc_time == 17
    assert first_operation.processing_time_distribution == {
        "dist": "exogenous_tape",
        "job_id": 0,
        "op_id": 0,
        "machine_id": 0,
    }


def test_snapshot_round_trip_preserves_hash_and_runtime_state():
    env = _environment()
    env.reset(seed=42)
    coordinator = _coordinator()
    snapshot = env.export_snapshot(
        coordinator=coordinator,
        runtime_state={"current_combo": {"route_solver": "reservation_astar"}},
    )
    expected_hash = env.snapshot_hash(snapshot)

    env.import_snapshot(snapshot, coordinator=coordinator)
    restored = env.export_snapshot(coordinator=coordinator)

    assert env.snapshot_hash(restored) == expected_hash
    assert restored["runtime_state"] == snapshot["runtime_state"]


def test_snapshot_schema_and_tape_are_strictly_validated():
    env = _environment()
    env.reset(seed=42)
    snapshot = env.export_snapshot()
    snapshot["schema_version"] = "unsupported"

    with pytest.raises(SnapshotValidationError):
        env.import_snapshot(snapshot)

    with pytest.raises(SnapshotValidationError):
        ExogenousTape(
            exception_events=(
                {
                    "step_offset": 0,
                    "type": "machine_breakdown",
                    "machine_id": 0,
                },
            )
        )
