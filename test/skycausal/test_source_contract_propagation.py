"""P1a source-contract propagation tests.

Validates the chain config.jobs.job_list -> JobConfig.custom_job_metadata
-> generate_jobs -> GridFactoryEnv.init_jobs -> reset -> pogema_env.jobs.

Reference: REPRESENTATION_V2_P1_DESIGN.md section 4 and
REPRESENTATION_V2_P0_AUDIT.md section 4 (source-contract defect).
"""

import pytest

from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)
from sky_executor.grid_factory.factory.Utils.job import generate_jobs
from sky_executor.grid_factory.factory.Utils.structure import JobConfig


def _topology():
    return {
        "gridWidth": 8,
        "gridHeight": 8,
        "zones": [],
        "machines": {
            f"machine-{index}": {
                "id": f"machine-{index}",
                "name": f"Machine {index}",
                "location": list(position),
                "size": [1, 1],
                "status": "IDLE",
            }
            for index, position in enumerate(
                [(2, 2), (5, 2), (3, 5)]
            )
        },
        "waypoints": {},
    }


def _agvs():
    return [
        {
            "id": index,
            "name": f"AGV {index}",
            "initialLocation": list(position),
            "velocity": 1.0,
            "capacity": 1,
            "status": "IDLE",
        }
        for index, position in enumerate([(1, 1), (6, 6)])
    ]


def _job(job_id, *, arrival=None, due=None, priority=None, name=None):
    job = {
        "job_id": job_id,
        "operations": [
            {
                "name": "op-a",
                "machine_options_with_time": [[0, 5.0], [1, 7.0]],
            },
            {
                "name": "op-b",
                "machine_options_with_time": [[1, 4.0], [2, 6.0]],
            },
        ],
    }
    if arrival is not None:
        job["arrival_time"] = arrival
    if due is not None:
        job["due_time"] = due
    if priority is not None:
        job["priority"] = priority
    if name is not None:
        job["name"] = name
    return job


def _config(job_list):
    return {
        "id": "source-contract-test",
        "name": "Source Contract Test",
        "version": "1.0.0",
        "topology": _topology(),
        "agvs": _agvs(),
        "jobs": {"job_list": job_list},
        "simulation_control": {"max_steps": 50, "step_interval_seconds": 0.0},
        "exception_config": {"enabled": False, "preset": "no_event"},
    }


def test_metadata_propagates_to_runtime_jobs_and_ops():
    config = _config(
        [
            _job(0, arrival=3, due=120, priority=2, name="Contract Job 0"),
            _job(1, arrival=0, due=200, priority=1, name="Contract Job 1"),
        ]
    )
    env = create_env_from_config(config)
    env.reset(seed=7)

    expected = [
        {"release": 3.0, "due": 120.0, "priority": 2, "name": "Contract Job 0"},
        {"release": 0.0, "due": 200.0, "priority": 1, "name": "Contract Job 1"},
    ]
    sources = (env.init_jobs, env.pogema_env.jobs)
    for source in sources:
        assert [job.job_id for job in source] == [0, 1]
        for job, meta in zip(source, expected):
            assert job.release == meta["release"]
            assert job.due == meta["due"]
            assert job.priority == meta["priority"]
            assert job.name == meta["name"]
            for op in job.ops:
                assert op.release == meta["release"]
                assert op.due == meta["due"]
                assert op.priority == meta["priority"]


def test_missing_metadata_keeps_defaults():
    config = _config([_job(0)])
    env = create_env_from_config(config)
    env.reset(seed=7)

    for source in (env.init_jobs, env.pogema_env.jobs):
        job = source[0]
        assert job.release == 0.0
        assert job.due is None
        assert job.priority == 0
        for op in job.ops:
            assert op.release == 0.0
            assert op.due is None
            assert op.priority == 0


def test_partial_metadata_propagates_only_declared_fields():
    config = _config([_job(0, priority=5)])
    env = create_env_from_config(config)

    job = env.init_jobs[0]
    assert job.priority == 5
    assert job.release == 0.0
    assert job.due is None
    assert all(op.priority == 5 for op in job.ops)


def test_generate_jobs_rejects_metadata_length_mismatch():
    job_config = JobConfig(
        strategy="custom_time",
        custom_jobs=[
            [([(0, 5.0)], 5.0, None)],
            [([(1, 4.0)], 4.0, None)],
        ],
        custom_job_metadata=[{"priority": 1}],
    )
    with pytest.raises(ValueError, match="custom_job_metadata length"):
        generate_jobs(job_config)


def test_generate_jobs_rejects_metadata_without_custom_jobs():
    job_config = JobConfig(
        strategy="custom_time",
        custom_jobs=None,
        custom_job_metadata=[{"priority": 1}],
    )
    with pytest.raises(ValueError, match="requires custom_jobs"):
        generate_jobs(job_config)


def test_random_strategy_defaults_without_metadata():
    job_config = JobConfig(
        num_jobs=3,
        min_ops_per_job=1,
        max_ops_per_job=2,
        min_proc_time=2,
        max_proc_time=4,
        machine_choices=1,
        total_machines=3,
        seed=11,
        strategy="random",
    )
    jobs = generate_jobs(job_config)
    assert len(jobs) == 3
    for job in jobs:
        assert job.release == 0.0
        assert job.due is None
        assert job.priority == 0
        for op in job.ops:
            assert op.release == 0.0
            assert op.due is None
            assert op.priority == 0
