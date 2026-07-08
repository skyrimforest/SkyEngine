#!/usr/bin/env python3
"""Processing-time uncertainty verification tests.

Run from the SkyEngine-dev root:
    python test/env_test/test_processing_time_sampler.py
"""

import sys
import unittest

sys.path.insert(0, ".")

from pogema import GridConfig

from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
from sky_executor.grid_factory.factory.Utils.structure import JobConfig, MachineConfig


def make_env(processing_time_config=None, custom_jobs=None):
    custom_jobs = custom_jobs or [
        [([(0, 3)], 3)],
    ]
    return GridFactoryEnv(
        grid_config=GridConfig(
            map=[
                [1, 1, 1, 1, 1],
                [1, 0, 0, 0, 1],
                [1, 0, 0, 0, 1],
                [1, 0, 0, 0, 1],
                [1, 1, 1, 1, 1],
            ],
            num_agents=1,
            seed=7,
            max_episode_steps=32,
            obs_radius=3,
            on_target="restart",
        ),
        machine_config=MachineConfig(
            num_machines=1,
            strategy="custom",
            seed=7,
            custom_positions=[(2, 2)],
        ),
        job_config=JobConfig(
            num_jobs=len(custom_jobs),
            total_machines=1,
            strategy="custom_time",
            custom_jobs=custom_jobs,
        ),
        processing_time_config=processing_time_config,
    )


def wait_actions():
    return {
        "job_actions": {},
        "assign_actions": {"assignments": {}, "pending_transfers": []},
        "agent_actions": [0],
    }


def start_first_operation(env):
    machine = env.pogema_env.machines[0]
    op = env.pogema_env.jobs[0].ops[0]
    machine.input_queue.append(op)
    env.pogema_env.activated_machines.append(machine)
    return machine, op


class ProcessingTimeSamplerTest(unittest.TestCase):
    def test_disabled_processing_time_config_keeps_nominal_duration(self):
        env = make_env(processing_time_config={"preset": "none"})
        env.reset()
        _machine, op = start_first_operation(env)

        env.step(wait_actions())

        self.assertEqual(op.nominal_proc_time, 3)
        self.assertEqual(op.proc_time, 3)
        self.assertIsNone(op.processing_time_distribution)

    def test_fixed_processing_time_is_sampled_when_operation_starts(self):
        env = make_env(processing_time_config={
            "enabled": True,
            "default_distribution": {"dist": "fixed", "value": 5},
        })
        env.reset()
        _machine, op = start_first_operation(env)

        env.step(wait_actions())
        self.assertEqual(op.nominal_proc_time, 3)
        self.assertEqual(op.sampled_proc_time, 5)
        self.assertEqual(op.proc_time, 5)
        self.assertEqual(op.status, "PROCESSING")

        env.step(wait_actions())
        env.step(wait_actions())
        self.assertEqual(op.status, "PROCESSING")

        env.step(wait_actions())
        env.step(wait_actions())
        self.assertEqual(op.status, "FINISHED")

    def test_operation_machine_distribution_overrides_preset(self):
        env = make_env(
            processing_time_config={"preset": "high_variance", "random_seed": 1},
            custom_jobs=[
                [(
                    [(0, 4)],
                    4,
                    {"machine_distributions": {"0": {"dist": "fixed", "value": 7}}},
                )],
            ],
        )
        env.reset()
        _machine, op = start_first_operation(env)

        env.step(wait_actions())

        self.assertEqual(op.nominal_proc_time, 4)
        self.assertEqual(op.sampled_proc_time, 7)
        self.assertEqual(op.processing_time_distribution["dist"], "fixed")


if __name__ == "__main__":
    unittest.main()
