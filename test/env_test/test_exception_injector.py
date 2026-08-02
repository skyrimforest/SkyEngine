#!/usr/bin/env python3
"""ExceptionInjector verification tests.

Run from the SkyEngine root:
    python test/env_test/test_exception_injector.py
"""

import sys
import json
import tempfile
import unittest

sys.path.insert(0, ".")

from pogema import GridConfig

from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
from sky_executor.grid_factory.factory.Utils.structure import (
    JobConfig,
    MachineConfig,
    RoutingTask,
)


def make_env(schedule=None, exception_config=None, grid=None, num_agents=1, machine_positions=None, custom_jobs=None):
    grid = grid or [
        [1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 1, 1, 1, 1],
    ]
    machine_positions = machine_positions or [(2, 2)]
    custom_jobs = custom_jobs or [
        [([0], 3)],
    ]
    return GridFactoryEnv(
        grid_config=GridConfig(
            map=grid,
            num_agents=num_agents,
            seed=7,
            max_episode_steps=32,
            obs_radius=3,
            on_target="restart",
        ),
        machine_config=MachineConfig(
            num_machines=len(machine_positions),
            strategy="custom",
            seed=7,
            custom_positions=machine_positions,
        ),
        job_config=JobConfig(
            num_jobs=len(custom_jobs),
            total_machines=len(machine_positions),
            strategy="custom",
            custom_jobs=custom_jobs,
        ),
        exception_config=exception_config or {
            "enabled": True,
            "schedule": schedule or [],
        },
    )


def wait_actions():
    return {
        "job_actions": {},
        "assign_actions": {"assignments": {}, "pending_transfers": []},
        "agent_actions": [0],
    }


class ExceptionInjectorTest(unittest.TestCase):
    def test_task_observation_positions_match_post_move_grid(self):
        env = make_env([])
        env.exception_injector.enabled = False
        env.reset()
        penv = env.pogema_env
        start = tuple(penv.grid.positions_xy[0])
        action = None
        target = None
        for candidate_action, (d_row, d_col) in enumerate(
            penv.grid_config.MOVES[1:],
            start=1,
        ):
            candidate = start[0] + d_row, start[1] + d_col
            if not penv.grid.has_obstacle(*candidate):
                action = candidate_action
                target = candidate
                break
        self.assertIsNotNone(action)
        penv.grid.finishes_xy[0] = target
        penv.grid.is_active[0] = True
        actions = wait_actions()
        actions["agent_actions"] = [action]

        obs, _rewards, _term, _trunc, _info = env.step(actions)

        self.assertEqual(tuple(penv.grid.positions_xy[0]), target)
        self.assertEqual(
            tuple(obs["task_observation"]["agents"][0].pos),
            target,
        )

    def test_default_exception_injector_is_disabled(self):
        env = make_env([])
        env.exception_injector.config["enabled"] = False
        env.exception_injector.enabled = False
        obs, _info = env.reset()

        obs, _rewards, _term, _trunc, info = env.step(wait_actions())

        self.assertEqual(info["events"], [])
        self.assertEqual(info["event_metrics"]["event_count_total"], 0)
        self.assertEqual(obs["task_observation"]["event_epoch"], 0)

    def test_machine_breakdown_pauses_processing_and_recovers(self):
        env = make_env([
            {
                "step": 1,
                "type": "machine_breakdown",
                "machine_id": 0,
                "duration_steps": 2,
            }
        ])
        env.reset()

        machine = env.pogema_env.machines[0]
        op = env.pogema_env.jobs[0].ops[0]
        machine.input_queue.append(op)
        env.pogema_env.activated_machines.append(machine)

        _obs, _rewards, _term, _trunc, info1 = env.step(wait_actions())
        self.assertEqual(machine.status, "DOWN")
        self.assertEqual(env.pogema_env.machine_process_time[machine.id], 0)
        self.assertEqual(op.status, "PENDING")
        self.assertEqual(info1["events"][0]["type"], "machine_breakdown")
        self.assertGreater(info1["event_epoch"], 0)

        env.step(wait_actions())
        self.assertEqual(machine.status, "OK")
        self.assertEqual(env.pogema_env.machine_process_time[machine.id], 0)

        env.step(wait_actions())
        self.assertEqual(op.status, "PROCESSING")
        self.assertEqual(env.pogema_env.machine_process_time[machine.id], 1)

    def test_agv_breakdown_blocks_assignment_and_forces_wait(self):
        env = make_env([
            {
                "step": 1,
                "type": "agv_breakdown",
                "agv_id": 0,
                "duration_steps": 2,
            }
        ])
        obs, _info = env.reset()
        start_pos = tuple(env.pogema_env.grid.positions_xy[0])

        machine = env.pogema_env.machines[0]
        task = RoutingTask(
            task_id=123,
            job_id=0,
            op_id=0,
            source=machine.location,
            destination=machine.location,
            candidate_machines=[0],
            ready_time=0,
        )
        actions = {
            "job_actions": {},
            "assign_actions": {"assignments": {0: task}, "pending_transfers": []},
            "agent_actions": [1],
        }

        obs, _rewards, _term, _trunc, info = env.step(actions)

        self.assertEqual(env.pogema_env.agv_status[0], "DOWN")
        self.assertEqual(tuple(env.pogema_env.grid.positions_xy[0]), start_pos)
        self.assertIsNone(env.pogema_env.agv_current_task[0])
        self.assertEqual(obs["task_observation"]["agents"][0].status, "DOWN")
        self.assertEqual(obs["task_observation"]["agv_status"][0], "DOWN")
        self.assertEqual(info["events"][0]["type"], "agv_breakdown")

        env.step(wait_actions())
        self.assertEqual(env.pogema_env.agv_status[0], "OK")

    def test_temporary_obstacle_is_recorded(self):
        obstacle_cell = (4, 5)
        env = make_env([
            {
                "step": 1,
                "type": "temporary_obstacle",
                "cell": list(obstacle_cell),
                "duration_steps": 2,
            },
        ])
        obs, _info = env.reset()

        obs, _rewards, _term, _trunc, info = env.step(wait_actions())
        event_types = [event["type"] for event in info["events"]]

        self.assertIn("temporary_obstacle", event_types)
        self.assertEqual(int(env.pogema_env.grid.obstacles[obstacle_cell]), 1)
        self.assertEqual(info["event_metrics"]["temporary_obstacle_count"], 1)
        self.assertGreater(obs["task_observation"]["event_epoch"], 0)

        _obs, _rewards, _term, _trunc, info2 = env.step(wait_actions())
        self.assertIn("obstacle_clear", [event["type"] for event in info2["events"]])
        self.assertEqual(int(env.pogema_env.grid.obstacles[obstacle_cell]), 0)

    def test_urgent_job_is_not_an_exception_type(self):
        env = make_env([])
        env.reset()
        old_job_count = len(env.pogema_env.jobs)

        result = env.exception_injector.inject_manual(
            env.pogema_env,
            0,
            {"type": "urgent_job_arrival"},
        )

        self.assertEqual(result["status"], "error")
        self.assertIn("Unsupported Exception type", result["message"])
        self.assertEqual(len(env.pogema_env.jobs), old_job_count)

    def test_probabilistic_machine_failure_uses_configured_distribution(self):
        env = make_env(exception_config={
            "enabled": True,
            "random_seed": 11,
            "machine_failure": {
                "enabled": True,
                "prob_per_machine_step": 1.0,
                "repair_time": {"dist": "fixed", "value": 2},
            },
        })
        env.reset()

        _obs, _rewards, _term, _trunc, info = env.step(wait_actions())

        self.assertEqual(env.pogema_env.machines[0].status, "DOWN")
        self.assertEqual(info["events"][0]["type"], "machine_breakdown")
        self.assertEqual(info["events"][0]["payload"]["duration_steps"], 2)
        self.assertEqual(info["event_metrics"]["machine_failure_count"], 1)

    def test_mtbf_config_and_per_machine_independent_sampling(self):
        env = make_env(
            machine_positions=[(1, 1), (3, 3)],
            custom_jobs=[
                [([0], 1)],
                [([1], 1)],
            ],
            exception_config={
                "enabled": True,
                "random_seed": 13,
                "machine_failure": {
                    "enabled": True,
                    "mtbf_steps": 0.001,
                    "repair_time": {"dist": "fixed", "value": 2},
                },
            },
        )
        env.reset()

        _obs, _rewards, _term, _trunc, info = env.step(wait_actions())
        event_types = [event["type"] for event in info["events"]]

        self.assertEqual(event_types.count("machine_breakdown"), 2)
        self.assertEqual([m.status for m in env.pogema_env.machines], ["DOWN", "DOWN"])
        self.assertEqual(info["event_metrics"]["machine_failure_count"], 2)

    def test_temporary_obstacle_preserves_connectivity_by_default(self):
        bridge_cell = (5, 5)
        grid = [
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 0, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ]
        env = make_env(
            grid=grid,
            machine_positions=[(1, 1)],
            exception_config={
                "enabled": True,
                "schedule": [
                    {
                        "step": 1,
                        "type": "temporary_obstacle",
                        "cell": list(bridge_cell),
                        "duration_steps": 2,
                    }
                ],
            },
        )
        env.reset()
        env.pogema_env.grid.positions_xy[0] = (1, 3)

        env.env_timeline = 1
        env.exception_injector.before_step(env)

        self.assertNotIn("temporary_obstacle", [event["type"] for event in env.exception_injector.get_step_events()])
        self.assertEqual(int(env.pogema_env.grid.obstacles[bridge_cell]), 0)

    def test_exception_preset_enables_named_configuration(self):
        env = make_env(exception_config={"preset": "mild_failure"})

        self.assertTrue(env.exception_injector.enabled)
        self.assertTrue(env.exception_injector.config["machine_failure"]["enabled"])
        self.assertEqual(env.exception_injector.config["machine_failure"]["mtbf_steps"], 300)

        moderate_env = make_env(exception_config={"preset": "moderate_failure"})
        stress_env = make_env(exception_config={"preset": "stress_failure"})
        self.assertTrue(moderate_env.exception_injector.config["temporary_obstacle"]["enabled"])
        self.assertTrue(stress_env.exception_injector.config["temporary_obstacle"]["enabled"])

    def test_moderate_exception_preset_is_visible_without_stress_level_frequency(self):
        env = make_env(
            exception_config={"preset": "moderate_failure", "random_seed": 42},
            machine_positions=[(1, 1), (1, 3), (3, 1), (3, 3)],
        )
        env.reset()

        self.assertEqual(env.exception_injector.config["machine_failure"]["mtbf_steps"], 180)
        self.assertEqual(env.exception_injector.config["agv_failure"]["mtbf_steps"], 260)
        self.assertEqual(env.exception_injector.config["temporary_obstacle"]["mean_interarrival_steps"], 140)

        seen_types = []
        for _ in range(200):
            _obs, _rewards, _term, _trunc, info = env.step(wait_actions())
            seen_types.extend(event["type"] for event in info["events"])
            if seen_types:
                break

        self.assertTrue(
            seen_types,
            "moderate_failure should be observable within a short interactive run",
        )

    def test_routing_disruption_preset_emits_temporary_obstacle_in_short_run(self):
        env = make_env(
            exception_config={"preset": "routing_disruption", "random_seed": 42},
            machine_positions=[(2, 2)],
        )
        env.reset()

        seen_types = []
        for _ in range(80):
            _obs, _rewards, _term, _trunc, info = env.step(wait_actions())
            seen_types.extend(event["type"] for event in info["events"])
            if "temporary_obstacle" in seen_types:
                break

        self.assertIn(
            "temporary_obstacle",
            seen_types,
            "routing_disruption should make temporary obstacles observable in a short run",
        )

    def test_random_temporary_obstacle_stays_inside_playable_map(self):
        env = make_env(exception_config={
            "enabled": True,
            "random_seed": 19,
            "temporary_obstacle": {
                "enabled": True,
                "prob_per_step": 1.0,
                "max_new_per_step": 1,
                "preserve_connectivity": False,
                "duration": {"dist": "fixed", "value": 3},
            },
        })
        env.reset()

        _obs, _rewards, _term, _trunc, info = env.step(wait_actions())
        obstacle_events = [event for event in info["events"] if event["type"] == "temporary_obstacle"]

        self.assertTrue(obstacle_events)
        cell = obstacle_events[0]["payload"]["cell"]
        obs_radius = env.pogema_env.grid_config.obs_radius
        grid_shape = env.pogema_env.grid.obstacles.shape
        self.assertGreaterEqual(cell[0], obs_radius)
        self.assertGreaterEqual(cell[1], obs_radius)
        self.assertLess(cell[0], grid_shape[0] - obs_radius)
        self.assertLess(cell[1], grid_shape[1] - obs_radius)

    def test_replay_file_and_event_log_jsonl(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            replay_path = f"{temp_dir}/events.jsonl"
            log_path = f"{temp_dir}/event_log.jsonl"
            with open(replay_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({
                    "step": 1,
                    "type": "agv_breakdown",
                    "agv_id": 0,
                    "duration_steps": 1,
                }) + "\n")

            env = make_env(exception_config={
                "enabled": True,
                "replay_file": replay_path,
                "exception_log_path": log_path,
            })
            env.reset()
            _obs, _rewards, _term, _trunc, info = env.step(wait_actions())

            self.assertEqual(info["events"][0]["type"], "agv_breakdown")
            with open(log_path, "r", encoding="utf-8") as f:
                log_events = [json.loads(line) for line in f if line.strip()]
            self.assertGreaterEqual(len(log_events), 1)
            self.assertEqual(log_events[0]["type"], "agv_breakdown")
            self.assertEqual(log_events[0]["payload"]["agv_id"], 0)

    def test_replay_file_produces_identical_events_across_envs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            replay_path = f"{temp_dir}/events.jsonl"
            with open(replay_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({
                    "step": 1,
                    "type": "machine_breakdown",
                    "machine_id": 0,
                    "duration_steps": 2,
                }) + "\n")
                f.write(json.dumps({
                    "step": 1,
                    "type": "agv_breakdown",
                    "agv_id": 0,
                    "duration_steps": 2,
                }) + "\n")

            exception_config = {
                "enabled": True,
                "replay_file": replay_path,
            }
            env_a = make_env(exception_config=exception_config)
            env_b = make_env(exception_config=exception_config)
            env_a.reset()
            env_b.reset()

            _obs, _rewards, _term, _trunc, info_a = env_a.step(wait_actions())
            _obs, _rewards, _term, _trunc, info_b = env_b.step(wait_actions())

            self.assertEqual(info_a["events"], info_b["events"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
