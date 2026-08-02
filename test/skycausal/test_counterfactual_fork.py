import pickle
import unittest

from test.env_test.test_exception_injector import make_env, wait_actions
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)


def _branch_signature(env, steps, coordinator=None):
    obs = env.observe()
    action_trace = []
    event_trace = []
    for _ in range(steps):
        if coordinator is None:
            actions = wait_actions()
        else:
            actions = coordinator.decide(obs)
        action_trace.append(list(actions["agent_actions"]))
        obs, _rewards, _terminations, _truncations, info = env.step(actions)
        event_trace.append(info["events"])
    penv = env.pogema_env
    return {
        "actions": action_trace,
        "events": event_trace,
        "positions": [tuple(position) for position in penv.grid.positions_xy],
        "goals": [tuple(position) for position in penv.grid.finishes_xy],
        "machine_status": [machine.status for machine in penv.machines],
        "agv_status": list(penv.agv_status),
        "event_metrics": env.exception_injector.get_metrics(),
        "metrics_history": env.metrics_hub.get_history(),
        "jobs": [
            (
                job.completion_time,
                tuple(op.status for op in job.ops),
            )
            for job in penv.jobs
        ],
    }


class CounterfactualForkTest(unittest.TestCase):
    def test_reset_clears_episode_level_machine_and_agv_metrics(self):
        env = make_env([])
        env.reset(seed=7)
        penv = env.pogema_env
        penv.machines[0].total_work_time = 9
        penv.machines[0].processed_ops_count = 2
        penv.machines[0].history_ops.append((0, 0, 1, 2))
        penv.agv_stats[0]["dist"] = 7
        penv.agv_finished_tasks[0].append(object())

        env.reset(seed=7)

        self.assertEqual(penv.machines[0].total_work_time, 0)
        self.assertEqual(penv.machines[0].processed_ops_count, 0)
        self.assertEqual(penv.machines[0].history_ops, [])
        self.assertEqual(penv.agv_stats[0]["dist"], 0)
        self.assertEqual(penv.agv_finished_tasks[0], [])

    def test_same_state_and_exogenous_seed_replay_identically(self):
        env = make_env(
            exception_config={
                "enabled": True,
                "random_seed": 17,
                "machine_failure": {
                    "enabled": True,
                    "prob_per_machine_step": 0.35,
                    "repair_time": {"dist": "discrete_uniform", "low": 1, "high": 3},
                },
                "agv_failure": {
                    "enabled": True,
                    "prob_per_agv_step": 0.25,
                    "repair_time": {"dist": "discrete_uniform", "low": 1, "high": 3},
                },
                "temporary_obstacle": {
                    "enabled": True,
                    "prob_per_step": 0.4,
                    "preserve_connectivity": True,
                    "duration": {"dist": "discrete_uniform", "low": 1, "high": 3},
                },
            }
        )
        env.reset(seed=7)
        env.step(wait_actions())
        snapshot = env.get_state()

        env.fork(snapshot, exogenous_seed=101)
        first = _branch_signature(env, steps=8)
        env.fork(snapshot, exogenous_seed=101)
        second = _branch_signature(env, steps=8)

        self.assertEqual(first, second)

    def test_intervention_is_removed_by_next_fork(self):
        env = make_env([])
        env.reset(seed=7)
        snapshot = env.get_state()

        _obs, info = env.fork(
            snapshot,
            intervention={
                "type": "machine_breakdown",
                "machine_id": 0,
                "duration_steps": 3,
            },
        )
        self.assertEqual(info["intervention_result"]["status"], "ok")
        self.assertEqual(env.pogema_env.machines[0].status, "DOWN")

        env.fork(snapshot)
        self.assertEqual(env.pogema_env.machines[0].status, "OK")
        self.assertEqual(
            env.exception_injector.get_metrics()["event_count_total"],
            0,
        )

    def test_coordinator_and_global_rng_are_restored(self):
        env = make_env(
            [],
            custom_jobs=[
                [([0], 2)],
                [([0], 2)],
            ],
        )
        obs, _ = env.reset(seed=7)
        coordinator = Coordinator(
            job_solver="greedy",
            route_solver="astar",
            assigner="random",
            route_solver_kwargs={
                "random_seed": 19,
                "random_rate": 0.4,
            },
        )
        for _ in range(2):
            actions = coordinator.decide(obs)
            obs, _rewards, _terminations, _truncations, _info = env.step(actions)

        snapshot = pickle.loads(
            pickle.dumps(env.get_state(coordinator=coordinator))
        )
        env.fork(snapshot, coordinator=coordinator)
        first = _branch_signature(env, steps=6, coordinator=coordinator)
        env.fork(snapshot, coordinator=coordinator)
        second = _branch_signature(env, steps=6, coordinator=coordinator)

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
