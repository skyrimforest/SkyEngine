import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiment.skycausal.r1_recovery import (
    HierarchicalRecoveryController,
    apply_due_dates,
    cascade_audit,
    realized_critical_path,
    reference_due_dates,
)
from sky_executor.grid_factory.factory.Utils.feature_extractor import (
    FeatureExtractor,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.reservation_astar_solver import (
    ReservationAStarRouteSolver,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.liveness_guard_solver import (
    LivenessGuardRouteSolver,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.astart_solver.astar_solver import (
    AStarRouteSolver,
)
from sky_executor.grid_factory.factory.Utils.structure import (
    Job,
    Machine,
    Operation,
    RoutingTask,
)


class R1RecoveryTest(unittest.TestCase):
    def test_local_astar_random_exploration_includes_action_four(self):
        class RightmostRng:
            def random(self):
                return 0.0

            def randint(self, low, high):
                self.bounds = low, high
                return high - 1

        solver = AStarRouteSolver(random_rate=1.0)
        solver._rnd = RightmostRng()
        obstacles = np.zeros((5, 5), dtype=np.int8)
        agents = np.zeros((5, 5), dtype=np.int8)
        goal = np.zeros((5, 5), dtype=np.int8)
        goal[2, 2] = 1

        actions = solver.plan([(obstacles, agents, goal)])

        self.assertEqual(actions, [4])
        self.assertEqual(solver._rnd.bounds, (1, 5))

    def test_reservation_astar_paths_have_no_vertex_or_swap_conflicts(self):
        solver = ReservationAStarRouteSolver(seed=7)
        obstacles = np.zeros((5, 5), dtype=np.int8)
        paths = solver._build_paths(
            obstacles,
            starts=[(2, 0), (2, 4)],
            goals=[(2, 4), (2, 0)],
            active_mask=[True, True],
        )
        horizon = max(map(len, paths))
        padded = [
            path + [path[-1]] * (horizon - len(path))
            for path in paths
        ]
        for step in range(horizon):
            self.assertEqual(len({path[step] for path in padded}), 2)
            if step > 0:
                self.assertFalse(
                    padded[0][step - 1] == padded[1][step]
                    and padded[1][step - 1] == padded[0][step]
                )

    def test_reservation_failure_falls_back_to_pibt_without_raising(self):
        solver = ReservationAStarRouteSolver(seed=7)
        task = RoutingTask(
            task_id=1,
            job_id=0,
            op_id=0,
            source=(2, 0),
            destination=(2, 4),
            ready_time=0,
            pickup_time=0,
        )
        agents = [
            SimpleNamespace(
                id=0,
                pos=(2, 0),
                current_task=task,
                status="OK",
            ),
            SimpleNamespace(
                id=1,
                pos=(2, 1),
                current_task=None,
                status="OK",
            ),
        ]
        obstacles = np.zeros((5, 5), dtype=np.int8)
        solver.set_context({"agents": agents})
        observations = [
            {
                "global_obstacles": obstacles,
                "global_xy": agent.pos,
                "global_target_xy": (
                    task.destination if agent.id == 0 else agent.pos
                ),
            }
            for agent in agents
        ]

        with patch.object(
            solver,
            "_build_paths",
            side_effect=RuntimeError("forced failure"),
        ):
            actions = solver.plan(observations)

        next_positions = solver._apply_actions(
            [agent.pos for agent in agents],
            actions,
        )
        self.assertEqual(len(set(next_positions)), 2)
        self.assertEqual(solver.pibt_fallback_count, 1)
        self.assertEqual(solver.planning_failure_count, 1)

    def test_local_astar_liveness_guard_activates_after_stall(self):
        guard = LivenessGuardRouteSolver(
            random_seed=7,
            random_rate=0.0,
            stall_threshold=1,
            recovery_window=4,
        )
        task = RoutingTask(
            task_id=2,
            job_id=0,
            op_id=0,
            source=(2, 0),
            destination=(2, 4),
            ready_time=0,
            pickup_time=0,
        )
        agents = [
            SimpleNamespace(
                id=0,
                pos=(2, 0),
                current_task=task,
                status="OK",
            ),
            SimpleNamespace(
                id=1,
                pos=(2, 1),
                current_task=None,
                status="OK",
            ),
        ]
        guard.set_context(
            {
                "agents": agents,
                "obstacle_grid": np.zeros((5, 5), dtype=np.int8),
                "env_timeline": 10,
            }
        )
        guard._update_progress()
        actions = guard.plan(obs=None)

        self.assertEqual(len(actions), 2)
        self.assertEqual(guard.fallback_activation_count, 1)
        self.assertGreater(guard.fallback_step_count, 0)

    def test_liveness_guard_reuses_pibt_failure_for_same_goals(self):
        guard = LivenessGuardRouteSolver(
            stall_threshold=1,
            recovery_window=4,
        )
        guard.set_context(
            {
                "agents": [
                    SimpleNamespace(
                        id=0,
                        pos=(2, 0),
                        current_task=None,
                        status="OK",
                    )
                ],
                "obstacle_grid": np.zeros((5, 5), dtype=np.int8),
                "env_timeline": 10,
            }
        )
        cached_failure = ((("goal",),), "obstacles")
        guard.fallback._pibt_signature = cached_failure

        with (
            patch.object(
                guard,
                "_update_progress",
                return_value=(1, 0),
            ),
            patch.object(
                guard.fallback,
                "plan",
                return_value=[0],
            ),
        ):
            guard.plan(obs=None)

        self.assertEqual(
            guard.fallback._pibt_signature,
            cached_failure,
        )

    def test_liveness_guard_state_replays_fallback_action(self):
        guard = LivenessGuardRouteSolver(
            random_seed=7,
            random_rate=0.0,
            stall_threshold=1,
            recovery_window=4,
        )
        task = RoutingTask(
            task_id=3,
            job_id=0,
            op_id=0,
            source=(2, 0),
            destination=(2, 4),
            ready_time=0,
            pickup_time=0,
        )
        context = {
            "agents": [
                SimpleNamespace(
                    id=0,
                    pos=(2, 0),
                    current_task=task,
                    status="OK",
                ),
                SimpleNamespace(
                    id=1,
                    pos=(2, 1),
                    current_task=None,
                    status="OK",
                ),
            ],
            "obstacle_grid": np.zeros((5, 5), dtype=np.int8),
            "env_timeline": 10,
        }
        guard.set_context(context)
        guard._update_progress()
        guard.plan(obs=None)
        state = guard.get_state()

        restored = LivenessGuardRouteSolver()
        restored.set_state(state)
        guard.set_context(context)
        restored.set_context(context)

        self.assertEqual(guard.plan(obs=None), restored.plan(obs=None))
        self.assertEqual(guard.get_diagnostics(), restored.get_diagnostics())

    def test_liveness_guard_forces_down_agv_to_wait(self):
        guard = LivenessGuardRouteSolver(
            random_seed=7,
            random_rate=0.0,
        )
        guard.set_context(
            {
                "agents": [
                    SimpleNamespace(
                        id=0,
                        pos=(2, 0),
                        current_task=None,
                        status="DOWN",
                    ),
                    SimpleNamespace(
                        id=1,
                        pos=(2, 1),
                        current_task=None,
                        status="OK",
                    ),
                ],
                "obstacle_grid": np.zeros((5, 5), dtype=np.int8),
                "env_timeline": 10,
            }
        )
        with patch.object(
            guard.primary,
            "plan",
            return_value=[4, 3],
        ):
            actions = guard.plan(obs=[object(), object()])

        self.assertEqual(actions, [0, 3])
        self.assertEqual(guard.forced_down_wait_count, 1)

    def test_reference_due_dates_are_frozen_on_jobs_and_operations(self):
        jobs = [
            Job(0, [Operation(0, 0)]),
            Job(1, [Operation(1, 0)]),
        ]
        due_dates = reference_due_dates({0: 10, 1: 21})
        apply_due_dates(jobs, due_dates)

        self.assertEqual(due_dates, {0: 11, 1: 24})
        self.assertEqual(jobs[0].due, 11)
        self.assertEqual(jobs[1].ops[0].due, 24)

    def test_down_agv_is_not_considered_idle_for_assignment(self):
        extractor = FeatureExtractor()
        agents = [
            SimpleNamespace(
                id=0,
                pos=(1, 1),
                current_task=None,
                status="DOWN",
            ),
            SimpleNamespace(
                id=1,
                pos=(1, 2),
                current_task=None,
                status="OK",
                total_loaded_time=0,
                total_empty_time=0,
                total_idle_time=0,
            ),
        ]
        result = extractor.extract(
            {
                "agents": agents,
                "machines": [],
                "pending_transfers": [
                    RoutingTask(
                        task_id=1,
                        job_id=0,
                        op_id=0,
                        source=(2, 2),
                        destination=(3, 3),
                        ready_time=0,
                    )
                ],
            }
        )

        self.assertEqual([agent.id for agent in result["idle_agents"]], [1])

    def test_u2_hands_loaded_material_to_another_agv(self):
        task = RoutingTask(
            task_id=2,
            job_id=0,
            op_id=0,
            source=(1, 1),
            destination=(3, 3),
            ready_time=0,
            pickup_time=2,
            assigned_agent_id=0,
        )
        penv = SimpleNamespace(
            agv_current_task=[task, None],
            agv_status=["DOWN", "OK"],
            agv_repair_remaining=[10, 0],
            active_transfers=[task],
            transfers_to_assign=[],
            grid=SimpleNamespace(
                positions_xy=[(2, 2), (4, 4)],
                finishes_xy=[(3, 3), (4, 4)],
                obstacles=np.zeros((6, 6), dtype=np.int8),
            ),
        )
        env = SimpleNamespace(pogema_env=penv)
        coordinator = SimpleNamespace(route_solver=SimpleNamespace(agents=None))

        controller = HierarchicalRecoveryController("U2")
        controller.apply(
            env,
            coordinator,
            {"type": "agv_breakdown", "agv_id": 0},
        )

        self.assertIsNone(penv.agv_current_task[0])
        self.assertEqual(task.source, (2, 2))
        self.assertEqual(task.pickup_time, -1)
        self.assertIsNone(task.assigned_agent_id)
        self.assertEqual(penv.transfers_to_assign, [task])

    def test_u3_restarts_interrupted_operation_on_healthy_alternative(self):
        operation = Operation(
            0,
            0,
            machine_options=[0, 1],
            machine_options_with_time=[(0, 8), (1, 10)],
            proc_time=8,
            status="PROCESSING",
            assigned_machine=0,
        )
        failed = Machine(0, (1, 1))
        healthy = Machine(1, (1, 4))
        failed.status = "DOWN"
        failed.repair_remaining = 30
        failed.current_op = operation
        penv = SimpleNamespace(
            machines=[failed, healthy],
            hash_machines={(1, 1): failed, (1, 4): healthy},
            hash_operations={(0, 0): operation},
            pending_transfers=[],
            buffered_tasks=[],
            transfers_to_assign=[],
            active_transfers=[],
            agv_current_task=[None],
            grid=SimpleNamespace(
                obstacles=np.zeros((6, 6), dtype=np.int8),
                positions_xy=[(4, 4)],
                finishes_xy=[(4, 4)],
            ),
            machine_process_time={0: 3, 1: 0},
            env_timeline=7,
        )
        job_solver = SimpleNamespace(
            fixed_plan=None,
            transfer_requests=[],
            task_idx=10,
        )
        coordinator = SimpleNamespace(
            route_solver=SimpleNamespace(agents=None),
            job_solver=job_solver,
        )

        controller = HierarchicalRecoveryController("U3")
        controller.apply(
            SimpleNamespace(pogema_env=penv),
            coordinator,
            {"type": "machine_breakdown", "machine_id": 0},
        )

        self.assertIsNone(failed.current_op)
        self.assertEqual(operation.status, "PENDING")
        self.assertEqual(operation.assigned_machine, 1)
        self.assertEqual(len(penv.transfers_to_assign), 1)
        self.assertEqual(penv.transfers_to_assign[0].source, (1, 1))
        self.assertEqual(penv.transfers_to_assign[0].destination, (1, 4))
        self.assertEqual(controller.audit.lost_processing_steps, 3)

    def test_realized_path_and_cascade_require_terminal_propagation(self):
        baseline_operations = {
            "0:0": {
                "job_id": 0,
                "op_id": 0,
                "machine": 0,
                "arrive": 1,
                "start": 2,
                "finish": 5,
                "preemption_count": 0,
            },
            "0:1": {
                "job_id": 0,
                "op_id": 1,
                "machine": 1,
                "arrive": 6,
                "start": 6,
                "finish": 10,
                "preemption_count": 0,
            },
        }
        observed_operations = {
            "0:0": {**baseline_operations["0:0"], "finish": 8},
            "0:1": {
                **baseline_operations["0:1"],
                "arrive": 9,
                "start": 9,
                "finish": 13,
            },
        }
        baseline = {
            "operations": baseline_operations,
            "critical_path": realized_critical_path(baseline_operations),
            "starvation_area": 0,
            "makespan": 10,
            "total_weighted_tardiness": 0,
            "recovery_audit": {},
        }
        observed = {
            "operations": observed_operations,
            "critical_path": realized_critical_path(observed_operations),
            "starvation_area": 3,
            "makespan": 13,
            "total_weighted_tardiness": 3,
            "recovery_audit": {},
        }

        audit = cascade_audit(
            baseline,
            observed,
            {"affected_operations": [[0, 0]]},
            event_applied=True,
        )

        self.assertEqual(observed["critical_path"], ["0:0", "0:1"])
        self.assertTrue(audit["auditable_cascade"])
        self.assertEqual(audit["makespan_loss_vs_twin"], 3)


if __name__ == "__main__":
    unittest.main()
