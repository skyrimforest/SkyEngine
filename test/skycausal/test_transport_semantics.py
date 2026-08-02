import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from sky_executor.grid_factory.factory.Component.JobSolver.priority_solver.solver import (
    GreedyJobSolver,
)
from sky_executor.grid_factory.factory.Metrics.collectors.coupling import (
    _bfs,
    collect,
)
from sky_executor.grid_factory.factory.Utils.structure import (
    Job,
    Machine,
    Operation,
    RoutingTask,
)
from sky_executor.grid_factory.factory.Utils.transfer_estimator import (
    TransferTimeEstimator,
    bfs_shortest_path,
)
from sky_executor.grid_factory.factory.Utils.machine import largest_free_region
from sky_executor.grid_factory.factory.assign_env import (
    PogemaLifeLongWithAssign,
)


class TransportSemanticsTest(unittest.TestCase):
    def test_bfs_uses_row_col_on_non_square_grid(self):
        obstacles = np.zeros((2, 4), dtype=np.int8)
        self.assertEqual(
            bfs_shortest_path(obstacles, (0, 0), (0, 3)),
            3.0,
        )
        self.assertEqual(_bfs(obstacles, (0, 0))[(0, 3)], 3)

    def test_largest_free_region_excludes_disconnected_cells(self):
        grid = [
            [0, 0, 1, 0],
            [0, 0, 1, 1],
        ]
        self.assertEqual(
            set(largest_free_region(grid)),
            {(0, 0), (0, 1), (1, 0), (1, 1)},
        )

    def test_transport_estimator_changes_machine_assignment(self):
        jobs = [
            Job(
                job_id=0,
                ops=[
                    Operation(
                        job_id=0,
                        op_id=0,
                        machine_options_with_time=[(0, 1)],
                    ),
                    Operation(
                        job_id=0,
                        op_id=1,
                        machine_options_with_time=[(0, 10), (1, 1)],
                    ),
                ],
            )
        ]
        machines = [Machine(0, (0, 0)), Machine(1, (0, 3))]

        static_solver = GreedyJobSolver()
        static_decision = static_solver.plan({"jobs": jobs, "machines": machines})
        self.assertEqual(
            static_decision["transfer_requests"][0].source,
            (-1, 0),
        )
        self.assertEqual(
            static_solver.get_schedule_audit()["machine_assignments"]["0:1"],
            1,
        )
        self.assertEqual(
            static_solver.get_schedule_audit()["operation_order"],
            {"0": ["0:0"], "1": ["0:1"]},
        )

        aware_solver = GreedyJobSolver(
            transfer_time_estimator=lambda source, target: (
                20.0 if source != target else 0.0
            )
        )
        aware_solver.plan({"jobs": jobs, "machines": machines})
        audit = aware_solver.get_schedule_audit()
        self.assertTrue(audit["transport_aware"])
        self.assertEqual(audit["machine_assignments"]["0:1"], 0)

    def test_delay_uses_loaded_source_to_destination_leg(self):
        obstacles = np.zeros((2, 4), dtype=np.int8)
        task = RoutingTask(
            task_id=0,
            job_id=0,
            op_id=0,
            source=(0, 0),
            destination=(0, 3),
            ready_time=0,
            create_time=0,
            assign_time=0,
            pickup_time=1,
            finish_time=5,
            assigned_from=(1, 0),
        )
        machine = Machine(0, (0, 3))
        penv = SimpleNamespace(
            grid=SimpleNamespace(obstacles=obstacles),
            machines=[machine],
            agv_finished_tasks=[[task]],
            active_transfers=[],
        )

        metrics = collect(penv, t=5)
        self.assertAlmostEqual(metrics["transport_blocking_delay_mean"], 1.0)
        self.assertAlmostEqual(metrics["transport_delay_ratio"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["empty_pickup_time_mean"], 1.0)
        self.assertAlmostEqual(metrics["loaded_transport_time_mean"], 4.0)

    def test_feedback_uses_loaded_leg_after_pickup(self):
        obstacles = np.zeros((2, 4), dtype=np.int8)
        machines = [Machine(0, (0, 0)), Machine(1, (0, 3))]
        estimator = TransferTimeEstimator(
            machines,
            obstacles,
            use_feedback=True,
        )
        task = RoutingTask(
            task_id=0,
            job_id=0,
            op_id=1,
            source=(0, 0),
            destination=(0, 3),
            ready_time=0,
            assign_time=1,
            pickup_time=2,
            finish_time=5,
            assigned_from=(1, 0),
        )

        estimator.update_from_task(task)
        stats = estimator.get_stats()
        self.assertEqual(stats["feedback_update_count"], 1)
        self.assertEqual(stats["feedback_origin_mismatch_count"], 0)
        self.assertEqual(stats["num_corrected_pairs"], 1)
        self.assertEqual(stats["correction_ratios"][(0, 1)], 1.0)

    def test_transport_goal_switches_after_pickup(self):
        task = RoutingTask(
            task_id=0,
            job_id=0,
            op_id=1,
            source=(0, 0),
            destination=(0, 3),
            ready_time=0,
        )
        self.assertEqual(task.current_goal, (0, 0))
        self.assertFalse(task.is_loaded)

        task.pickup_time = 4
        self.assertEqual(task.current_goal, (0, 3))
        self.assertTrue(task.is_loaded)

    def test_environment_advances_pickup_before_delivery(self):
        env = object.__new__(PogemaLifeLongWithAssign)
        env.env_timeline = 7
        env.grid = SimpleNamespace(finishes_xy=[None])
        env._deliver = Mock()
        task = RoutingTask(
            task_id=0,
            job_id=0,
            op_id=1,
            source=(1, 1),
            destination=(1, 3),
            ready_time=0,
        )

        env._advance_transfer_at_position(0, task, (1, 1))
        self.assertEqual(task.pickup_time, 7)
        self.assertEqual(env.grid.finishes_xy[0], (1, 3))
        env._deliver.assert_not_called()

        env._advance_transfer_at_position(0, task, (1, 3))
        env._deliver.assert_called_once_with(0, task)

    def test_first_operation_source_resolves_to_fixed_job_depot(self):
        env = object.__new__(PogemaLifeLongWithAssign)
        env.raw_material_depots = [(0, 1), (3, 4)]
        env.machines = [Machine(0, (2, 2))]
        task = RoutingTask(
            task_id=0,
            job_id=3,
            op_id=0,
            source=(-1, 0),
            destination=(0, 0),
            ready_time=0,
        )

        resolved = env._resolve_routing_task(task)
        self.assertEqual(resolved.source, (3, 4))
        self.assertEqual(resolved.destination, (2, 2))


if __name__ == "__main__":
    unittest.main()
