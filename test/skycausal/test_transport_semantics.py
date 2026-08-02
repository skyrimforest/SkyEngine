import unittest
from types import SimpleNamespace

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


class TransportSemanticsTest(unittest.TestCase):
    def test_bfs_uses_row_col_on_non_square_grid(self):
        obstacles = np.zeros((2, 4), dtype=np.int8)
        self.assertEqual(
            bfs_shortest_path(obstacles, (0, 0), (0, 3)),
            3.0,
        )
        self.assertEqual(_bfs(obstacles, (0, 0))[(0, 3)], 3)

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
        static_solver.plan({"jobs": jobs, "machines": machines})
        self.assertEqual(
            static_solver.get_schedule_audit()["machine_assignments"]["0:1"],
            1,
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

    def test_delay_baseline_starts_at_assignment_origin(self):
        obstacles = np.zeros((2, 4), dtype=np.int8)
        task = RoutingTask(
            task_id=0,
            job_id=0,
            op_id=0,
            source=(1, 0),
            destination=(0, 3),
            ready_time=0,
            create_time=0,
            assign_time=1,
            finish_time=5,
            assigned_from=(0, 0),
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

    def test_feedback_rejects_wrong_machine_pair_origin(self):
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
            finish_time=5,
            assigned_from=(1, 0),
        )

        estimator.update_from_task(task)
        stats = estimator.get_stats()
        self.assertEqual(stats["feedback_update_count"], 0)
        self.assertEqual(stats["feedback_origin_mismatch_count"], 1)
        self.assertEqual(stats["num_corrected_pairs"], 0)


if __name__ == "__main__":
    unittest.main()
