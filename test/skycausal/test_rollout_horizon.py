import unittest
from types import SimpleNamespace

from experiment.skycausal.rollout_horizon import (
    capture_repair_operation_milestone,
    remaining_job_chain_lower_bound,
    repair_operation_milestone_status,
)


def _operation(
    job_id,
    op_id,
    status,
    durations,
    *,
    proc_time=0,
):
    return SimpleNamespace(
        job_id=job_id,
        op_id=op_id,
        status=status,
        machine_options_with_time=[
            (machine_id, duration)
            for machine_id, duration in enumerate(durations)
        ],
        nominal_proc_time=min(durations),
        proc_time=proc_time,
        remaining_proc_time=None,
    )


class RolloutHorizonTest(unittest.TestCase):
    def test_repair_operation_milestone_requires_both_conditions(self):
        operation = _operation(0, 0, "PENDING", [3])
        machine = SimpleNamespace(
            id=0,
            status="DOWN",
            repair_remaining=2,
            current_op=None,
        )
        env = SimpleNamespace(
            env_timeline=10,
            pogema_env=SimpleNamespace(
                jobs=[SimpleNamespace(ops=[operation])],
                machines=[machine],
                machine_process_time={0: 0},
            ),
        )
        milestone = capture_repair_operation_milestone(
            env,
            target_machine_id=0,
            required_new_finished_operations=1,
        )

        operation.status = "FINISHED"
        env.env_timeline = 12
        status = repair_operation_milestone_status(env, milestone)
        self.assertFalse(status["reached"])
        self.assertEqual(status["new_finished_operations"], 1)

        machine.status = "OK"
        machine.repair_remaining = 0
        status = repair_operation_milestone_status(env, milestone)
        self.assertTrue(status["reached"])
        self.assertEqual(status["elapsed_physical_steps"], 2)

    def test_remaining_job_chain_is_optimistic_makespan_bound(self):
        finished = _operation(0, 0, "FINISHED", [4])
        pending = _operation(0, 1, "PENDING", [5, 3])
        processing = _operation(
            1,
            0,
            "PROCESSING",
            [10],
            proc_time=10,
        )
        tail = _operation(1, 1, "PENDING", [2])
        machine = SimpleNamespace(
            id=0,
            status="OK",
            repair_remaining=0,
            current_op=processing,
        )
        env = SimpleNamespace(
            env_timeline=20,
            pogema_env=SimpleNamespace(
                jobs=[
                    SimpleNamespace(job_id=0, ops=[finished, pending]),
                    SimpleNamespace(job_id=1, ops=[processing, tail]),
                ],
                machines=[machine],
                machine_process_time={0: 4},
            ),
        )

        bound = remaining_job_chain_lower_bound(env)

        self.assertEqual(
            bound["remaining_work_by_job"],
            {"0": 3.0, "1": 8.0},
        )
        self.assertEqual(bound["critical_remaining_job_work"], 8.0)
        self.assertEqual(bound["lower_bound_makespan"], 28.0)
        self.assertEqual(bound["remaining_operation_count"], 3)


if __name__ == "__main__":
    unittest.main()
