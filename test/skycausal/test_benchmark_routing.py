import unittest
from types import SimpleNamespace

from experiment.skycausal.benchmark_routing import (
    terminal_capped_makespan,
    transport_execution_audit,
)
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask


class TerminalCappedMakespanTest(unittest.TestCase):
    def test_completed_episode_uses_observed_makespan(self):
        self.assertEqual(
            terminal_capped_makespan(
                done=True,
                summary={"completed_makespan": 231},
                steps=233,
                episode_cap=500,
            ),
            231,
        )

    def test_failed_episode_uses_cap_instead_of_early_timeline(self):
        self.assertEqual(
            terminal_capped_makespan(
                done=False,
                summary={"full_makespan": 17},
                steps=19,
                episode_cap=500,
            ),
            500,
        )

    def test_transport_audit_checks_pickup_location_and_order(self):
        task = RoutingTask(
            task_id=1,
            job_id=0,
            op_id=1,
            source=(1, 1),
            destination=(1, 3),
            ready_time=0,
            assign_time=2,
            pickup_time=4,
            pickup_at=(1, 1),
            finish_time=7,
        )
        audit = transport_execution_audit(
            SimpleNamespace(agv_finished_tasks=[[task]])
        )
        self.assertEqual(audit["task_count"], 1)
        self.assertEqual(audit["invalid_source_pickup_count"], 0)
        self.assertEqual(audit["timestamp_order_violation_count"], 0)
        self.assertEqual(audit["empty_pickup_time_mean"], 2.0)
        self.assertEqual(audit["loaded_transport_time_mean"], 3.0)


if __name__ == "__main__":
    unittest.main()
