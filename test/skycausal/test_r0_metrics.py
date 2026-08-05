import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiment.skycausal.reproducibility import (
    METRIC_SCHEMA_VERSION,
    build_run_manifest,
)
from sky_executor.grid_factory.factory.Metrics.collectors.industrial import (
    delivery_collect,
    paired_performance_recovery,
    recovery_collect,
)
from sky_executor.grid_factory.factory.Metrics.schedule_revision import (
    ScheduleRevisionTracker,
    compare_schedule_audits,
)
from sky_executor.grid_factory.factory.Metrics.hub import MetricsHub
from sky_executor.grid_factory.factory.Utils.structure import Job, Operation


class IndustrialMetricsTest(unittest.TestCase):
    def test_job_completion_controls_episode_done(self):
        hub = MetricsHub.__new__(MetricsHub)
        self.assertTrue(
            hub._check_done(
                {
                    "job_done": True,
                    "task_done": [False],
                    "agent_done": [False],
                }
            )
        )

    def test_delivery_metrics_include_unfinished_due_jobs(self):
        on_time = Job(
            job_id=0,
            ops=[Operation(0, 0, status="FINISHED")],
            due=10,
            completion_time=8,
        )
        late = Job(
            job_id=1,
            ops=[Operation(1, 0, status="FINISHED")],
            due=5,
            priority=2,
            completion_time=9,
        )
        unfinished = Job(
            job_id=2,
            ops=[Operation(2, 0, status="PENDING")],
            due=6,
        )

        metrics = delivery_collect(
            SimpleNamespace(jobs=[on_time, late, unfinished]),
            t=12,
        )

        self.assertEqual(metrics["throughput_jobs"], 2)
        self.assertEqual(metrics["due_job_count"], 3)
        self.assertAlmostEqual(metrics["on_time_delivery_rate"], 1 / 3)
        self.assertEqual(metrics["total_tardiness"], 10)
        self.assertEqual(metrics["total_weighted_tardiness"], 14)

    def test_resource_recovery_is_distinct_from_terminal_recovery(self):
        events = [
            {
                "step": 3,
                "type": "machine_breakdown",
                "payload": {"machine_id": 0},
            },
            {
                "step": 8,
                "type": "machine_recovery",
                "payload": {"machine_id": 0},
            },
            {
                "step": 7,
                "type": "agv_breakdown",
                "payload": {"agv_id": 0},
            },
        ]
        penv = SimpleNamespace(
            machines=[SimpleNamespace(status="OK")],
            agv_status=["DOWN"],
            _active_exception_obstacles=[],
            grid=SimpleNamespace(obstacles=np.zeros((2, 2), dtype=np.int8)),
        )
        metrics = recovery_collect(
            penv,
            t=10,
            event_history=events,
            event_metrics={
                "machine_down_steps_total": 6,
                "agv_down_steps_total": 4,
                "obstacle_blocked_steps_total": 0,
            },
        )

        self.assertEqual(metrics["resource_time_to_recover_mean"], 6)
        self.assertEqual(metrics["active_recovery_age_max"], 4)
        self.assertEqual(metrics["resource_disruption_loss_area"], 10)
        self.assertTrue(metrics["resource_loss_recompute_matches"])

    def test_paired_performance_loss_requires_a_baseline_twin(self):
        baseline = [
            {"step": step, "throughput": value}
            for step, value in enumerate([1, 2, 3, 4, 5], start=1)
        ]
        observed = [
            {"step": step, "throughput": value}
            for step, value in enumerate([1, 1, 2, 4, 5], start=1)
        ]

        metrics = paired_performance_recovery(
            baseline,
            observed,
            "throughput",
            recovery_start_step=2,
            stability_window=2,
        )

        self.assertEqual(metrics["cumulative_performance_loss"], 2)
        self.assertEqual(metrics["performance_recovered_at"], 4)
        self.assertEqual(metrics["performance_time_to_recover"], 2)


class ScheduleRevisionTest(unittest.TestCase):
    def test_revision_counts_machine_sequence_and_start_shift(self):
        before = {
            "initialized": True,
            "machine_assignments": {"0:0": 0, "1:0": 0},
            "operation_order": {"0": ["0:0", "1:0"]},
            "planned_start_times": {"0:0": 0, "1:0": 5},
        }
        after = {
            "initialized": True,
            "machine_assignments": {"0:0": 1, "1:0": 0},
            "operation_order": {"0": ["1:0"], "1": ["0:0"]},
            "planned_start_times": {"0:0": 2, "1:0": 4},
        }

        changes = compare_schedule_audits(before, after)
        self.assertEqual(changes["machine_assignment_change_count"], 1)
        self.assertEqual(changes["operation_sequence_change_count"], 2)
        self.assertEqual(changes["start_time_shift_total"], 3)

        tracker = ScheduleRevisionTracker()
        self.assertIsNone(tracker.observe(before, timeline=0))
        self.assertIsNone(tracker.observe(before, timeline=1))
        event = tracker.observe(after, timeline=2)
        self.assertIsNotNone(event)
        self.assertEqual(
            tracker.get_metrics()["schedule_revision_count"],
            1,
        )


class RunManifestTest(unittest.TestCase):
    def test_manifest_hashes_inputs_and_outputs(self):
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.txt"
            output_path = root / "output.json"
            input_path.write_text("input\n", encoding="utf-8")
            output_path.write_text("{}\n", encoding="utf-8")

            manifest = build_run_manifest(
                repo_root,
                {"seed": 42},
                [input_path],
                [output_path],
            )

        self.assertEqual(
            manifest["metric_schema_version"],
            METRIC_SCHEMA_VERSION,
        )
        self.assertEqual(len(manifest["inputs"][0]["sha256"]), 64)
        self.assertIn("commit", manifest["git"])
        self.assertIn("schedule_nervousness", manifest["metric_schema"])

    def test_manifest_uses_immutable_image_commit_without_git(self):
        commit = "a" * 40
        with patch(
            "experiment.skycausal.reproducibility.subprocess.run",
            side_effect=FileNotFoundError,
        ), patch.dict(
            "os.environ",
            {"SKYENGINE_CODE_COMMIT": commit},
            clear=True,
        ):
            manifest = build_run_manifest(
                Path("/app"),
                {"seed": 42},
                [],
                [],
            )

        self.assertEqual(manifest["git"]["commit"], commit)
        self.assertEqual(
            manifest["git"]["branch"],
            "immutable-container-image",
        )
        self.assertFalse(manifest["git"]["dirty"])


if __name__ == "__main__":
    unittest.main()
