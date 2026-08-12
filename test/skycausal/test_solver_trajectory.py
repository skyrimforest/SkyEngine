import unittest

from experiment.skycausal.solver_trajectory import (
    SolverTrajectoryEvent,
    SolverTrajectoryLog,
)


def _event(
    index,
    *,
    timestamp=None,
    elapsed=None,
    remaining=None,
    alternative_id="de-to-cp-sat",
):
    return SolverTrajectoryEvent(
        experiment_id="two-stage-pilot",
        cluster_id="maze/300",
        alternative_id=alternative_id,
        stage_id="stage-a" if index == 0 else "stage-b",
        event_index=index,
        timestamp_monotonic_ns=(
            1_000_000 + index * 100_000
            if timestamp is None
            else timestamp
        ),
        elapsed_wall_ms=(
            float(index * 100)
            if elapsed is None
            else elapsed
        ),
        remaining_wall_ms=(
            float(1_000 - index * 100)
            if remaining is None
            else remaining
        ),
        solver_id="de" if index == 0 else "cp_sat",
        solver_version="1.0",
        config_hash="config-v1",
        event_type="started" if index == 0 else "warm_imported",
        incumbent={
            "incumbent_id": f"incumbent-{index}",
            "objective": 100 - index,
        },
        progress={
            "time_since_last_improvement_ms": index * 20,
        },
        transition={
            "mode": "warm_switch" if index else "none",
        },
        resources={
            "solver_compute_ms": index * 80,
            "orchestration_overhead_ms": index * 20,
        },
        audit={"status": "passed"},
    )


class SolverTrajectoryEventTest(unittest.TestCase):
    def test_event_hash_is_stable(self):
        first = _event(0)
        second = _event(0)

        self.assertEqual(first.event_hash, second.event_hash)
        self.assertEqual(len(first.to_dict()["event_hash"]), 64)

    def test_event_rejects_non_finite_metrics(self):
        with self.assertRaisesRegex(
            ValueError,
            "finite JSON data",
        ):
            SolverTrajectoryEvent(
                experiment_id="pilot",
                cluster_id="maze/300",
                alternative_id="de",
                stage_id="stage-a",
                event_index=0,
                timestamp_monotonic_ns=0,
                elapsed_wall_ms=0,
                remaining_wall_ms=100,
                solver_id="de",
                solver_version="1",
                config_hash="config",
                event_type="observation",
                progress={"slope": float("nan")},
            )


class SolverTrajectoryLogTest(unittest.TestCase):
    def test_append_only_log_accepts_solver_switch(self):
        log = SolverTrajectoryLog()

        log.append(_event(0))
        log.append(_event(1))

        record = log.to_dict()
        self.assertEqual(record["event_count"], 2)
        self.assertEqual(
            record["events"][1]["solver_id"],
            "cp_sat",
        )
        self.assertEqual(len(record["log_hash"]), 64)
        restored = SolverTrajectoryLog.from_dict(record)
        self.assertEqual(restored.to_dict(), record)

    def test_log_hash_rejects_tampered_event(self):
        log = SolverTrajectoryLog()
        log.append(_event(0))
        record = log.to_dict()
        record["events"][0]["remaining_wall_ms"] = 999

        with self.assertRaisesRegex(ValueError, "event hash mismatch"):
            SolverTrajectoryLog.from_dict(record)

    def test_first_event_must_start_at_zero(self):
        log = SolverTrajectoryLog()

        with self.assertRaisesRegex(ValueError, "must be zero"):
            log.append(_event(1))

    def test_event_index_must_be_contiguous(self):
        log = SolverTrajectoryLog()
        log.append(_event(0))

        with self.assertRaisesRegex(ValueError, "increase by one"):
            log.append(_event(2))

    def test_monotonic_clock_cannot_move_backwards(self):
        log = SolverTrajectoryLog()
        first = _event(0, timestamp=1_000_000)
        log.append(first)

        with self.assertRaisesRegex(ValueError, "move backwards"):
            log.append(_event(1, timestamp=999_999))

    def test_remaining_budget_cannot_increase(self):
        log = SolverTrajectoryLog()
        log.append(_event(0, remaining=900))

        with self.assertRaisesRegex(ValueError, "must not increase"):
            log.append(_event(1, remaining=901))

    def test_identity_cannot_change_within_log(self):
        log = SolverTrajectoryLog()
        log.append(_event(0))

        with self.assertRaisesRegex(
            ValueError,
            "alternative_id changed",
        ):
            log.append(_event(1, alternative_id="other"))


if __name__ == "__main__":
    unittest.main()
