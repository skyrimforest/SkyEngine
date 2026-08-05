import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from experiment.skycausal.flat_root_teacher_retry import (
    _bundle_payload,
    classify_root_run,
    health_is_quiescent,
    validate_attempt_bundle,
    validate_protocol_root_arguments,
    wait_for_quiescence,
)


def _health(*, active=0, sessions=0):
    return {
        "fjsp": {
            "http://fjsp": {
                "status": "ok",
                "active_request_count": active,
            }
        },
        "mapf": {
            "http://mapf": {
                "status": "ok",
                "active_request_count": active,
                "session_count": sessions,
            }
        },
    }


def _run(*, status="completed", gate_passed=True):
    checks = {
        "root_coverage_complete": gate_passed,
        "partial_backup_count_zero": True,
        "all_process_deadlines_accounted": True,
        "all_branches_error_free": True,
        "all_physical_invariants_passed": True,
        "all_fjsp_deadlines_accounted": True,
        "all_mapf_deadlines_accounted": True,
        "all_rollout_horizons_completed": True,
        "selected_lowest_mean_cost": gate_passed,
        "search_within_wall_budget": True,
        "worker_pool_warmup_complete": True,
        "worker_session_cleanup_complete": True,
        "all_services_quiescent": gate_passed,
        "all_mapf_sessions_released": True,
    }
    evaluations = []
    for action_id in ("a", "b"):
        evaluations.append(
            {
                "action_id": action_id,
                "completed_simulations": 1 if gate_passed else 0,
                "simulation_attempts": [
                    {
                        "action_id": action_id,
                        "status": status,
                        "accepted_for_backup": gate_passed,
                    }
                ],
            }
        )
    return {
        "gate_passed": gate_passed,
        "gate_checks": checks,
        "decision": {"evaluations": evaluations},
    }


def _metadata():
    return argparse.Namespace(
        family="j10",
        fjsp_path="/dataset/fjsp/J10P5M6.json",
        topology="maze",
        map_spec=(
            "medium-mazes-seed-0000@/dataset/mapf/medium_maps.yaml"
        ),
        profile_config=Path(
            "experiment/skycausal/protocols/"
            "joint_profiles_deadline_v2.json"
        ),
        snapshot_artifact=Path("/snapshots/maze_seed130.pkl"),
        seed=130,
        planning_seed_base=2010130,
        severity="high",
        num_agv=4,
        max_steps=1000,
        due_factor=1.1,
        processing_time_preset="moderate_variance",
        rollout_horizon="terminal",
        milestone_operations=5,
        execution_mode="warm_profile_pool",
        warmup_timeout_seconds=30.0,
        search_budget_ms=12000,
        per_simulation_cap_ms=10000,
        commit_reserve_ms=100,
        cancellation_grace_ms=100,
        simulation_limit=6,
        termination_grace_ms=50,
    )


def _write_attempt_files(root, attempt_index, run):
    prefix = f"attempt_{attempt_index:02d}"
    contents = {
        f"{prefix}.json": json.dumps(run, sort_keys=True),
        f"{prefix}_manifest.json": "manifest",
        f"{prefix}.log": "log",
    }
    records = {}
    for name, content in contents.items():
        path = root / name
        path.write_text(content, encoding="utf-8")
        records[name] = {
            "path": name,
            "sha256": hashlib.sha256(
                content.encode("utf-8")
            ).hexdigest(),
            "size_bytes": len(content),
        }
    return {
        "run": records[f"{prefix}.json"],
        "manifest": records[f"{prefix}_manifest.json"],
        "log": records[f"{prefix}.log"],
    }


def _barriers(attempt_count):
    return [
        {
            "phase": phase,
            "attempt_index": attempt_index,
            "passed": True,
        }
        for attempt_index in range(1, attempt_count + 1)
        for phase in ("before_attempt", "after_attempt")
    ]


class FakeClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


class FlatRootTeacherRetryTest(unittest.TestCase):
    def test_health_requires_zero_requests_and_mapf_sessions(self):
        self.assertTrue(health_is_quiescent(_health()))
        self.assertFalse(health_is_quiescent(_health(active=1)))
        self.assertFalse(health_is_quiescent(_health(sessions=1)))

    def test_quiescence_requires_consecutive_stable_samples(self):
        sequence = [
            _health(active=1),
            _health(),
            _health(active=1),
            _health(),
            _health(),
            _health(),
        ]
        clock = FakeClock()

        def read(_profiles):
            return sequence.pop(0)

        audit = wait_for_quiescence(
            {"profile": {}},
            timeout_ms=100,
            poll_ms=10,
            stable_samples=3,
            health_reader=read,
            clock=clock,
            sleep=clock.sleep,
        )

        self.assertTrue(audit["passed"])
        self.assertEqual(audit["sample_count"], 6)
        self.assertEqual(audit["observed_stable_samples"], 3)

    def test_complete_gate_is_accepted_without_retry(self):
        classification = classify_root_run(_run())

        self.assertTrue(classification["accepted"])
        self.assertFalse(classification["retryable"])
        self.assertEqual(classification["classification"], "accepted")

    def test_protocol_arguments_are_frozen(self):
        metadata = _metadata()

        role = validate_protocol_root_arguments(metadata, [])

        self.assertEqual(role, "teacher_planning")
        metadata.per_simulation_cap_ms = 9999
        with self.assertRaisesRegex(ValueError, "do not match"):
            validate_protocol_root_arguments(metadata, [])

    def test_atomic_hard_deadline_is_retryable(self):
        run = _run(status="hard_deadline", gate_passed=False)

        classification = classify_root_run(run)

        self.assertFalse(classification["accepted"])
        self.assertTrue(classification["retryable"])
        self.assertEqual(
            classification["classification"],
            "retryable_atomic_hard_deadline",
        )

    def test_partial_backup_is_never_retryable(self):
        run = _run(status="hard_deadline", gate_passed=False)
        run["decision"]["evaluations"][0]["completed_simulations"] = 1
        run["decision"]["evaluations"][0]["simulation_attempts"][0][
            "accepted_for_backup"
        ] = True

        classification = classify_root_run(run)

        self.assertFalse(classification["retryable"])
        self.assertEqual(
            classification["classification"],
            "nonretryable_nonatomic_failure",
        )

    def test_physical_failure_is_never_retryable(self):
        run = _run(status="hard_deadline", gate_passed=False)
        run["gate_checks"]["all_physical_invariants_passed"] = False

        classification = classify_root_run(run)

        self.assertFalse(classification["retryable"])
        self.assertEqual(
            classification["classification"],
            "nonretryable_semantic_gate_failure",
        )

    def test_attempt_bundle_hashes_all_attempt_files(self):
        protocol_sha256 = "a" * 64
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = _write_attempt_files(root, 1, _run())
            metadata = _metadata()
            attempts = [
                {
                    "attempt_index": 1,
                    "classification": "accepted",
                    "retryable": False,
                    "accepted": True,
                    "reasons": [],
                    **records,
                    "post_attempt_barrier": {"passed": True},
                }
            ]
            bundle = _bundle_payload(
                protocol_sha256=protocol_sha256,
                metadata=metadata,
                snapshot_sha256="b" * 64,
                root_arguments=["--seed", "130"],
                attempts=attempts,
                barriers=_barriers(1),
                accepted_attempt_index=1,
                final_status="accepted",
            )
            path = root / "attempt_bundle.json"
            path.write_text(
                json.dumps(bundle, sort_keys=True),
                encoding="utf-8",
            )

            validated = validate_attempt_bundle(
                path,
                expected_protocol_sha256=protocol_sha256,
            )

            self.assertEqual(validated["final_status"], "accepted")
            (root / "attempt_01.log").write_text(
                "tampered",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "log hash mismatch"):
                validate_attempt_bundle(path)

    def test_bundle_cannot_select_retryable_attempt(self):
        protocol_sha256 = "c" * 64
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = _write_attempt_files(
                root,
                1,
                _run(status="hard_deadline", gate_passed=False),
            )
            attempts = [
                {
                    "attempt_index": 1,
                    "classification": (
                        "retryable_atomic_hard_deadline"
                    ),
                    "retryable": True,
                    "accepted": False,
                    "reasons": ["hard_deadline"],
                    **records,
                    "post_attempt_barrier": {"passed": True},
                }
            ]
            bundle = _bundle_payload(
                protocol_sha256=protocol_sha256,
                metadata=_metadata(),
                snapshot_sha256="d" * 64,
                root_arguments=["--seed", "130"],
                attempts=attempts,
                barriers=_barriers(1),
                accepted_attempt_index=1,
                final_status="accepted",
            )
            path = root / "attempt_bundle.json"
            path.write_text(
                json.dumps(bundle, sort_keys=True),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "accepted attempt classification mismatch",
            ):
                validate_attempt_bundle(path)


if __name__ == "__main__":
    unittest.main()
