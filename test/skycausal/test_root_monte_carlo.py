import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from experiment.skycausal.decision_backend import (
    DecisionAction,
    DecisionBudget,
    DecisionState,
    FixedDecisionBackend,
    SolverPortfolio,
)
from experiment.skycausal.root_monte_carlo import (
    Deadline,
    RootSimulationResult,
    StratifiedRootMonteCarloBackend,
)
from experiment.skycausal.run_root_monte_carlo import (
    _cancel_remote_request_prefix,
    _capture_baseline_profile,
    _capture_semantic_signature,
    _load_or_capture_snapshot,
    _remote_request_cleanup_complete,
    _require_locked_provenance,
    _solver_fallback_failure_type,
)


class FakeClock:
    def __init__(self):
        self.now_ns = 1_000_000_000

    def __call__(self):
        return self.now_ns

    def advance_ms(self, value):
        self.now_ns += int(value * 1_000_000)


def _action(action_id, rank):
    return DecisionAction(
        action_id=action_id,
        recovery_operator=action_id,
        rank=rank,
    )


class LockedProvenanceTest(unittest.TestCase):
    def test_missing_provenance_is_rejected(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(
                RuntimeError,
                "SKYENGINE_IMAGE_DIGEST",
            ):
                _require_locked_provenance()

    def test_full_commits_and_image_digests_are_accepted(self):
        environment = {
            "SKYENGINE_IMAGE_DIGEST": f"sha256:{'1' * 64}",
            "FJSP_IMAGE_DIGEST": f"sha256:{'2' * 64}",
            "MAPF_IMAGE_DIGEST": f"sha256:{'3' * 64}",
            "FJSP_CODE_COMMIT": "4" * 40,
            "MAPF_CODE_COMMIT": "5" * 40,
        }
        with patch.dict("os.environ", environment, clear=True):
            self.assertEqual(
                _require_locked_provenance(),
                environment,
            )


class DeadlineTest(unittest.TestCase):
    def test_budget_reserves_split_soft_and_hard_deadlines(self):
        budget = DecisionBudget(
            wall_time_ms=200,
            commit_reserve_ms=20,
            cancellation_grace_ms=10,
            per_simulation_cap_ms=50,
        )

        deadline = Deadline.from_budget(
            budget,
            started_at_ns=1_000_000_000,
        )

        self.assertEqual(
            deadline.soft_deadline_ns,
            1_170_000_000,
        )
        self.assertEqual(
            deadline.hard_deadline_ns,
            1_180_000_000,
        )
        self.assertTrue(
            deadline.can_admit(
                50,
                now_ns=1_100_000_000,
            )
        )
        self.assertFalse(
            deadline.can_admit(
                80,
                now_ns=1_100_000_000,
            )
        )

    def test_budget_rejects_reserves_that_remove_search_time(self):
        with self.assertRaisesRegex(ValueError, "leave search time"):
            DecisionBudget(
                wall_time_ms=100,
                commit_reserve_ms=80,
                cancellation_grace_ms=20,
            )


class RootInfrastructureCleanupTest(unittest.TestCase):
    def test_cancel_remote_request_prefix_is_targeted_and_audited(self):
        active = Mock()
        active.json.return_value = {
            "status": "ok",
            "active_request_ids": [
                "root-worker-1-mapf-a",
                "other-worker-mapf-b",
            ]
        }
        quiescent = Mock()
        quiescent.json.return_value = {
            "status": "ok",
            "active_request_ids": ["other-worker-mapf-b"]
        }
        cancelled = Mock(status_code=200, content=b"{}")
        cancelled.json.return_value = {"status": "cancelled"}

        with patch(
            "experiment.skycausal.run_root_monte_carlo.requests.get",
            side_effect=[active, quiescent],
        ), patch(
            "experiment.skycausal.run_root_monte_carlo.requests.post",
            return_value=cancelled,
        ) as post:
            audits = _cancel_remote_request_prefix(
                {"http://mapf"},
                "root-worker-1",
            )

        post.assert_called_once_with(
            "http://mapf/cancel/root-worker-1-mapf-a",
            json={"reason": "client_timeout"},
            timeout=0.5,
        )
        self.assertTrue(_remote_request_cleanup_complete(audits))
        self.assertEqual(
            audits[0]["active_request_ids_after"],
            [],
        )
        audits[0]["cancellations"][0]["http_status"] = 400
        self.assertFalse(_remote_request_cleanup_complete(audits))

    def test_solver_fallback_is_a_branch_failure(self):
        self.assertEqual(
            _solver_fallback_failure_type(
                {
                    "fjsp_fallback_used": True,
                    "mapf_fallback_count": 0,
                }
            ),
            "fjsp_solver_fallback",
        )
        self.assertEqual(
            _solver_fallback_failure_type(
                {
                    "fjsp_fallback_used": False,
                    "mapf_fallback_count": 1,
                }
            ),
            "mapf_solver_fallback",
        )
        self.assertIsNone(
            _solver_fallback_failure_type(
                {
                    "fjsp_fallback_used": False,
                    "mapf_fallback_count": 0,
                }
            )
        )


class RootSimulationResultTest(unittest.TestCase):
    def test_incomplete_result_cannot_expose_backup_cost(self):
        with self.assertRaisesRegex(
            ValueError,
            "must not be exposed",
        ):
            RootSimulationResult(
                status="cancelled",
                cumulative_cost=1.0,
            )


class RootSnapshotArtifactTest(unittest.TestCase):
    def test_deterministic_capture_profile_does_not_change_actions(self):
        baseline = {
            "fjsp": {
                "algorithm": "cp_sat",
                "budget_ms": 1000,
                "timeout_seconds": 2.0,
                "config": {
                    "time_limit": 1.0,
                    "num_workers": 1,
                },
            }
        }

        capture = _capture_baseline_profile(
            baseline,
            time_limit_seconds=5.0,
            max_deterministic_time=0.1,
        )

        self.assertEqual(
            capture["fjsp"]["config"]["max_deterministic_time"],
            0.1,
        )
        self.assertEqual(capture["fjsp"]["budget_ms"], 5000)
        self.assertNotIn(
            "max_deterministic_time",
            baseline["fjsp"]["config"],
        )

    def test_capture_signature_ignores_runtime_identifiers(self):
        def snapshot(revision_id):
            return {
                "env_timeline": 10,
                "pogema_env": {"machines": [1, 2]},
                "coordinator": {
                    "schedule_revision_tracker": {
                        "last_audit": {
                            "plan_revision_id": revision_id,
                            "machine_assignments": {"1:1": 2},
                        }
                    }
                },
            }

        first = _capture_semantic_signature(
            snapshot("runtime-a"),
            {"machine_id": 2},
            state_key={"seed": 7},
            clean_physical_outcome_hash="1" * 64,
        )
        second = _capture_semantic_signature(
            snapshot("runtime-b"),
            {"machine_id": 2},
            state_key={"seed": 7},
            clean_physical_outcome_hash="1" * 64,
        )

        self.assertEqual(first, second)

    def test_snapshot_is_captured_once_then_reused(self):
        state_key = {"seed": 7, "input_hash": "fixture"}
        capture_result = (
            {"state": "snapshot"},
            {"type": "machine_breakdown"},
            {"clean_makespan": 10},
        )
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "snapshot.pkl"
            with patch(
                "experiment.skycausal.run_root_monte_carlo."
                "_capture_snapshot",
                return_value=capture_result,
            ) as capture:
                first = _load_or_capture_snapshot(
                    artifact,
                    state_key=state_key,
                    fjsp_path="fixture.json",
                    mapf_spec="fixture@maps.yaml",
                    seed=7,
                    baseline_profile={},
                    num_agv=4,
                    max_steps=100,
                    due_factor=1.1,
                    processing_time_preset="moderate_variance",
                )
            self.assertEqual(capture.call_count, 1)
            self.assertTrue(
                first[2]["snapshot_artifact"]["created"]
            )

            with patch(
                "experiment.skycausal.run_root_monte_carlo."
                "_capture_snapshot",
                side_effect=AssertionError("must not recapture"),
            ):
                second = _load_or_capture_snapshot(
                    artifact,
                    state_key=state_key,
                    fjsp_path="fixture.json",
                    mapf_spec="fixture@maps.yaml",
                    seed=7,
                    baseline_profile={},
                    num_agv=4,
                    max_steps=100,
                    due_factor=1.1,
                    processing_time_preset="moderate_variance",
                )
            self.assertEqual(first[0], second[0])
            self.assertEqual(first[1], second[1])
            self.assertFalse(
                second[2]["snapshot_artifact"]["created"]
            )
            self.assertEqual(
                first[2]["snapshot_artifact"]["sha256"],
                second[2]["snapshot_artifact"]["sha256"],
            )

            with self.assertRaisesRegex(
                ValueError,
                "state key does not match",
            ):
                _load_or_capture_snapshot(
                    artifact,
                    state_key={"seed": 8},
                    fjsp_path="fixture.json",
                    mapf_spec="fixture@maps.yaml",
                    seed=8,
                    baseline_profile={},
                    num_agv=4,
                    max_steps=100,
                    due_factor=1.1,
                    processing_time_preset="moderate_variance",
                )


class StratifiedRootMonteCarloBackendTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.state = DecisionState(event_type="machine_breakdown")
        self.actions = (_action("a", 0), _action("b", 1))
        self.portfolio = SolverPortfolio()

    def _budget(self, *, simulation_limit=6, wall_time_ms=300):
        return DecisionBudget(
            wall_time_ms=wall_time_ms,
            simulation_limit=simulation_limit,
            commit_reserve_ms=10,
            cancellation_grace_ms=10,
            per_simulation_cap_ms=50,
        )

    def test_complete_paired_strata_select_lowest_mean_cost(self):
        calls = []

        def evaluator(_state, action, seed, _deadline):
            calls.append((seed, action.action_id))
            self.clock.advance_ms(5)
            base = {"a": 10.0, "b": 5.0}[action.action_id]
            return RootSimulationResult.completed(base + seed)

        backend = StratifiedRootMonteCarloBackend(
            evaluator,
            FixedDecisionBackend("a"),
            planning_seed_base=20,
            clock_ns=self.clock,
        )

        decision = backend.decide(
            self.state,
            self.actions,
            self.portfolio,
            self._budget(),
        )

        self.assertEqual(decision.selected_action.action_id, "b")
        self.assertEqual(
            calls,
            [
                (20, "a"),
                (20, "b"),
                (21, "a"),
                (21, "b"),
                (22, "a"),
                (22, "b"),
            ],
        )
        for evaluation in decision.evaluations:
            self.assertEqual(
                evaluation["completed_simulations"],
                3,
            )
            self.assertEqual(
                evaluation["planning_seeds"],
                [20, 21, 22],
            )
            self.assertEqual(
                evaluation["partial_backup_count"],
                0,
            )

    def test_insufficient_admission_budget_uses_fixed_fallback(self):
        calls = []

        def evaluator(*args):
            calls.append(args)
            return RootSimulationResult.completed(1)

        backend = StratifiedRootMonteCarloBackend(
            evaluator,
            FixedDecisionBackend("b"),
            clock_ns=self.clock,
        )

        decision = backend.decide(
            self.state,
            self.actions,
            self.portfolio,
            self._budget(
                simulation_limit=2,
                wall_time_ms=100,
            ),
        )

        self.assertEqual(calls, [])
        self.assertEqual(decision.selected_action.action_id, "b")
        self.assertIn(
            "insufficient_budget_for_root_coverage",
            decision.reason,
        )

    def test_incomplete_first_stratum_has_zero_backup(self):
        def evaluator(_state, action, _seed, _deadline):
            self.clock.advance_ms(5)
            if action.action_id == "a":
                return RootSimulationResult.completed(10)
            return RootSimulationResult(status="cancelled")

        backend = StratifiedRootMonteCarloBackend(
            evaluator,
            FixedDecisionBackend("a"),
            clock_ns=self.clock,
        )

        decision = backend.decide(
            self.state,
            self.actions,
            self.portfolio,
            self._budget(simulation_limit=2),
        )

        self.assertEqual(decision.selected_action.action_id, "a")
        self.assertIn(
            "insufficient_complete_root_coverage",
            decision.reason,
        )
        attempts = [
            attempt
            for evaluation in decision.evaluations
            for attempt in evaluation["simulation_attempts"]
        ]
        self.assertEqual(len(attempts), 2)
        self.assertFalse(
            any(
                attempt["accepted_for_backup"]
                for attempt in attempts
            )
        )
        self.assertTrue(
            all(
                evaluation["completed_simulations"] == 0
                for evaluation in decision.evaluations
            )
        )

    def test_incomplete_later_stratum_does_not_erase_coverage(self):
        def evaluator(_state, action, seed, _deadline):
            self.clock.advance_ms(5)
            if seed == 1 and action.action_id == "b":
                return RootSimulationResult(status="hard_deadline")
            return RootSimulationResult.completed(
                {"a": 10.0, "b": 5.0}[action.action_id]
            )

        backend = StratifiedRootMonteCarloBackend(
            evaluator,
            FixedDecisionBackend("a"),
            planning_seed_base=0,
            clock_ns=self.clock,
        )

        decision = backend.decide(
            self.state,
            self.actions,
            self.portfolio,
            self._budget(simulation_limit=4),
        )

        self.assertEqual(decision.selected_action.action_id, "b")
        for evaluation in decision.evaluations:
            self.assertEqual(
                evaluation["completed_simulations"],
                1,
            )
            self.assertEqual(evaluation["planning_seeds"], [0])
            self.assertEqual(
                evaluation["partial_backup_count"],
                0,
            )
        second_a = next(
            attempt
            for evaluation in decision.evaluations
            if evaluation["action_id"] == "a"
            for attempt in evaluation["simulation_attempts"]
            if attempt["planning_seed"] == 1
        )
        self.assertFalse(second_a["accepted_for_backup"])

    def test_late_completed_simulation_is_not_backed_up(self):
        def evaluator(_state, _action, _seed, _deadline):
            self.clock.advance_ms(60)
            return RootSimulationResult.completed(1)

        backend = StratifiedRootMonteCarloBackend(
            evaluator,
            FixedDecisionBackend("a"),
            clock_ns=self.clock,
        )

        decision = backend.decide(
            self.state,
            self.actions,
            self.portfolio,
            self._budget(simulation_limit=2),
        )

        self.assertEqual(decision.selected_action.action_id, "a")
        self.assertTrue(
            all(
                evaluation["completed_simulations"] == 0
                for evaluation in decision.evaluations
            )
        )
        first_attempt = decision.evaluations[0][
            "simulation_attempts"
        ][0]
        self.assertEqual(first_attempt["status"], "completed")
        self.assertFalse(first_attempt["accepted_for_backup"])

    def test_evaluator_exception_is_audited_and_falls_back(self):
        def evaluator(*_args):
            self.clock.advance_ms(1)
            raise RuntimeError("fixture failure")

        backend = StratifiedRootMonteCarloBackend(
            evaluator,
            FixedDecisionBackend("b"),
            clock_ns=self.clock,
        )

        decision = backend.decide(
            self.state,
            self.actions,
            self.portfolio,
            self._budget(simulation_limit=2),
        )

        self.assertEqual(decision.selected_action.action_id, "b")
        attempt = decision.evaluations[0][
            "simulation_attempts"
        ][0]
        self.assertEqual(attempt["status"], "failed")
        self.assertEqual(
            attempt["evaluator_error"]["type"],
            "RuntimeError",
        )

    def test_parallel_strata_use_one_cap_and_commit_atomically(self):
        clock = self.clock

        class BatchEvaluator:
            def __init__(self):
                self.calls = []

            def __call__(self, *_args):
                raise AssertionError("scalar evaluator must not run")

            def evaluate_stratum(
                self,
                _state,
                actions,
                seed,
                deadlines,
            ):
                self.calls.append(
                    (
                        seed,
                        [action.action_id for action in actions],
                        [deadline.to_dict() for deadline in deadlines],
                    )
                )
                clock.advance_ms(5)
                return tuple(
                    RootSimulationResult.completed(
                        {"a": 10.0, "b": 5.0}[action.action_id]
                    )
                    for action in actions
                )

        evaluator = BatchEvaluator()
        backend = StratifiedRootMonteCarloBackend(
            evaluator,
            FixedDecisionBackend("a"),
            planning_seed_base=30,
            clock_ns=self.clock,
        )

        decision = backend.decide(
            self.state,
            self.actions,
            self.portfolio,
            self._budget(
                simulation_limit=4,
                wall_time_ms=100,
            ),
        )

        self.assertEqual(decision.selected_action.action_id, "b")
        self.assertEqual(
            [(seed, actions) for seed, actions, _ in evaluator.calls],
            [(30, ["a", "b"]), (31, ["a", "b"])],
        )
        self.assertEqual(
            decision.backend_config["stratum_evaluation_mode"],
            "parallel",
        )
        for evaluation in decision.evaluations:
            self.assertEqual(
                evaluation["completed_simulations"],
                2,
            )
            self.assertTrue(
                all(
                    attempt["accepted_for_backup"]
                    for attempt in evaluation[
                        "simulation_attempts"
                    ]
                )
            )

    def test_incomplete_parallel_stratum_has_zero_backup(self):
        class BatchEvaluator:
            def __call__(self, *_args):
                raise AssertionError("scalar evaluator must not run")

            def evaluate_stratum(
                self,
                _state,
                _actions,
                _seed,
                _deadlines,
            ):
                return (
                    RootSimulationResult.completed(1),
                    RootSimulationResult(status="hard_deadline"),
                )

        backend = StratifiedRootMonteCarloBackend(
            BatchEvaluator(),
            FixedDecisionBackend("b"),
            clock_ns=self.clock,
        )

        decision = backend.decide(
            self.state,
            self.actions,
            self.portfolio,
            self._budget(
                simulation_limit=2,
                wall_time_ms=100,
            ),
        )

        self.assertEqual(decision.selected_action.action_id, "b")
        for evaluation in decision.evaluations:
            self.assertEqual(
                evaluation["completed_simulations"],
                0,
            )
            self.assertFalse(
                any(
                    attempt["accepted_for_backup"]
                    for attempt in evaluation[
                        "simulation_attempts"
                    ]
                )
            )


if __name__ == "__main__":
    unittest.main()
