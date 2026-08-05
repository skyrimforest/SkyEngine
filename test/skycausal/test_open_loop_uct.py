import unittest
from types import SimpleNamespace

from experiment.skycausal.decision_backend import (
    DecisionAction,
    DecisionBudget,
    DecisionState,
    FixedDecisionBackend,
    SolverPortfolio,
)
from experiment.skycausal.open_loop_uct import OpenLoopUCTBackend
from experiment.skycausal.root_monte_carlo import (
    RootSimulationResult,
)
from experiment.skycausal.run_open_loop_uct import (
    _selected_profile_sequence,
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


class OpenLoopUCTBackendTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.state = DecisionState(event_type="machine_breakdown")
        self.actions = (_action("a", 0), _action("b", 1))
        self.portfolio = SolverPortfolio()

    def _budget(self, *, simulation_limit=5, wall_time_ms=500):
        return DecisionBudget(
            wall_time_ms=wall_time_ms,
            simulation_limit=simulation_limit,
            commit_reserve_ms=10,
            cancellation_grace_ms=10,
            per_simulation_cap_ms=50,
        )

    def _backend(self, evaluator):
        return OpenLoopUCTBackend(
            evaluator,
            FixedDecisionBackend("a"),
            planning_seed_base=7,
            max_depth=2,
            clock_ns=self.clock,
        )

    def test_paired_root_coverage_then_expands_sequence(self):
        calls = []

        def evaluator(_state, sequence, seed, _deadline):
            action_ids = tuple(
                action.action_id for action in sequence
            )
            calls.append((seed, action_ids))
            self.clock.advance_ms(5)
            costs = {
                ("a",): 10.0,
                ("b",): 5.0,
                ("b", "a"): 4.0,
                ("b", "b"): 1.0,
            }
            return RootSimulationResult.completed(costs[action_ids])

        decision = self._backend(evaluator).decide(
            self.state,
            self.actions,
            self.portfolio,
            self._budget(simulation_limit=4),
        )

        self.assertEqual(
            calls,
            [
                (7, ("a",)),
                (7, ("b",)),
                (9, ("b", "a")),
                (10, ("b", "b")),
            ],
        )
        self.assertEqual(decision.selected_action.action_id, "b")
        by_action = {
            item["action_id"]: item
            for item in decision.evaluations
        }
        self.assertEqual(by_action["a"]["visits"], 1)
        self.assertEqual(by_action["b"]["visits"], 3)
        self.assertEqual(
            by_action["b"]["planning_seeds"],
            [7, 9, 10],
        )
        tree = decision.backend_config["tree"]
        self.assertEqual(tree["visits"], 4)
        b_node = next(
            child
            for child in tree["children"]
            if child["action_sequence"] == ["b"]
        )
        self.assertEqual(
            [
                child["action_sequence"]
                for child in b_node["children"]
            ],
            [["b", "a"], ["b", "b"]],
        )

    def test_incomplete_root_stratum_has_zero_backup(self):
        def evaluator(_state, sequence, _seed, _deadline):
            self.clock.advance_ms(5)
            if sequence[0].action_id == "a":
                return RootSimulationResult.completed(1.0)
            return RootSimulationResult(status="hard_deadline")

        decision = self._backend(evaluator).decide(
            self.state,
            self.actions,
            self.portfolio,
            self._budget(),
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
        self.assertTrue(
            all(
                not attempt["accepted_for_backup"]
                for attempt in attempts
            )
        )
        self.assertTrue(
            all(
                evaluation["visits"] == 0
                for evaluation in decision.evaluations
            )
        )

    def test_late_completed_root_result_is_not_backed_up(self):
        def evaluator(_state, _sequence, _seed, _deadline):
            self.clock.advance_ms(60)
            return RootSimulationResult.completed(1.0)

        decision = self._backend(evaluator).decide(
            self.state,
            self.actions,
            self.portfolio,
            self._budget(),
        )

        attempts = [
            attempt
            for evaluation in decision.evaluations
            for attempt in evaluation["simulation_attempts"]
        ]
        self.assertEqual(len(attempts), 1)
        self.assertFalse(attempts[0]["accepted_for_backup"])
        self.assertTrue(
            all(
                evaluation["completed_simulations"] == 0
                for evaluation in decision.evaluations
            )
        )

    def test_limit_before_root_coverage_uses_fallback(self):
        calls = []

        def evaluator(*args):
            calls.append(args)
            return RootSimulationResult.completed(1.0)

        decision = self._backend(evaluator).decide(
            self.state,
            self.actions,
            self.portfolio,
            self._budget(simulation_limit=1),
        )

        self.assertEqual(calls, [])
        self.assertEqual(decision.selected_action.action_id, "a")
        self.assertIn(
            "insufficient_complete_root_coverage",
            decision.reason,
        )

    def test_parallel_root_stratum_uses_one_cap(self):
        clock = self.clock

        class ParallelEvaluator:
            def __call__(self, *_args):
                raise AssertionError("no post-coverage simulation")

            def evaluate_root_stratum(
                self,
                _state,
                actions,
                _seed,
                _deadlines,
            ):
                clock.advance_ms(30)
                return [
                    RootSimulationResult.completed(
                        10.0 if action.action_id == "a" else 5.0
                    )
                    for action in actions
                ]

        backend = self._backend(ParallelEvaluator())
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
        self.assertEqual(
            decision.backend_config["root_evaluation_mode"],
            "parallel",
        )
        self.assertTrue(
            all(
                evaluation["completed_simulations"] == 1
                for evaluation in decision.evaluations
            )
        )

    def test_parallel_incomplete_stratum_is_atomic(self):
        class ParallelEvaluator:
            def __call__(self, *_args):
                raise AssertionError("no post-coverage simulation")

            def evaluate_root_stratum(
                self,
                _state,
                _actions,
                _seed,
                _deadlines,
            ):
                return [
                    RootSimulationResult.completed(1.0),
                    RootSimulationResult(status="hard_deadline"),
                ]

        decision = self._backend(ParallelEvaluator()).decide(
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
        attempts = [
            attempt
            for evaluation in decision.evaluations
            for attempt in evaluation["simulation_attempts"]
        ]
        self.assertEqual(len(attempts), 2)
        self.assertTrue(
            all(
                not attempt["accepted_for_backup"]
                for attempt in attempts
            )
        )

    def test_selection_is_invariant_to_cost_scale(self):
        def run(scale):
            self.clock = FakeClock()
            calls = []

            def evaluator(_state, sequence, _seed, _deadline):
                action_ids = tuple(
                    action.action_id for action in sequence
                )
                calls.append(action_ids)
                self.clock.advance_ms(5)
                root_cost = (
                    10.0 if action_ids[0] == "a" else 5.0
                )
                continuation_cost = (
                    2.0
                    if len(action_ids) == 2
                    and action_ids[1] == "a"
                    else 0.0
                )
                return RootSimulationResult.completed(
                    scale * (root_cost + continuation_cost)
                )

            decision = self._backend(evaluator).decide(
                self.state,
                self.actions,
                self.portfolio,
                self._budget(simulation_limit=6),
            )
            return calls, decision.selected_action.action_id

        unit_calls, unit_selection = run(1.0)
        scaled_calls, scaled_selection = run(1000.0)

        self.assertEqual(scaled_calls, unit_calls)
        self.assertEqual(scaled_selection, unit_selection)

    def test_fallback_decision_uses_default_continuation(self):
        decision = SimpleNamespace(
            selected_action=SimpleNamespace(action_id="a"),
            backend_config={"type": "open_loop_uct"},
        )

        self.assertEqual(
            _selected_profile_sequence(
                decision,
                default_continuation_profile="b",
            ),
            ["a", "b"],
        )


if __name__ == "__main__":
    unittest.main()
