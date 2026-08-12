import unittest

from experiment.skycausal.portfolio_allocators import (
    FixedBudgetPortfolioSampler,
    SuccessiveHalvingPortfolioSampler,
)
from experiment.skycausal.portfolio_sampling import (
    ProgressiveWideningPortfolioMCTS,
)
from experiment.skycausal.run_online_meta_episode import (
    _make_coordinator,
)
from experiment.skycausal.run_online_meta_instance import (
    _allocator_config,
    _build_parser,
    _probe_schedule,
    _resolve_map_spec,
)


class OnlineMetaInstanceConfigTest(unittest.TestCase):
    def test_initial_coordinator_uses_deterministic_time(self):
        coordinator = _make_coordinator(
            "http://127.0.0.1:18202",
            52,
            time_limit_seconds=5.0,
            max_deterministic_time=0.1,
        )

        self.assertEqual(
            coordinator.job_solver.solver_config,
            {
                "time_limit": 5.0,
                "max_deterministic_time": 0.1,
                "num_workers": 1,
                "seed": 52,
            },
        )

    def test_mcts_and_halving_share_budget_schedule(self):
        mcts = _allocator_config(
            "mcts",
            None,
            (500, 1000),
            5,
            4000,
            500,
        )
        halving = _allocator_config(
            "successive_halving",
            None,
            (500, 1000),
            5,
            4000,
            500,
        )

        self.assertIs(mcts[0], ProgressiveWideningPortfolioMCTS)
        self.assertIs(
            halving[0],
            SuccessiveHalvingPortfolioSampler,
        )
        self.assertEqual(mcts[2:], halving[2:])

    def test_fixed_solver_receives_full_search_budget(self):
        allocator = _allocator_config(
            "fixed",
            "fjsp.de",
            (500, 1000),
            None,
            4000,
            500,
        )

        self.assertIs(
            allocator[0],
            FixedBudgetPortfolioSampler,
        )
        self.assertEqual(allocator[1], ("fjsp.de",))
        self.assertEqual(allocator[2], (3500,))
        self.assertEqual(allocator[3], 1)

    def test_fixed_allocator_requires_solver(self):
        with self.assertRaisesRegex(
            ValueError,
            "fixed-solver-id",
        ):
            _allocator_config(
                "fixed",
                None,
                (500, 1000),
                None,
                4000,
                500,
            )

    def test_probe_schedule_parser(self):
        self.assertEqual(
            _probe_schedule("500, 1000"),
            (500, 1000),
        )

    def test_map_spec_paths_are_made_absolute(self):
        resolved = _resolve_map_spec(
            "maze@dataset/mapf/medium_maps.yaml"
        )

        name, path = resolved.split("@", 1)
        self.assertEqual(name, "maze")
        self.assertTrue(path.startswith("/"))

    def test_keep_current_is_an_explicit_allocator_choice(self):
        action = next(
            item
            for item in _build_parser()._actions
            if item.dest == "allocator"
        )

        self.assertIn("keep_current", action.choices)


if __name__ == "__main__":
    unittest.main()
