import unittest

from experiment.skycausal.portfolio_allocators import (
    CalibratedBudgetPortfolioMCTS,
    FixedBudgetPortfolioSampler,
    SuccessiveHalvingPortfolioSampler,
)
from experiment.skycausal.portfolio_sampling import (
    OptionProbeResult,
    PortfolioSamplingBudget,
    SolverOption,
)


def _option(name, *, informative_budget_ms=None):
    return SolverOption(
        option_id=name,
        solver_id=f"fjsp.{name}",
        solver_version="v1",
        domain="fjsp",
        config={},
        budget_ms=1000,
        metadata=(
            {}
            if informative_budget_ms is None
            else {
                "minimum_informative_probe_ms": (
                    informative_budget_ms
                )
            }
        ),
    )


class FakeClock:
    def __init__(self):
        self.now_ns = 1_000_000_000

    def __call__(self):
        return self.now_ns

    def advance_ms(self, milliseconds):
        self.now_ns += int(milliseconds * 1_000_000)


class FixedBudgetPortfolioSamplerTest(unittest.TestCase):
    def test_reserves_wrapper_time_inside_search_window(self):
        option = _option("a")
        clock = FakeClock()
        calls = []

        def evaluator(candidate, budget_ms, seed, probe_index):
            calls.append(
                (candidate.option_id, budget_ms, seed, probe_index)
            )
            clock.advance_ms(950)
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=850,
                objective_value=12,
            )

        decision = FixedBudgetPortfolioSampler(
            evaluator,
            fallback_option_id="a",
            failure_cost=100,
            planning_seed_base=50,
            clock_ns=clock,
            work_reserve_ms=100,
        ).sample(
            [option],
            PortfolioSamplingBudget(
                total_wall_time_ms=1500,
                probe_budget_schedule_ms=(1000,),
                commit_reserve_ms=500,
                max_probes=1,
            ),
        )

        self.assertEqual(decision.status, "selected")
        self.assertEqual(calls, [("a", 900, 50, 0)])
        self.assertEqual(
            decision.attempts[0]["admitted_probe_budget_ms"],
            1000,
        )
        self.assertEqual(
            decision.attempts[0]["evaluator_work_budget_ms"],
            900,
        )

    def test_total_window_overrun_falls_back(self):
        option = _option("a")
        clock = FakeClock()

        def evaluator(*_args):
            clock.advance_ms(1001)
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=850,
                objective_value=12,
            )

        decision = FixedBudgetPortfolioSampler(
            evaluator,
            fallback_option_id="a",
            failure_cost=100,
            clock_ns=clock,
            work_reserve_ms=100,
        ).sample(
            [option],
            PortfolioSamplingBudget(
                total_wall_time_ms=1500,
                probe_budget_schedule_ms=(1000,),
                commit_reserve_ms=500,
                max_probes=1,
            ),
        )

        self.assertEqual(
            decision.status,
            "fallback_infrastructure_failure",
        )


class SuccessiveHalvingPortfolioSamplerTest(unittest.TestCase):
    def test_equal_rounds_then_retains_better_half(self):
        options = [_option("a"), _option("b"), _option("c")]
        calls = []

        def evaluator(candidate, budget_ms, seed, probe_index):
            calls.append(
                (
                    candidate.option_id,
                    budget_ms,
                    seed,
                    probe_index,
                )
            )
            costs = {
                (500, "a"): 10,
                (500, "b"): 20,
                (500, "c"): 30,
                (1000, "a"): 15,
                (1000, "b"): 5,
            }
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=1,
                objective_value=costs[
                    (budget_ms, candidate.option_id)
                ],
            )

        sampler = SuccessiveHalvingPortfolioSampler(
            evaluator,
            fallback_option_id="a",
            failure_cost=100,
            planning_seed_base=50,
        )
        decision = sampler.sample(
            options,
            PortfolioSamplingBudget(
                total_wall_time_ms=4000,
                probe_budget_schedule_ms=(500, 1000),
                commit_reserve_ms=500,
                max_probes=5,
            ),
        )

        self.assertEqual(decision.status, "selected")
        self.assertEqual(decision.selected_option.option_id, "b")
        self.assertEqual(len(decision.attempts), 5)
        self.assertEqual(
            [item[2] for item in calls],
            [50, 50, 50, 51, 51],
        )
        self.assertEqual(
            [item[0] for item in calls[:3]],
            ["a", "b", "c"],
        )
        self.assertEqual(
            {item[0] for item in calls[3:]},
            {"a", "b"},
        )

    def test_infrastructure_failure_uses_declared_fallback(self):
        options = [_option("a"), _option("b")]

        def evaluator(candidate, *_args):
            return OptionProbeResult(
                status=(
                    "infrastructure_failure"
                    if candidate.option_id == "b"
                    else "completed"
                ),
                feasible=candidate.option_id == "a",
                elapsed_ms=1,
                objective_value=(
                    10 if candidate.option_id == "a" else None
                ),
            )

        sampler = SuccessiveHalvingPortfolioSampler(
            evaluator,
            fallback_option_id="a",
            failure_cost=100,
        )
        decision = sampler.sample(
            options,
            PortfolioSamplingBudget(
                total_wall_time_ms=2000,
                probe_budget_schedule_ms=(500,),
                commit_reserve_ms=500,
                max_probes=2,
            ),
        )

        self.assertEqual(
            decision.status,
            "fallback_infrastructure_failure",
        )
        self.assertEqual(decision.selected_option.option_id, "a")


class CalibratedBudgetPortfolioMCTSTest(unittest.TestCase):
    def test_first_probe_uses_solver_specific_informative_budget(self):
        options = [
            _option("cp", informative_budget_ms=1000),
            _option("de", informative_budget_ms=500),
            _option("pso", informative_budget_ms=500),
        ]
        calls = []

        def evaluator(candidate, budget_ms, seed, probe_index):
            calls.append(
                (
                    candidate.option_id,
                    budget_ms,
                    seed,
                    probe_index,
                )
            )
            feasible = not (
                candidate.option_id == "cp" and budget_ms < 1000
            )
            return OptionProbeResult(
                status="completed",
                feasible=feasible,
                elapsed_ms=1,
                objective_value=(
                    {
                        "cp": 5,
                        "de": 20,
                        "pso": 30,
                    }[candidate.option_id]
                    if feasible
                    else None
                ),
            )

        decision = CalibratedBudgetPortfolioMCTS(
            evaluator,
            fallback_option_id="cp",
            failure_cost=100,
            planning_seed_base=70,
            initial_candidate_count=3,
        ).sample(
            options,
            PortfolioSamplingBudget(
                total_wall_time_ms=4000,
                probe_budget_schedule_ms=(500, 1000),
                commit_reserve_ms=500,
                max_probes=5,
            ),
        )

        self.assertEqual(decision.status, "selected")
        self.assertEqual(decision.selected_option.option_id, "cp")
        self.assertEqual(
            [(item[0], item[1]) for item in calls[:3]],
            [("cp", 1000), ("de", 500), ("pso", 500)],
        )
        self.assertEqual(
            [item[2] for item in calls[:3]],
            [70, 70, 70],
        )
        self.assertEqual(
            decision.sampler_config["first_probe_budget_policy"],
            "solver_option_metadata_then_global_schedule",
        )

    def test_informative_budget_must_be_registered_level(self):
        option = _option("cp", informative_budget_ms=750)

        with self.assertRaisesRegex(
            ValueError,
            "registered probe budget levels",
        ):
            CalibratedBudgetPortfolioMCTS(
                lambda *_args: None,
                fallback_option_id="cp",
                failure_cost=100,
            ).sample(
                [option],
                PortfolioSamplingBudget(
                    total_wall_time_ms=2000,
                    probe_budget_schedule_ms=(500, 1000),
                    commit_reserve_ms=500,
                    max_probes=1,
                ),
            )


if __name__ == "__main__":
    unittest.main()
