import unittest

from experiment.skycausal.meta_action import (
    PortfolioMetaAction,
    build_portfolio_meta_actions,
)
from experiment.skycausal.portfolio_sampling import (
    FactorizedTopKComposer,
    OptionProbeResult,
    PortfolioSamplingBudget,
    ProgressiveWideningPortfolioMCTS,
    SolverOption,
)


def _option(
    option_id,
    domain,
    *,
    prior=0.0,
    budget_ms=100,
):
    return SolverOption(
        option_id=option_id,
        solver_id=f"{domain}.{option_id}",
        solver_version="1.0",
        domain=domain,
        config={"seed": 7},
        budget_ms=budget_ms,
        prior_score=prior,
        required_capabilities=("start", "observe", "cleanup"),
    )


def _budget(
    *,
    total=100,
    schedule=(10,),
    max_probes=10,
):
    return PortfolioSamplingBudget(
        total_wall_time_ms=total,
        probe_budget_schedule_ms=schedule,
        max_probes=max_probes,
    )


class FakeClock:
    def __init__(self):
        self.now_ns = 1_000_000_000

    def __call__(self):
        return self.now_ns

    def advance_ms(self, value):
        self.now_ns += int(value * 1_000_000)


class SolverOptionTest(unittest.TestCase):
    def test_option_hash_is_stable_and_covers_config(self):
        first = _option("cp", "fjsp")
        second = _option("cp", "fjsp")
        changed = SolverOption(
            option_id="cp",
            solver_id="fjsp.cp",
            solver_version="1.0",
            domain="fjsp",
            config={"seed": 8},
            budget_ms=100,
            required_capabilities=("cleanup", "observe", "start"),
        )

        self.assertEqual(first.option_hash, second.option_hash)
        self.assertNotEqual(first.option_hash, changed.option_hash)

    def test_option_rejects_unknown_domain(self):
        with self.assertRaisesRegex(ValueError, "domain"):
            _option("unknown", "joint")


class PortfolioMetaActionTest(unittest.TestCase):
    def test_action_space_unifies_keep_solver_config_and_budget(self):
        options = (
            _option("cp", "fjsp", budget_ms=100),
            _option("de", "fjsp", budget_ms=100),
        )

        actions = build_portfolio_meta_actions(
            options,
            (25, 100),
        )

        self.assertEqual(len(actions), 5)
        self.assertEqual(actions[0].action_id, "keep_current")
        self.assertFalse(actions[0].probe_required)
        solver_actions = actions[1:]
        self.assertEqual(
            {action.probe_budget_ms for action in solver_actions},
            {25, 100},
        )
        self.assertEqual(
            {
                action.to_dict()["solver_id"]
                for action in solver_actions
            },
            {"fjsp.cp", "fjsp.de"},
        )
        self.assertTrue(
            all(action.to_dict()["config"] for action in solver_actions)
        )
        self.assertEqual(
            len({action.action_hash for action in actions}),
            len(actions),
        )

    def test_keep_current_rejects_probe_budget(self):
        with self.assertRaisesRegex(ValueError, "must be zero"):
            PortfolioMetaAction(
                action_id="keep_current",
                action_kind="keep_current",
                probe_budget_ms=1,
            )


class FactorizedTopKComposerTest(unittest.TestCase):
    def test_composer_evaluates_only_bounded_beams(self):
        fjsp = tuple(
            _option(
                f"fjsp-{index}",
                "fjsp",
                prior=10 - index,
            )
            for index in range(5)
        )
        mapf = tuple(
            _option(
                f"mapf-{index}",
                "mapf",
                prior=10 - index,
            )
            for index in range(6)
        )
        compatibility_calls = []

        def compatible(fjsp_option, mapf_option):
            compatibility_calls.append(
                (fjsp_option.option_id, mapf_option.option_id)
            )
            return not (
                fjsp_option.option_id == "fjsp-0"
                and mapf_option.option_id == "mapf-0"
            )

        composer = FactorizedTopKComposer(
            fjsp_beam_width=2,
            mapf_beam_width=3,
            joint_limit=4,
            compatibility=compatible,
        )

        result = composer.compose(fjsp, mapf)

        self.assertEqual(result.fjsp_input_count, 5)
        self.assertEqual(result.mapf_input_count, 6)
        self.assertEqual(result.evaluated_pair_count, 6)
        self.assertEqual(len(compatibility_calls), 6)
        self.assertEqual(result.rejected_pair_count, 1)
        self.assertEqual(len(result.options), 4)
        self.assertTrue(
            all(option.domain == "joint" for option in result.options)
        )
        self.assertTrue(
            all(
                option.fjsp_option.option_id
                in {"fjsp-0", "fjsp-1"}
                for option in result.options
            )
        )
        self.assertTrue(
            all(
                option.mapf_option.option_id
                in {"mapf-0", "mapf-1", "mapf-2"}
                for option in result.options
            )
        )

    def test_composition_is_stable_under_input_reordering(self):
        fjsp = (
            _option("de", "fjsp", prior=1),
            _option("cp", "fjsp", prior=2),
        )
        mapf = (
            _option("lacam", "mapf", prior=1),
            _option("eecbs", "mapf", prior=2),
        )
        composer = FactorizedTopKComposer(
            fjsp_beam_width=2,
            mapf_beam_width=2,
            joint_limit=4,
        )

        first = composer.compose(fjsp, mapf)
        second = composer.compose(
            tuple(reversed(fjsp)),
            tuple(reversed(mapf)),
        )

        self.assertEqual(
            [option.option_id for option in first.options],
            [option.option_id for option in second.options],
        )


class OptionProbeResultTest(unittest.TestCase):
    def test_feasible_probe_requires_objective(self):
        with self.assertRaisesRegex(ValueError, "objective_value"):
            OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=1,
            )

    def test_infeasible_probe_cannot_expose_objective(self):
        with self.assertRaisesRegex(ValueError, "must not expose"):
            OptionProbeResult(
                status="solver_failure",
                feasible=False,
                elapsed_ms=1,
                objective_value=10,
            )


class ProgressiveWideningPortfolioMCTSTest(unittest.TestCase):
    def test_new_solver_joins_without_sampler_reconfiguration(self):
        costs = {
            "fallback": 10.0,
            "existing": 8.0,
            "new-solver": 3.0,
        }

        def evaluator(candidate, probe_budget_ms, _seed, _index):
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=probe_budget_ms,
                objective_value=costs[candidate.option_id],
            )

        sampler = ProgressiveWideningPortfolioMCTS(
            evaluator,
            fallback_option_id="fallback",
            failure_cost=1000,
            initial_candidate_count=3,
        )
        candidates = (
            _option("fallback", "fjsp", prior=3),
            _option("existing", "fjsp", prior=2),
            _option("new-solver", "fjsp", prior=1),
        )

        decision = sampler.sample(
            candidates,
            _budget(total=30, schedule=(10,), max_probes=3),
        )

        self.assertEqual(
            decision.selected_option.option_id,
            "new-solver",
        )
        self.assertEqual(len(decision.evaluations), 3)

    def test_factorized_joint_options_feed_dynamic_sampler(self):
        fjsp = (
            _option("cp", "fjsp", prior=2),
            _option("de", "fjsp", prior=1),
        )
        mapf = (
            _option("eecbs", "mapf", prior=2),
            _option("lacam", "mapf", prior=1),
        )
        composition = FactorizedTopKComposer(
            fjsp_beam_width=2,
            mapf_beam_width=2,
            joint_limit=4,
        ).compose(fjsp, mapf)
        expected_costs = {
            (
                "cp",
                "eecbs",
            ): 12.0,
            (
                "cp",
                "lacam",
            ): 8.0,
            (
                "de",
                "eecbs",
            ): 6.0,
            (
                "de",
                "lacam",
            ): 9.0,
        }

        def evaluator(candidate, probe_budget_ms, _seed, _index):
            key = (
                candidate.fjsp_option.option_id,
                candidate.mapf_option.option_id,
            )
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=probe_budget_ms,
                objective_value=expected_costs[key],
            )

        fallback = next(
            option
            for option in composition.options
            if option.fjsp_option.option_id == "cp"
            and option.mapf_option.option_id == "eecbs"
        )
        sampler = ProgressiveWideningPortfolioMCTS(
            evaluator,
            fallback_option_id=fallback.option_id,
            failure_cost=1000,
            initial_candidate_count=4,
        )

        decision = sampler.sample(
            composition.options,
            _budget(total=40, schedule=(10,), max_probes=4),
        )

        self.assertEqual(decision.status, "selected")
        self.assertEqual(
            decision.selected_option.fjsp_option.option_id,
            "de",
        )
        self.assertEqual(
            decision.selected_option.mapf_option.option_id,
            "eecbs",
        )
        self.assertEqual(len(decision.evaluations), 4)

    def test_short_probes_select_lowest_mean_cost(self):
        costs = {
            "fallback": 10.0,
            "candidate-b": 7.0,
            "candidate-c": 3.0,
        }
        calls = []

        def evaluator(candidate, probe_budget_ms, seed, probe_index):
            calls.append(
                (
                    candidate.option_id,
                    probe_budget_ms,
                    seed,
                    probe_index,
                )
            )
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=probe_budget_ms,
                objective_value=costs[candidate.option_id],
            )

        candidates = (
            _option("fallback", "fjsp", prior=3),
            _option("candidate-b", "fjsp", prior=2),
            _option("candidate-c", "fjsp", prior=1),
        )
        sampler = ProgressiveWideningPortfolioMCTS(
            evaluator,
            fallback_option_id="fallback",
            failure_cost=1000,
            planning_seed_base=100,
            initial_candidate_count=3,
        )

        decision = sampler.sample(
            candidates,
            _budget(total=60, schedule=(10,), max_probes=6),
        )

        self.assertEqual(decision.status, "selected")
        self.assertEqual(
            decision.selected_option.option_id,
            "candidate-c",
        )
        self.assertEqual(decision.used_probe_budget_ms, 60)
        self.assertEqual(
            [call[2] for call in calls[:3]],
            [100, 100, 100],
        )
        seeds_by_option = {}
        for option_id, _budget_ms, seed, _probe_index in calls:
            seeds_by_option.setdefault(option_id, []).append(seed)
        for seeds in seeds_by_option.values():
            self.assertEqual(
                seeds,
                list(range(100, 100 + len(seeds))),
            )
        self.assertEqual(
            [
                attempt["candidate_visit_index"]
                for attempt in decision.attempts
            ],
            [
                seed - 100
                for _option_id, _budget_ms, seed, _index in calls
            ],
        )
        self.assertEqual(len(decision.evaluations), 3)

    def test_progressive_widening_does_not_expand_full_catalog(self):
        calls = []

        def evaluator(candidate, probe_budget_ms, _seed, _index):
            calls.append(candidate.option_id)
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=probe_budget_ms,
                objective_value=float(
                    candidate.option_id.removeprefix("option-")
                ),
            )

        candidates = tuple(
            _option(
                f"option-{index}",
                "fjsp",
                prior=10 - index,
            )
            for index in range(8)
        )
        sampler = ProgressiveWideningPortfolioMCTS(
            evaluator,
            fallback_option_id="option-0",
            failure_cost=1000,
            initial_candidate_count=1,
            progressive_widening_constant=1.0,
            progressive_widening_exponent=0.5,
        )

        decision = sampler.sample(
            candidates,
            _budget(total=40, schedule=(10,), max_probes=4),
        )

        self.assertEqual(decision.status, "selected")
        self.assertLess(len(set(calls)), len(candidates))
        self.assertLessEqual(len(set(calls)), 2)
        self.assertEqual(len(decision.evaluations), len(candidates))

    def test_probe_budget_schedule_grows_for_repeated_visits(self):
        observed_budgets = []

        def evaluator(
            _candidate,
            probe_budget_ms,
            _seed,
            _probe_index,
        ):
            observed_budgets.append(probe_budget_ms)
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=probe_budget_ms,
                objective_value=10,
            )

        candidate = _option("fallback", "fjsp")
        sampler = ProgressiveWideningPortfolioMCTS(
            evaluator,
            fallback_option_id="fallback",
            failure_cost=1000,
            initial_candidate_count=1,
        )

        decision = sampler.sample(
            (candidate,),
            _budget(
                total=70,
                schedule=(10, 20, 40),
                max_probes=3,
            ),
        )

        self.assertEqual(observed_budgets, [10, 20, 40])
        self.assertEqual(decision.used_probe_budget_ms, 70)

    def test_option_budget_caps_probe_schedule(self):
        observed_budgets = []

        def evaluator(
            _candidate,
            probe_budget_ms,
            _seed,
            _probe_index,
        ):
            observed_budgets.append(probe_budget_ms)
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=probe_budget_ms,
                objective_value=10,
            )

        candidate = _option(
            "fallback",
            "fjsp",
            budget_ms=10,
        )
        sampler = ProgressiveWideningPortfolioMCTS(
            evaluator,
            fallback_option_id="fallback",
            failure_cost=1000,
            initial_candidate_count=1,
        )

        decision = sampler.sample(
            (candidate,),
            _budget(
                total=30,
                schedule=(10, 20),
                max_probes=2,
            ),
        )

        self.assertEqual(observed_budgets, [10])
        self.assertEqual(decision.used_probe_budget_ms, 10)
        self.assertEqual(decision.status, "selected")

    def test_solver_failure_is_backed_up_as_capped_cost(self):
        def evaluator(candidate, probe_budget_ms, _seed, _index):
            if candidate.option_id == "bad":
                return OptionProbeResult(
                    status="solver_failure",
                    feasible=False,
                    elapsed_ms=probe_budget_ms,
                )
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=probe_budget_ms,
                objective_value=10,
            )

        candidates = (
            _option("bad", "fjsp", prior=2),
            _option("fallback", "fjsp", prior=1),
        )
        sampler = ProgressiveWideningPortfolioMCTS(
            evaluator,
            fallback_option_id="fallback",
            failure_cost=1000,
            initial_candidate_count=2,
        )

        decision = sampler.sample(
            candidates,
            _budget(total=20, schedule=(10,), max_probes=2),
        )

        self.assertEqual(
            decision.selected_option.option_id,
            "fallback",
        )
        bad = next(
            item
            for item in decision.evaluations
            if item["option_id"] == "bad"
        )
        self.assertEqual(bad["failure_count"], 1)
        self.assertEqual(bad["mean_cost"], 1000)
        bad_attempt = next(
            item
            for item in decision.attempts
            if item["option_id"] == "bad"
        )
        self.assertTrue(bad_attempt["accepted_for_backup"])
        self.assertEqual(bad_attempt["backed_up_cost"], 1000)

    def test_evaluator_exception_immediately_uses_fallback(self):
        def evaluator(candidate, *_args):
            if candidate.option_id == "candidate":
                raise RuntimeError("probe service unavailable")
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=1,
                objective_value=10,
            )

        candidates = (
            _option("candidate", "fjsp", prior=2),
            _option("fallback", "fjsp", prior=1),
        )
        sampler = ProgressiveWideningPortfolioMCTS(
            evaluator,
            fallback_option_id="fallback",
            failure_cost=1000,
            initial_candidate_count=2,
        )

        decision = sampler.sample(
            candidates,
            _budget(total=20, schedule=(10,), max_probes=2),
        )

        self.assertEqual(
            decision.status,
            "fallback_infrastructure_failure",
        )
        self.assertEqual(
            decision.selected_option.option_id,
            "fallback",
        )
        self.assertEqual(
            decision.attempts[0]["evaluator_error"]["type"],
            "RuntimeError",
        )
        self.assertFalse(
            decision.attempts[0]["accepted_for_backup"]
        )

    def test_probe_exceeding_admitted_budget_uses_fallback(self):
        def evaluator(_candidate, probe_budget_ms, _seed, _index):
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=probe_budget_ms + 1,
                objective_value=1,
            )

        candidates = (
            _option("candidate", "fjsp", prior=2),
            _option("fallback", "fjsp", prior=1),
        )
        sampler = ProgressiveWideningPortfolioMCTS(
            evaluator,
            fallback_option_id="fallback",
            failure_cost=1000,
            initial_candidate_count=2,
        )

        decision = sampler.sample(
            candidates,
            _budget(total=20, schedule=(10,), max_probes=2),
        )

        self.assertEqual(
            decision.status,
            "fallback_infrastructure_failure",
        )
        self.assertIn(
            "deadline_violation",
            decision.attempts[0],
        )

    def test_measured_probe_overrun_cannot_be_underreported(self):
        clock = FakeClock()

        def evaluator(_candidate, _budget_ms, _seed, _index):
            clock.advance_ms(11)
            return OptionProbeResult(
                status="completed",
                feasible=True,
                elapsed_ms=1,
                objective_value=1,
            )

        candidates = (
            _option("candidate", "fjsp", prior=2),
            _option("fallback", "fjsp", prior=1),
        )
        sampler = ProgressiveWideningPortfolioMCTS(
            evaluator,
            fallback_option_id="fallback",
            failure_cost=1000,
            initial_candidate_count=2,
            clock_ns=clock,
        )

        decision = sampler.sample(
            candidates,
            _budget(total=20, schedule=(10,), max_probes=2),
        )

        self.assertEqual(
            decision.status,
            "fallback_infrastructure_failure",
        )
        violation = decision.attempts[0]["deadline_violation"]
        self.assertEqual(violation["reported_elapsed_ms"], 1)
        self.assertEqual(violation["measured_elapsed_ms"], 11)

    def test_no_feasible_probe_uses_declared_fallback(self):
        def evaluator(_candidate, probe_budget_ms, _seed, _index):
            return OptionProbeResult(
                status="hard_deadline",
                feasible=False,
                elapsed_ms=probe_budget_ms,
            )

        candidates = (
            _option("candidate", "fjsp", prior=2),
            _option("fallback", "fjsp", prior=1),
        )
        sampler = ProgressiveWideningPortfolioMCTS(
            evaluator,
            fallback_option_id="fallback",
            failure_cost=1000,
            initial_candidate_count=2,
        )

        decision = sampler.sample(
            candidates,
            _budget(total=20, schedule=(10,), max_probes=2),
        )

        self.assertEqual(
            decision.status,
            "fallback_no_feasible_probe",
        )
        self.assertEqual(
            decision.selected_option.option_id,
            "fallback",
        )


if __name__ == "__main__":
    unittest.main()
