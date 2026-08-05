import unittest
from types import SimpleNamespace

from experiment.skycausal.decision_backend import (
    DecisionAction,
    DecisionBudget,
    DecisionState,
    FixedDecisionBackend,
    PortfolioDecisionBackend,
    SolverPortfolio,
    SolverProfile,
    build_decision_backend,
)
from experiment.skycausal.event_decision import EventDecisionController
from experiment.skycausal.event_response import (
    ActionEligibility,
    EventResponseRegistry,
    ResponseActionSpec,
)
from experiment.skycausal.machine_decision_policies import (
    build_machine_decision_backend,
    machine_decision_state,
)
from experiment.skycausal.machine_response import (
    GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT,
    MACHINE_BREAKDOWN,
    PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
    SINGLE_OPERATION_REASSIGNMENT,
    WAIT_FOR_REPAIR,
    machine_decision_controller,
)
from test.skycausal import test_online_fjsp


def _action(
    action_id,
    recovery_operator=None,
    rank=0,
    advantage=None,
    profile=None,
):
    metadata = {}
    if advantage is not None:
        metadata = {
            "eligibility": {
                "details": {
                    "selected": {
                        "estimated_reassignment_advantage": advantage,
                    }
                }
            }
        }
    return DecisionAction(
        action_id=action_id,
        recovery_operator=recovery_operator or action_id,
        solver_profile=profile,
        compute_budget_ms=100 if profile is not None else None,
        rank=rank,
        metadata=metadata,
    )


class DecisionBackendTest(unittest.TestCase):
    def setUp(self):
        self.state = DecisionState(
            event_type="machine_breakdown",
            features={"duration_steps": 10},
        )
        self.budget = DecisionBudget(wall_time_ms=100)
        self.empty_portfolio = SolverPortfolio()

    def test_fixed_backend_uses_declared_legal_fallback(self):
        backend = FixedDecisionBackend(
            preferred_action_id="unavailable",
            fallback_order=("reassign", "wait"),
        )

        decision = backend.decide(
            self.state,
            (
                _action("wait", rank=0),
                _action("reassign", rank=2),
            ),
            self.empty_portfolio,
            self.budget,
        )

        self.assertEqual(
            decision.selected_action.recovery_operator,
            "reassign",
        )
        self.assertEqual(
            decision.backend_config["fallback_order"],
            ["reassign", "wait"],
        )

    def test_priority_backend_never_selects_an_ineligible_action(self):
        backend = build_decision_backend(
            {
                "type": "priority",
                "rules": [
                    {
                        "name": "positive_advantage",
                        "priority": 100,
                        "recovery_operator": "reassign",
                        "conditions": [
                            {
                                "source": "action",
                                "path": (
                                    "metadata.eligibility.details.selected."
                                    "estimated_reassignment_advantage"
                                ),
                                "operator": "gt",
                                "value": 0,
                            }
                        ],
                    }
                ],
                "default_order": ["wait"],
            }
        )

        decision = backend.decide(
            self.state,
            (_action("wait"),),
            self.empty_portfolio,
            self.budget,
        )

        self.assertEqual(decision.selected_action.action_id, "wait")

    def test_policy_config_is_passed_through_and_changes_decision(self):
        actions = (
            _action(WAIT_FOR_REPAIR, rank=0),
            _action(
                SINGLE_OPERATION_REASSIGNMENT,
                rank=2,
                advantage=5,
            ),
            _action(
                PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
                rank=4,
                advantage=5,
            ),
            _action(
                GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT,
                rank=5,
                advantage=5,
            ),
        )
        selected = {}
        for name in (
            "wait_only",
            "v1_positive_advantage",
            "v3_physical_positive_advantage",
            "global_projection_positive_advantage",
        ):
            decision = build_machine_decision_backend(name).decide(
                self.state,
                actions,
                self.empty_portfolio,
                self.budget,
            )
            selected[name] = decision.selected_action.recovery_operator

        self.assertEqual(selected["wait_only"], WAIT_FOR_REPAIR)
        self.assertEqual(
            selected["v1_positive_advantage"],
            SINGLE_OPERATION_REASSIGNMENT,
        )
        self.assertEqual(
            selected["v3_physical_positive_advantage"],
            PHYSICAL_COST_OPERATION_MACHINE_REASSIGNMENT,
        )
        self.assertEqual(
            selected["global_projection_positive_advantage"],
            GLOBAL_MAKESPAN_OPERATION_MACHINE_REASSIGNMENT,
        )
        self.assertEqual(len(set(selected.values())), 4)

    def test_portfolio_backend_respects_profile_priority_and_budget(self):
        portfolio = SolverPortfolio(
            (
                SolverProfile(
                    name="fast",
                    fjsp_profile="greedy",
                    mapf_profile="pibt",
                    minimum_budget_ms=10,
                ),
                SolverProfile(
                    name="quality",
                    fjsp_profile="cp_sat",
                    mapf_profile="eecbs",
                    minimum_budget_ms=100,
                ),
            )
        )
        backend = PortfolioDecisionBackend(
            operator_backend=FixedDecisionBackend("wait"),
            profile_priority=("quality", "fast"),
        )

        decision = backend.decide(
            self.state,
            (
                _action(
                    "wait@fast",
                    recovery_operator="wait",
                    profile="fast",
                ),
                _action(
                    "wait@quality",
                    recovery_operator="wait",
                    profile="quality",
                ),
            ),
            portfolio,
            self.budget,
        )

        self.assertEqual(decision.selected_action.action_id, "wait@quality")
        self.assertEqual(
            decision.selected_action.solver_profile,
            "quality",
        )

    def test_strict_factory_rejects_unconsumed_config(self):
        with self.assertRaisesRegex(ValueError, "unknown fixed backend"):
            build_decision_backend(
                {
                    "type": "fixed",
                    "preferred_action_id": "wait",
                    "ignored_strategy": "must-not-be-silently-dropped",
                }
            )

    def test_machine_policy_reaches_different_physical_handlers(self):
        outcomes = {}
        event = {
            "type": MACHINE_BREAKDOWN,
            "machine_id": 0,
            "duration_steps": 10,
            "intensity": {"severity": "fixture", "duration_steps": 10},
        }
        for policy in ("wait_only", "v1_positive_advantage"):
            env, solver, _session, pending, _old_task = (
                test_online_fjsp.OnlineFJSPTest._dynamic_repair_fixture()
            )
            coordinator = SimpleNamespace(
                job_solver=solver,
                route_solver=None,
            )
            controller = machine_decision_controller(
                backend=build_machine_decision_backend(policy),
                budget=DecisionBudget(wall_time_ms=100),
                state_builder=machine_decision_state,
            )

            audit = controller.apply(env, coordinator, event)
            outcomes[policy] = {
                "selected": audit["decision"]["selected_action"][
                    "recovery_operator"
                ],
                "assigned_machine": pending.assigned_machine,
                "revision_count": len(
                    solver.plan_revision_ledger.revisions
                ),
            }

        self.assertEqual(
            outcomes["wait_only"],
            {
                "selected": WAIT_FOR_REPAIR,
                "assigned_machine": None,
                "revision_count": 1,
            },
        )
        self.assertEqual(
            outcomes["v1_positive_advantage"],
            {
                "selected": SINGLE_OPERATION_REASSIGNMENT,
                "assigned_machine": 1,
                "revision_count": 2,
            },
        )


class EventDecisionControllerTest(unittest.TestCase):
    @staticmethod
    def _registry(eligible=True):
        registry = EventResponseRegistry()

        def eligibility(*_args):
            if eligible:
                return ActionEligibility.allowed(scope=["0:1"])
            return ActionEligibility.denied("fixture_ineligible")

        def handler(_env, _coordinator, _event, _eligibility):
            return {
                "status": "applied",
                "actions": [{"type": "reassign"}],
            }

        registry.register(
            ResponseActionSpec(
                event_type="machine_breakdown",
                response_action="reassign",
                rank_within_event=1,
                eligibility=eligibility,
                handler=handler,
            )
        )
        return registry

    def test_controller_filters_then_executes_backend_selection(self):
        controller = EventDecisionController(
            registry=self._registry(),
            event_type="machine_breakdown",
            backend=FixedDecisionBackend("reassign"),
            budget=DecisionBudget(wall_time_ms=50),
        )

        audit = controller.apply(
            object(),
            object(),
            {
                "type": "machine_breakdown",
                "duration_steps": 5,
                "intensity": {"severity": "fixture"},
            },
        )

        self.assertEqual(audit["status"], "applied")
        self.assertEqual(
            audit["decision"]["selected_action"]["recovery_operator"],
            "reassign",
        )
        self.assertEqual(
            audit["decision"]["backend_config"]["preferred_action_id"],
            "reassign",
        )
        self.assertEqual(len(audit["legal_actions"]), 1)

    def test_controller_reports_no_legal_action_without_executing(self):
        controller = EventDecisionController(
            registry=self._registry(eligible=False),
            event_type="machine_breakdown",
            backend=FixedDecisionBackend("reassign"),
            budget=DecisionBudget(wall_time_ms=50),
        )

        audit = controller.apply(
            object(),
            object(),
            {"type": "machine_breakdown"},
        )

        self.assertEqual(audit["status"], "not_applicable")
        self.assertEqual(
            audit["ineligible_reasons"],
            ["no_legal_response_action"],
        )

    def test_controller_does_not_bypass_portfolio_budget_filter(self):
        portfolio = SolverPortfolio(
            (
                SolverProfile(
                    name="quality",
                    minimum_budget_ms=100,
                    supported_event_types=("machine_breakdown",),
                ),
            )
        )
        controller = EventDecisionController(
            registry=self._registry(),
            event_type="machine_breakdown",
            backend=PortfolioDecisionBackend(
                operator_backend=FixedDecisionBackend("reassign"),
                profile_priority=("quality",),
            ),
            budget=DecisionBudget(wall_time_ms=50),
            solver_portfolio=portfolio,
        )

        audit = controller.apply(
            object(),
            object(),
            {"type": "machine_breakdown"},
        )

        self.assertEqual(audit["status"], "not_applicable")
        self.assertEqual(
            audit["ineligible_reasons"],
            ["no_legal_response_action"],
        )


if __name__ == "__main__":
    unittest.main()
