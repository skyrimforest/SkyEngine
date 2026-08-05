"""Adapter from event-response registries to a pluggable DecisionBackend."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy

from experiment.skycausal.decision_backend import (
    Decision,
    DecisionAction,
    DecisionBackend,
    DecisionBudget,
    DecisionState,
    SolverPortfolio,
)
from experiment.skycausal.event_response import (
    EVENT_RESPONSE_SCHEMA_VERSION,
    ActionEligibility,
    EventResponseController,
    EventResponseRegistry,
)


StateBuilder = Callable[[object, object, dict, Mapping[str, object]], object]
ProfileActivator = Callable[[object, object, object], Mapping[str, object]]


class EventDecisionController:
    """Filter legal actions, delegate selection, then execute one response."""

    def __init__(
        self,
        registry: EventResponseRegistry,
        event_type: str,
        backend: DecisionBackend,
        budget: DecisionBudget,
        solver_portfolio: SolverPortfolio | None = None,
        state_builder: StateBuilder | None = None,
        profile_activator: ProfileActivator | None = None,
    ):
        self.registry = registry
        self.event_type = str(event_type)
        self.backend = backend
        self.budget = budget
        self.solver_portfolio = solver_portfolio or SolverPortfolio()
        self.state_builder = state_builder
        self.profile_activator = profile_activator
        self.last_selection: dict | None = None
        self.last_audit: dict | None = None

    def _decision_state(
        self,
        env,
        coordinator,
        event: dict,
        eligibility_by_action: Mapping[str, object],
    ) -> DecisionState:
        if self.state_builder is not None:
            state = self.state_builder(
                env,
                coordinator,
                event,
                eligibility_by_action,
            )
            if isinstance(state, DecisionState):
                return state
            if not isinstance(state, Mapping):
                raise TypeError(
                    "state_builder must return DecisionState or a mapping"
                )
            return DecisionState(
                event_type=self.event_type,
                features=deepcopy(dict(state)),
            )
        features = deepcopy(event.get("intensity", {}))
        for name in (
            "duration_steps",
            "machine_id",
            "agv_id",
            "order_id",
        ):
            if name in event:
                features[name] = deepcopy(event[name])
        features["eligible_action_count"] = sum(
            eligibility.eligible
            for eligibility in eligibility_by_action.values()
        )
        return DecisionState(
            event_type=self.event_type,
            features=features,
        )

    def _collect(
        self,
        env,
        coordinator,
        event: dict,
    ) -> tuple[DecisionState, tuple[DecisionAction, ...], dict]:
        if str(event.get("type")) != self.event_type:
            raise ValueError(
                f"expected event type {self.event_type!r}, "
                f"got {event.get('type')!r}"
            )
        eligibility_by_action = {}
        for spec in self.registry.actions_for(self.event_type):
            eligibility = spec.eligibility(env, coordinator, event)
            if not isinstance(eligibility, ActionEligibility):
                raise TypeError(
                    "eligibility callback must return ActionEligibility"
                )
            eligibility_by_action[spec.response_action] = eligibility

        state = self._decision_state(
            env,
            coordinator,
            event,
            eligibility_by_action,
        )
        profiles = self.solver_portfolio.available(
            self.event_type,
            self.budget,
        )
        actions = []
        for spec in self.registry.actions_for(self.event_type):
            eligibility = eligibility_by_action[spec.response_action]
            if not eligibility.eligible:
                continue
            action_profiles = (
                profiles
                if self.solver_portfolio.profiles
                else (None,)
            )
            for profile in action_profiles:
                profile_name = profile.name if profile is not None else None
                action_id = spec.response_action
                if profile_name is not None:
                    action_id = f"{action_id}@{profile_name}"
                actions.append(
                    DecisionAction(
                        action_id=action_id,
                        recovery_operator=spec.response_action,
                        solver_profile=profile_name,
                        compute_budget_ms=(
                            self.budget.wall_time_ms
                            if profile is not None
                            else None
                        ),
                        rank=spec.rank_within_event,
                        metadata={
                            "eligibility": eligibility.to_dict(),
                        },
                    )
                )
        context = {
            "eligibility": {
                action: eligibility.to_dict()
                for action, eligibility in eligibility_by_action.items()
            },
            "profiles": [profile.to_dict() for profile in profiles],
        }
        return state, tuple(actions), context

    def _select(self, env, coordinator, event: dict) -> tuple[Decision, dict]:
        state, actions, context = self._collect(
            env,
            coordinator,
            event,
        )
        decision = self.backend.decide(
            state,
            actions,
            self.solver_portfolio,
            self.budget,
        )
        selection = {
            "decision": decision.to_dict(),
            "decision_state": state.to_dict(),
            "decision_budget": self.budget.to_dict(),
            "legal_actions": [action.to_dict() for action in actions],
            **context,
        }
        self.last_selection = deepcopy(selection)
        return decision, selection

    def decide(self, env, coordinator, event: dict) -> Decision:
        decision, _selection = self._select(env, coordinator, event)
        del _selection
        return decision

    def apply(self, env, coordinator, event: dict) -> dict:
        try:
            decision, selection = self._select(
                env,
                coordinator,
                event,
            )
        except ValueError as exc:
            if "at least one legal action" not in str(exc):
                raise
            audit = {
                "schema_version": EVENT_RESPONSE_SCHEMA_VERSION,
                "event_type": self.event_type,
                "event_intensity": deepcopy(event.get("intensity", {})),
                "status": "not_applicable",
                "eligible": False,
                "ineligible_reasons": ["no_legal_response_action"],
                "actions": [],
                "decision_backend": self.backend.to_config(),
            }
            self.last_audit = deepcopy(audit)
            return audit

        selected = decision.selected_action
        profile_activation = None
        if selected.solver_profile is not None:
            if self.profile_activator is None:
                raise RuntimeError(
                    "selected solver profile requires a profile_activator"
                )
            profile = self.solver_portfolio.get(selected.solver_profile)
            profile_activation = dict(
                self.profile_activator(env, coordinator, profile)
            )

        controller = EventResponseController(
            self.registry,
            self.event_type,
            selected.recovery_operator,
        )
        audit = controller.apply(env, coordinator, event)
        audit["decision"] = selection["decision"]
        audit["decision_state"] = selection["decision_state"]
        audit["decision_budget"] = selection["decision_budget"]
        audit["legal_actions"] = selection["legal_actions"]
        audit["ineligible_actions"] = {
            action: details
            for action, details in selection["eligibility"].items()
            if not details["eligible"]
        }
        audit["available_solver_profiles"] = selection["profiles"]
        audit["profile_activation"] = deepcopy(profile_activation)
        self.last_audit = deepcopy(audit)
        return audit
