"""Event-specific response contracts for SkyCausal experiments."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Callable


EVENT_RESPONSE_SCHEMA_VERSION = "skycausal.event-response.v1"


@dataclass(frozen=True)
class ActionEligibility:
    eligible: bool
    scope: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    details: dict = field(default_factory=dict)

    @classmethod
    def allowed(cls, scope=(), **details) -> "ActionEligibility":
        return cls(
            eligible=True,
            scope=tuple(sorted(str(item) for item in scope)),
            details=deepcopy(details),
        )

    @classmethod
    def denied(cls, *reasons: str, **details) -> "ActionEligibility":
        normalized = tuple(
            str(reason) for reason in reasons if str(reason).strip()
        )
        if not normalized:
            normalized = ("unspecified_ineligibility",)
        return cls(
            eligible=False,
            reasons=normalized,
            details=deepcopy(details),
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ResponseActionSpec:
    event_type: str
    response_action: str
    rank_within_event: int
    eligibility: Callable
    handler: Callable


class EventResponseRegistry:
    """Map one event type to explicit, non-nested response actions."""

    def __init__(self):
        self._specs: dict[tuple[str, str], ResponseActionSpec] = {}

    def register(self, spec: ResponseActionSpec) -> None:
        key = (spec.event_type, spec.response_action)
        if key in self._specs:
            raise ValueError(f"duplicate event response action: {key!r}")
        ranks = {
            item.rank_within_event
            for item in self._specs.values()
            if item.event_type == spec.event_type
        }
        if spec.rank_within_event in ranks:
            raise ValueError(
                "duplicate response rank for event "
                f"{spec.event_type!r}: {spec.rank_within_event}"
            )
        self._specs[key] = spec

    def get(self, event_type: str, response_action: str) -> ResponseActionSpec:
        key = (str(event_type), str(response_action))
        try:
            return self._specs[key]
        except KeyError as exc:
            raise ValueError(
                f"unsupported response action {response_action!r} "
                f"for event {event_type!r}"
            ) from exc

    def actions_for(self, event_type: str) -> list[ResponseActionSpec]:
        return sorted(
            (
                spec
                for spec in self._specs.values()
                if spec.event_type == str(event_type)
            ),
            key=lambda spec: spec.rank_within_event,
        )


class EventResponseController:
    """Evaluate and execute exactly one event-specific response action."""

    def __init__(
        self,
        registry: EventResponseRegistry,
        event_type: str,
        response_action: str,
    ):
        self.registry = registry
        self.spec = registry.get(event_type, response_action)
        self.last_audit: dict | None = None

    def evaluate(self, env, coordinator, event: dict) -> ActionEligibility:
        event_type = str(event.get("type"))
        if event_type != self.spec.event_type:
            return ActionEligibility.denied(
                "event_type_mismatch",
                expected_event_type=self.spec.event_type,
                observed_event_type=event_type,
            )
        result = self.spec.eligibility(env, coordinator, event)
        if not isinstance(result, ActionEligibility):
            raise TypeError("eligibility callback must return ActionEligibility")
        return result

    def apply(self, env, coordinator, event: dict) -> dict:
        eligibility = self.evaluate(env, coordinator, event)
        audit = {
            "schema_version": EVENT_RESPONSE_SCHEMA_VERSION,
            "event_type": self.spec.event_type,
            "event_intensity": deepcopy(event.get("intensity", {})),
            "physical_state": deepcopy(
                eligibility.details.get("physical_state", {})
            ),
            "response_action": self.spec.response_action,
            "response_rank_within_event": self.spec.rank_within_event,
            "response_scope": list(eligibility.scope),
            "eligible": eligibility.eligible,
            "ineligible_reasons": list(eligibility.reasons),
            "eligibility_details": deepcopy(eligibility.details),
            "status": "not_applicable",
            "actions": [],
        }
        if not eligibility.eligible:
            self.last_audit = audit
            return deepcopy(audit)

        try:
            outcome = self.spec.handler(
                env,
                coordinator,
                event,
                eligibility,
            )
        except Exception as exc:
            audit["status"] = "failed"
            audit["error"] = str(exc)
            self.last_audit = audit
            raise

        if not isinstance(outcome, dict):
            raise TypeError("response handler must return a dictionary")
        audit.update(deepcopy(outcome))
        audit["status"] = outcome.get("status", "applied")
        self.last_audit = audit
        return deepcopy(audit)
