"""Canonical recovery levels with legacy experiment-label compatibility."""

from __future__ import annotations

from enum import IntEnum


class RecoveryLevel(IntEnum):
    NO_ADDITIONAL_RECOVERY = 0
    ROUTE_REPAIR = 1
    TRANSPORT_REASSIGNMENT = 2
    PARTIAL_SCHEDULE_REPAIR = 3
    JOINT_FULL_RESCHEDULING = 4


RECOVERY_ACTIONS = {
    RecoveryLevel.NO_ADDITIONAL_RECOVERY: "no_additional_recovery",
    RecoveryLevel.ROUTE_REPAIR: "route_repair",
    RecoveryLevel.TRANSPORT_REASSIGNMENT: "transport_reassignment",
    RecoveryLevel.PARTIAL_SCHEDULE_REPAIR: "partial_schedule_repair",
    RecoveryLevel.JOINT_FULL_RESCHEDULING: "joint_full_rescheduling",
}

_ALIASES = {
    "no_additional_recovery": RecoveryLevel.NO_ADDITIONAL_RECOVERY,
    "no_response": RecoveryLevel.NO_ADDITIONAL_RECOVERY,
    "route_repair": RecoveryLevel.ROUTE_REPAIR,
    "transport_reassignment": RecoveryLevel.TRANSPORT_REASSIGNMENT,
    "partial_schedule_repair": RecoveryLevel.PARTIAL_SCHEDULE_REPAIR,
    "joint_full_rescheduling": RecoveryLevel.JOINT_FULL_RESCHEDULING,
}
for _level in RecoveryLevel:
    _ALIASES[str(int(_level))] = _level
    _ALIASES[f"u{int(_level)}"] = _level
    _ALIASES[f"l{int(_level)}"] = _level
    _ALIASES[f"level_{int(_level)}"] = _level


def normalize_recovery_level(value: int | str | RecoveryLevel) -> RecoveryLevel:
    """Return one canonical level while accepting frozen historical labels."""
    if isinstance(value, bool):
        raise ValueError("boolean is not a valid recovery level")
    if isinstance(value, RecoveryLevel):
        return value
    if isinstance(value, int):
        try:
            return RecoveryLevel(value)
        except ValueError as exc:
            raise ValueError(f"unsupported recovery level: {value!r}") from exc
    if isinstance(value, str):
        normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
        try:
            return _ALIASES[normalized]
        except KeyError as exc:
            raise ValueError(f"unsupported recovery level: {value!r}") from exc
    raise TypeError(
        "recovery level must be an integer, string, or RecoveryLevel"
    )


def recovery_action(value: int | str | RecoveryLevel) -> str:
    return RECOVERY_ACTIONS[normalize_recovery_level(value)]


def legacy_recovery_label(value: int | str | RecoveryLevel) -> str:
    """Return the immutable U-label required by historical result readers."""
    return f"U{int(normalize_recovery_level(value))}"


def recovery_descriptor(value: int | str | RecoveryLevel) -> dict:
    level = normalize_recovery_level(value)
    return {
        "recovery_level": int(level),
        "recovery_action": RECOVERY_ACTIONS[level],
        "legacy_strategy": legacy_recovery_label(level),
    }


def legacy_level_mapping(max_level: int = 4) -> dict[str, int]:
    return {
        legacy_recovery_label(level): int(level)
        for level in RecoveryLevel
        if int(level) <= int(max_level)
    }
