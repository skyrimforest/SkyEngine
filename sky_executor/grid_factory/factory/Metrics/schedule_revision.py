"""Plan revision metrics used to quantify schedule nervousness."""

from __future__ import annotations

from copy import deepcopy


def _predecessors(operation_order: dict) -> dict:
    predecessors = {}
    for machine_id, sequence in (operation_order or {}).items():
        previous = None
        for operation in sequence:
            predecessors[str(operation)] = (
                str(machine_id),
                previous,
            )
            previous = str(operation)
    return predecessors


def compare_schedule_audits(before: dict, after: dict) -> dict:
    """Return changed decisions between two normalized schedule audits."""
    before_assignments = before.get("machine_assignments") or {}
    after_assignments = after.get("machine_assignments") or {}
    operation_ids = set(before_assignments) | set(after_assignments)
    machine_changes = sum(
        before_assignments.get(operation) != after_assignments.get(operation)
        for operation in operation_ids
    )

    before_predecessors = _predecessors(before.get("operation_order") or {})
    after_predecessors = _predecessors(after.get("operation_order") or {})
    ordered_operations = set(before_predecessors) | set(after_predecessors)
    sequence_changes = sum(
        before_predecessors.get(operation) != after_predecessors.get(operation)
        for operation in ordered_operations
    )

    before_starts = before.get("planned_start_times") or {}
    after_starts = after.get("planned_start_times") or {}
    common_starts = set(before_starts) & set(after_starts)
    shifts = [
        abs(float(after_starts[operation]) - float(before_starts[operation]))
        for operation in common_starts
    ]
    added_or_removed = (
        set(before_starts).symmetric_difference(after_starts)
    )

    return {
        "changed_operation_count": len(
            {
                operation
                for operation in operation_ids
                if before_assignments.get(operation)
                != after_assignments.get(operation)
            }
            | {
                operation
                for operation in ordered_operations
                if before_predecessors.get(operation)
                != after_predecessors.get(operation)
            }
            | added_or_removed
        ),
        "machine_assignment_change_count": machine_changes,
        "operation_sequence_change_count": sequence_changes,
        "start_time_shift_total": float(sum(shifts)),
        "start_time_shift_max": float(max(shifts, default=0.0)),
    }


class ScheduleRevisionTracker:
    """Accumulate schedule changes while ignoring repeated identical audits."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._last_audit = None
        self._events = []
        self._totals = {
            "schedule_revision_count": 0,
            "changed_operation_count": 0,
            "machine_assignment_change_count": 0,
            "operation_sequence_change_count": 0,
            "start_time_shift_total": 0.0,
            "start_time_shift_max": 0.0,
        }

    def observe(self, audit: dict, timeline: float | None = None) -> dict | None:
        if not audit or not audit.get("initialized", False):
            return None
        normalized = deepcopy(audit)
        if self._last_audit is None:
            self._last_audit = normalized
            return None
        changes = compare_schedule_audits(self._last_audit, normalized)
        self._last_audit = normalized
        if not any(
            changes[key]
            for key in (
                "changed_operation_count",
                "machine_assignment_change_count",
                "operation_sequence_change_count",
                "start_time_shift_total",
            )
        ):
            return None

        event = {
            "timeline": timeline,
            **changes,
        }
        self._events.append(event)
        self._totals["schedule_revision_count"] += 1
        for key in (
            "changed_operation_count",
            "machine_assignment_change_count",
            "operation_sequence_change_count",
            "start_time_shift_total",
        ):
            self._totals[key] += changes[key]
        self._totals["start_time_shift_max"] = max(
            self._totals["start_time_shift_max"],
            changes["start_time_shift_max"],
        )
        return event

    def get_metrics(self) -> dict:
        return deepcopy(self._totals)

    def get_events(self) -> list[dict]:
        return deepcopy(self._events)

    def get_state(self) -> dict:
        return {
            "last_audit": deepcopy(self._last_audit),
            "events": deepcopy(self._events),
            "totals": deepcopy(self._totals),
        }

    def set_state(self, state: dict) -> None:
        self._last_audit = deepcopy(state.get("last_audit"))
        self._events = deepcopy(state.get("events", []))
        self._totals = deepcopy(state.get("totals", {}))
