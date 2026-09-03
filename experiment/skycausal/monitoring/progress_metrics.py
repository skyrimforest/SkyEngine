"""Window and previous-window production progress diagnostics."""

from __future__ import annotations

from collections.abc import Sequence

from experiment.skycausal.monitoring.feature_schema import StateObservation


def _rate(
    samples: Sequence[StateObservation],
    attribute: str,
) -> float:
    if len(samples) < 2:
        return 0.0
    elapsed = samples[-1].step - samples[0].step
    if elapsed <= 0:
        return 0.0
    delta = float(
        getattr(samples[-1], attribute)
        - getattr(samples[0], attribute)
    )
    return max(0.0, delta) / elapsed


def _transfer_count(sample: StateObservation) -> int:
    return len(sample.completed_transfers)


def _transfer_rate(samples: Sequence[StateObservation]) -> float:
    if len(samples) < 2:
        return 0.0
    elapsed = samples[-1].step - samples[0].step
    if elapsed <= 0:
        return 0.0
    return max(
        0.0,
        float(
            _transfer_count(samples[-1])
            - _transfer_count(samples[0])
        ),
    ) / elapsed


def _drop(previous: float, current: float, epsilon: float = 1e-9) -> float:
    return max(0.0, previous - current) / max(previous, epsilon)


def progress_features(
    current: Sequence[StateObservation],
    previous: Sequence[StateObservation],
) -> tuple[dict[str, float], dict[str, bool]]:
    operation_rate = _rate(current, "operations_completed")
    job_rate = _rate(current, "jobs_completed")
    transfer_rate = _transfer_rate(current)
    previous_available = len(previous) >= 2
    previous_operation_rate = _rate(previous, "operations_completed")
    previous_job_rate = _rate(previous, "jobs_completed")
    previous_transfer_rate = _transfer_rate(previous)
    values = {
        "operations_completed_per_step": operation_rate,
        "jobs_completed_per_step": job_rate,
        "transfers_completed_per_step": transfer_rate,
        "previous_operations_completed_per_step": (
            previous_operation_rate
        ),
        "previous_jobs_completed_per_step": previous_job_rate,
        "previous_transfers_completed_per_step": previous_transfer_rate,
        "operation_progress_drop": (
            _drop(previous_operation_rate, operation_rate)
            if previous_available
            else 0.0
        ),
        "job_progress_drop": (
            _drop(previous_job_rate, job_rate)
            if previous_available
            else 0.0
        ),
        "transport_progress_drop": (
            _drop(previous_transfer_rate, transfer_rate)
            if previous_available
            else 0.0
        ),
    }
    availability = {
        f"progress.{key}": (
            previous_available if key.endswith("_drop") else len(current) >= 2
        )
        for key in values
    }
    return values, availability
