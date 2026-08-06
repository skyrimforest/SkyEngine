#!/usr/bin/env python3
"""Stress real FJSP/MAPF services under completion, deadline, and cancel."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import requests

from experiment.skycausal.reproducibility import (
    build_run_manifest,
    write_run_manifest,
)
from experiment.skycausal.run_joint_profile_headroom import (
    REPO_ROOT,
    _apply_mapf_budget_override,
    _load_profile_config,
)


SCHEMA_VERSION = "skycausal.deadline-infrastructure-stress.v1"


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(
        0,
        min(
            len(ordered) - 1,
            math.ceil(quantile * len(ordered)) - 1,
        ),
    )
    return ordered[index]


def _request_modes(iterations: int) -> list[str]:
    if iterations < 4:
        raise ValueError("iterations must be at least 4")
    normal = iterations // 2
    hard = iterations // 4
    cancel = iterations - normal - hard
    modes = (
        ["normal"] * normal
        + ["hard_deadline"] * hard
        + ["explicit_cancel"] * cancel
    )
    # Interleave modes so leaked state cannot hide at the end of a phase.
    interleaved = []
    buckets = {
        mode: list(range(modes.count(mode)))
        for mode in ("normal", "hard_deadline", "explicit_cancel")
    }
    while any(buckets.values()):
        for mode in ("normal", "hard_deadline", "normal", "explicit_cancel"):
            if buckets[mode]:
                buckets[mode].pop()
                interleaved.append(mode)
    return interleaved


def _unique_components(profiles: dict[str, dict]) -> list[dict]:
    components = {}
    for profile_name, profile in profiles.items():
        for component in ("fjsp", "mapf"):
            spec = deepcopy(profile[component])
            key = (component, spec["service_url"])
            record = {
                "component": component,
                "service_url": spec["service_url"],
                "algorithm": spec["algorithm"],
                "config": spec["config"],
                "budget_ms": int(spec["budget_ms"]),
                "timeout_seconds": float(spec["timeout_seconds"]),
                "image_digest": spec.get("image_digest"),
                "profiles": [profile_name],
            }
            if key in components:
                current = components[key]
                for field in (
                    "algorithm",
                    "config",
                    "budget_ms",
                    "image_digest",
                ):
                    if current[field] != record[field]:
                        raise ValueError(
                            f"conflicting {component} service spec for "
                            f"{spec['service_url']}: {field}"
                        )
                current["profiles"].append(profile_name)
            else:
                components[key] = record
    return sorted(
        components.values(),
        key=lambda item: (item["component"], item["algorithm"]),
    )


def _fjsp_problem(scale: int, *, stress: bool = False) -> dict:
    if stress:
        num_jobs, num_ops, num_machines = 30, 10, 10
    else:
        num_jobs, num_ops, num_machines = (
            (3, 3, 3),
            (6, 4, 4),
            (8, 4, 5),
        )[scale]
    jobs = {}
    for job_id in range(num_jobs):
        operations = []
        for op_id in range(num_ops):
            alternatives = []
            count = min(3, num_machines)
            for offset in range(count):
                machine_id = (
                    job_id + op_id * 2 + offset
                ) % num_machines
                duration = (
                    job_id * 3
                    + op_id * 5
                    + machine_id * 7
                ) % 9 + 1
                alternatives.append([duration, machine_id])
            operations.append(alternatives)
        jobs[str(job_id)] = operations
    return {
        "jobs": jobs,
        "machines": {
            str(machine_id): {"loc": [machine_id, 0]}
            for machine_id in range(num_machines)
        },
        "job_release_times": [
            job_id % 4 for job_id in range(num_jobs)
        ],
        "machine_available_times": {
            str(machine_id): machine_id % 3
            for machine_id in range(num_machines)
        },
    }


def _mapf_problem(scale: int, *, stress: bool = False) -> dict:
    if stress:
        size, num_agents = 20, 160
        cells = [
            [row, col]
            for row in range(size)
            for col in range(size)
        ]
        starts = cells[:num_agents]
        goals = list(reversed(cells[-num_agents:]))
    else:
        size, num_agents = ((8, 4), (12, 8), (16, 12))[scale]
        starts = [[0, col] for col in range(num_agents)]
        goals = [
            [size - 1, num_agents - 1 - col]
            for col in range(num_agents)
        ]
    return {
        "grid": [[0] * size for _ in range(size)],
        "starts": starts,
        "goals": goals,
    }


def _post_json(
    url: str,
    payload: dict,
    timeout: float | tuple[float, float],
) -> tuple[int | None, dict, float, str | None]:
    started = time.monotonic()
    try:
        response = requests.post(url, json=payload, timeout=timeout)
        elapsed_ms = (time.monotonic() - started) * 1000.0
        try:
            body = response.json()
        except ValueError:
            body = {}
        return response.status_code, body, elapsed_ms, None
    except Exception as exc:
        elapsed_ms = (time.monotonic() - started) * 1000.0
        return (
            None,
            {},
            elapsed_ms,
            f"{type(exc).__name__}: {exc}",
        )


def _health(service_url: str) -> dict:
    response = requests.get(f"{service_url}/health", timeout=2)
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "ok":
        raise RuntimeError(f"service is unhealthy: {payload}")
    return payload


def _service_identity(
    component: dict,
    health: dict,
) -> dict:
    field = (
        "solver"
        if component["component"] == "fjsp"
        else "algorithm"
    )
    observed = str(health.get(field, ""))
    expected = str(component["algorithm"])

    def normalize(value: str) -> str:
        return "".join(
            character
            for character in value.lower()
            if character.isalnum()
        )

    return {
        "field": field,
        "expected": expected,
        "observed": observed,
        "matched": normalize(observed) == normalize(expected),
    }


def _cleanup_session(
    component: dict,
    *,
    session_id: str,
) -> dict:
    if component["component"] != "mapf":
        return {
            "required": False,
            "session_id": None,
            "ok": True,
        }
    started = time.monotonic()
    try:
        response = requests.delete(
            f"{component['service_url']}/session/{session_id}",
            timeout=2,
        )
        elapsed_ms = (time.monotonic() - started) * 1000.0
        body = response.json()
        ok = (
            response.status_code == 200
            and body.get("status") in {"deleted", "not_found"}
            and int(body.get("session_count", -1)) == 0
        )
        return {
            "required": True,
            "session_id": session_id,
            "http_status": response.status_code,
            "response": body,
            "elapsed_ms": elapsed_ms,
            "error": None,
            "ok": ok,
        }
    except Exception as exc:
        return {
            "required": True,
            "session_id": session_id,
            "http_status": None,
            "response": {},
            "elapsed_ms": (
                time.monotonic() - started
            )
            * 1000.0,
            "error": f"{type(exc).__name__}: {exc}",
            "ok": False,
        }


def _wait_quiescent(
    service_url: str,
    *,
    timeout_ms: int,
) -> tuple[bool, dict]:
    deadline = time.monotonic() + timeout_ms / 1000.0
    latest = {}
    while time.monotonic() <= deadline:
        latest = _health(service_url)
        if int(latest.get("active_request_count", -1)) == 0:
            return True, latest
        time.sleep(0.005)
    return False, latest


def _validate_fjsp(
    response: dict,
    obs: dict,
) -> tuple[bool, str | None, str | None]:
    actions = response.get("machine_actions") or []
    jobs = obs["jobs"]
    expected = {
        (int(job_id), op_id)
        for job_id, operations in jobs.items()
        for op_id in range(len(operations))
    }
    by_operation = {
        (int(action["job_id"]), int(action["op_id"])): action
        for action in actions
    }
    if len(actions) != len(expected) or set(by_operation) != expected:
        return False, "operation_coverage_mismatch", None
    releases = obs["job_release_times"]
    availability = obs["machine_available_times"]
    for (job_id, op_id), action in by_operation.items():
        start = float(action["start_time"])
        end = float(action["expected_end"])
        if end <= start:
            return False, "nonpositive_operation_duration", None
        machine_id = int(action["machine_id"])
        alternatives = {
            int(candidate_machine): float(duration)
            for duration, candidate_machine in jobs[str(job_id)][op_id]
        }
        if machine_id not in alternatives:
            return False, "invalid_machine_assignment", None
        if abs((end - start) - alternatives[machine_id]) > 1e-9:
            return False, "processing_duration_mismatch", None
        if start < float(availability[str(machine_id)]):
            return False, "machine_availability_violation", None
        if op_id == 0 and start < float(releases[job_id]):
            return False, "job_release_violation", None
        if op_id > 0:
            predecessor = by_operation[(job_id, op_id - 1)]
            if start < float(predecessor["expected_end"]):
                return False, "precedence_violation", None
    by_machine = {}
    for action in actions:
        by_machine.setdefault(int(action["machine_id"]), []).append(action)
    for machine_actions in by_machine.values():
        machine_actions.sort(
            key=lambda item: (
                float(item["start_time"]),
                int(item["job_id"]),
                int(item["op_id"]),
            )
        )
        for first, second in zip(
            machine_actions,
            machine_actions[1:],
        ):
            if float(first["expected_end"]) > float(
                second["start_time"]
            ):
                return False, "machine_overlap", None
    artifact_hash = _canonical_hash(
        {
            "machine_actions": actions,
            "transfer_requests": response.get(
                "transfer_requests",
                [],
            ),
        }
    )
    return True, None, artifact_hash


def _consume_mapf_plan(
    service_url: str,
    *,
    session_id: str,
    total_timesteps: int,
    num_agents: int,
) -> tuple[bool, str | None, str | None]:
    actions = []
    for _ in range(total_timesteps):
        status, body, _elapsed, error = _post_json(
            f"{service_url}/plan",
            {"session_id": session_id},
            2.0,
        )
        if error is not None or status != 200:
            return False, "plan_playback_failure", None
        frame = [int(value) for value in body.get("actions", [])]
        if len(frame) != num_agents:
            return False, "plan_agent_count_mismatch", None
        actions.append(frame)
    status, body, _elapsed, error = _post_json(
        f"{service_url}/plan",
        {"session_id": session_id},
        2.0,
    )
    if (
        error is not None
        or status != 200
        or body.get("finished") is not True
        or any(int(value) != 0 for value in body.get("actions", []))
    ):
        return False, "plan_terminal_state_mismatch", None
    return True, None, _canonical_hash(actions)


def _normal_payload(
    component: dict,
    *,
    scale: int,
    request_id: str,
) -> tuple[str, dict, dict]:
    budget_ms = int(component["budget_ms"])
    config = deepcopy(component["config"])
    config["seed"] = 8100 + scale
    if component["component"] == "fjsp":
        payload = {
            "request_id": request_id,
            "solver_budget_ms": budget_ms,
            "hard_deadline_unix_ns": (
                time.time_ns() + budget_ms * 1_000_000
            ),
            "obs": _fjsp_problem(scale),
            "config": config,
        }
        return f"{component['service_url']}/solve", payload, payload["obs"]
    config["time_limit_ms"] = budget_ms
    problem = _mapf_problem(scale)
    payload = {
        "request_id": request_id,
        "session_id": request_id,
        "hard_deadline_unix_ns": (
            time.time_ns() + budget_ms * 1_000_000
        ),
        **problem,
        "config": config,
    }
    return f"{component['service_url']}/init", payload, problem


def _stress_payload(
    component: dict,
    *,
    request_id: str,
    budget_ms: int,
) -> tuple[str, dict]:
    config = deepcopy(component["config"])
    config["seed"] = 9917
    if component["component"] == "fjsp":
        if component["algorithm"].lower() in {"de", "pso"}:
            config["maxgen"] = 1_000_000
        else:
            config["time_limit"] = max(
                30.0,
                budget_ms / 1000.0,
            )
        return (
            f"{component['service_url']}/solve",
            {
                "request_id": request_id,
                "solver_budget_ms": budget_ms,
                "hard_deadline_unix_ns": (
                    time.time_ns() + budget_ms * 1_000_000
                ),
                "obs": _fjsp_problem(0, stress=True),
                "config": config,
            },
        )
    config["time_limit_ms"] = budget_ms
    return (
        f"{component['service_url']}/init",
        {
            "request_id": request_id,
            "session_id": request_id,
            "hard_deadline_unix_ns": (
                time.time_ns() + budget_ms * 1_000_000
            ),
            **_mapf_problem(0, stress=True),
            "config": config,
        },
    )


def _run_normal(
    component: dict,
    *,
    index: int,
    request_id: str,
) -> dict:
    scale = index % 3
    url, payload, problem = _normal_payload(
        component,
        scale=scale,
        request_id=request_id,
    )
    budget_ms = int(component["budget_ms"])
    status, body, elapsed_ms, error = _post_json(
        url,
        payload,
        max(2.0, budget_ms / 1000.0 + 1.0),
    )
    audit = body.get("deadline_audit") or {}
    valid = False
    validation_error = None
    artifact_hash = None
    if status == 200 and error is None:
        if component["component"] == "fjsp":
            valid, validation_error, artifact_hash = _validate_fjsp(
                body,
                problem,
            )
        else:
            valid, validation_error, artifact_hash = _consume_mapf_plan(
                component["service_url"],
                session_id=request_id,
                total_timesteps=int(body.get("total_timesteps", 0)),
                num_agents=len(problem["starts"]),
            )
    ok = (
        status == 200
        and error is None
        and audit.get("status") == "completed"
        and valid
    )
    return {
        "mode": "normal",
        "scale": scale,
        "request_id": request_id,
        "http_status": status,
        "response_status": body.get("status"),
        "failure_type": body.get("failure_type"),
        "deadline_audit": audit,
        "elapsed_ms": elapsed_ms,
        "transport_error": error,
        "physical_valid": valid,
        "validation_error": validation_error,
        "artifact_hash": artifact_hash,
        "solution_metrics": (
            body.get("stats", {})
            if component["component"] == "fjsp"
            else {
                key: body[key]
                for key in (
                    "algorithm",
                    "makespan",
                    "sum_of_costs",
                    "total_timesteps",
                )
                if key in body
            }
        ),
        "ok": ok,
    }


def _run_hard_deadline(
    component: dict,
    *,
    request_id: str,
    hard_deadline_ms: int,
) -> dict:
    url, payload = _stress_payload(
        component,
        request_id=request_id,
        budget_ms=hard_deadline_ms,
    )
    # Refresh immediately before transport so expiry is not consumed locally.
    payload["hard_deadline_unix_ns"] = (
        time.time_ns() + hard_deadline_ms * 1_000_000
    )
    status, body, elapsed_ms, error = _post_json(
        url,
        payload,
        2.0,
    )
    audit = body.get("deadline_audit") or {}
    ok = (
        status == 503
        and error is None
        and body.get("failure_type") == "hard_deadline"
        and audit.get("status") == "hard_deadline_exceeded"
    )
    return {
        "mode": "hard_deadline",
        "scale": "stress",
        "request_id": request_id,
        "http_status": status,
        "response_status": body.get("status"),
        "failure_type": body.get("failure_type"),
        "deadline_audit": audit,
        "elapsed_ms": elapsed_ms,
        "transport_error": error,
        "physical_valid": None,
        "validation_error": None,
        "artifact_hash": None,
        "solution_metrics": {},
        "ok": ok,
    }


def _run_explicit_cancel(
    component: dict,
    *,
    request_id: str,
    cancel_budget_ms: int,
    active_wait_ms: int,
) -> dict:
    url, payload = _stress_payload(
        component,
        request_id=request_id,
        budget_ms=cancel_budget_ms,
    )
    holder = {}

    def solve_request() -> None:
        holder["response"] = _post_json(
            url,
            payload,
            max(2.0, cancel_budget_ms / 1000.0 + 1.0),
        )

    started = time.monotonic()
    thread = threading.Thread(target=solve_request)
    thread.start()
    active_deadline = (
        time.monotonic() + active_wait_ms / 1000.0
    )
    observed_active = False
    health = {}
    while time.monotonic() <= active_deadline:
        health = _health(component["service_url"])
        if request_id in health.get("active_request_ids", []):
            observed_active = True
            break
        if not thread.is_alive():
            break
        time.sleep(0.002)

    cancel_started = time.monotonic()
    cancel_status, cancel_body, cancel_elapsed_ms, cancel_error = (
        _post_json(
            f"{component['service_url']}/cancel/{request_id}",
            {"reason": "client_cancel"},
            1.0,
        )
    )
    cancel_ack_ms = (time.monotonic() - cancel_started) * 1000.0
    thread.join(timeout=2.0)
    solve_status, solve_body, solve_elapsed_ms, solve_error = holder.get(
        "response",
        (None, {}, (time.monotonic() - started) * 1000.0, "join_timeout"),
    )
    audit = solve_body.get("deadline_audit") or {}
    cancel_audit = cancel_body.get("deadline_audit") or {}
    ok = (
        observed_active
        and cancel_status == 200
        and cancel_error is None
        and cancel_body.get("status") == "cancelled"
        and solve_status == 503
        and solve_error is None
        and solve_body.get("failure_type") == "solver_cancelled"
        and audit.get("status") == "cancelled"
        and not thread.is_alive()
    )
    return {
        "mode": "explicit_cancel",
        "scale": "stress",
        "request_id": request_id,
        "http_status": solve_status,
        "response_status": solve_body.get("status"),
        "failure_type": solve_body.get("failure_type"),
        "deadline_audit": audit,
        "elapsed_ms": solve_elapsed_ms,
        "transport_error": solve_error,
        "cancel_http_status": cancel_status,
        "cancel_status": cancel_body.get("status"),
        "cancel_deadline_audit": cancel_audit,
        "cancel_error": cancel_error,
        "cancel_elapsed_ms": cancel_elapsed_ms,
        "cancel_ack_ms": cancel_ack_ms,
        "observed_active": observed_active,
        "thread_joined": not thread.is_alive(),
        "physical_valid": None,
        "validation_error": None,
        "artifact_hash": None,
        "solution_metrics": {},
        "ok": ok,
    }


def _summarize_component(
    component: dict,
    rows: list[dict],
    *,
    iterations: int,
    hard_deadline_ms: int,
    normal_grace_ms: int,
    hard_grace_ms: int,
    cancel_ack_limit_ms: int,
) -> dict:
    by_mode = {
        mode: [row for row in rows if row["mode"] == mode]
        for mode in ("normal", "hard_deadline", "explicit_cancel")
    }
    artifact_groups = {}
    for row in by_mode["normal"]:
        artifact_groups.setdefault(str(row["scale"]), set()).add(
            row.get("artifact_hash")
        )
    output_hash_consistent = all(
        hashes and None not in hashes and len(hashes) == 1
        for hashes in artifact_groups.values()
    )
    artifact_hash_present = all(
        row.get("artifact_hash") is not None
        for row in by_mode["normal"]
    )
    normal_p99 = _percentile(
        [row["elapsed_ms"] for row in by_mode["normal"]],
        0.99,
    )
    hard_p99 = _percentile(
        [row["elapsed_ms"] for row in by_mode["hard_deadline"]],
        0.99,
    )
    cancel_p99 = _percentile(
        [
            row["cancel_ack_ms"]
            for row in by_mode["explicit_cancel"]
        ],
        0.99,
    )
    checks = {
        "request_count": len(rows) == iterations,
        "all_requests_expected_outcome": all(
            row["ok"] for row in rows
        ),
        "normal_physical_valid": all(
            row["physical_valid"] is True
            for row in by_mode["normal"]
        ),
        "normal_artifact_hash_present": artifact_hash_present,
        "normal_p99_within_budget_plus_grace": (
            normal_p99 is not None
            and normal_p99
            <= int(component["budget_ms"]) + normal_grace_ms
        ),
        "hard_p99_within_deadline_plus_grace": (
            hard_p99 is not None
            and hard_p99 <= hard_deadline_ms + hard_grace_ms
        ),
        "cancel_ack_p99_within_limit": (
            cancel_p99 is not None
            and cancel_p99 <= cancel_ack_limit_ms
        ),
        "no_late_active_request": all(
            row.get("quiescent") is True for row in rows
        ),
        "no_orphan_session": all(
            int(row.get("health_after", {}).get("session_count", 0))
            == 0
            for row in rows
        ),
        "all_session_cleanup_succeeded": all(
            not row.get("session_cleanup", {}).get(
                "required",
                False,
            )
            or row.get("session_cleanup", {}).get("ok") is True
            for row in rows
        ),
    }
    mode_summaries = {}
    for mode, mode_rows in by_mode.items():
        elapsed = [row["elapsed_ms"] for row in mode_rows]
        mode_summaries[mode] = {
            "count": len(mode_rows),
            "passed": sum(row["ok"] for row in mode_rows),
            "p50_elapsed_ms": _percentile(elapsed, 0.50),
            "p95_elapsed_ms": _percentile(elapsed, 0.95),
            "p99_elapsed_ms": _percentile(elapsed, 0.99),
            "max_elapsed_ms": max(elapsed) if elapsed else None,
        }
    mode_summaries["explicit_cancel"]["p99_cancel_ack_ms"] = (
        cancel_p99
    )
    return {
        **component,
        "mode_summaries": mode_summaries,
        "artifact_hashes": {
            scale: sorted(
                hashes,
                key=lambda value: (
                    value is not None,
                    str(value),
                ),
            )
            for scale, hashes in artifact_groups.items()
        },
        "diagnostics": {
            "same_input_output_hash_consistent": (
                output_hash_consistent
            ),
            "output_hash_cardinality_by_scale": {
                scale: len(hashes)
                for scale, hashes in artifact_groups.items()
            },
            "note": (
                "Repeated time-bounded solves may return different legal "
                "artifacts. Physical replay is gated in the v2 cohort "
                "using one committed artifact and exogenous seed."
            ),
        },
        "checks": checks,
        "gate_passed": all(checks.values()),
    }


def run_stress(
    profiles: dict[str, dict],
    *,
    iterations: int,
    hard_deadline_ms: int,
    cancel_budget_ms: int,
    active_wait_ms: int,
    settle_timeout_ms: int,
    normal_grace_ms: int,
    hard_grace_ms: int,
    cancel_ack_limit_ms: int,
) -> dict:
    components = _unique_components(profiles)
    modes = _request_modes(iterations)
    rows = []
    summaries = []
    for component in components:
        initial_health = _health(component["service_url"])
        identity = _service_identity(component, initial_health)
        if identity["matched"] is not True:
            raise RuntimeError(
                "service algorithm identity mismatch: "
                f"{component['service_url']} {identity}"
            )
        component = {
            **component,
            "service_identity": identity,
        }
        initially_quiescent = (
            int(initial_health.get("active_request_count", -1)) == 0
            and (
                component["component"] != "mapf"
                or int(initial_health.get("session_count", -1)) == 0
            )
        )
        if not initially_quiescent:
            raise RuntimeError(
                f"service is not quiescent before stress: {initial_health}"
            )
        component_rows = []
        for index, mode in enumerate(modes):
            request_id = (
                f"stress-{component['component']}-"
                f"{component['algorithm']}-{index}"
            )
            if mode == "normal":
                row = _run_normal(
                    component,
                    index=index,
                    request_id=request_id,
                )
            elif mode == "hard_deadline":
                row = _run_hard_deadline(
                    component,
                    request_id=request_id,
                    hard_deadline_ms=hard_deadline_ms,
                )
            else:
                row = _run_explicit_cancel(
                    component,
                    request_id=request_id,
                    cancel_budget_ms=cancel_budget_ms,
                    active_wait_ms=active_wait_ms,
                )
            session_cleanup = _cleanup_session(
                component,
                session_id=request_id,
            )
            quiescent, health = _wait_quiescent(
                component["service_url"],
                timeout_ms=settle_timeout_ms,
            )
            if (
                component["component"] == "mapf"
                and int(health.get("session_count", -1)) != 0
            ):
                quiescent = False
            row.update(
                {
                    "component": component["component"],
                    "algorithm": component["algorithm"],
                    "service_url": component["service_url"],
                    "iteration": index,
                    "quiescent": quiescent,
                    "health_after": health,
                    "session_cleanup": session_cleanup,
                }
            )
            row["ok"] = bool(
                row["ok"]
                and session_cleanup["ok"]
                and quiescent
            )
            component_rows.append(row)
            rows.append(row)
        summaries.append(
            _summarize_component(
                component,
                component_rows,
                iterations=iterations,
                hard_deadline_ms=hard_deadline_ms,
                normal_grace_ms=normal_grace_ms,
                hard_grace_ms=hard_grace_ms,
                cancel_ack_limit_ms=cancel_ack_limit_ms,
            )
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "config": {
            "iterations_per_component": iterations,
            "mode_schedule": {
                mode: modes.count(mode)
                for mode in sorted(set(modes))
            },
            "hard_deadline_ms": hard_deadline_ms,
            "cancel_budget_ms": cancel_budget_ms,
            "active_wait_ms": active_wait_ms,
            "settle_timeout_ms": settle_timeout_ms,
            "normal_grace_ms": normal_grace_ms,
            "hard_grace_ms": hard_grace_ms,
            "cancel_ack_limit_ms": cancel_ack_limit_ms,
        },
        "component_summaries": summaries,
        "rows": rows,
        "gate_passed": all(
            summary["gate_passed"] for summary in summaries
        ),
    }


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-config", type=Path, required=True)
    parser.add_argument("--mapf-budget-ms", type=int)
    parser.add_argument("--mapf-time-limit-ms", type=int)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--hard-deadline-ms", type=int, default=20)
    parser.add_argument("--cancel-budget-ms", type=int, default=5000)
    parser.add_argument("--active-wait-ms", type=int, default=1000)
    parser.add_argument("--settle-timeout-ms", type=int, default=500)
    parser.add_argument("--normal-grace-ms", type=int, default=350)
    parser.add_argument("--hard-grace-ms", type=int, default=150)
    parser.add_argument("--cancel-ack-limit-ms", type=int, default=250)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    baseline_profile, profiles = _load_profile_config(
        args.profile_config
    )
    _apply_mapf_budget_override(
        profiles,
        budget_ms=args.mapf_budget_ms,
        time_limit_ms=args.mapf_time_limit_ms,
    )
    result = run_stress(
        profiles,
        iterations=args.iterations,
        hard_deadline_ms=args.hard_deadline_ms,
        cancel_budget_ms=args.cancel_budget_ms,
        active_wait_ms=args.active_wait_ms,
        settle_timeout_ms=args.settle_timeout_ms,
        normal_grace_ms=args.normal_grace_ms,
        hard_grace_ms=args.hard_grace_ms,
        cancel_ack_limit_ms=args.cancel_ack_limit_ms,
    )
    result["baseline_profile"] = baseline_profile
    result["profile_config"] = str(args.profile_config.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest_path = args.output.with_name(
        f"{args.output.stem}_manifest.json"
    )
    manifest = build_run_manifest(
        REPO_ROOT,
        result["config"],
        [args.profile_config],
        [args.output],
    )
    write_run_manifest(manifest_path, manifest)
    print(
        json.dumps(
            {
                "component_count": len(
                    result["component_summaries"]
                ),
                "gate_passed": result["gate_passed"],
                "components": {
                    (
                        f"{item['component']}:"
                        f"{item['algorithm']}"
                    ): item["gate_passed"]
                    for item in result["component_summaries"]
                },
            },
            sort_keys=True,
        )
    )
    print(f"WROTE {args.output}")
    print(f"WROTE {manifest_path}")
    if not result["gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
