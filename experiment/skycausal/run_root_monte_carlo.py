#!/usr/bin/env python3
"""Run one real, process-isolated stratified root Monte Carlo decision."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from enum import Enum
from pathlib import Path
from uuid import uuid4

import numpy as np
import requests

from experiment.skycausal.analyze_joint_profile_headroom import (
    _fjsp_deadline_accounted,
    _mapf_deadline_accounted,
)
from experiment.skycausal.decision_backend import (
    DecisionAction,
    DecisionBudget,
    DecisionState,
    FixedDecisionBackend,
    SolverPortfolio,
)
from experiment.skycausal.r1_recovery import reference_due_dates
from experiment.skycausal.reproducibility import (
    build_run_manifest,
    sha256_file,
    write_run_manifest,
)
from experiment.skycausal.root_monte_carlo import (
    Deadline,
    RootSimulationResult,
    StratifiedRootMonteCarloBackend,
)
from experiment.skycausal.run_fjsp_profile_headroom import (
    _snapshot_hash,
)
from experiment.skycausal.run_joint_profile_headroom import (
    REPO_ROOT,
    _health_check,
    _load_profile_config,
    _make_coordinator,
    _run_profile_branch,
    _safe_switch_snapshot,
)
from experiment.skycausal.run_partial_repair_value import (
    _capture_target_snapshot,
    _make_env,
    _run_clean_reference,
)
from experiment.skycausal.machine_response import (
    AFFECTED_JOB_PARTIAL_RESCHEDULING,
)
from experiment.skycausal.multi_event_profile_sequence import (
    run_two_event_profile_sequence,
)
from experiment.skycausal.solver_profile_activation import (
    _rolling_route_solver,
)


RUN_SCHEMA_VERSION = "skycausal.root-monte-carlo-run.v1"
SNAPSHOT_ARTIFACT_SCHEMA_VERSION = (
    "skycausal.root-snapshot-artifact.v1"
)
PROCESS_AUDIT_SCHEMA_VERSION = (
    "skycausal.root-simulation-process-audit.v1"
)
_IMAGE_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_LOCKED_PROVENANCE_FIELDS = {
    "SKYENGINE_IMAGE_DIGEST": _IMAGE_DIGEST_RE,
    "FJSP_IMAGE_DIGEST": _IMAGE_DIGEST_RE,
    "MAPF_IMAGE_DIGEST": _IMAGE_DIGEST_RE,
    "FJSP_CODE_COMMIT": _COMMIT_RE,
    "MAPF_CODE_COMMIT": _COMMIT_RE,
}


def _require_locked_provenance() -> dict[str, str]:
    values = {
        name: os.getenv(name, "").strip()
        for name in _LOCKED_PROVENANCE_FIELDS
    }
    invalid = [
        name
        for name, pattern in _LOCKED_PROVENANCE_FIELDS.items()
        if not pattern.fullmatch(values[name])
    ]
    if invalid:
        raise RuntimeError(
            "Root MC requires locked provenance environment: "
            + ", ".join(invalid)
        )
    return values


def _atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, allow_nan=False, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_write_pickle(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=4)
    os.replace(temporary, path)


def _snapshot_state_key(
    *,
    family: str,
    fjsp_path: str,
    topology: str,
    mapf_spec: str,
    profile_config: Path,
    baseline_name: str,
    seed: int,
    num_agv: int,
    max_steps: int,
    due_factor: float,
    processing_time_preset: str,
    capture_fjsp_time_limit_seconds: float | None = None,
    capture_fjsp_max_deterministic_time: float | None = None,
) -> dict:
    map_name, map_path = (
        mapf_spec.split("@", 1)
        if "@" in mapf_spec
        else (topology, mapf_spec)
    )
    state_key = {
        "family": family,
        "fjsp_sha256": sha256_file(Path(fjsp_path)),
        "topology": topology,
        "map_name": map_name,
        "map_sha256": sha256_file(Path(map_path)),
        "profile_config_sha256": sha256_file(profile_config),
        "baseline_profile": baseline_name,
        "seed": int(seed),
        "num_agv": int(num_agv),
        "max_steps": int(max_steps),
        "due_factor": float(due_factor),
        "processing_time_preset": processing_time_preset,
    }
    if (
        capture_fjsp_time_limit_seconds is not None
        or capture_fjsp_max_deterministic_time is not None
    ):
        state_key["capture_policy"] = {
            "fjsp_time_limit_seconds": (
                capture_fjsp_time_limit_seconds
            ),
            "fjsp_max_deterministic_time": (
                capture_fjsp_max_deterministic_time
            ),
            "fjsp_num_workers": 1,
        }
    return state_key


def _capture_baseline_profile(
    baseline_profile: dict,
    *,
    time_limit_seconds: float | None,
    max_deterministic_time: float | None,
) -> dict:
    if time_limit_seconds is None and max_deterministic_time is None:
        return baseline_profile
    if time_limit_seconds is None or max_deterministic_time is None:
        raise ValueError(
            "deterministic snapshot capture requires both FJSP limits"
        )
    if time_limit_seconds <= 0 or max_deterministic_time <= 0:
        raise ValueError(
            "deterministic snapshot capture limits must be positive"
        )
    if (
        baseline_profile.get("fjsp", {}).get("algorithm")
        != "cp_sat"
    ):
        raise ValueError(
            "deterministic snapshot capture requires CP-SAT baseline"
        )
    profile = deepcopy(baseline_profile)
    profile["fjsp"]["config"].update(
        {
            "time_limit": float(time_limit_seconds),
            "max_deterministic_time": float(
                max_deterministic_time
            ),
            "num_workers": 1,
        }
    )
    profile["fjsp"]["budget_ms"] = int(
        round(time_limit_seconds * 1000)
    )
    profile["fjsp"]["timeout_seconds"] = max(
        float(profile["fjsp"]["timeout_seconds"]),
        float(time_limit_seconds) + 1.0,
    )
    return profile


def _capture_semantic_signature(
    snapshot: dict,
    target: dict,
    *,
    state_key: dict,
    clean_physical_outcome_hash: str,
) -> str:
    environment_state = {
        key: value
        for key, value in snapshot.items()
        if key != "coordinator"
    }
    exception_state = environment_state.get("exception_injector")
    if (
        isinstance(exception_state, dict)
        and exception_state.get("enabled") is False
    ):
        exception_state = deepcopy(exception_state)
        exception_state.pop("random_seed", None)
        exception_state.pop("rng_state", None)
        environment_state["exception_injector"] = exception_state
    schedule_audit = deepcopy(
        snapshot.get("coordinator", {})
        .get("schedule_revision_tracker", {})
        .get("last_audit", {})
    )
    schedule_audit.pop("plan_revision_id", None)
    payload = {
        "state_key": state_key,
        "clean_physical_outcome_hash": clean_physical_outcome_hash,
        "environment_state_hash": hashlib.sha256(
            json.dumps(
                _canonical_capture_value(environment_state),
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest(),
        "schedule_audit": schedule_audit,
        "target": target,
    }
    canonical_payload = _canonical_capture_value(payload)
    return hashlib.sha256(
        json.dumps(
            canonical_payload,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _canonical_capture_value(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, np.generic):
        return _canonical_capture_value(value.item())
    if isinstance(value, np.ndarray):
        return _canonical_capture_value(value.tolist())
    if isinstance(value, Enum):
        return _canonical_capture_value(value.value)
    if dataclasses.is_dataclass(value):
        return {
            field.name: _canonical_capture_value(
                getattr(value, field.name)
            )
            for field in dataclasses.fields(value)
        }
    if (
        hasattr(value, "model_dump")
        and type(value).__module__.startswith("sky_executor.")
    ):
        return _canonical_capture_value(
            value.model_dump(mode="python")
        )
    if (
        hasattr(value, "dict")
        and type(value).__module__.startswith("sky_executor.")
    ):
        return _canonical_capture_value(value.dict())
    if isinstance(value, dict):
        return {
            str(key): _canonical_capture_value(item)
            for key, item in sorted(
                value.items(),
                key=lambda pair: str(pair[0]),
            )
        }
    if isinstance(value, (list, tuple)):
        return [
            _canonical_capture_value(item) for item in value
        ]
    if isinstance(value, (set, frozenset)):
        items = [
            _canonical_capture_value(item) for item in value
        ]
        return sorted(
            items,
            key=lambda item: json.dumps(
                item,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ),
        )
    if hasattr(value, "__dict__"):
        return {
            "__class__": (
                f"{type(value).__module__}."
                f"{type(value).__qualname__}"
            ),
            "fields": _canonical_capture_value(vars(value)),
        }
    raise TypeError(
        "unsupported snapshot state value for semantic signature: "
        f"{type(value)!r}"
    )


def _load_or_capture_snapshot(
    snapshot_artifact: Path,
    *,
    state_key: dict,
    fjsp_path: str,
    mapf_spec: str,
    seed: int,
    baseline_profile: dict,
    num_agv: int,
    max_steps: int,
    due_factor: float,
    processing_time_preset: str,
) -> tuple[dict, dict, dict]:
    created = False
    if snapshot_artifact.exists():
        with snapshot_artifact.open("rb") as handle:
            payload = pickle.load(handle)
        if (
            payload.get("schema_version")
            != SNAPSHOT_ARTIFACT_SCHEMA_VERSION
        ):
            raise ValueError(
                "unsupported root snapshot artifact schema"
            )
        if payload.get("state_key") != state_key:
            raise ValueError(
                "root snapshot artifact state key does not match "
                "the requested experiment"
            )
    else:
        snapshot, target, capture_metadata = _capture_snapshot(
            fjsp_path=fjsp_path,
            mapf_spec=mapf_spec,
            seed=seed,
            baseline_profile=baseline_profile,
            num_agv=num_agv,
            max_steps=max_steps,
            due_factor=due_factor,
            processing_time_preset=processing_time_preset,
        )
        clean_hash = capture_metadata.get(
            "clean_physical_outcome_hash"
        )
        if clean_hash is not None:
            capture_metadata["semantic_signature"] = (
                _capture_semantic_signature(
                    snapshot,
                    target,
                    state_key=state_key,
                    clean_physical_outcome_hash=str(clean_hash),
                )
            )
        payload = {
            "schema_version": SNAPSHOT_ARTIFACT_SCHEMA_VERSION,
            "state_key": state_key,
            "snapshot": snapshot,
            "target": target,
            "capture_metadata": capture_metadata,
        }
        _atomic_write_pickle(snapshot_artifact, payload)
        created = True
    reported_signature = payload["capture_metadata"].get(
        "semantic_signature"
    )
    if reported_signature is not None:
        actual_signature = _capture_semantic_signature(
            payload["snapshot"],
            payload["target"],
            state_key=state_key,
            clean_physical_outcome_hash=str(
                payload["capture_metadata"][
                    "clean_physical_outcome_hash"
                ]
            ),
        )
        if actual_signature != reported_signature:
            raise ValueError(
                "root snapshot semantic signature mismatch"
            )
    return (
        payload["snapshot"],
        payload["target"],
        {
            **payload["capture_metadata"],
            "snapshot_artifact": {
                "path": str(snapshot_artifact.resolve()),
                "sha256": sha256_file(snapshot_artifact),
                "created": created,
                "state_key": state_key,
            },
        },
    )


def _close_route_session(coordinator) -> dict:
    if coordinator is None:
        return {"status": "coordinator_not_created"}
    try:
        route_solver = _rolling_route_solver(
            coordinator.route_solver
        )
        return route_solver.close_remote_session()
    except Exception as exc:
        return {
            "status": "close_failed",
            "exception": f"{type(exc).__name__}: {exc}",
        }


def _set_route_session_prefix(
    coordinator,
    session_prefix: str,
) -> None:
    route_solver = _rolling_route_solver(coordinator.route_solver)
    route_solver.set_remote_session_prefix(session_prefix)
    coordinator.job_solver.gateway.set_request_id_prefix(
        session_prefix
    )


def _delete_remote_session_prefix(
    service_urls,
    session_prefix: str,
) -> list[dict]:
    audits = []
    for service_url in sorted(
        {str(value).rstrip("/") for value in service_urls}
    ):
        try:
            response = requests.delete(
                f"{service_url}/sessions/{session_prefix}",
                timeout=1.0,
            )
            response.raise_for_status()
            result = response.json()
        except Exception as exc:
            result = {
                "status": "delete_failed",
                "exception": f"{type(exc).__name__}: {exc}",
            }
        audits.append(
            {
                "service_url": service_url,
                "session_prefix": session_prefix,
                **result,
            }
        )
    return audits


def _cancel_remote_request_prefix(
    service_urls,
    request_prefix: str,
    *,
    settle_timeout_ms: int = 500,
) -> list[dict]:
    audits = []
    for service_url in sorted(
        {str(value).rstrip("/") for value in service_urls}
    ):
        active_before = []
        cancellations = []
        latest_health = {}
        error = None
        try:
            health_response = requests.get(
                f"{service_url}/health",
                timeout=0.5,
            )
            health_response.raise_for_status()
            latest_health = health_response.json()
            if latest_health.get("status") != "ok":
                raise RuntimeError(
                    f"service is unhealthy: {latest_health}"
                )
            active_before = sorted(
                str(request_id)
                for request_id in latest_health.get(
                    "active_request_ids",
                    [],
                )
                if str(request_id).startswith(request_prefix)
            )
            for request_id in active_before:
                response = requests.post(
                    f"{service_url}/cancel/{request_id}",
                    json={"reason": "client_timeout"},
                    timeout=0.5,
                )
                cancellations.append(
                    {
                        "request_id": request_id,
                        "http_status": response.status_code,
                        "response": (
                            response.json()
                            if response.content
                            else {}
                        ),
                    }
                )
            settle_deadline = (
                time.monotonic() + settle_timeout_ms / 1000.0
            )
            while True:
                health_response = requests.get(
                    f"{service_url}/health",
                    timeout=0.5,
                )
                health_response.raise_for_status()
                latest_health = health_response.json()
                if latest_health.get("status") != "ok":
                    raise RuntimeError(
                        f"service is unhealthy: {latest_health}"
                    )
                active_after = sorted(
                    str(request_id)
                    for request_id in latest_health.get(
                        "active_request_ids",
                        [],
                    )
                    if str(request_id).startswith(request_prefix)
                )
                if not active_after or time.monotonic() >= settle_deadline:
                    break
                time.sleep(0.005)
        except Exception as exc:
            active_after = active_before
            error = f"{type(exc).__name__}: {exc}"
        audits.append(
            {
                "service_url": service_url,
                "request_prefix": request_prefix,
                "active_request_ids_before": active_before,
                "cancellations": cancellations,
                "active_request_ids_after": active_after,
                "status": (
                    "quiescent"
                    if not active_after and error is None
                    else "cleanup_failed"
                ),
                "error": error,
            }
        )
    return audits


def _remote_request_cleanup_complete(audits: list[dict]) -> bool:
    return bool(audits) and all(
        audit.get("status") == "quiescent"
        and len(audit.get("cancellations") or [])
        == len(audit.get("active_request_ids_before") or [])
        and all(
            cancellation.get("http_status") == 200
            and (
                cancellation.get("response") or {}
            ).get("status")
            in {"cancelled", "not_active"}
            for cancellation in (
                audit.get("cancellations") or []
            )
        )
        for audit in audits
    )


def _solver_fallback_failure_type(row: dict) -> str | None:
    if row.get("fjsp_fallback_used") is True:
        return "fjsp_solver_fallback"
    if int(row.get("mapf_fallback_count") or 0) > 0:
        return "mapf_solver_fallback"
    return None


def _worker(input_path: Path, output_path: Path) -> None:
    with input_path.open("rb") as handle:
        request = pickle.load(handle)
    coordinator = None
    try:
        env = _make_env(
            request["fjsp_path"],
            request["mapf_spec"],
            request["solver_seed"],
            request["num_agv"],
            request["max_steps"],
            obs_type="MAPF",
            processing_time_preset=request[
                "processing_time_preset"
            ],
        )
        coordinator = _make_coordinator(
            request["baseline_profile"],
            request["solver_seed"],
        )
        _set_route_session_prefix(
            coordinator,
            request["session_prefix"],
        )
        env.reset(seed=request["solver_seed"])
        row = _run_profile_branch(
            env,
            coordinator,
            request["snapshot"],
            request["target"],
            severity=request["severity"],
            profile_name=request["profile_name"],
            profile_spec=request["profile_spec"],
            solver_seed=request["solver_seed"],
            exogenous_seed=request["planning_seed"],
            max_steps=request["max_steps"],
            rollout_horizon=request["rollout_horizon"],
        )
        row["fjsp_instance"] = request["family"]
        row["map"] = request["topology"]
        row["target"] = request["target"]
        _atomic_write_json(
            output_path,
            {
                "status": "completed",
                "row": row,
            },
        )
    except Exception as exc:
        _atomic_write_json(
            output_path,
            {
                "status": "failed",
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            },
        )
    finally:
        _close_route_session(coordinator)


def _terminate_process_group(
    process: subprocess.Popen,
    *,
    grace_seconds: float,
) -> str | None:
    if process.poll() is not None:
        return None
    killpg = getattr(os, "killpg", None)
    try:
        if killpg is not None:
            killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        return None
    try:
        process.wait(timeout=grace_seconds)
        return "SIGTERM"
    except subprocess.TimeoutExpired:
        try:
            if killpg is not None:
                killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        process.wait()
        return "SIGKILL"


class JointProfileProcessEvaluator:
    def __init__(
        self,
        *,
        profiles: dict[str, dict],
        baseline_profile: dict,
        snapshot: dict,
        target: dict,
        family: str,
        fjsp_path: str,
        topology: str,
        mapf_spec: str,
        solver_seed: int,
        severity: str,
        num_agv: int,
        max_steps: int,
        termination_grace_ms: int,
        processing_time_preset: str,
        rollout_horizon: dict | None,
    ):
        self.profiles = profiles
        self.baseline_profile = baseline_profile
        self.snapshot = snapshot
        self.target = target
        self.family = family
        self.fjsp_path = fjsp_path
        self.topology = topology
        self.mapf_spec = mapf_spec
        self.solver_seed = int(solver_seed)
        self.severity = severity
        self.num_agv = int(num_agv)
        self.max_steps = int(max_steps)
        self.termination_grace_ms = int(termination_grace_ms)
        self.processing_time_preset = processing_time_preset
        self.rollout_horizon = rollout_horizon
        self.rows: list[dict] = []
        self.process_audits: list[dict] = []

    def __call__(
        self,
        _decision_state: DecisionState,
        action: DecisionAction,
        planning_seed: int,
        deadline: Deadline,
    ) -> RootSimulationResult:
        request_id = (
            f"root-{self.solver_seed}-{planning_seed}-"
            f"{action.action_id}"
        )
        started_at_ns = time.monotonic_ns()
        with tempfile.TemporaryDirectory(
            prefix="sky-root-simulation-"
        ) as directory:
            directory_path = Path(directory)
            input_path = directory_path / "request.pkl"
            output_path = directory_path / "response.json"
            request = {
                "request_id": request_id,
                "profile_name": action.action_id,
                "profile_spec": self.profiles[action.action_id],
                "baseline_profile": self.baseline_profile,
                "snapshot": self.snapshot,
                "target": self.target,
                "family": self.family,
                "fjsp_path": self.fjsp_path,
                "topology": self.topology,
                "mapf_spec": self.mapf_spec,
                "solver_seed": self.solver_seed,
                "planning_seed": int(planning_seed),
                "severity": self.severity,
                "num_agv": self.num_agv,
                "max_steps": self.max_steps,
                "processing_time_preset": (
                    self.processing_time_preset
                ),
                "rollout_horizon": self.rollout_horizon,
                "session_prefix": f"root-{uuid4().hex}",
            }
            with input_path.open("wb") as handle:
                pickle.dump(request, handle, protocol=4)
            command = [
                sys.executable,
                "-m",
                "experiment.skycausal.run_root_monte_carlo",
                "--worker",
                str(input_path),
                str(output_path),
            ]
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=(
                    getattr(os, "killpg", None) is not None
                ),
            )
            remaining_seconds = max(
                0.0,
                (
                    deadline.hard_deadline_ns
                    - time.monotonic_ns()
                )
                / 1_000_000_000.0,
            )
            stopped_by = "process_exit"
            termination_signal = None
            stdout = ""
            stderr = ""
            timed_out = False
            try:
                stdout, stderr = process.communicate(
                    timeout=remaining_seconds
                )
            except subprocess.TimeoutExpired:
                timed_out = True
                stopped_by = "hard_deadline"
                termination_signal = _terminate_process_group(
                    process,
                    grace_seconds=(
                        self.termination_grace_ms / 1000.0
                    ),
                )
                stdout, stderr = process.communicate()
            remote_request_cleanup = (
                _cancel_remote_request_prefix(
                    {
                        self.profiles[action.action_id]["fjsp"][
                            "service_url"
                        ],
                        self.profiles[action.action_id]["mapf"][
                            "service_url"
                        ],
                    },
                    request["session_prefix"],
                )
            )
            session_cleanup = _delete_remote_session_prefix(
                {
                    self.baseline_profile["mapf"]["service_url"],
                    self.profiles[action.action_id]["mapf"][
                        "service_url"
                    ],
                },
                request["session_prefix"],
            )
            completed_at_ns = time.monotonic_ns()
            audit = {
                "schema_version": PROCESS_AUDIT_SCHEMA_VERSION,
                "request_id": request_id,
                "profile": action.action_id,
                "planning_seed": int(planning_seed),
                "status": (
                    "hard_deadline_exceeded"
                    if timed_out
                    else "completed"
                ),
                "started_at_monotonic_ns": started_at_ns,
                "soft_deadline_monotonic_ns": (
                    deadline.soft_deadline_ns
                ),
                "hard_deadline_monotonic_ns": (
                    deadline.hard_deadline_ns
                ),
                "completed_at_monotonic_ns": completed_at_ns,
                "elapsed_ms": (
                    completed_at_ns - started_at_ns
                )
                / 1_000_000.0,
                "returncode": process.returncode,
                "stopped_by": stopped_by,
                "termination_signal": termination_signal,
                "remote_request_cleanup": remote_request_cleanup,
                "session_cleanup": session_cleanup,
                "stdout_tail": stdout[-1000:],
                "stderr_tail": stderr[-1000:],
            }
            self.process_audits.append(audit)
            if timed_out:
                return RootSimulationResult(
                    status="hard_deadline",
                    metadata={"process_audit": audit},
                )
            if process.returncode != 0 or not output_path.exists():
                return RootSimulationResult(
                    status="failed",
                    metadata={
                        "process_audit": audit,
                        "failure_type": "worker_process_error",
                    },
                )
            response = json.loads(
                output_path.read_text(encoding="utf-8")
            )
            if response.get("status") != "completed":
                return RootSimulationResult(
                    status="failed",
                    metadata={
                        "process_audit": audit,
                        "worker_error": response.get("error"),
                    },
                )
            row = response["row"]
            self.rows.append(row)
            if (
                (row.get("rollout_horizon") or {}).get(
                    "completed"
                )
                is not True
            ):
                return RootSimulationResult(
                    status="failed",
                    metadata={
                        "process_audit": audit,
                        "failure_type": (
                            "physical_rollout_horizon_incomplete"
                        ),
                    },
                )
            fallback_failure = _solver_fallback_failure_type(row)
            if fallback_failure is not None:
                return RootSimulationResult(
                    status="failed",
                    metadata={
                        "process_audit": audit,
                        "failure_type": fallback_failure,
                        "fjsp_fallback_used": row[
                            "fjsp_fallback_used"
                        ],
                        "mapf_fallback_count": row[
                            "mapf_fallback_count"
                        ],
                    },
                )
            return RootSimulationResult.completed(
                float(row["rollout_value"]),
                metadata={
                    "process_audit": audit,
                    "done": bool(row["done"]),
                    "physical_outcome_hash": row[
                        "physical_outcome_hash"
                    ],
                    "fjsp_fallback_used": row[
                        "fjsp_fallback_used"
                    ],
                    "mapf_fallback_count": row[
                        "mapf_fallback_count"
                    ],
                    "rollout_horizon": row["rollout_horizon"],
                    "leaf_lower_bound": row.get(
                        "leaf_lower_bound"
                    ),
                },
            )


def _warm_profile_worker(connection, request: dict) -> None:
    try:
        env = _make_env(
            request["fjsp_path"],
            request["mapf_spec"],
            request["solver_seed"],
            request["num_agv"],
            request["max_steps"],
            obs_type="MAPF",
            processing_time_preset=request[
                "processing_time_preset"
            ],
        )
        coordinator = _make_coordinator(
            request["baseline_profile"],
            request["solver_seed"],
        )
        _set_route_session_prefix(
            coordinator,
            request["session_prefix"],
        )
        env.reset(seed=request["solver_seed"])
        connection.send({"status": "ready"})
    except Exception as exc:
        connection.send(
            {
                "status": "startup_failed",
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            }
        )
        connection.close()
        return

    while True:
        try:
            command = connection.recv()
        except EOFError:
            break
        if command.get("type") == "stop":
            break
        try:
            if request["multi_event_config"] is None:
                row = _run_profile_branch(
                    env,
                    coordinator,
                    request["snapshot"],
                    request["target"],
                    severity=request["severity"],
                    profile_name=request["profile_name"],
                    profile_spec=request["profile_spec"],
                    solver_seed=request["solver_seed"],
                    exogenous_seed=int(command["planning_seed"]),
                    max_steps=request["max_steps"],
                    rollout_horizon=request["rollout_horizon"],
                )
            else:
                row = run_two_event_profile_sequence(
                    env,
                    coordinator,
                    request["snapshot"],
                    request["target"],
                    profile_sequence=command["action_sequence"],
                    profiles=request["profiles"],
                    default_continuation_profile=request[
                        "multi_event_config"
                    ]["default_continuation_profile"],
                    severity=request["severity"],
                    solver_seed=request["solver_seed"],
                    exogenous_seed=int(command["planning_seed"]),
                    max_steps=request["max_steps"],
                    followup_completed_operations=int(
                        request["multi_event_config"][
                            "followup_completed_operations"
                        ]
                    ),
                )
            row["fjsp_instance"] = request["family"]
            row["map"] = request["topology"]
            row["target"] = request["target"]
            connection.send({"status": "completed", "row": row})
        except Exception as exc:
            connection.send(
                {
                    "status": "failed",
                    "error": {
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "traceback": traceback.format_exc(),
                    },
                }
            )
    _close_route_session(coordinator)
    connection.close()


class WarmProfilePoolEvaluator:
    """Keep one killable, snapshot-restored worker per root action."""

    def __init__(
        self,
        *,
        profiles: dict[str, dict],
        baseline_profile: dict,
        snapshot: dict,
        target: dict,
        family: str,
        fjsp_path: str,
        topology: str,
        mapf_spec: str,
        solver_seed: int,
        severity: str,
        num_agv: int,
        max_steps: int,
        termination_grace_ms: int,
        processing_time_preset: str,
        rollout_horizon: dict | None,
        warmup_timeout_seconds: float,
        multi_event_config: dict | None = None,
    ):
        self.termination_grace_ms = int(termination_grace_ms)
        self.rows: list[dict] = []
        self.process_audits: list[dict] = []
        self.warmup_audits: list[dict] = []
        self.worker_shutdown_audits: list[dict] = []
        self._workers = {}
        methods = mp.get_all_start_methods()
        self._context = mp.get_context(
            "fork" if "fork" in methods else methods[0]
        )
        common = {
            "baseline_profile": baseline_profile,
            "snapshot": snapshot,
            "target": target,
            "family": family,
            "fjsp_path": fjsp_path,
            "topology": topology,
            "mapf_spec": mapf_spec,
            "solver_seed": int(solver_seed),
            "severity": severity,
            "num_agv": int(num_agv),
            "max_steps": int(max_steps),
            "processing_time_preset": processing_time_preset,
            "rollout_horizon": rollout_horizon,
            "profiles": profiles,
            "multi_event_config": multi_event_config,
        }
        warmup_started = time.monotonic_ns()
        for profile_name, profile_spec in profiles.items():
            session_prefix = f"root-{uuid4().hex}"
            service_urls = {
                baseline_profile["mapf"]["service_url"],
                *(
                    spec["mapf"]["service_url"]
                    for spec in profiles.values()
                ),
            }
            parent_connection, child_connection = (
                self._context.Pipe()
            )
            process = self._context.Process(
                target=_warm_profile_worker,
                args=(
                    child_connection,
                    {
                        **common,
                        "profile_name": profile_name,
                        "profile_spec": profile_spec,
                        "session_prefix": session_prefix,
                    },
                ),
                name=f"root-profile-{profile_name}",
                daemon=True,
            )
            process.start()
            child_connection.close()
            self._workers[profile_name] = {
                "connection": parent_connection,
                "process": process,
                "service_urls": service_urls,
                "request_service_urls": {
                    profile_spec["fjsp"]["service_url"],
                    profile_spec["mapf"]["service_url"],
                },
                "session_prefix": session_prefix,
            }

        warmup_deadline = (
            time.monotonic() + warmup_timeout_seconds
        )
        try:
            for profile_name, worker in self._workers.items():
                remaining = max(
                    0.0,
                    warmup_deadline - time.monotonic(),
                )
                connection = worker["connection"]
                process = worker["process"]
                ready = connection.poll(remaining)
                response = connection.recv() if ready else None
                audit = {
                    "profile": profile_name,
                    "pid": process.pid,
                    "status": (
                        response.get("status")
                        if response is not None
                        else "warmup_timeout"
                    ),
                }
                self.warmup_audits.append(audit)
                if (
                    response is None
                    or response.get("status") != "ready"
                ):
                    raise RuntimeError(
                        f"warm profile worker {profile_name!r} "
                        f"failed: {response}"
                    )
        except Exception:
            self.close()
            raise
        self.warmup_wall_time_seconds = (
            time.monotonic_ns() - warmup_started
        ) / 1_000_000_000.0

    def _stop_worker(self, profile_name: str) -> str | None:
        worker = self._workers[profile_name]
        process = worker["process"]
        if not process.is_alive():
            worker["last_remote_request_cleanup"] = (
                _cancel_remote_request_prefix(
                    worker["request_service_urls"],
                    worker["session_prefix"],
                )
            )
            worker["last_session_cleanup"] = (
                _delete_remote_session_prefix(
                    worker["service_urls"],
                    worker["session_prefix"],
                )
            )
            return None
        process.terminate()
        process.join(self.termination_grace_ms / 1000.0)
        if process.is_alive():
            process.kill()
            process.join()
            signal_name = "SIGKILL"
        else:
            signal_name = "SIGTERM"
        worker["last_remote_request_cleanup"] = (
            _cancel_remote_request_prefix(
                worker["request_service_urls"],
                worker["session_prefix"],
            )
        )
        worker["last_session_cleanup"] = (
            _delete_remote_session_prefix(
                worker["service_urls"],
                worker["session_prefix"],
            )
        )
        return signal_name

    def __call__(
        self,
        _decision_state: DecisionState,
        action,
        planning_seed: int,
        deadline: Deadline,
    ) -> RootSimulationResult:
        action_sequence = (
            (action,)
            if isinstance(action, DecisionAction)
            else tuple(action)
        )
        if not action_sequence:
            raise ValueError("profile sequence must not be empty")
        if not all(
            isinstance(item, DecisionAction)
            for item in action_sequence
        ):
            raise TypeError(
                "profile sequence must contain DecisionAction values"
            )
        action = action_sequence[0]
        action_ids = tuple(
            item.action_id for item in action_sequence
        )
        request_id = (
            f"root-warm-{planning_seed}-{'__'.join(action_ids)}"
        )
        worker = self._workers[action.action_id]
        connection = worker["connection"]
        process = worker["process"]
        started_at_ns = time.monotonic_ns()
        if not process.is_alive():
            return RootSimulationResult(
                status="failed",
                metadata={"failure_type": "warm_worker_not_alive"},
            )
        connection.send(
            {
                "type": "evaluate",
                "planning_seed": int(planning_seed),
                "action_sequence": list(action_ids),
            }
        )
        remaining_seconds = max(
            0.0,
            (
                deadline.hard_deadline_ns - time.monotonic_ns()
            )
            / 1_000_000_000.0,
        )
        ready = connection.poll(remaining_seconds)
        termination_signal = None
        response = None
        if ready:
            response = connection.recv()
        else:
            termination_signal = self._stop_worker(
                action.action_id
            )
        completed_at_ns = time.monotonic_ns()
        audit = {
            "schema_version": PROCESS_AUDIT_SCHEMA_VERSION,
            "execution_mode": "warm_profile_pool",
            "request_id": request_id,
            "profile": action.action_id,
            "action_sequence": list(action_ids),
            "planning_seed": int(planning_seed),
            "status": (
                "completed" if ready else "hard_deadline_exceeded"
            ),
            "started_at_monotonic_ns": started_at_ns,
            "soft_deadline_monotonic_ns": deadline.soft_deadline_ns,
            "hard_deadline_monotonic_ns": deadline.hard_deadline_ns,
            "completed_at_monotonic_ns": completed_at_ns,
            "elapsed_ms": (
                completed_at_ns - started_at_ns
            )
            / 1_000_000.0,
            "pid": process.pid,
            "stopped_by": (
                "worker_response" if ready else "hard_deadline"
            ),
            "termination_signal": termination_signal,
            "remote_request_cleanup": worker.get(
                "last_remote_request_cleanup"
            ),
            "session_cleanup": worker.get(
                "last_session_cleanup"
            ),
        }
        self.process_audits.append(audit)
        if not ready:
            return RootSimulationResult(
                status="hard_deadline",
                metadata={"process_audit": audit},
            )
        if response.get("status") != "completed":
            return RootSimulationResult(
                status="failed",
                metadata={
                    "process_audit": audit,
                    "worker_error": response.get("error"),
                },
            )
        row = response["row"]
        self.rows.append(row)
        if (
            (row.get("rollout_horizon") or {}).get("completed")
            is not True
        ):
            return RootSimulationResult(
                status="failed",
                metadata={
                    "process_audit": audit,
                    "failure_type": (
                        "physical_rollout_horizon_incomplete"
                    ),
                },
            )
        fallback_failure = _solver_fallback_failure_type(row)
        if fallback_failure is not None:
            return RootSimulationResult(
                status="failed",
                metadata={
                    "process_audit": audit,
                    "failure_type": fallback_failure,
                    "fjsp_fallback_used": row[
                        "fjsp_fallback_used"
                    ],
                    "mapf_fallback_count": row[
                        "mapf_fallback_count"
                    ],
                },
            )
        return RootSimulationResult.completed(
            float(row["rollout_value"]),
            metadata={
                "process_audit": audit,
                "done": bool(row["done"]),
                "physical_outcome_hash": row[
                    "physical_outcome_hash"
                ],
                "fjsp_fallback_used": row["fjsp_fallback_used"],
                "mapf_fallback_count": row[
                    "mapf_fallback_count"
                ],
                "rollout_horizon": row["rollout_horizon"],
                "leaf_lower_bound": row.get("leaf_lower_bound"),
                "requested_profile_sequence": row.get(
                    "requested_profile_sequence",
                    list(action_ids),
                ),
                "executed_profile_sequence": row.get(
                    "executed_profile_sequence",
                    list(action_ids),
                ),
            },
        )

    def evaluate_sequence(
        self,
        decision_state: DecisionState,
        actions: tuple[DecisionAction, ...],
        planning_seed: int,
        deadline: Deadline,
    ) -> RootSimulationResult:
        return self(
            decision_state,
            actions,
            planning_seed,
            deadline,
        )

    def evaluate_stratum(
        self,
        decision_state: DecisionState,
        actions: tuple[DecisionAction, ...],
        planning_seed: int,
        deadlines: tuple[Deadline, ...],
    ) -> tuple[RootSimulationResult, ...]:
        if len(actions) != len(deadlines):
            raise ValueError(
                "parallel stratum actions and deadlines must match"
            )
        with ThreadPoolExecutor(
            max_workers=len(actions),
            thread_name_prefix="root-profile",
        ) as executor:
            futures = [
                executor.submit(
                    self,
                    decision_state,
                    action,
                    planning_seed,
                    deadline,
                )
                for action, deadline in zip(actions, deadlines)
            ]
            return tuple(future.result() for future in futures)

    def evaluate_root_stratum(
        self,
        decision_state: DecisionState,
        actions: tuple[DecisionAction, ...],
        planning_seed: int,
        deadlines: tuple[Deadline, ...],
    ) -> tuple[RootSimulationResult, ...]:
        return self.evaluate_stratum(
            decision_state,
            actions,
            planning_seed,
            deadlines,
        )

    def close(self) -> None:
        for worker in self._workers.values():
            connection = worker["connection"]
            process = worker["process"]
            if process.is_alive():
                try:
                    connection.send({"type": "stop"})
                except (BrokenPipeError, EOFError, OSError):
                    pass
        for profile_name, worker in self._workers.items():
            process = worker["process"]
            process.join(self.termination_grace_ms / 1000.0)
            if process.is_alive():
                termination_signal = self._stop_worker(profile_name)
            else:
                termination_signal = None
                worker["last_remote_request_cleanup"] = (
                    _cancel_remote_request_prefix(
                        worker["request_service_urls"],
                        worker["session_prefix"],
                    )
                )
                worker["last_session_cleanup"] = (
                    _delete_remote_session_prefix(
                        worker["service_urls"],
                        worker["session_prefix"],
                    )
                )
            self.worker_shutdown_audits.append(
                {
                    "profile": profile_name,
                    "pid": process.pid,
                    "termination_signal": termination_signal,
                    "remote_request_cleanup": worker.get(
                        "last_remote_request_cleanup"
                    ),
                    "session_cleanup": worker.get(
                        "last_session_cleanup"
                    ),
                }
            )
            worker["connection"].close()


def _capture_snapshot(
    *,
    fjsp_path: str,
    mapf_spec: str,
    seed: int,
    baseline_profile: dict,
    num_agv: int,
    max_steps: int,
    due_factor: float,
    processing_time_preset: str,
) -> tuple[dict, dict, dict]:
    random.seed(seed)
    np.random.seed(seed)
    started = time.monotonic()
    clean_env = _make_env(
        fjsp_path,
        mapf_spec,
        seed,
        num_agv,
        max_steps,
        obs_type="MAPF",
        processing_time_preset=processing_time_preset,
    )
    clean_coordinator = _make_coordinator(baseline_profile, seed)
    try:
        clean = _run_clean_reference(
            clean_env,
            clean_coordinator,
            seed,
            max_steps,
        )
    finally:
        _close_route_session(clean_coordinator)
    if not clean["done"]:
        raise RuntimeError("root Monte Carlo clean reference failed")
    due_dates = reference_due_dates(
        clean["completion_times"],
        due_factor,
    )
    snapshot_env = _make_env(
        fjsp_path,
        mapf_spec,
        seed,
        num_agv,
        max_steps,
        obs_type="MAPF",
        processing_time_preset=processing_time_preset,
    )
    snapshot_coordinator = _make_coordinator(
        baseline_profile,
        seed,
    )
    try:
        snapshot, target = _capture_target_snapshot(
            snapshot_env,
            snapshot_coordinator,
            seed,
            max_steps,
            due_dates,
            clean["makespan"],
            set(clean["critical_path"]),
            snapshot_predicate=_safe_switch_snapshot,
        )
    finally:
        _close_route_session(snapshot_coordinator)
    if snapshot is None or target is None:
        raise RuntimeError(
            "no safe root Monte Carlo machine-breakdown snapshot"
        )
    target["safe_switch_loaded_transport_count"] = 0
    return (
        snapshot,
        target,
        {
            "wall_time_seconds": time.monotonic() - started,
            "clean_makespan": clean["makespan"],
            "clean_physical_outcome_hash": clean[
                "physical_outcome_hash"
            ],
        },
    )


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", default="j10")
    parser.add_argument("--fjsp-path", required=True)
    parser.add_argument("--topology", default="maze")
    parser.add_argument("--map-spec", required=True)
    parser.add_argument("--profile-config", type=Path, required=True)
    parser.add_argument(
        "--snapshot-artifact",
        type=Path,
        required=True,
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--planning-seed-base", type=int, required=True)
    parser.add_argument("--severity", default="high")
    parser.add_argument("--num-agv", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--due-factor", type=float, default=1.10)
    parser.add_argument(
        "--processing-time-preset",
        choices=(
            "no_variance",
            "mild_variance",
            "moderate_variance",
            "high_variance",
        ),
        default="moderate_variance",
    )
    parser.add_argument(
        "--rollout-horizon",
        choices=("terminal", "repair_plus_operations"),
        default="terminal",
    )
    parser.add_argument(
        "--milestone-operations",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--execution-mode",
        choices=("process_per_simulation", "warm_profile_pool"),
        default="process_per_simulation",
    )
    parser.add_argument(
        "--warmup-timeout-seconds",
        type=float,
        default=30.0,
    )
    parser.add_argument("--search-budget-ms", type=int, default=65000)
    parser.add_argument(
        "--per-simulation-cap-ms",
        type=int,
        default=10000,
    )
    parser.add_argument("--commit-reserve-ms", type=int, default=100)
    parser.add_argument(
        "--cancellation-grace-ms",
        type=int,
        default=100,
    )
    parser.add_argument("--simulation-limit", type=int, default=6)
    parser.add_argument("--termination-grace-ms", type=int, default=50)
    parser.add_argument(
        "--capture-fjsp-time-limit-seconds",
        type=float,
    )
    parser.add_argument(
        "--capture-fjsp-max-deterministic-time",
        type=float,
    )
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        _worker(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    args = _arguments()
    _require_locked_provenance()
    baseline_name, profiles = _load_profile_config(
        args.profile_config
    )
    capture_profile = _capture_baseline_profile(
        profiles[baseline_name],
        time_limit_seconds=(
            args.capture_fjsp_time_limit_seconds
        ),
        max_deterministic_time=(
            args.capture_fjsp_max_deterministic_time
        ),
    )
    health = _health_check(profiles)
    state_key = _snapshot_state_key(
        family=args.family,
        fjsp_path=args.fjsp_path,
        topology=args.topology,
        mapf_spec=args.map_spec,
        profile_config=args.profile_config,
        baseline_name=baseline_name,
        seed=args.seed,
        num_agv=args.num_agv,
        max_steps=args.max_steps,
        due_factor=args.due_factor,
        processing_time_preset=args.processing_time_preset,
        capture_fjsp_time_limit_seconds=(
            args.capture_fjsp_time_limit_seconds
        ),
        capture_fjsp_max_deterministic_time=(
            args.capture_fjsp_max_deterministic_time
        ),
    )
    try:
        snapshot, target, state_build = _load_or_capture_snapshot(
            args.snapshot_artifact,
            state_key=state_key,
            fjsp_path=args.fjsp_path,
            mapf_spec=args.map_spec,
            seed=args.seed,
            baseline_profile=capture_profile,
            num_agv=args.num_agv,
            max_steps=args.max_steps,
            due_factor=args.due_factor,
            processing_time_preset=args.processing_time_preset,
        )
    except RuntimeError as exc:
        if (
            not args.capture_only
            or str(exc)
            != "no safe root Monte Carlo machine-breakdown snapshot"
        ):
            raise
        capture_config = {
            "family": args.family,
            "fjsp_path": args.fjsp_path,
            "topology": args.topology,
            "map_spec": args.map_spec,
            "profile_config": str(args.profile_config),
            "snapshot_artifact": str(args.snapshot_artifact),
            "baseline_profile": baseline_name,
            "seed": args.seed,
            "num_agv": args.num_agv,
            "max_steps": args.max_steps,
            "due_factor": args.due_factor,
            "processing_time_preset": args.processing_time_preset,
            "capture_fjsp_time_limit_seconds": (
                args.capture_fjsp_time_limit_seconds
            ),
            "capture_fjsp_max_deterministic_time": (
                args.capture_fjsp_max_deterministic_time
            ),
            "capture_only": True,
        }
        result = {
            "schema_version": (
                "skycausal.root-snapshot-eligibility.v1"
            ),
            "config": capture_config,
            "health": health,
            "eligible": False,
            "reasons": ["no_safe_machine_breakdown_snapshot"],
            "state_key": state_key,
        }
        _atomic_write_json(args.output, result)
        map_path = Path(
            args.map_spec.split("@", 1)[1]
            if "@" in args.map_spec
            else args.map_spec
        )
        manifest_path = args.output.with_name(
            f"{args.output.stem}_manifest.json"
        )
        manifest = build_run_manifest(
            REPO_ROOT,
            capture_config,
            [
                Path(args.fjsp_path),
                map_path,
                args.profile_config,
            ],
            [args.output],
        )
        write_run_manifest(manifest_path, manifest)
        print(
            json.dumps(
                {
                    "eligible": False,
                    "reasons": result["reasons"],
                },
                sort_keys=True,
            )
        )
        print(f"WROTE {args.output}")
        print(f"WROTE {manifest_path}")
        return
    decision_state = DecisionState(
        event_type="machine_breakdown",
        features=target,
        context={
            "family": args.family,
            "topology": args.topology,
            "seed": args.seed,
            "state_seed": args.seed,
            "snapshot_hash": _snapshot_hash(snapshot),
            "snapshot_artifact_sha256": state_build[
                "snapshot_artifact"
            ]["sha256"],
        },
    )
    if args.capture_only:
        capture_config = {
            "family": args.family,
            "fjsp_path": args.fjsp_path,
            "topology": args.topology,
            "map_spec": args.map_spec,
            "profile_config": str(args.profile_config),
            "snapshot_artifact": str(args.snapshot_artifact),
            "baseline_profile": baseline_name,
            "seed": args.seed,
            "num_agv": args.num_agv,
            "max_steps": args.max_steps,
            "due_factor": args.due_factor,
            "processing_time_preset": args.processing_time_preset,
            "capture_fjsp_time_limit_seconds": (
                args.capture_fjsp_time_limit_seconds
            ),
            "capture_fjsp_max_deterministic_time": (
                args.capture_fjsp_max_deterministic_time
            ),
            "capture_only": True,
        }
        result = {
            "schema_version": (
                "skycausal.root-snapshot-eligibility.v1"
            ),
            "config": capture_config,
            "health": health,
            "eligible": True,
            "reasons": [],
            "state_build": state_build,
            "decision_state": decision_state.to_dict(),
        }
        _atomic_write_json(args.output, result)
        map_path = Path(
            args.map_spec.split("@", 1)[1]
            if "@" in args.map_spec
            else args.map_spec
        )
        manifest_path = args.output.with_name(
            f"{args.output.stem}_manifest.json"
        )
        manifest = build_run_manifest(
            REPO_ROOT,
            capture_config,
            [
                Path(args.fjsp_path),
                map_path,
                args.profile_config,
                args.snapshot_artifact,
            ],
            [args.output],
        )
        write_run_manifest(manifest_path, manifest)
        print(
            json.dumps(
                {
                    "eligible": True,
                    "snapshot_sha256": state_build[
                        "snapshot_artifact"
                    ]["sha256"],
                },
                sort_keys=True,
            )
        )
        print(f"WROTE {args.output}")
        print(f"WROTE {manifest_path}")
        return
    rollout_horizon = (
        None
        if args.rollout_horizon == "terminal"
        else {
            "type": "repair_plus_completed_operations",
            "completed_operations": args.milestone_operations,
        }
    )
    evaluator_arguments = {
        "profiles": profiles,
        "baseline_profile": profiles[baseline_name],
        "snapshot": snapshot,
        "target": target,
        "family": args.family,
        "fjsp_path": args.fjsp_path,
        "topology": args.topology,
        "mapf_spec": args.map_spec,
        "solver_seed": args.seed,
        "severity": args.severity,
        "num_agv": args.num_agv,
        "max_steps": args.max_steps,
        "termination_grace_ms": args.termination_grace_ms,
        "processing_time_preset": args.processing_time_preset,
        "rollout_horizon": rollout_horizon,
    }
    if args.execution_mode == "warm_profile_pool":
        evaluator = WarmProfilePoolEvaluator(
            **evaluator_arguments,
            warmup_timeout_seconds=args.warmup_timeout_seconds,
        )
    else:
        evaluator = JointProfileProcessEvaluator(
            **evaluator_arguments,
        )
    actions = tuple(
        DecisionAction(
            action_id=name,
            recovery_operator=(
                AFFECTED_JOB_PARTIAL_RESCHEDULING
            ),
            rank=index,
            metadata={
                "fjsp_algorithm": spec["fjsp"]["algorithm"],
                "mapf_algorithm": spec["mapf"]["algorithm"],
            },
        )
        for index, (name, spec) in enumerate(profiles.items())
    )
    budget = DecisionBudget(
        wall_time_ms=args.search_budget_ms,
        simulation_limit=args.simulation_limit,
        commit_reserve_ms=args.commit_reserve_ms,
        cancellation_grace_ms=args.cancellation_grace_ms,
        per_simulation_cap_ms=args.per_simulation_cap_ms,
    )
    backend = StratifiedRootMonteCarloBackend(
        evaluator,
        FixedDecisionBackend(baseline_name),
        planning_seed_base=args.planning_seed_base,
        default_per_simulation_cap_ms=(
            args.per_simulation_cap_ms
        ),
        clock_ns=time.monotonic_ns,
    )
    search_started = time.monotonic()
    try:
        decision = backend.decide(
            decision_state,
            actions,
            SolverPortfolio(),
            budget,
        )
        search_wall_time_seconds = (
            time.monotonic() - search_started
        )
    finally:
        close_evaluator = getattr(evaluator, "close", None)
        if close_evaluator is not None:
            close_evaluator()
    health_after = _health_check(profiles)
    evaluations = {
        item["action_id"]: item for item in decision.evaluations
    }
    root_coverage_complete = all(
        evaluations[action.action_id]["completed_simulations"] >= 1
        for action in actions
    )
    simulation_attempt_count = sum(
        len(evaluations[action.action_id]["simulation_attempts"])
        for action in actions
    )
    completed_process_count = sum(
        audit["status"] == "completed"
        for audit in evaluator.process_audits
    )
    session_cleanup_audits = (
        evaluator.worker_shutdown_audits
        if args.execution_mode == "warm_profile_pool"
        else evaluator.process_audits
    )
    session_cleanup_complete = all(
        cleanup.get("status") != "delete_failed"
        for audit in session_cleanup_audits
        for cleanup in (audit.get("session_cleanup") or [])
    )
    remote_request_cleanup_complete = all(
        _remote_request_cleanup_complete(
            audit.get("remote_request_cleanup") or []
        )
        for audit in session_cleanup_audits
    )
    checks = {
        "root_coverage_complete": root_coverage_complete,
        "partial_backup_count_zero": all(
            evaluations[action.action_id][
                "partial_backup_count"
            ]
            == 0
            for action in actions
        ),
        "all_process_deadlines_accounted": (
            len(evaluator.process_audits) == simulation_attempt_count
            and all(
                audit["status"]
                in {"completed", "hard_deadline_exceeded"}
                for audit in evaluator.process_audits
            )
        ),
        "all_branches_error_free": (
            len(evaluator.rows) == completed_process_count
            and all(
                row.get("error") is None
                for row in evaluator.rows
            )
        ),
        "all_physical_invariants_passed": (
            len(evaluator.rows) == completed_process_count
            and all(
                not row.get("failed_immediate_invariants")
                for row in evaluator.rows
            )
        ),
        "all_fjsp_deadlines_accounted": (
            len(evaluator.rows) == completed_process_count
            and all(
                _fjsp_deadline_accounted(row)
                for row in evaluator.rows
            )
        ),
        "all_mapf_deadlines_accounted": (
            len(evaluator.rows) == completed_process_count
            and all(
                _mapf_deadline_accounted(row)
                for row in evaluator.rows
            )
        ),
        "all_rollout_horizons_completed": (
            len(evaluator.rows) == completed_process_count
            and all(
                (row.get("rollout_horizon") or {}).get(
                    "completed"
                )
                is True
                for row in evaluator.rows
            )
        ),
        "selected_lowest_mean_cost": (
            root_coverage_complete
            and (
                decision.selected_action.action_id
                == min(
                    actions,
                    key=lambda action: (
                        evaluations[action.action_id]["mean_cost"],
                        action.rank,
                        action.action_id,
                    ),
                ).action_id
            )
        ),
        "search_within_wall_budget": (
            search_wall_time_seconds * 1000
            <= args.search_budget_ms
        ),
        "worker_pool_warmup_complete": (
            args.execution_mode != "warm_profile_pool"
            or (
                len(evaluator.warmup_audits) == len(actions)
                and all(
                    audit["status"] == "ready"
                    for audit in evaluator.warmup_audits
                )
            )
        ),
        "worker_session_cleanup_complete": (
            len(session_cleanup_audits) > 0
            and session_cleanup_complete
        ),
        "worker_remote_request_cleanup_complete": (
            len(session_cleanup_audits) > 0
            and remote_request_cleanup_complete
        ),
        "all_services_quiescent": all(
            payload.get("active_request_count", 0) == 0
            for component in health_after.values()
            for payload in component.values()
        ),
        "all_mapf_sessions_released": all(
            payload.get("session_count", 0) == 0
            for payload in health_after["mapf"].values()
        ),
    }
    config = {
        "family": args.family,
        "fjsp_path": args.fjsp_path,
        "topology": args.topology,
        "map_spec": args.map_spec,
        "profile_config": str(args.profile_config),
        "snapshot_artifact": str(args.snapshot_artifact),
        "baseline_profile": baseline_name,
        "profiles": profiles,
        "seed": args.seed,
        "planning_seed_base": args.planning_seed_base,
        "severity": args.severity,
        "num_agv": args.num_agv,
        "max_steps": args.max_steps,
        "due_factor": args.due_factor,
        "processing_time_preset": args.processing_time_preset,
        "rollout_horizon": {
            "type": args.rollout_horizon,
            "milestone_operations": (
                args.milestone_operations
                if args.rollout_horizon
                == "repair_plus_operations"
                else None
            ),
        },
        "execution_mode": args.execution_mode,
        "warmup_timeout_seconds": args.warmup_timeout_seconds,
        "mapf_image_digest_override": None,
        "budget": budget.to_dict(),
        "termination_grace_ms": args.termination_grace_ms,
    }
    result = {
        "schema_version": RUN_SCHEMA_VERSION,
        "config": config,
        "health": health,
        "health_after": health_after,
        "state_build": state_build,
        "decision_state": decision_state.to_dict(),
        "decision": decision.to_dict(),
        "search_wall_time_seconds": search_wall_time_seconds,
        "worker_warmup_wall_time_seconds": getattr(
            evaluator,
            "warmup_wall_time_seconds",
            0.0,
        ),
        "worker_warmup_audits": getattr(
            evaluator,
            "warmup_audits",
            [],
        ),
        "worker_shutdown_audits": getattr(
            evaluator,
            "worker_shutdown_audits",
            [],
        ),
        "process_audits": evaluator.process_audits,
        "simulation_rows": evaluator.rows,
        "gate_checks": checks,
        "gate_passed": all(checks.values()),
    }
    _atomic_write_json(args.output, result)
    map_path = Path(
        args.map_spec.split("@", 1)[1]
        if "@" in args.map_spec
        else args.map_spec
    )
    manifest_path = args.output.with_name(
        f"{args.output.stem}_manifest.json"
    )
    manifest = build_run_manifest(
        REPO_ROOT,
        config,
        [
            Path(args.fjsp_path),
            map_path,
            args.profile_config,
            args.snapshot_artifact,
        ],
        [args.output],
    )
    write_run_manifest(manifest_path, manifest)
    print(
        json.dumps(
            {
                "gate_passed": result["gate_passed"],
                "paired_round_count": decision.evaluations[0][
                    "paired_round_count"
                ],
                "search_wall_time_seconds": (
                    search_wall_time_seconds
                ),
                "selected_action": (
                    decision.selected_action.action_id
                ),
                "costs": {
                    item["action_id"]: item["mean_cost"]
                    for item in decision.evaluations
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
