"""Stateless HTTP gateway for replayable online FJSP plan artifacts."""

from __future__ import annotations

import math
from copy import deepcopy
from threading import Event, Lock, Thread
from time import time_ns
from uuid import uuid4

import requests

from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
    operation_key,
    payload_sha256,
)

FJSP_WARM_START_SCHEMA_VERSION = (
    "skyengine.fjsp-schedule-warm-start.v1"
)
PORTABLE_INCUMBENT_SCHEMA_VERSION = (
    "skycausal.portable-incumbent-bundle.v1"
)


class OnlineFJSPGatewayError(RuntimeError):
    def __init__(self, failure_type: str, message: str):
        super().__init__(message)
        self.failure_type = failure_type


def _machine_source_for_first_operation(
    job: dict,
    selected: list[dict],
) -> list[int] | None:
    first_op_id = int(selected[0]["op_id"])
    if first_op_id == 0:
        return [-1, 0]
    predecessors = [
        operation
        for operation in job["operations"]
        if int(operation["op_id"]) < first_op_id
    ]
    if not predecessors:
        return None
    previous = max(predecessors, key=lambda item: int(item["op_id"]))
    machine_id = previous.get("assigned_machine")
    if machine_id is None:
        return None
    return [int(machine_id), 0]


def encode_cp_sat_request(
    problem: ResidualFJSPProblem,
    config: dict,
    warm_start_bundle: dict | None = None,
) -> tuple[dict, dict]:
    """Convert a residual problem to the CP-SAT service's compact schema."""
    reschedulable = set(problem.reschedulable_operations)
    jobs = {}
    job_release_times = []
    operation_mapping = {}
    first_sources = {}
    unresolved = []

    machine_available_relative = {
        int(machine["machine_id"]): max(
            0,
            int(
                math.ceil(
                    float(machine["available_at"])
                    - float(problem.current_time)
                )
            ),
        )
        for machine in problem.machines
    }
    machine_by_current_operation = {
        machine["current_operation"]: machine
        for machine in problem.machines
        if machine.get("current_operation") is not None
    }

    for job in problem.jobs:
        selected = [
            operation
            for operation in job["operations"]
            if operation["operation"] in reschedulable
        ]
        if not selected:
            continue
        selected.sort(key=lambda item: int(item["op_id"]))
        remote_job_id = len(jobs)
        encoded_operations = []
        for remote_op_id, operation in enumerate(selected):
            alternatives = [
                [
                    max(
                        1,
                        int(math.ceil(item["processing_time"])),
                    ),
                    int(item["machine_id"]),
                ]
                for item in operation["alternatives"]
            ]
            if not alternatives:
                raise OnlineFJSPGatewayError(
                    "invalid_problem",
                    f"{operation['operation']} has no machine alternatives",
                )
            encoded_operations.append(alternatives)
            operation_mapping[f"{remote_job_id}:{remote_op_id}"] = {
                "job_id": int(job["job_id"]),
                "op_id": int(operation["op_id"]),
            }
        jobs[remote_job_id] = encoded_operations

        relative_release = max(
            0,
            int(
                math.ceil(
                    float(job.get("release", 0.0))
                    - float(problem.current_time)
                )
            ),
        )
        first_predecessor = selected[0].get("predecessor")
        if first_predecessor is not None:
            predecessor = next(
                (
                    operation
                    for operation in job["operations"]
                    if operation["operation"] == first_predecessor
                ),
                None,
            )
            if predecessor is not None and predecessor["status"] in {
                "PROCESSING",
                "SUSPENDED",
            }:
                machine = machine_by_current_operation.get(first_predecessor)
                if machine is not None:
                    relative_release = max(
                        relative_release,
                        machine_available_relative[
                            int(machine["machine_id"])
                        ],
                    )
            elif (
                predecessor is not None
                and predecessor["commitment"] in {
                    "machine_queue",
                    "transport",
                }
            ):
                unresolved.append(first_predecessor)
        job_release_times.append(relative_release)
        source = _machine_source_for_first_operation(job, selected)
        if source is None:
            unresolved.append(selected[0]["operation"])
        else:
            first_sources[str(remote_job_id)] = source

    machines = {
        int(machine["machine_id"]): {
            "loc": list(machine["location"]),
            "current_op": None,
        }
        for machine in problem.machines
    }
    payload = {
        "obs": {
            "jobs": jobs,
            "machines": machines,
            "job_release_times": job_release_times,
            "machine_available_times": machine_available_relative,
        },
        "config": deepcopy(config),
    }
    if warm_start_bundle is not None:
        payload["warm_start"] = _encode_warm_start(
            problem,
            operation_mapping,
            warm_start_bundle,
        )
    adapter = {
        "operation_mapping": operation_mapping,
        "first_sources": first_sources,
        "job_release_times": list(job_release_times),
        "unresolved_commitments": sorted(set(unresolved)),
        "expected_operation_count": len(operation_mapping),
    }
    return payload, adapter


def _encode_warm_start(
    problem: ResidualFJSPProblem,
    operation_mapping: dict,
    bundle: dict,
) -> dict:
    if not isinstance(bundle, dict):
        raise OnlineFJSPGatewayError(
            "invalid_warm_start",
            "warm-start bundle must be a mapping",
        )
    if bundle.get("schema_version") != (
        PORTABLE_INCUMBENT_SCHEMA_VERSION
    ):
        raise OnlineFJSPGatewayError(
            "invalid_warm_start",
            "unsupported portable incumbent schema",
        )
    bundle_hash = str(bundle.get("bundle_hash", "")).strip()
    unsigned_bundle = {
        key: value
        for key, value in bundle.items()
        if key != "bundle_hash"
    }
    if not bundle_hash or payload_sha256(unsigned_bundle) != bundle_hash:
        raise OnlineFJSPGatewayError(
            "invalid_warm_start",
            "portable incumbent bundle hash mismatch",
        )
    if bundle.get("domain") != "fjsp":
        raise OnlineFJSPGatewayError(
            "invalid_warm_start",
            "warm-start bundle domain must be fjsp",
        )
    if bundle.get("problem_hash") != problem.input_hash:
        raise OnlineFJSPGatewayError(
            "invalid_warm_start",
            "warm-start bundle problem hash mismatch",
        )
    if bundle.get("feasibility_status") != "certified":
        raise OnlineFJSPGatewayError(
            "invalid_warm_start",
            "warm-start bundle must be certified",
        )
    payload = bundle.get("payload")
    if not isinstance(payload, dict):
        raise OnlineFJSPGatewayError(
            "invalid_warm_start",
            "warm-start bundle payload must be a mapping",
        )
    schedule = payload.get("schedule")
    if not isinstance(schedule, list):
        raise OnlineFJSPGatewayError(
            "invalid_warm_start",
            "warm-start payload.schedule must be a list",
        )

    reverse_mapping = {
        operation_key(
            original["job_id"],
            original["op_id"],
        ): remote_key
        for remote_key, original in operation_mapping.items()
    }
    expected = set(reverse_mapping)
    all_operations = {
        operation["operation"]
        for job in problem.jobs
        for operation in job["operations"]
    }
    remote_actions = []
    seen = set()
    for action in schedule:
        if not isinstance(action, dict):
            raise OnlineFJSPGatewayError(
                "invalid_warm_start",
                "warm-start schedule action must be a mapping",
            )
        try:
            original_key = operation_key(
                action["job_id"],
                action["op_id"],
            )
            machine_id = int(action["machine_id"])
            absolute_start = float(action["start_time"])
        except (KeyError, TypeError, ValueError) as exc:
            raise OnlineFJSPGatewayError(
                "invalid_warm_start",
                "warm-start action requires job_id, op_id, "
                "machine_id and start_time",
            ) from exc
        if original_key not in reverse_mapping:
            if original_key in all_operations:
                continue
            raise OnlineFJSPGatewayError(
                "invalid_warm_start",
                f"warm-start contains unknown operation {original_key}",
            )
        if original_key in seen:
            raise OnlineFJSPGatewayError(
                "invalid_warm_start",
                f"warm-start contains duplicate operation {original_key}",
            )
        relative_start = absolute_start - float(problem.current_time)
        rounded_start = round(relative_start)
        if relative_start < -1e-6 or abs(
            relative_start - rounded_start
        ) > 1e-6:
            raise OnlineFJSPGatewayError(
                "invalid_warm_start",
                f"warm-start start_time for {original_key} is not "
                "a non-negative integral residual time",
            )
        remote_job_id, remote_op_id = (
            int(value)
            for value in reverse_mapping[original_key].split(":", 1)
        )
        remote_actions.append(
            {
                "job_id": remote_job_id,
                "op_id": remote_op_id,
                "machine_id": machine_id,
                "start_time": int(rounded_start),
            }
        )
        seen.add(original_key)
    missing = sorted(expected - seen)
    if missing:
        raise OnlineFJSPGatewayError(
            "invalid_warm_start",
            "warm-start does not cover all residual operations: "
            + ", ".join(missing),
        )
    return {
        "schema_version": FJSP_WARM_START_SCHEMA_VERSION,
        "source_bundle_hash": bundle_hash,
        "source_incumbent_id": bundle.get("incumbent_id"),
        "require_complete": True,
        "machine_actions": sorted(
            remote_actions,
            key=lambda item: (item["job_id"], item["op_id"]),
        ),
    }


def _remap_cp_sat_response(
    problem: ResidualFJSPProblem,
    response: dict,
    adapter: dict,
) -> dict:
    mapping = adapter["operation_mapping"]
    machine_actions = []
    for action in response.get("machine_actions", []):
        remote_key = operation_key(action["job_id"], action["op_id"])
        if remote_key not in mapping:
            raise OnlineFJSPGatewayError(
                "invalid_response",
                f"unknown remote operation {remote_key}",
            )
        original = mapping[remote_key]
        machine_actions.append(
            {
                "machine_id": int(action["machine_id"]),
                "job_id": original["job_id"],
                "op_id": original["op_id"],
                "start_time": float(problem.current_time)
                + float(action["start_time"]),
                "expected_end": float(problem.current_time)
                + float(action["expected_end"]),
            }
        )

    if len(machine_actions) != adapter["expected_operation_count"]:
        raise OnlineFJSPGatewayError(
            "invalid_response",
            "CP-SAT response does not cover every reschedulable operation",
        )

    transfers = []
    for transfer in response.get("transfer_requests", []):
        remote_job_id = int(transfer["job_id"])
        remote_op_id = int(transfer["op_id"])
        remote_key = operation_key(remote_job_id, remote_op_id)
        if remote_key not in mapping:
            raise OnlineFJSPGatewayError(
                "invalid_response",
                f"unknown remote transfer {remote_key}",
            )
        original = mapping[remote_key]
        source = transfer.get("source")
        if remote_op_id == 0:
            source = adapter["first_sources"].get(
                str(remote_job_id),
                source,
            )
        relative_ready = float(transfer["ready_time"])
        if remote_op_id == 0:
            relative_ready = max(
                relative_ready,
                float(adapter["job_release_times"][remote_job_id]),
            )
        transfers.append(
            {
                "task_id": len(transfers),
                "job_id": original["job_id"],
                "op_id": original["op_id"],
                "source": list(source) if source is not None else None,
                "destination": list(transfer["destination"]),
                "candidate_machines": [
                    int(machine_id)
                    for machine_id in transfer.get(
                        "candidate_machines",
                        [],
                    )
                ],
                "ready_time": float(problem.current_time) + relative_ready,
            }
        )

    return {
        "machine_actions": sorted(
            machine_actions,
            key=lambda item: (
                item["start_time"],
                item["job_id"],
                item["op_id"],
            ),
        ),
        "transfer_requests": sorted(
            transfers,
            key=lambda item: (
                item["ready_time"],
                item["job_id"],
                item["op_id"],
            ),
        ),
        "stats": deepcopy(response.get("stats", {})),
        "execution_ready": not adapter["unresolved_commitments"],
        "unresolved_commitments": list(
            adapter["unresolved_commitments"]
        ),
    }


class OnlineFJSPGateway:
    """Call a stateless full-plan endpoint and cache exact replay artifacts."""

    STATE_SCHEMA_VERSION = "skycausal.online-fjsp-gateway-state.v1"

    def __init__(
        self,
        service_url: str,
        config: dict | None = None,
        timeout: float = 600.0,
        budget_ms: int | None = None,
        cancellation_grace_ms: int = 50,
        cancel_ack_timeout_ms: int = 250,
        session=None,
        request_id_prefix: str | None = None,
    ):
        self.service_url = service_url.rstrip("/")
        self.config = {
            "time_limit": 30,
            "num_workers": 1,
            "seed": 42,
            **(config or {}),
        }
        self.timeout = float(timeout)
        inferred_budget_ms = (
            self.config.get("time_limit_ms")
            if self.config.get("time_limit_ms") is not None
            else float(self.config.get("time_limit", self.timeout)) * 1000
        )
        self.budget_ms = int(
            inferred_budget_ms if budget_ms is None else budget_ms
        )
        self.cancellation_grace_ms = int(cancellation_grace_ms)
        self.cancel_ack_timeout_ms = int(cancel_ack_timeout_ms)
        if self.budget_ms <= 0:
            raise ValueError("FJSP budget_ms must be positive")
        if self.cancellation_grace_ms < 0:
            raise ValueError(
                "FJSP cancellation_grace_ms must be non-negative"
            )
        if self.cancel_ack_timeout_ms <= 0:
            raise ValueError(
                "FJSP cancel_ack_timeout_ms must be positive"
            )
        self._session = session or requests.Session()
        self._request_id_prefix = None
        self._branch_session_id = None
        self._request_serial = 0
        if request_id_prefix is not None:
            self.set_request_id_prefix(request_id_prefix)
        self._artifact_cache = {}
        self.request_count = 0
        self.cache_hit_count = 0
        self.failure_events = []
        self.request_audits = []
        self._active_request_ids = set()
        self._unresolved_request_ids = set()
        self._active_request_lock = Lock()
        self._async_handles = {}
        self._async_handle_lock = Lock()
        self.progress_audits = []
        self.stop_audits = []

    def set_request_id_prefix(self, prefix: str) -> None:
        normalized = str(prefix).strip()
        if not normalized:
            raise ValueError("request ID prefix must not be empty")
        self._request_id_prefix = normalized
        self._branch_session_id = normalized

    def _new_request_id(self) -> str:
        if self._request_id_prefix is None:
            return f"fjsp-{uuid4().hex}"
        request_id = (
            f"{self._request_id_prefix}-fjsp-"
            f"{self._request_serial:06d}"
        )
        self._request_serial += 1
        return request_id

    def cancel_request(
        self,
        request_id: str,
        reason: str = "client_cancel",
    ) -> dict:
        if reason not in {"client_cancel", "client_timeout"}:
            raise ValueError("unsupported FJSP cancel reason")
        try:
            response = self._session.post(
                f"{self.service_url}/cancel/{request_id}",
                json={"reason": reason},
                timeout=(
                    min(max(self.timeout, 0.001), 1.0),
                    self.cancel_ack_timeout_ms / 1000.0,
                ),
            )
            if not response.ok:
                return {
                    "status": "cancel_failed",
                    "http_status": response.status_code,
                }
            result = response.json()
            with self._async_handle_lock:
                async_handle = self._async_handles.get(request_id)
            async_still_running = (
                async_handle is not None
                and not async_handle["done"].is_set()
            )
            if (
                result.get("status") == "not_active"
                and async_still_running
            ):
                return {
                    **result,
                    "status": "not_active_yet",
                }
            if result.get("status") in {"cancelled", "not_active"}:
                with self._active_request_lock:
                    self._active_request_ids.discard(request_id)
                    self._unresolved_request_ids.discard(request_id)
            return result
        except Exception as exc:
            return {
                "status": "cancel_failed",
                "exception": f"{type(exc).__name__}: {exc}",
            }

    def request_stop(
        self,
        request_id: str,
        reason: str = "controller_stop",
    ) -> dict:
        if reason not in {
            "solver_switch",
            "budget_reallocation",
            "controller_stop",
        }:
            raise ValueError("unsupported FJSP cooperative stop reason")
        started_ns = time_ns()
        try:
            response = self._session.post(
                f"{self.service_url}/stop/{request_id}",
                json={"reason": reason},
                timeout=(
                    min(max(self.timeout, 0.001), 1.0),
                    self.cancel_ack_timeout_ms / 1000.0,
                ),
            )
            if not response.ok:
                result = {
                    "status": "stop_failed",
                    "http_status": response.status_code,
                }
            else:
                result = response.json()
                with self._async_handle_lock:
                    async_handle = self._async_handles.get(request_id)
                if (
                    result.get("status") == "not_active"
                    and async_handle is not None
                    and not async_handle["done"].is_set()
                ):
                    result = {
                        **result,
                        "status": "not_active_yet",
                    }
        except Exception as exc:
            result = {
                "status": "stop_failed",
                "exception": f"{type(exc).__name__}: {exc}",
            }
        self.stop_audits.append(
            {
                "request_id": request_id,
                "reason": reason,
                "requested_at_unix_ns": started_ns,
                "elapsed_ms": (time_ns() - started_ns) / 1_000_000.0,
                "result": deepcopy(result),
            }
        )
        return result

    def active_request_ids(self) -> tuple[str, ...]:
        with self._active_request_lock:
            return tuple(
                sorted(
                    self._active_request_ids
                    | self._unresolved_request_ids
                )
            )

    def unresolved_request_ids(self) -> tuple[str, ...]:
        with self._active_request_lock:
            return tuple(sorted(self._unresolved_request_ids))

    def cancel_active_requests(
        self,
        reason: str = "client_cancel",
    ) -> list[dict]:
        return [
            {
                "request_id": request_id,
                "result": self.cancel_request(request_id, reason),
            }
            for request_id in self.active_request_ids()
        ]

    def _post_solve(
        self,
        payload: dict,
        *,
        request_id: str | None = None,
    ) -> tuple[dict, dict]:
        request_id = request_id or self._new_request_id()
        hard_deadline_unix_ns = (
            time_ns() + self.budget_ms * 1_000_000
        )
        request_payload = deepcopy(payload)
        request_payload.update(
            {
                "request_id": request_id,
                "session_id": self._branch_session_id,
                "solver_budget_ms": self.budget_ms,
                "hard_deadline_unix_ns": hard_deadline_unix_ns,
            }
        )
        connect_timeout_seconds = max(
            0.001,
            min(self.timeout, 1.0, self.budget_ms / 1000.0),
        )
        read_timeout_seconds = (
            self.budget_ms
            + self.cancellation_grace_ms
            + self.cancel_ack_timeout_ms
        ) / 1000.0
        control = {
            "request_id": request_id,
            "session_id": self._branch_session_id,
            "solver_budget_ms": self.budget_ms,
            "hard_deadline_unix_ns": hard_deadline_unix_ns,
            "connect_timeout_seconds": connect_timeout_seconds,
            "read_timeout_seconds": read_timeout_seconds,
        }
        with self._active_request_lock:
            self._active_request_ids.add(request_id)
        try:
            response = self._session.post(
                f"{self.service_url}/solve",
                json=request_payload,
                timeout=(
                    connect_timeout_seconds,
                    read_timeout_seconds,
                ),
            )
        except requests.Timeout as exc:
            control["cancel"] = self.cancel_request(
                request_id,
                "client_timeout",
            )
            if control["cancel"].get("status") not in {
                "cancelled",
                "not_active",
            }:
                with self._active_request_lock:
                    self._unresolved_request_ids.add(request_id)
            self.request_audits.append(deepcopy(control))
            raise OnlineFJSPGatewayError(
                "transport_timeout",
                f"FJSP /solve timed out for request {request_id}",
            ) from exc
        except requests.RequestException as exc:
            with self._active_request_lock:
                self._unresolved_request_ids.add(request_id)
            control["request_error"] = (
                f"{type(exc).__name__}: {exc}"
            )
            self.request_audits.append(deepcopy(control))
            raise OnlineFJSPGatewayError(
                "request_error",
                str(exc),
            ) from exc
        finally:
            with self._active_request_lock:
                self._active_request_ids.discard(request_id)
        if not response.ok:
            try:
                detail = response.json()
            except ValueError:
                detail = response.text
            if isinstance(detail, dict):
                control["deadline_audit"] = detail.get(
                    "deadline_audit"
                )
            self.request_audits.append(deepcopy(control))
            raise OnlineFJSPGatewayError(
                (
                    detail.get("failure_type", "http_error")
                    if isinstance(detail, dict)
                    else "http_error"
                ),
                f"FJSP /solve returned HTTP {response.status_code}: {detail}",
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise OnlineFJSPGatewayError(
                "output_parse_error",
                "FJSP /solve did not return JSON",
            ) from exc
        if data.get("status") != "solved":
            raise OnlineFJSPGatewayError(
                "no_solution",
                str(data.get("message") or data),
            )
        control["deadline_audit"] = data.get("deadline_audit")
        self.request_audits.append(deepcopy(control))
        return data, control

    def _prepare_request(
        self,
        problem: ResidualFJSPProblem,
        warm_start_bundle: dict | None,
    ) -> tuple[dict, dict, str]:
        payload, adapter = encode_cp_sat_request(
            problem,
            self.config,
            warm_start_bundle=warm_start_bundle,
        )
        cache_key = payload_sha256(
            {
                "service_url": self.service_url,
                "problem_hash": problem.input_hash,
                "payload": payload,
                "adapter": adapter,
                "budget_ms": self.budget_ms,
            }
        )
        return payload, adapter, cache_key

    def _finalize_response(
        self,
        *,
        problem: ResidualFJSPProblem,
        payload: dict,
        adapter: dict,
        cache_key: str,
        response: dict,
        request_control: dict,
    ) -> dict:
        artifact = _remap_cp_sat_response(
            problem,
            response,
            adapter,
        )
        artifact["gateway_record"] = {
            "cache_key": cache_key,
            "request_hash": payload_sha256(payload),
            "response_hash": payload_sha256(response),
            "service_url": self.service_url,
            "config": deepcopy(self.config),
            "budget_ms": self.budget_ms,
            "request_control": deepcopy(request_control),
        }
        self._artifact_cache[cache_key] = deepcopy(artifact)
        return artifact

    @staticmethod
    def _empty_artifact(cache_key: str) -> dict:
        artifact = {
            "machine_actions": [],
            "transfer_requests": [],
            "stats": {"makespan": 0, "status": "EMPTY"},
            "execution_ready": True,
            "unresolved_commitments": [],
        }
        artifact["gateway_record"] = {
            "cache_key": cache_key,
            "request_hash": None,
            "response_hash": payload_sha256(artifact),
            "service_url": None,
            "config": {},
            "budget_ms": 0,
            "request_control": None,
        }
        return artifact

    def begin_solve(
        self,
        problem: ResidualFJSPProblem,
        warm_start_bundle: dict | None = None,
    ) -> str:
        payload, adapter, cache_key = self._prepare_request(
            problem,
            warm_start_bundle,
        )
        request_id = self._new_request_id()
        handle = {
            "request_id": request_id,
            "done": Event(),
            "lock": Lock(),
            "artifact": None,
            "error": None,
            "cache_hit": False,
        }
        with self._async_handle_lock:
            self._async_handles[request_id] = handle

        if cache_key in self._artifact_cache:
            self.cache_hit_count += 1
            handle["artifact"] = deepcopy(
                self._artifact_cache[cache_key]
            )
            handle["cache_hit"] = True
            handle["done"].set()
            return request_id

        if not adapter["operation_mapping"]:
            artifact = self._empty_artifact(cache_key)
            artifact["gateway_record"].update(
                {
                    "request_hash": payload_sha256(payload),
                    "service_url": self.service_url,
                    "config": deepcopy(self.config),
                    "budget_ms": self.budget_ms,
                }
            )
            self._artifact_cache[cache_key] = deepcopy(artifact)
            handle["artifact"] = artifact
            handle["done"].set()
            return request_id

        self.request_count += 1
        with self._active_request_lock:
            self._active_request_ids.add(request_id)

        def execute() -> None:
            try:
                response, request_control = self._post_solve(
                    payload,
                    request_id=request_id,
                )
                artifact = self._finalize_response(
                    problem=problem,
                    payload=payload,
                    adapter=adapter,
                    cache_key=cache_key,
                    response=response,
                    request_control=request_control,
                )
                with handle["lock"]:
                    handle["artifact"] = artifact
            except OnlineFJSPGatewayError as exc:
                self.failure_events.append(
                    {
                        "failure_type": exc.failure_type,
                        "message": str(exc),
                        "problem_hash": problem.input_hash,
                    }
                )
                with handle["lock"]:
                    handle["error"] = exc
            except Exception as exc:
                error = OnlineFJSPGatewayError(
                    "async_worker_error",
                    f"{type(exc).__name__}: {exc}",
                )
                self.failure_events.append(
                    {
                        "failure_type": error.failure_type,
                        "message": str(error),
                        "problem_hash": problem.input_hash,
                    }
                )
                with handle["lock"]:
                    handle["error"] = error
            finally:
                with self._active_request_lock:
                    self._active_request_ids.discard(request_id)
                handle["done"].set()

        Thread(
            target=execute,
            name=f"fjsp-async-{request_id}",
            daemon=True,
        ).start()
        return request_id

    def observe_request(self, request_id: str) -> dict:
        with self._async_handle_lock:
            handle = self._async_handles.get(str(request_id))
        if handle is None:
            raise ValueError(f"unknown async request {request_id!r}")
        if handle["done"].is_set():
            with handle["lock"]:
                error = handle["error"]
                artifact = handle["artifact"]
            if error is not None:
                return {
                    "status": "failed",
                    "request_id": request_id,
                    "failure_type": error.failure_type,
                    "error": str(error),
                }
            return {
                "status": "completed",
                "request_id": request_id,
                "cache_hit": bool(handle["cache_hit"]),
                "artifact": deepcopy(artifact),
            }

        started_ns = time_ns()
        try:
            response = self._session.get(
                f"{self.service_url}/progress/{request_id}",
                timeout=(
                    min(max(self.timeout, 0.001), 1.0),
                    min(max(self.timeout, 0.001), 0.25),
                ),
            )
            if not response.ok:
                progress = {
                    "status": "progress_http_error",
                    "http_status": response.status_code,
                }
            else:
                progress = response.json()
                progress_request_id = progress.get("request_id")
                if (
                    progress_request_id is not None
                    and str(progress_request_id) != str(request_id)
                ):
                    progress = {
                        "status": "progress_invalid",
                        "error": "progress request_id mismatch",
                    }
        except Exception as exc:
            progress = {
                "status": "progress_unavailable",
                "error": f"{type(exc).__name__}: {exc}",
            }
        audit = {
            "request_id": request_id,
            "observed_at_unix_ns": started_ns,
            "elapsed_ms": (time_ns() - started_ns) / 1_000_000.0,
            "progress_status": progress.get("status"),
            "event_count": progress.get("event_count"),
        }
        self.progress_audits.append(audit)
        return {
            "status": "running",
            "request_id": request_id,
            "progress": progress,
        }

    def await_request(
        self,
        request_id: str,
        timeout_ms: int | None = None,
    ) -> dict | None:
        with self._async_handle_lock:
            handle = self._async_handles.get(str(request_id))
        if handle is None:
            raise ValueError(f"unknown async request {request_id!r}")
        timeout_seconds = (
            None
            if timeout_ms is None
            else max(0, int(timeout_ms)) / 1000.0
        )
        if not handle["done"].wait(timeout_seconds):
            return None
        with handle["lock"]:
            error = handle["error"]
            artifact = handle["artifact"]
        if error is not None:
            raise error
        return deepcopy(artifact)

    def forget_request(self, request_id: str) -> None:
        with self._async_handle_lock:
            handle = self._async_handles.get(str(request_id))
            if handle is None:
                return
            if not handle["done"].is_set():
                raise RuntimeError(
                    "cannot forget an active async FJSP request"
                )
            del self._async_handles[str(request_id)]

    def solve(
        self,
        problem: ResidualFJSPProblem,
        warm_start_bundle: dict | None = None,
    ) -> dict:
        payload, adapter, cache_key = self._prepare_request(
            problem,
            warm_start_bundle,
        )
        if cache_key in self._artifact_cache:
            self.cache_hit_count += 1
            return deepcopy(self._artifact_cache[cache_key])

        if not adapter["operation_mapping"]:
            artifact = self._empty_artifact(cache_key)
        else:
            self.request_count += 1
            try:
                response, request_control = self._post_solve(payload)
                artifact = self._finalize_response(
                    problem=problem,
                    payload=payload,
                    adapter=adapter,
                    cache_key=cache_key,
                    response=response,
                    request_control=request_control,
                )
            except OnlineFJSPGatewayError as exc:
                self.failure_events.append(
                    {
                        "failure_type": exc.failure_type,
                        "message": str(exc),
                        "problem_hash": problem.input_hash,
                    }
                )
                raise

        if not adapter["operation_mapping"]:
            artifact["gateway_record"].update(
                {
                    "request_hash": payload_sha256(payload),
                    "service_url": self.service_url,
                    "config": deepcopy(self.config),
                    "budget_ms": self.budget_ms,
                }
            )
            self._artifact_cache[cache_key] = deepcopy(artifact)
        return artifact

    def get_state(self) -> dict:
        active = self.active_request_ids()
        if active:
            raise RuntimeError(
                "cannot snapshot FJSP gateway with active or "
                f"unresolved requests: {list(active)}"
            )
        return {
            "schema_version": self.STATE_SCHEMA_VERSION,
            "service_url": self.service_url,
            "config": deepcopy(self.config),
            "timeout": self.timeout,
            "budget_ms": self.budget_ms,
            "cancellation_grace_ms": self.cancellation_grace_ms,
            "cancel_ack_timeout_ms": self.cancel_ack_timeout_ms,
            "request_id_prefix": self._request_id_prefix,
            "branch_session_id": self._branch_session_id,
            "request_serial": self._request_serial,
            "artifact_cache": deepcopy(self._artifact_cache),
            "request_count": self.request_count,
            "cache_hit_count": self.cache_hit_count,
            "failure_events": deepcopy(self.failure_events),
            "request_audits": deepcopy(self.request_audits),
            "progress_audits": deepcopy(self.progress_audits),
            "stop_audits": deepcopy(self.stop_audits),
        }

    def set_state(self, state: dict) -> None:
        active = self.active_request_ids()
        if active:
            raise RuntimeError(
                "cannot restore FJSP gateway with active or "
                f"unresolved requests: {list(active)}"
            )
        if state.get("schema_version") != self.STATE_SCHEMA_VERSION:
            raise ValueError(
                "unsupported online FJSP gateway state schema: "
                f"{state.get('schema_version')!r}"
            )
        self.service_url = str(state["service_url"]).rstrip("/")
        self.config = deepcopy(state.get("config", {}))
        self.timeout = float(state.get("timeout", self.timeout))
        self.budget_ms = int(state.get("budget_ms", self.budget_ms))
        self.cancellation_grace_ms = int(
            state.get(
                "cancellation_grace_ms",
                self.cancellation_grace_ms,
            )
        )
        self.cancel_ack_timeout_ms = int(
            state.get(
                "cancel_ack_timeout_ms",
                self.cancel_ack_timeout_ms,
            )
        )
        self._request_id_prefix = state.get("request_id_prefix")
        self._branch_session_id = state.get("branch_session_id")
        self._request_serial = int(state.get("request_serial", 0))
        self._artifact_cache = deepcopy(state.get("artifact_cache", {}))
        self.request_count = int(state.get("request_count", 0))
        self.cache_hit_count = int(state.get("cache_hit_count", 0))
        self.failure_events = deepcopy(state.get("failure_events", []))
        self.request_audits = deepcopy(state.get("request_audits", []))
        self.progress_audits = deepcopy(
            state.get("progress_audits", [])
        )
        self.stop_audits = deepcopy(state.get("stop_audits", []))
        with self._active_request_lock:
            self._active_request_ids.clear()
            self._unresolved_request_ids.clear()
        with self._async_handle_lock:
            self._async_handles.clear()

    def diagnostics(self) -> dict:
        with self._async_handle_lock:
            async_requests = {
                request_id: (
                    "completed"
                    if handle["done"].is_set()
                    else "running"
                )
                for request_id, handle in self._async_handles.items()
            }
        return {
            "request_count": self.request_count,
            "cache_hit_count": self.cache_hit_count,
            "cached_artifact_count": len(self._artifact_cache),
            "failure_events": deepcopy(self.failure_events),
            "budget_ms": self.budget_ms,
            "request_audits": deepcopy(self.request_audits),
            "progress_audits": deepcopy(self.progress_audits),
            "stop_audits": deepcopy(self.stop_audits),
            "async_requests": async_requests,
            "active_request_ids": list(self.active_request_ids()),
            "unresolved_request_ids": list(
                self.unresolved_request_ids()
            ),
        }
