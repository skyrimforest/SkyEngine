"""Stateless HTTP gateway for replayable online FJSP plan artifacts."""

from __future__ import annotations

import math
from copy import deepcopy
from time import time_ns
from uuid import uuid4

import requests

from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
    operation_key,
    payload_sha256,
)


class OnlineFJSPGatewayError(RuntimeError):
    def __init__(self, failure_type: str, message: str):
        super().__init__(message)
        self.failure_type = failure_type


def _machine_source_for_first_operation(
    job: dict,
    selected: list[dict],
    committed_machine=None,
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
    if machine_id is None and committed_machine is not None:
        machine_id = committed_machine(previous)
    if machine_id is None:
        return None
    return [int(machine_id), 0]


def _predecessor_processing_bound(
    predecessor: dict,
    machine_id: int,
) -> int:
    """Conservative processing duration of `predecessor` on `machine_id`.

    Uses the alternative entry for that machine when present, otherwise the
    maximum over all alternatives (over-estimate keeps releases sound).
    """
    alternatives = predecessor.get("alternatives") or []
    for item in alternatives:
        if int(item["machine_id"]) == int(machine_id):
            return max(1, int(math.ceil(float(item["processing_time"]))))
    if alternatives:
        return max(
            1,
            int(
                math.ceil(
                    max(float(item["processing_time"]) for item in alternatives)
                )
            ),
        )
    return 1


def encode_cp_sat_request(
    problem: ResidualFJSPProblem,
    config: dict,
) -> tuple[dict, dict]:
    """Convert a residual problem to the CP-SAT service's compact schema.

    Soft-commitment mode (``config["soft_commitments"]``): predecessors that
    are queued at a machine or whose material is in transit no longer make
    the request "unresolved". Instead the successor's release is pushed to a
    conservative bound:

      - machine_queue: machine availability + predecessor processing there
        (exact and sound: the predecessor starts when the machine frees);
      - transport: ``soft_commitment_travel_allowance`` (default 200 steps,
        a generous travel bound for grid maps up to ~32x32) + predecessor
        processing. Over-estimating only idles machines, never schedules
        work before its material exists.

    Legacy mode (default, ``soft_commitments`` unset/false) keeps the
    historical behavior of marking these requests unresolved, which made any
    revision with in-flight commitments impossible to activate.
    """
    reschedulable = set(problem.reschedulable_operations)
    jobs = {}
    job_release_times = []
    operation_mapping = {}
    first_sources = {}
    unresolved = []
    soft_commitments = bool(config.get("soft_commitments", False))
    travel_allowance = max(
        1, int(config.get("soft_commitment_travel_allowance", 200))
    )

    # --- 承诺机器解析: assigned_machine 仅在开工后设置; 排队工序在机器
    # input_queue 里, 在途工序的运输记录带目的地坐标, 可精确映射回机器 ---
    queue_machine_by_op: dict[str, int] = {}
    location_to_machine: dict[tuple, int] = {}
    for machine in problem.machines:
        mid = int(machine["machine_id"])
        location_to_machine[tuple(machine["location"])] = mid
        for op_key in machine.get("input_queue", []) or []:
            queue_machine_by_op[op_key] = mid
    transport_destination_by_op: dict[str, tuple] = {}
    for record in getattr(problem, "transports", []) or []:
        op_key = record.get("operation")
        destination = record.get("destination")
        if op_key is not None and destination is not None:
            transport_destination_by_op[op_key] = tuple(destination)

    def committed_machine(predecessor: dict) -> int | None:
        machine_id = predecessor.get("assigned_machine")
        if machine_id is not None:
            return int(machine_id)
        op_key = predecessor["operation"]
        if op_key in queue_machine_by_op:
            return queue_machine_by_op[op_key]
        destination = transport_destination_by_op.get(op_key)
        if destination is not None:
            return location_to_machine.get(destination)
        return None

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
                and predecessor["commitment"] == "machine_queue"
            ):
                queued_machine = (
                    committed_machine(predecessor)
                    if soft_commitments
                    else predecessor.get("assigned_machine")
                )
                if queued_machine is not None:
                    if soft_commitments:
                        relative_release = max(
                            relative_release,
                            machine_available_relative[int(queued_machine)]
                            + _predecessor_processing_bound(
                                predecessor, int(queued_machine)
                            ),
                        )
                else:
                    unresolved.append(first_predecessor)
            elif (
                predecessor is not None
                and predecessor["commitment"] == "transport"
            ):
                target_machine = (
                    committed_machine(predecessor)
                    if soft_commitments
                    else predecessor.get("assigned_machine")
                )
                if target_machine is not None:
                    if soft_commitments:
                        relative_release = max(
                            relative_release,
                            travel_allowance
                            + _predecessor_processing_bound(
                                predecessor, int(target_machine)
                            ),
                        )
                else:
                    unresolved.append(first_predecessor)
        job_release_times.append(relative_release)
        source = _machine_source_for_first_operation(
            job,
            selected,
            committed_machine=(
                committed_machine if soft_commitments else None
            ),
        )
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
    service_config = deepcopy(config)
    # 客户端专用开关不下发给服务端, 避免未知键破坏服务端 schema
    service_config.pop("soft_commitments", None)
    service_config.pop("soft_commitment_travel_allowance", None)
    payload = {
        "obs": {
            "jobs": jobs,
            "machines": machines,
            "job_release_times": job_release_times,
            "machine_available_times": machine_available_relative,
        },
        "config": service_config,
    }
    adapter = {
        "operation_mapping": operation_mapping,
        "first_sources": first_sources,
        "job_release_times": list(job_release_times),
        "unresolved_commitments": sorted(set(unresolved)),
        "expected_operation_count": len(operation_mapping),
    }
    return payload, adapter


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
        if request_id_prefix is not None:
            self.set_request_id_prefix(request_id_prefix)
        self._artifact_cache = {}
        self.request_count = 0
        self.cache_hit_count = 0
        self.failure_events = []
        self.request_audits = []

    def set_request_id_prefix(self, prefix: str) -> None:
        normalized = str(prefix).strip()
        if not normalized:
            raise ValueError("request ID prefix must not be empty")
        self._request_id_prefix = normalized

    def _new_request_id(self) -> str:
        prefix = (
            f"{self._request_id_prefix}-"
            if self._request_id_prefix is not None
            else ""
        )
        return f"{prefix}fjsp-{uuid4().hex}"

    def _cancel_request(self, request_id: str) -> dict:
        try:
            response = self._session.post(
                f"{self.service_url}/cancel/{request_id}",
                json={"reason": "client_timeout"},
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
            return response.json()
        except Exception as exc:
            return {
                "status": "cancel_failed",
                "exception": f"{type(exc).__name__}: {exc}",
            }

    def _post_solve(self, payload: dict) -> tuple[dict, dict]:
        request_id = self._new_request_id()
        hard_deadline_unix_ns = (
            time_ns() + self.budget_ms * 1_000_000
        )
        request_payload = deepcopy(payload)
        request_payload.update(
            {
                "request_id": request_id,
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
            "solver_budget_ms": self.budget_ms,
            "hard_deadline_unix_ns": hard_deadline_unix_ns,
            "connect_timeout_seconds": connect_timeout_seconds,
            "read_timeout_seconds": read_timeout_seconds,
        }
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
            control["cancel"] = self._cancel_request(request_id)
            self.request_audits.append(deepcopy(control))
            raise OnlineFJSPGatewayError(
                "transport_timeout",
                f"FJSP /solve timed out for request {request_id}",
            ) from exc
        except requests.RequestException as exc:
            control["request_error"] = (
                f"{type(exc).__name__}: {exc}"
            )
            self.request_audits.append(deepcopy(control))
            raise OnlineFJSPGatewayError(
                "request_error",
                str(exc),
            ) from exc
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

    def solve(self, problem: ResidualFJSPProblem) -> dict:
        payload, adapter = encode_cp_sat_request(problem, self.config)
        cache_key = payload_sha256(
            {
                "service_url": self.service_url,
                "problem_hash": problem.input_hash,
                "payload": payload,
                "adapter": adapter,
                "budget_ms": self.budget_ms,
            }
        )
        if cache_key in self._artifact_cache:
            self.cache_hit_count += 1
            return deepcopy(self._artifact_cache[cache_key])

        if not adapter["operation_mapping"]:
            artifact = {
                "machine_actions": [],
                "transfer_requests": [],
                "stats": {"makespan": 0, "status": "EMPTY"},
                "execution_ready": True,
                "unresolved_commitments": [],
            }
            response_hash = payload_sha256(artifact)
        else:
            self.request_count += 1
            try:
                response, request_control = self._post_solve(payload)
                artifact = _remap_cp_sat_response(
                    problem,
                    response,
                    adapter,
                )
                response_hash = payload_sha256(response)
            except OnlineFJSPGatewayError as exc:
                self.failure_events.append(
                    {
                        "failure_type": exc.failure_type,
                        "message": str(exc),
                        "problem_hash": problem.input_hash,
                    }
                )
                raise

        artifact["gateway_record"] = {
            "cache_key": cache_key,
            "request_hash": payload_sha256(payload),
            "response_hash": response_hash,
            "service_url": self.service_url,
            "config": deepcopy(self.config),
            "budget_ms": self.budget_ms,
            "request_control": (
                deepcopy(request_control)
                if adapter["operation_mapping"]
                else None
            ),
        }
        self._artifact_cache[cache_key] = deepcopy(artifact)
        return artifact

    def get_state(self) -> dict:
        return {
            "schema_version": self.STATE_SCHEMA_VERSION,
            "service_url": self.service_url,
            "config": deepcopy(self.config),
            "timeout": self.timeout,
            "budget_ms": self.budget_ms,
            "cancellation_grace_ms": self.cancellation_grace_ms,
            "cancel_ack_timeout_ms": self.cancel_ack_timeout_ms,
            "artifact_cache": deepcopy(self._artifact_cache),
            "request_count": self.request_count,
            "cache_hit_count": self.cache_hit_count,
            "failure_events": deepcopy(self.failure_events),
            "request_audits": deepcopy(self.request_audits),
        }

    def set_state(self, state: dict) -> None:
        if state.get("schema_version") != self.STATE_SCHEMA_VERSION:
            raise ValueError(
                "unsupported online FJSP gateway state schema: "
                f"{state.get('schema_version')!r}"
            )
        request_id_prefix = self._request_id_prefix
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
        self._request_id_prefix = request_id_prefix
        self._artifact_cache = deepcopy(state.get("artifact_cache", {}))
        self.request_count = int(state.get("request_count", 0))
        self.cache_hit_count = int(state.get("cache_hit_count", 0))
        self.failure_events = deepcopy(state.get("failure_events", []))
        self.request_audits = deepcopy(state.get("request_audits", []))

    def diagnostics(self) -> dict:
        return {
            "request_count": self.request_count,
            "cache_hit_count": self.cache_hit_count,
            "cached_artifact_count": len(self._artifact_cache),
            "failure_events": deepcopy(self.failure_events),
            "budget_ms": self.budget_ms,
            "request_audits": deepcopy(self.request_audits),
        }
