"""Stateless HTTP gateway for replayable online FJSP plan artifacts."""

from __future__ import annotations

import math
from copy import deepcopy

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
        session=None,
    ):
        self.service_url = service_url.rstrip("/")
        self.config = {
            "time_limit": 30,
            "num_workers": 1,
            "seed": 42,
            **(config or {}),
        }
        self.timeout = float(timeout)
        self._session = session or requests.Session()
        self._artifact_cache = {}
        self.request_count = 0
        self.cache_hit_count = 0
        self.failure_events = []

    def _post_solve(self, payload: dict) -> dict:
        try:
            response = self._session.post(
                f"{self.service_url}/solve",
                json=payload,
                timeout=self.timeout,
            )
        except requests.Timeout as exc:
            raise OnlineFJSPGatewayError(
                "timeout",
                f"FJSP /solve timed out after {self.timeout}s",
            ) from exc
        except requests.RequestException as exc:
            raise OnlineFJSPGatewayError(
                "request_error",
                str(exc),
            ) from exc
        if not response.ok:
            try:
                detail = response.json()
            except ValueError:
                detail = response.text
            raise OnlineFJSPGatewayError(
                "http_error",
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
        return data

    def solve(self, problem: ResidualFJSPProblem) -> dict:
        payload, adapter = encode_cp_sat_request(problem, self.config)
        cache_key = payload_sha256(
            {
                "service_url": self.service_url,
                "problem_hash": problem.input_hash,
                "payload": payload,
                "adapter": adapter,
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
                response = self._post_solve(payload)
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
        }
        self._artifact_cache[cache_key] = deepcopy(artifact)
        return artifact

    def get_state(self) -> dict:
        return {
            "schema_version": self.STATE_SCHEMA_VERSION,
            "service_url": self.service_url,
            "config": deepcopy(self.config),
            "timeout": self.timeout,
            "artifact_cache": deepcopy(self._artifact_cache),
            "request_count": self.request_count,
            "cache_hit_count": self.cache_hit_count,
            "failure_events": deepcopy(self.failure_events),
        }

    def set_state(self, state: dict) -> None:
        if state.get("schema_version") != self.STATE_SCHEMA_VERSION:
            raise ValueError(
                "unsupported online FJSP gateway state schema: "
                f"{state.get('schema_version')!r}"
            )
        self.service_url = str(state["service_url"]).rstrip("/")
        self.config = deepcopy(state.get("config", {}))
        self.timeout = float(state.get("timeout", self.timeout))
        self._artifact_cache = deepcopy(state.get("artifact_cache", {}))
        self.request_count = int(state.get("request_count", 0))
        self.cache_hit_count = int(state.get("cache_hit_count", 0))
        self.failure_events = deepcopy(state.get("failure_events", []))

    def diagnostics(self) -> dict:
        return {
            "request_count": self.request_count,
            "cache_hit_count": self.cache_hit_count,
            "cached_artifact_count": len(self._artifact_cache),
            "failure_events": deepcopy(self.failure_events),
        }
