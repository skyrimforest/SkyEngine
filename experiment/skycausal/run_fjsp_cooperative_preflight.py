#!/usr/bin/env python3
"""Run the frozen cooperative-stop infrastructure preflight."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import re
import time
import traceback
from typing import Any, Mapping

from experiment.skycausal.fjsp_orchestration_adapter import (
    StatelessFJSPOrchestrationAdapter,
)
from experiment.skycausal.run_machine_response_value import _event
from experiment.skycausal.run_partial_repair_value import _make_env
from sky_executor.grid_factory.factory.Component.JobSolver.http_solver.online_fjsp_gateway import (
    OnlineFJSPGateway,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
    build_residual_problem,
)


PREFLIGHT_SCHEMA_VERSION = (
    "skycausal.fjsp-cooperative-preflight.v1"
)
PREFLIGHT_RECORD_SCHEMA_VERSION = (
    "skycausal.fjsp-cooperative-preflight-record.v1"
)
PREFLIGHT_MANIFEST_SCHEMA_VERSION = (
    "skycausal.fjsp-cooperative-preflight-manifest.v1"
)
PREFLIGHT_SUMMARY_SCHEMA_VERSION = (
    "skycausal.fjsp-cooperative-preflight-summary.v1"
)
ROOT_SNAPSHOT_SCHEMA_VERSION = (
    "skycausal.root-snapshot-artifact.v1"
)
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_SOLVER_ORDER = ("de", "pso", "cp_sat")


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            dict(value),
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _signed_payload(
    value: Mapping[str, Any],
    hash_field: str,
) -> dict:
    payload = deepcopy(dict(value))
    payload[hash_field] = _canonical_hash(payload)
    return payload


def _validate_signed_payload(
    value: Mapping[str, Any],
    hash_field: str,
) -> dict:
    payload = deepcopy(dict(value))
    expected = str(payload.pop(hash_field, ""))
    if len(expected) != 64 or _canonical_hash(payload) != expected:
        raise ValueError(f"{hash_field} mismatch")
    return dict(value)


def _r7_percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= float(probability) <= 1.0:
        raise ValueError("probability must be within [0, 1]")
    ordered = sorted(float(value) for value in values)
    if not all(math.isfinite(value) for value in ordered):
        raise ValueError("percentile values must be finite")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * float(probability)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return (
        ordered[lower] * (1.0 - weight)
        + ordered[upper] * weight
    )


def _preflight_seed(
    preflight: Mapping[str, Any],
    solver_id: str,
    repetition: int,
) -> int:
    solver_codes = preflight["solver_codes"]
    return (
        int(preflight["solver_seed_base"])
        + int(repetition) * int(preflight["replicate_stride"])
        + int(solver_codes[solver_id])
    )


def _load_protocol(path: Path) -> tuple[dict, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != (
        "skycausal.fjsp-two-stage-pilot.v1"
    ):
        raise ValueError("unsupported two-stage pilot protocol")
    if payload.get("status") != "SPEC_FROZEN_EXECUTION_BLOCKED":
        raise ValueError("unexpected two-stage pilot protocol status")
    preflight = payload.get("preflight")
    if not isinstance(preflight, Mapping):
        raise ValueError("protocol preflight must be a mapping")
    if preflight.get("schema_version") != PREFLIGHT_SCHEMA_VERSION:
        raise ValueError("unsupported cooperative preflight schema")
    return payload, _file_sha256(path)


def _load_profile_configs(path: Path, expected_hash: str) -> dict:
    if _file_sha256(path) != str(expected_hash):
        raise ValueError("profile config SHA256 mismatch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    configs: dict[str, dict] = {}
    for profile in payload.get("profiles", {}).values():
        fjsp = profile.get("fjsp", {})
        solver_id = str(fjsp.get("algorithm", "")).strip()
        if solver_id not in _SOLVER_ORDER:
            continue
        config = deepcopy(dict(fjsp.get("config", {})))
        previous = configs.get(solver_id)
        if previous is not None and previous != config:
            raise ValueError(
                f"inconsistent profile config for {solver_id}"
            )
        configs[solver_id] = config
    if set(configs) != set(_SOLVER_ORDER):
        raise ValueError("profile config does not cover all solvers")
    return configs


def _extract_residual_problem(
    *,
    snapshot_path: Path,
    snapshot_sha256: str,
    fjsp_path: Path,
    fjsp_sha256: str,
    map_path: Path,
    map_sha256: str,
    map_name: str,
) -> tuple[ResidualFJSPProblem, dict]:
    file_hashes = {
        "snapshot": _file_sha256(snapshot_path),
        "fjsp": _file_sha256(fjsp_path),
        "map": _file_sha256(map_path),
    }
    expected = {
        "snapshot": str(snapshot_sha256),
        "fjsp": str(fjsp_sha256),
        "map": str(map_sha256),
    }
    if file_hashes != expected:
        raise ValueError(
            f"preflight input SHA256 mismatch: {file_hashes}"
        )
    with snapshot_path.open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("schema_version") != ROOT_SNAPSHOT_SCHEMA_VERSION:
        raise ValueError("unsupported root snapshot schema")
    state_key = payload.get("state_key", {})
    if (
        state_key.get("fjsp_sha256") != fjsp_sha256
        or state_key.get("map_sha256") != map_sha256
        or state_key.get("map_name") != map_name
    ):
        raise ValueError("snapshot state key does not match inputs")
    target = payload.get("target")
    if not isinstance(target, Mapping):
        raise ValueError("snapshot target must be a mapping")
    if int(target.get("safe_switch_loaded_transport_count", -1)) != 0:
        raise ValueError("snapshot is not at the safe switch boundary")

    map_spec = f"{map_name}@{map_path.resolve()}"
    env = _make_env(
        str(fjsp_path.resolve()),
        map_spec,
        int(state_key["seed"]),
        int(state_key["num_agv"]),
        int(state_key["max_steps"]),
        obs_type="MAPF",
        processing_time_preset=str(
            state_key["processing_time_preset"]
        ),
    )
    env.reset(seed=int(state_key["seed"]))
    env.set_state(payload["snapshot"])
    injection = env.exception_injector.inject_manual(
        env.pogema_env,
        env.env_timeline,
        _event(dict(target), "high"),
    )
    if injection.get("status") != "ok":
        raise RuntimeError(
            f"historical breakdown injection failed: {injection}"
        )
    observation = env.observe()
    problem = build_residual_problem(
        observation["job_observation"],
        observation["task_observation"],
        frozen_operations=target["frozen_operations"],
    )
    expected_scope = sorted(str(item) for item in target["repair_scope"])
    if sorted(problem.reschedulable_operations) != expected_scope:
        raise ValueError("residual problem does not match repair scope")
    extraction_audit = {
        "snapshot_sha256": file_hashes["snapshot"],
        "fjsp_sha256": file_hashes["fjsp"],
        "map_sha256": file_hashes["map"],
        "state_seed": int(state_key["seed"]),
        "event_type": target.get("type"),
        "event_step": int(env.env_timeline),
        "machine_id": int(target["machine_id"]),
        "safe_switch_loaded_transport_count": int(
            target["safe_switch_loaded_transport_count"]
        ),
        "residual_problem_hash": problem.input_hash,
        "reschedulable_operation_count": len(
            problem.reschedulable_operations
        ),
        "frozen_operation_count": len(problem.frozen_operations),
        "transport_count": len(problem.transports),
        "scope_hash": _canonical_hash(expected_scope),
        "injection": deepcopy(injection),
    }
    return problem, extraction_audit


def _deadline_record(audit) -> dict | None:
    requests = audit.deadline_audit.get("requests", [])
    return (
        None
        if not requests
        else deepcopy(requests[-1])
    )


def _run_one(
    *,
    solver_id: str,
    repetition: int,
    seed: int,
    service_url: str,
    image_digest: str,
    base_config: Mapping[str, Any],
    problem: ResidualFJSPProblem,
    protocol_sha256: str,
    snapshot_sha256: str,
    preflight: Mapping[str, Any],
) -> dict:
    started_unix_ns = time.time_ns()
    started_ns = time.perf_counter_ns()
    adapter = None
    operation_audits = []
    poll_count = 0
    first_incumbent_ms = None
    finalization_ms = None
    bundle = None
    deadline_audit = None
    failure = None
    completion_mode = None
    latest_live_event = None
    budget_ms = int(preflight["solver_budget_ms"])
    poll_interval_ms = int(preflight["poll_interval_ms"])
    incumbent_wait_limit_ms = int(
        preflight["incumbent_wait_limit_ms"]
    )
    finalization_timeout_ms = int(
        preflight["finalization_timeout_ms"]
    )
    request_prefix = (
        f"coop-preflight-{protocol_sha256[:8]}-"
        f"{solver_id}-{repetition:03d}"
    )
    config = {
        **deepcopy(dict(base_config)),
        **deepcopy(
            dict(
                preflight["solver_config_overrides"][solver_id]
            )
        ),
        "seed": int(seed),
    }
    gateway = OnlineFJSPGateway(
        service_url,
        config=config,
        timeout=max(8.0, budget_ms / 1000.0 + 2.0),
        budget_ms=budget_ms,
        request_id_prefix=request_prefix,
    )
    adapter = StatelessFJSPOrchestrationAdapter(
        solver_id=solver_id,
        solver_version=image_digest,
        algorithm=solver_id,
        gateway=gateway,
        require_solver_progress_trace=True,
        supports_live_observe=True,
        supports_cooperative_stop=True,
    )
    try:
        started = adapter.start(
            problem.to_dict(),
            {
                "stage_budget_ms": budget_ms,
                "snapshot_hash": snapshot_sha256,
                "scope_hash": str(preflight["scope_hash"]),
            },
        )
        operation_audits.append(started)
        if started.status != "completed":
            raise RuntimeError(f"adapter start failed: {started.details}")
        running = adapter.start_run(budget_ms)
        operation_audits.append(running)
        if running.status != "running":
            raise RuntimeError(
                f"adapter start_run failed: {running.details}"
            )

        observe_started_ns = time.perf_counter_ns()
        while True:
            observation, observed = adapter.observe()
            operation_audits.append(observed)
            poll_count += 1
            live = observation.get("live_observation")
            if isinstance(live, Mapping):
                progress = live.get("progress")
                if isinstance(progress, Mapping):
                    event = progress.get("latest_event")
                    if isinstance(event, Mapping):
                        latest_live_event = deepcopy(dict(event))
            if observation.get("live_incumbent_seen"):
                first_incumbent_ms = (
                    time.perf_counter_ns() - observe_started_ns
                ) / 1_000_000.0
                stop_started_ns = time.perf_counter_ns()
                stopped = adapter.request_stop("controller_stop")
                operation_audits.append(stopped)
                if stopped.status != "completed":
                    raise RuntimeError(
                        f"cooperative stop failed: {stopped.details}"
                    )
                awaited = adapter.await_run(
                    timeout_ms=finalization_timeout_ms
                )
                operation_audits.append(awaited)
                finalization_ms = (
                    time.perf_counter_ns() - stop_started_ns
                ) / 1_000_000.0
                if awaited.status != "completed":
                    raise RuntimeError(
                        "cooperative finalization did not complete: "
                        f"{awaited.status}"
                    )
                deadline_audit = _deadline_record(awaited)
                completion_mode = "cooperative_stop"
                break
            live_status = (
                live.get("status")
                if isinstance(live, Mapping)
                else None
            )
            if live_status in {"completed", "failed"}:
                awaited = adapter.await_run(timeout_ms=0)
                operation_audits.append(awaited)
                completion_mode = "normal_completion_before_stop"
                deadline_audit = _deadline_record(awaited)
                raise RuntimeError(completion_mode)
            elapsed_ms = (
                time.perf_counter_ns() - observe_started_ns
            ) / 1_000_000.0
            if elapsed_ms >= incumbent_wait_limit_ms:
                completion_mode = "no_incumbent_before_wait_limit"
                raise RuntimeError(completion_mode)
            time.sleep(poll_interval_ms / 1000.0)

        bundle, exported = adapter.export_incumbent()
        operation_audits.append(exported)
        if exported.status != "completed" or bundle is None:
            raise RuntimeError(
                f"certified export failed: {exported.details}"
            )
        cleaned = adapter.cleanup()
        operation_audits.append(cleaned)
        audited = adapter.audit()
        operation_audits.append(audited)
        if cleaned.status != "completed" or audited.status != "completed":
            raise RuntimeError("cleanup or final adapter audit failed")
    except Exception as exc:
        failure = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    finally:
        if adapter is not None:
            active = tuple(adapter.gateway.active_request_ids())
            if active:
                operation_audits.append(
                    adapter.stop("client_timeout")
                )
            operation_audits.append(adapter.cleanup())
            operation_audits.append(adapter.audit())

    active_after = list(gateway.active_request_ids())
    unresolved_after = list(gateway.unresolved_request_ids())
    termination_signal = (
        None
        if not isinstance(deadline_audit, Mapping)
        else deadline_audit.get("termination_signal")
    )
    stop_reason = (
        None
        if not isinstance(deadline_audit, Mapping)
        else deadline_audit.get("cooperative_stop_reason")
    )
    schedule_passed = bool(
        bundle is not None
        and bundle.feasibility_certificate.get("passed")
    )
    trace_audit = (
        {}
        if bundle is None
        else bundle.metadata.get("solver_progress_trace_audit", {})
    )
    requirements = preflight["requirements"]
    record_passed = (
        failure is None
        and completion_mode == "cooperative_stop"
        and finalization_ms is not None
        and finalization_ms
        <= float(requirements["finalization_max_ms_max"])
        and schedule_passed
        and bool(trace_audit.get("passed"))
        and termination_signal is None
        and stop_reason == "controller_stop"
        and not active_after
        and not unresolved_after
    )
    record = {
        "schema_version": PREFLIGHT_RECORD_SCHEMA_VERSION,
        "protocol_sha256": protocol_sha256,
        "snapshot_sha256": snapshot_sha256,
        "residual_problem_hash": problem.input_hash,
        "solver_id": solver_id,
        "repetition": int(repetition),
        "solver_seed": int(seed),
        "service_url": service_url,
        "image_digest": image_digest,
        "config": config,
        "request_id_prefix": request_prefix,
        "started_at_unix_ns": started_unix_ns,
        "completed_at_unix_ns": time.time_ns(),
        "wall_time_ms": (
            time.perf_counter_ns() - started_ns
        ) / 1_000_000.0,
        "completion_mode": completion_mode,
        "poll_count": poll_count,
        "first_incumbent_ms": first_incumbent_ms,
        "latest_live_event": latest_live_event,
        "finalization_ms": finalization_ms,
        "objective": (
            None if bundle is None else bundle.objective_value
        ),
        "bundle_hash": (
            None if bundle is None else bundle.bundle_hash
        ),
        "schedule_audit": (
            None
            if bundle is None
            else deepcopy(bundle.feasibility_certificate)
        ),
        "trace_audit": deepcopy(dict(trace_audit)),
        "deadline_audit": deepcopy(deadline_audit),
        "termination_signal": termination_signal,
        "cooperative_stop_reason": stop_reason,
        "active_request_ids_after": active_after,
        "unresolved_request_ids_after": unresolved_after,
        "operation_audits": [
            audit.to_dict() for audit in operation_audits
        ],
        "failure": failure,
        "passed": record_passed,
    }
    return _signed_payload(record, "record_hash")


def _evaluate_gate(
    records: list[Mapping[str, Any]],
    preflight: Mapping[str, Any],
) -> dict:
    repetitions = int(
        preflight["cooperative_stop_repetitions_per_solver"]
    )
    requirements = preflight["requirements"]
    by_solver = {}
    for solver_id in _SOLVER_ORDER:
        subset = [
            record
            for record in records
            if record["solver_id"] == solver_id
        ]
        finalization = [
            float(record["finalization_ms"])
            for record in subset
            if record.get("finalization_ms") is not None
        ]
        by_solver[solver_id] = {
            "record_count": len(subset),
            "pass_count": sum(
                bool(record.get("passed")) for record in subset
            ),
            "cooperative_stop_count": sum(
                record.get("completion_mode") == "cooperative_stop"
                for record in subset
            ),
            "schedule_audit_failure_count": sum(
                not bool(
                    (record.get("schedule_audit") or {}).get("passed")
                )
                for record in subset
            ),
            "deadline_overrun_count": sum(
                (record.get("deadline_audit") or {}).get("status")
                != "completed"
                for record in subset
            ),
            "orphan_request_count": sum(
                len(record.get("active_request_ids_after", []))
                for record in subset
            ),
            "unresolved_request_count": sum(
                len(record.get("unresolved_request_ids_after", []))
                for record in subset
            ),
            "termination_signal_count": sum(
                record.get("termination_signal") is not None
                for record in subset
            ),
            "stop_ack_failure_count": sum(
                record.get("completion_mode")
                not in {"cooperative_stop"}
                for record in subset
            ),
            "finalization_p99_ms": (
                None
                if not finalization
                else _r7_percentile(finalization, 0.99)
            ),
            "finalization_max_ms": (
                None if not finalization else max(finalization)
            ),
        }
        metrics = by_solver[solver_id]
        metrics["passed"] = (
            metrics["record_count"] == repetitions
            and metrics["pass_count"] == repetitions
            and metrics["cooperative_stop_count"] == repetitions
            and metrics["schedule_audit_failure_count"]
            <= int(requirements["schedule_audit_failure_count"])
            and metrics["deadline_overrun_count"]
            <= int(requirements["deadline_overrun_count"])
            and metrics["orphan_request_count"]
            <= int(requirements["orphan_request_count"])
            and metrics["unresolved_request_count"]
            <= int(requirements["unresolved_request_count"])
            and metrics["termination_signal_count"]
            <= int(requirements["termination_signal_count"])
            and metrics["stop_ack_failure_count"]
            <= int(requirements["stop_ack_failure_count"])
            and metrics["finalization_p99_ms"] is not None
            and metrics["finalization_p99_ms"]
            <= float(requirements["finalization_p99_ms_max"])
            and metrics["finalization_max_ms"] is not None
            and metrics["finalization_max_ms"]
            <= float(requirements["finalization_max_ms_max"])
        )
    return {
        "required_records": repetitions * len(_SOLVER_ORDER),
        "observed_records": len(records),
        "by_solver": by_solver,
        "passed": (
            len(records) == repetitions * len(_SOLVER_ORDER)
            and all(item["passed"] for item in by_solver.values())
        ),
    }


def _load_records(
    records_dir: Path,
    *,
    protocol_sha256: str,
    residual_problem_hash: str,
) -> dict[tuple[str, int], dict]:
    records = {}
    if not records_dir.exists():
        return records
    for path in sorted(records_dir.glob("*.json")):
        record = _validate_signed_payload(
            json.loads(path.read_text(encoding="utf-8")),
            "record_hash",
        )
        if (
            record.get("schema_version")
            != PREFLIGHT_RECORD_SCHEMA_VERSION
            or record.get("protocol_sha256") != protocol_sha256
            or record.get("residual_problem_hash")
            != residual_problem_hash
        ):
            raise ValueError(f"incompatible preflight record: {path}")
        key = (str(record["solver_id"]), int(record["repetition"]))
        if key in records:
            raise ValueError(f"duplicate preflight record: {key}")
        records[key] = record
    return records


def run_preflight(args) -> dict:
    protocol_path = args.protocol.resolve()
    protocol, protocol_sha256 = _load_protocol(protocol_path)
    preflight = protocol["preflight"]
    fixture = preflight["fixture"]
    problem = None
    problem, extraction_audit = _extract_residual_problem(
        snapshot_path=args.snapshot.resolve(),
        snapshot_sha256=str(fixture["sha256"]),
        fjsp_path=args.fjsp_input.resolve(),
        fjsp_sha256=str(protocol["problem"]["fjsp_input"]["sha256"]),
        map_path=args.map_input.resolve(),
        map_sha256=str(preflight["map_input_sha256"]),
        map_name=str(preflight["map_name"]),
    )
    if problem.input_hash != preflight["residual_problem_hash"]:
        raise ValueError("frozen residual problem hash mismatch")
    configs = _load_profile_configs(
        args.profile_config.resolve(),
        str(preflight["profile_config_sha256"]),
    )
    endpoints = {
        "de": args.de_url.rstrip("/"),
        "pso": args.pso_url.rstrip("/"),
        "cp_sat": args.cp_sat_url.rstrip("/"),
    }
    images = {
        "de": args.de_image,
        "pso": args.pso_image,
        "cp_sat": args.cp_sat_image,
    }
    if not all(_DIGEST_RE.fullmatch(value) for value in images.values()):
        raise ValueError("all preflight image digests must be immutable")

    output_dir = args.output_dir.resolve()
    manifest_path = output_dir / "manifest.json"
    start_manifest_path = output_dir / "manifest.start.json"
    records_dir = output_dir / "records"
    summary_path = output_dir / "summary.json"
    manifest_unsigned = {
        "schema_version": PREFLIGHT_MANIFEST_SCHEMA_VERSION,
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_sha256,
        "snapshot_path": str(args.snapshot.resolve()),
        "snapshot_sha256": fixture["sha256"],
        "fjsp_input_path": str(args.fjsp_input.resolve()),
        "map_input_path": str(args.map_input.resolve()),
        "profile_config_path": str(args.profile_config.resolve()),
        "residual_problem_hash": problem.input_hash,
        "extraction_audit": extraction_audit,
        "endpoints": endpoints,
        "images": images,
        "schedule": preflight["execution_order"],
        "status": "running",
    }
    manifest = _signed_payload(
        manifest_unsigned,
        "manifest_hash",
    )
    if manifest_path.exists():
        if not args.resume:
            raise FileExistsError(
                "preflight output exists; pass --resume to continue"
            )
        if not start_manifest_path.is_file():
            raise ValueError("resume requires immutable start manifest")
        existing = _validate_signed_payload(
            json.loads(
                start_manifest_path.read_text(encoding="utf-8")
            ),
            "manifest_hash",
        )
        comparable = deepcopy(existing)
        comparable.pop("status", None)
        comparable.pop("manifest_hash", None)
        requested = deepcopy(manifest)
        requested.pop("status", None)
        requested.pop("manifest_hash", None)
        if comparable != requested:
            raise ValueError("resume manifest does not match invocation")
    else:
        if args.resume:
            raise FileNotFoundError("cannot resume missing preflight")
        output_dir.mkdir(parents=True, exist_ok=False)
        records_dir.mkdir()
        _atomic_write_json(
            output_dir / "residual_problem.json",
            problem.to_dict(),
        )
        _atomic_write_json(start_manifest_path, manifest)
        _atomic_write_json(manifest_path, manifest)

    records = _load_records(
        records_dir,
        protocol_sha256=protocol_sha256,
        residual_problem_hash=problem.input_hash,
    )
    if any(not record.get("passed") for record in records.values()):
        raise RuntimeError(
            "preflight contains a failed record; issue a new protocol "
            "version instead of overwriting it"
        )
    repetitions = int(
        preflight["cooperative_stop_repetitions_per_solver"]
    )
    for repetition in range(repetitions):
        for solver_id in _SOLVER_ORDER:
            key = (solver_id, repetition)
            if key in records:
                continue
            seed = _preflight_seed(preflight, solver_id, repetition)
            record = _run_one(
                solver_id=solver_id,
                repetition=repetition,
                seed=seed,
                service_url=endpoints[solver_id],
                image_digest=images[solver_id],
                base_config=configs[solver_id],
                problem=problem,
                protocol_sha256=protocol_sha256,
                snapshot_sha256=str(fixture["sha256"]),
                preflight=preflight,
            )
            record_path = (
                records_dir
                / f"{repetition:03d}_{solver_id}.json"
            )
            _atomic_write_json(record_path, record)
            records[key] = record
            if not record["passed"]:
                raise RuntimeError(
                    "cooperative preflight failed at "
                    f"{solver_id}/{repetition}"
                )

    ordered_records = [
        records[(solver_id, repetition)]
        for repetition in range(repetitions)
        for solver_id in _SOLVER_ORDER
    ]
    gate = _evaluate_gate(ordered_records, preflight)
    summary_unsigned = {
        "schema_version": PREFLIGHT_SUMMARY_SCHEMA_VERSION,
        "protocol_sha256": protocol_sha256,
        "manifest_hash": manifest["manifest_hash"],
        "residual_problem_hash": problem.input_hash,
        "record_hashes": [
            record["record_hash"] for record in ordered_records
        ],
        "gate": gate,
    }
    summary = _signed_payload(summary_unsigned, "summary_hash")
    _atomic_write_json(summary_path, summary)
    completed_manifest = {
        **manifest_unsigned,
        "status": "completed" if gate["passed"] else "failed",
        "start_manifest_hash": manifest["manifest_hash"],
        "summary_hash": summary["summary_hash"],
    }
    _atomic_write_json(
        manifest_path,
        _signed_payload(completed_manifest, "manifest_hash"),
    )
    if not gate["passed"]:
        raise RuntimeError("cooperative preflight Gate failed")
    return summary


def _arguments():
    parser = argparse.ArgumentParser(
        description=__doc__,
    )
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--fjsp-input", type=Path, required=True)
    parser.add_argument("--map-input", type=Path, required=True)
    parser.add_argument("--profile-config", type=Path, required=True)
    parser.add_argument("--de-url", required=True)
    parser.add_argument("--pso-url", required=True)
    parser.add_argument("--cp-sat-url", required=True)
    parser.add_argument("--de-image", required=True)
    parser.add_argument("--pso-image", required=True)
    parser.add_argument("--cp-sat-image", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    summary = run_preflight(_arguments())
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
