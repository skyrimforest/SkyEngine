"""Missing-only Root-Once execution for Phase 7.5A."""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any, Iterable

from experiment.skycausal.phase7.integrity import atomic_json
from experiment.skycausal.phase75.pilot import _control_run
from experiment.skycausal.phase75a.protocol import (
    PHASE75A_CALIBRATION_EPISODE_IDS,
    PHASE75A_DEFAULT_OUTPUT,
    PHASE75A_HASH_SEED,
    PHASE75A_MAX_PROJECTED_ARTIFACT_BYTES,
    PHASE75A_MAX_PROJECTED_WALL_SECONDS,
    PHASE75A_MISSING_PILOT_EPISODE_ID,
    protocol_payload,
)
from experiment.skycausal.phase75a.stage0 import (
    build_root_inventory,
    freeze_protocol,
)
from experiment.skycausal.solver_recipe import canonical_hash


ROOT_POLICY_ID = "phase75_root_once_exact_d1"
STEP30_POLICY_ID = "phase75_step30_once_exact_d1"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(
        item.stat().st_size
        for item in path.rglob("*")
        if item.is_file()
    )


def _episode_path(
    output: Path,
    episode_id: str,
    policy_id: str,
) -> Path:
    return (
        output
        / "episodes"
        / episode_id
        / policy_id
        / "episode.json"
    )


def _telemetry_path(
    output: Path,
    episode_id: str,
    policy_id: str,
) -> Path:
    unit = canonical_hash(
        {"episode_id": episode_id, "policy_id": policy_id}
    )[:20]
    return output / "unit_telemetry" / f"{unit}.json"


def _run_task(
    *,
    output: Path,
    episode_id: str,
    policy_id: str,
) -> dict[str, Any]:
    fingerprint = protocol_payload()["protocol_fingerprint"]
    episode_path = _episode_path(output, episode_id, policy_id)
    telemetry_path = _telemetry_path(output, episode_id, policy_id)
    if episode_path.exists():
        payload = _load_json(episode_path)
        if telemetry_path.exists():
            telemetry = _load_json(telemetry_path)
        else:
            result = payload["result"]
            telemetry = {
                "schema_version": (
                    "skycausal.phase75a-unit-telemetry.v1"
                ),
                "episode_id": episode_id,
                "policy_id": policy_id,
                "wall_seconds": (
                    float(result["execution_runtime_ms"])
                    + float(result["search_runtime_ms"])
                    + float(result["monitor_runtime_ms"])
                    + float(result["trigger_runtime_ms"])
                )
                / 1000.0,
                "artifact_bytes": sum(
                    item.stat().st_size
                    for item in episode_path.parent.rglob("*")
                    if item.is_file()
                ),
                "simulated_steps": int(result["simulated_steps"]),
                "reconstructed_from_result": True,
            }
            atomic_json(telemetry_path, telemetry)
        return {
            "existing": True,
            "payload": payload,
            "telemetry": telemetry,
        }

    before = _artifact_bytes(output)
    started = perf_counter()
    payload = _control_run(
        destination=output,
        fingerprint=fingerprint,
        episode_id=episode_id,
        policy_id=policy_id,
    )
    wall_seconds = perf_counter() - started
    telemetry = {
        "schema_version": "skycausal.phase75a-unit-telemetry.v1",
        "episode_id": episode_id,
        "policy_id": policy_id,
        "wall_seconds": wall_seconds,
        "artifact_bytes": max(0, _artifact_bytes(output) - before),
        "simulated_steps": int(payload["result"]["simulated_steps"]),
        "reconstructed_from_result": False,
    }
    atomic_json(telemetry_path, telemetry)
    print(
        "[phase75a] "
        f"{episode_id}/{policy_id}: "
        f"cost={payload['result']['evaluation_makespan']} "
        f"sim_steps={payload['result']['simulated_steps']} "
        f"wall={wall_seconds:.2f}s",
        flush=True,
    )
    return {
        "existing": False,
        "payload": payload,
        "telemetry": telemetry,
    }


def _refresh_inventory(output: Path) -> dict[str, Any]:
    inventory = build_root_inventory(output)
    atomic_json(output / "phase75a_root_inventory.json", inventory)
    return inventory


def run_missing_pilot_pair(
    output: Path = PHASE75A_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    freeze_protocol(output)
    rows = []
    for policy_id in (ROOT_POLICY_ID, STEP30_POLICY_ID):
        result = _run_task(
            output=output,
            episode_id=PHASE75A_MISSING_PILOT_EPISODE_ID,
            policy_id=policy_id,
        )
        rows.append(
            {
                "episode_id": PHASE75A_MISSING_PILOT_EPISODE_ID,
                "policy_id": policy_id,
                "cost": float(
                    result["payload"]["result"]["evaluation_makespan"]
                ),
                "terminal_status": result["payload"]["result"][
                    "terminal_status"
                ],
                "episode_semantic_hash": result["payload"][
                    "episode_semantic_hash"
                ],
                "telemetry": result["telemetry"],
            }
        )
    inventory = _refresh_inventory(output)
    report = {
        "schema_version": "skycausal.phase75a-pilot-pair.v1",
        "complete": len(rows) == 2,
        "episode_id": PHASE75A_MISSING_PILOT_EPISODE_ID,
        "rows": rows,
        "paired_difference_root_minus_step30": (
            rows[0]["cost"] - rows[1]["cost"]
        ),
        "root_inventory_count": inventory["root_once_count"],
    }
    report["semantic_hash"] = canonical_hash(
        {
            key: deepcopy(value)
            for key, value in report.items()
            if key not in {"semantic_hash"}
        }
    )
    atomic_json(output / "phase75a_missing_pilot_pair.json", report)
    return report


def run_calibration(
    output: Path = PHASE75A_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    rows = []
    for episode_id in PHASE75A_CALIBRATION_EPISODE_IDS:
        result = _run_task(
            output=output,
            episode_id=episode_id,
            policy_id=ROOT_POLICY_ID,
        )
        rows.append(deepcopy(result["telemetry"]))
    inventory = _refresh_inventory(output)
    root_telemetry = [
        _load_json(path)
        for path in sorted((output / "unit_telemetry").glob("*.json"))
        if _load_json(path)["policy_id"] == ROOT_POLICY_ID
    ]
    missing_count = len(inventory["missing_root_episode_ids"])
    average_wall = mean(
        float(item["wall_seconds"]) for item in root_telemetry
    )
    average_bytes = mean(
        int(item["artifact_bytes"]) for item in root_telemetry
    )
    observed_wall = sum(
        float(item["wall_seconds"]) for item in root_telemetry
    )
    projected_wall = observed_wall + average_wall * missing_count
    projected_bytes = (
        _artifact_bytes(output) + average_bytes * missing_count
    )
    gate = {
        "schema_version": "skycausal.phase75a-eta-gate.v1",
        "calibration_root_count": len(root_telemetry),
        "new_calibration_rows": rows,
        "remaining_missing_root_count": missing_count,
        "average_wall_seconds_per_root": average_wall,
        "average_artifact_bytes_per_root": average_bytes,
        "observed_root_wall_seconds": observed_wall,
        "projected_total_wall_seconds": projected_wall,
        "projected_total_artifact_bytes": projected_bytes,
        "wall_limit_seconds": PHASE75A_MAX_PROJECTED_WALL_SECONDS,
        "artifact_limit_bytes": (
            PHASE75A_MAX_PROJECTED_ARTIFACT_BYTES
        ),
        "passed": (
            projected_wall <= PHASE75A_MAX_PROJECTED_WALL_SECONDS
            and projected_bytes
            <= PHASE75A_MAX_PROJECTED_ARTIFACT_BYTES
        ),
    }
    gate["semantic_hash"] = canonical_hash(
        {
            key: deepcopy(value)
            for key, value in gate.items()
            if key not in {
                "semantic_hash",
                "new_calibration_rows",
                "average_wall_seconds_per_root",
                "observed_root_wall_seconds",
                "projected_total_wall_seconds",
            }
        }
    )
    atomic_json(output / "phase75a_eta_cost_gate.json", gate)
    return gate


def run_missing_root_outcomes(
    output: Path = PHASE75A_DEFAULT_OUTPUT,
    *,
    episode_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    output = Path(output)
    gate_path = output / "phase75a_eta_cost_gate.json"
    if not gate_path.exists():
        raise RuntimeError("Phase 7.5A ETA gate has not been run")
    gate = _load_json(gate_path)
    if not gate["passed"]:
        raise RuntimeError("Phase 7.5A ETA gate did not pass")
    inventory = _refresh_inventory(output)
    selected = list(
        episode_ids or inventory["missing_root_episode_ids"]
    )
    started = perf_counter()
    completed = 0
    stop_reason = None
    for episode_id in selected:
        if perf_counter() - started > PHASE75A_MAX_PROJECTED_WALL_SECONDS:
            stop_reason = "actual_wall_guard"
            break
        if _artifact_bytes(output) > PHASE75A_MAX_PROJECTED_ARTIFACT_BYTES:
            stop_reason = "actual_artifact_guard"
            break
        _run_task(
            output=output,
            episode_id=episode_id,
            policy_id=ROOT_POLICY_ID,
        )
        completed += 1
    inventory = _refresh_inventory(output)
    status = {
        "schema_version": "skycausal.phase75a-root-run-status.v1",
        "requested_count": len(selected),
        "completed_count": completed,
        "stop_reason": stop_reason,
        "root_once_count": inventory["root_once_count"],
        "paired_complete_count": inventory["paired_complete_count"],
        "remaining_missing_root_count": len(
            inventory["missing_root_episode_ids"]
        ),
        "complete": (
            inventory["root_once_count"] == inventory["episode_count"]
            and stop_reason is None
        ),
        "active_stage_wall_seconds": perf_counter() - started,
        "artifact_bytes": _artifact_bytes(output),
    }
    atomic_json(output / "phase75a_root_run_status.json", status)
    return status


def run_root_closure(
    output: Path = PHASE75A_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    if os.environ.get("PYTHONHASHSEED") != str(PHASE75A_HASH_SEED):
        raise RuntimeError("Phase 7.5A requires PYTHONHASHSEED=11")
    pair = run_missing_pilot_pair(output)
    calibration = run_calibration(output)
    if not calibration["passed"]:
        return {
            "complete": False,
            "stop_reason": "eta_cost_gate",
            "pilot_pair": pair,
            "eta_gate": calibration,
        }
    root_status = run_missing_root_outcomes(output)
    return {
        "complete": root_status["complete"],
        "stop_reason": root_status["stop_reason"],
        "pilot_pair": pair,
        "eta_gate": calibration,
        "root_status": root_status,
    }
