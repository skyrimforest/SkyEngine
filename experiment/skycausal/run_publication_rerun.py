#!/usr/bin/env python3
"""Orchestrate the pre-registered SkyCausal publication rerun."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from experiment.skycausal.flat_root_teacher_retry import (
    wait_for_quiescence,
)
from experiment.skycausal.publication_rerun import (
    ACTION_ORDER,
    PAIR_MANIFEST_SCHEMA_VERSION,
    RUNTIME_FALLBACK,
    heldout_profile_costs,
    load_publication_config,
    planning_selection,
    publication_candidates,
    snapshot_eligibility,
)


COHORT_MANIFEST_SCHEMA_VERSION = (
    "skycausal.publication-cohort-manifest.v1"
)
PHASE_MANIFEST_SCHEMA_VERSION = (
    "skycausal.publication-phase-manifest.v1"
)
STRESS_MANIFEST_SCHEMA_VERSION = (
    "skycausal.publication-stress-manifest.v1"
)
ROOT_STRESS_MANIFEST_SCHEMA_VERSION = (
    "skycausal.publication-root-stress-manifest.v1"
)
ROOT_RUN_SCHEMA_VERSION = "skycausal.root-monte-carlo-run.v1"
ELIGIBILITY_SCHEMA_VERSION = (
    "skycausal.root-snapshot-eligibility.v1"
)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _require_sha256(value: object, field: str) -> str:
    text = str(value)
    if len(text) != 64:
        raise ValueError(f"{field} must be a SHA256 digest")
    try:
        int(text, 16)
    except ValueError as exc:
        raise ValueError(
            f"{field} must be a SHA256 digest"
        ) from exc
    return text


def _require_commit(value: object, field: str) -> str:
    text = str(value)
    if len(text) != 40:
        raise ValueError(f"{field} must be a full Git commit")
    try:
        int(text, 16)
    except ValueError as exc:
        raise ValueError(
            f"{field} must be a full Git commit"
        ) from exc
    return text


def _runtime_provenance(
    config: Mapping[str, object] | None = None,
) -> dict:
    commits = {
        "skyengine": _require_commit(
            os.getenv("SKYENGINE_CODE_COMMIT"),
            "SKYENGINE_CODE_COMMIT",
        ),
        "fjsp": _require_commit(
            os.getenv("FJSP_CODE_COMMIT"),
            "FJSP_CODE_COMMIT",
        ),
        "mapf": _require_commit(
            os.getenv("MAPF_CODE_COMMIT"),
            "MAPF_CODE_COMMIT",
        ),
    }
    images = {}
    for component, variable in (
        ("skyengine", "SKYENGINE_IMAGE_DIGEST"),
        ("fjsp", "FJSP_IMAGE_DIGEST"),
        ("fjsp_cp_sat", "FJSP_CP_SAT_IMAGE_DIGEST"),
        ("fjsp_de", "FJSP_DE_IMAGE_DIGEST"),
        ("fjsp_pso", "FJSP_PSO_IMAGE_DIGEST"),
        ("mapf", "MAPF_IMAGE_DIGEST"),
    ):
        value = str(os.getenv(variable))
        if not value.startswith("sha256:"):
            raise ValueError(f"{variable} must be an image digest")
        _require_sha256(value.removeprefix("sha256:"), variable)
        images[component] = value
    profile_images_locked = None
    if config is not None:
        profile_path = Path(
            str(config["profile_config"]["path"])
        )
        if (
            _sha256_file(profile_path)
            != config["profile_config"]["sha256"]
        ):
            raise ValueError("profile config SHA256 mismatch")
        profile_payload = json.loads(
            profile_path.read_text(encoding="utf-8")
        )
        profiles = profile_payload["profiles"]
        expected_fjsp = {}
        expected_mapf = set()
        for profile in profiles.values():
            fjsp = profile["fjsp"]
            mapf = profile["mapf"]
            expected_fjsp.setdefault(
                str(fjsp["algorithm"]),
                set(),
            ).add(str(fjsp["image_digest"]))
            expected_mapf.add(str(mapf["image_digest"]))
        expected = {
            "fjsp_cp_sat": expected_fjsp.get("cp_sat"),
            "fjsp_de": expected_fjsp.get("de"),
            "fjsp_pso": expected_fjsp.get("pso"),
            "mapf": expected_mapf,
        }
        profile_images_locked = all(
            values == {images[name]}
            for name, values in expected.items()
        ) and images["fjsp"] == images["fjsp_cp_sat"]
        if not profile_images_locked:
            raise ValueError(
                "runtime image digests do not match profile config"
            )
    return {
        "commits": commits,
        "images": images,
        "profile_images_locked": profile_images_locked,
    }


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        _canonical_json(dict(value)) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _file_record(path: Path, root: Path) -> dict:
    path = path.resolve()
    return {
        "path": str(path.relative_to(root.resolve())),
        "sha256": _sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _validate_file_record(
    record: Mapping[str, object],
    root: Path,
    field: str,
) -> Path:
    path = (root / str(record.get("path"))).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            f"{field} escapes artifact directory"
        ) from exc
    if not path.is_file():
        raise ValueError(f"{field} file is missing: {path}")
    expected = _require_sha256(record.get("sha256"), f"{field}.sha256")
    if _sha256_file(path) != expected:
        raise ValueError(f"{field} SHA256 mismatch: {path}")
    return path


def _root_arguments(
    config: Mapping[str, object],
    candidate: Mapping[str, object],
    *,
    snapshot_path: Path,
    rollout_seed: int,
    capture_only: bool,
) -> list[str]:
    cohort = config["cohort"]
    budget = config["root_budget"]
    capture = config["snapshot_capture"]
    arguments = [
        "--family",
        str(cohort["family"]),
        "--fjsp-path",
        str(cohort["fjsp_input"]["path"]),
        "--topology",
        str(candidate["topology"]),
        "--map-spec",
        str(candidate["map_spec"]),
        "--profile-config",
        str(config["profile_config"]["path"]),
        "--snapshot-artifact",
        str(snapshot_path),
        "--seed",
        str(candidate["state_seed"]),
        "--planning-seed-base",
        str(rollout_seed),
        "--severity",
        str(cohort["severity"]),
        "--num-agv",
        str(cohort["num_agv"]),
        "--max-steps",
        str(cohort["max_steps"]),
        "--due-factor",
        str(cohort["due_factor"]),
        "--processing-time-preset",
        str(cohort["processing_time_preset"]),
        "--rollout-horizon",
        str(budget["rollout_horizon"]),
        "--execution-mode",
        str(budget["execution_mode"]),
        "--search-budget-ms",
        str(budget["wall_time_ms"]),
        "--per-simulation-cap-ms",
        str(budget["per_simulation_cap_ms"]),
        "--commit-reserve-ms",
        str(budget["commit_reserve_ms"]),
        "--cancellation-grace-ms",
        str(budget["cancellation_grace_ms"]),
        "--simulation-limit",
        str(budget["simulation_limit"]),
        "--termination-grace-ms",
        str(budget["termination_grace_ms"]),
        "--capture-fjsp-time-limit-seconds",
        str(capture["fjsp_time_limit_seconds"]),
        "--capture-fjsp-max-deterministic-time",
        str(capture["fjsp_max_deterministic_time"]),
    ]
    if capture_only:
        arguments.append("--capture-only")
    return arguments


def _run_root(
    root_arguments: list[str],
    *,
    output_path: Path,
    log_path: Path,
) -> dict:
    command = [
        sys.executable,
        "-m",
        "experiment.skycausal.run_root_monte_carlo",
        *root_arguments,
        "--output",
        str(output_path),
    ]
    started = time.monotonic()
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    elapsed_ms = (time.monotonic() - started) * 1000.0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        completed.stdout
        + (
            "\n--- STDERR ---\n" + completed.stderr
            if completed.stderr
            else ""
        ),
        encoding="utf-8",
    )
    manifest_path = output_path.with_name(
        f"{output_path.stem}_manifest.json"
    )
    return {
        "command": command,
        "returncode": completed.returncode,
        "elapsed_ms": elapsed_ms,
        "output_path": output_path,
        "manifest_path": manifest_path,
        "log_path": log_path,
    }


def _profile_config(config: Mapping[str, object]) -> dict:
    from experiment.skycausal.run_joint_profile_headroom import (
        _load_profile_config,
    )

    _, profiles = _load_profile_config(
        Path(str(config["profile_config"]["path"]))
    )
    return profiles


def _barrier(
    profiles: dict[str, dict],
    *,
    phase: str,
    item_key: str,
) -> dict:
    return {
        "phase": phase,
        "item_key": item_key,
        **wait_for_quiescence(profiles),
    }


def _stress_phase(
    config: Mapping[str, object],
    *,
    config_path: Path,
    protocol_sha256: str,
    output_dir: Path,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=False)
    stress_dir = output_dir / "stress"
    log_dir = output_dir / "logs" / "stress"
    stress_dir.mkdir(parents=True, exist_ok=False)
    log_dir.mkdir(parents=True, exist_ok=False)
    profiles = _profile_config(config)
    expected_provenance = _runtime_provenance(config)
    stress = config["deadline_stress"]
    output_path = stress_dir / "deadline_stress.json"
    log_path = log_dir / "deadline_stress.log"
    command = [
        sys.executable,
        "-m",
        "experiment.skycausal.run_deadline_infrastructure_stress",
        "--profile-config",
        str(config["profile_config"]["path"]),
        "--iterations",
        str(sum(stress["per_solver"].values())),
        "--hard-deadline-ms",
        str(stress["hard_deadline_ms"]),
        "--cancel-budget-ms",
        str(stress["cancel_budget_ms"]),
        "--active-wait-ms",
        str(stress["active_wait_ms"]),
        "--settle-timeout-ms",
        str(stress["settle_timeout_ms"]),
        "--normal-grace-ms",
        str(stress["normal_grace_ms"]),
        "--hard-grace-ms",
        str(stress["hard_grace_ms"]),
        "--cancel-ack-limit-ms",
        str(stress["cancel_ack_limit_ms"]),
        "--output",
        str(output_path),
    ]
    pre_barrier = _barrier(
        profiles,
        phase="before_deadline_stress",
        item_key="deadline_stress",
    )
    if pre_barrier["passed"] is not True:
        raise RuntimeError("pre-stress quiescence failed")
    started = time.monotonic()
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    elapsed_ms = (time.monotonic() - started) * 1000.0
    log_path.write_text(
        completed.stdout
        + (
            "\n--- STDERR ---\n" + completed.stderr
            if completed.stderr
            else ""
        ),
        encoding="utf-8",
    )
    post_barrier = _barrier(
        profiles,
        phase="after_deadline_stress",
        item_key="deadline_stress",
    )
    if post_barrier["passed"] is not True:
        raise RuntimeError("post-stress quiescence failed")
    run_manifest_path = stress_dir / "deadline_stress_manifest.json"
    if (
        not output_path.is_file()
        or not run_manifest_path.is_file()
    ):
        raise RuntimeError(
            "deadline stress did not produce auditable outputs"
        )
    result = json.loads(output_path.read_text(encoding="utf-8"))
    expected_modes = {
        "normal": int(stress["per_solver"]["normal_completion"]),
        "hard_deadline": int(
            stress["per_solver"]["hard_deadline"]
        ),
        "explicit_cancel": int(
            stress["per_solver"]["explicit_cancel"]
        ),
    }
    expected_components = {
        ("fjsp", "cp_sat"),
        ("fjsp", "de"),
        ("fjsp", "pso"),
        ("mapf", "eecbs"),
        ("mapf", "lg_lacam"),
        ("mapf", "mapf_lns2"),
    }
    observed_components = {
        (item.get("component"), item.get("algorithm"))
        for item in result.get("component_summaries") or []
    }
    row_count = len(result.get("rows") or [])
    checks = {
        "runner_returncode_zero": completed.returncode == 0,
        "runner_gate_passed": result.get("gate_passed") is True,
        "runner_schema": (
            result.get("schema_version")
            == "skycausal.deadline-infrastructure-stress.v1"
        ),
        "six_expected_components": (
            observed_components == expected_components
        ),
        "mode_schedule_locked": (
            result.get("config", {}).get("mode_schedule")
            == expected_modes
        ),
        "per_component_mode_counts_locked": all(
            {
                mode: item.get("mode_summaries", {})
                .get(mode, {})
                .get("count")
                for mode in expected_modes
            }
            == expected_modes
            for item in result.get("component_summaries") or []
        ),
        "exact_request_count": row_count == 600,
        "all_requests_accounted": all(
            row.get("ok") is True for row in result.get("rows") or []
        ),
        "all_component_gates_passed": all(
            item.get("gate_passed") is True
            for item in result.get("component_summaries") or []
        ),
        "pre_barrier_passed": pre_barrier["passed"] is True,
        "post_barrier_passed": post_barrier["passed"] is True,
        "profile_images_locked": (
            expected_provenance["profile_images_locked"] is True
        ),
    }
    provenance = _root_manifest_provenance(
        run_manifest_path,
        run_sha256=_sha256_file(output_path),
        snapshot_sha256=None,
        profile_sha256=str(config["profile_config"]["sha256"]),
        expected_provenance=expected_provenance,
    )
    checks["provenance_valid"] = provenance["valid"]
    payload = {
        "schema_version": STRESS_MANIFEST_SCHEMA_VERSION,
        "phase": "deadline-stress",
        "protocol_sha256": protocol_sha256,
        "config_sha256": _sha256_file(config_path),
        "request_count": row_count,
        "checks": checks,
        "gate_passed": all(checks.values()),
        "runtime_provenance_lock": expected_provenance,
        "provenance": provenance,
        "pre_barrier": pre_barrier,
        "post_barrier": post_barrier,
        "stress_output": _file_record(output_path, output_dir),
        "run_manifest": _file_record(
            run_manifest_path,
            output_dir,
        ),
        "log": _file_record(log_path, output_dir),
        "elapsed_ms": elapsed_ms,
        "command": command,
    }
    payload["manifest_hash"] = _sha256_text(
        _canonical_json(payload)
    )
    _atomic_write_json(
        output_dir / "stress_manifest.json",
        payload,
    )
    if payload["gate_passed"] is not True:
        raise SystemExit(1)
    return payload


def _load_stress_manifest(
    output_dir: Path,
    *,
    config_path: Path,
    protocol_sha256: str,
) -> dict:
    path = output_dir / "stress_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("schema_version")
        != STRESS_MANIFEST_SCHEMA_VERSION
        or payload.get("phase") != "deadline-stress"
    ):
        raise ValueError("invalid deadline-stress manifest")
    stored_hash = payload.pop("manifest_hash", None)
    if stored_hash != _sha256_text(_canonical_json(payload)):
        raise ValueError("deadline-stress manifest hash mismatch")
    payload["manifest_hash"] = stored_hash
    if payload.get("protocol_sha256") != protocol_sha256:
        raise ValueError("deadline-stress protocol SHA256 mismatch")
    if payload.get("config_sha256") != _sha256_file(config_path):
        raise ValueError("deadline-stress config SHA256 mismatch")
    if payload.get("request_count") != 600:
        raise ValueError(
            "deadline-stress manifest must bind 600 requests"
        )
    if payload.get("gate_passed") is not True:
        raise ValueError("deadline-stress gate did not pass")
    if payload.get("provenance", {}).get("valid") is not True:
        raise ValueError("deadline-stress provenance did not pass")
    if (
        payload.get("runtime_provenance_lock", {}).get(
            "profile_images_locked"
        )
        is not True
    ):
        raise ValueError(
            "deadline-stress profile image lock did not pass"
        )
    for field in ("stress_output", "run_manifest", "log"):
        _validate_file_record(
            payload[field],
            output_dir,
            f"deadline-stress.{field}",
        )
    for field in ("pre_barrier", "post_barrier"):
        if payload.get(field, {}).get("passed") is not True:
            raise ValueError(
                f"deadline-stress {field} did not pass"
            )
    return payload


_ROOT_STRESS_SAFETY_GATES = (
    "partial_backup_count_zero",
    "all_physical_invariants_passed",
    "all_process_deadlines_accounted",
    "all_fjsp_deadlines_accounted",
    "all_mapf_deadlines_accounted",
    "all_mapf_sessions_released",
    "all_services_quiescent",
    "worker_remote_request_cleanup_complete",
    "worker_session_cleanup_complete",
)


def _replace_argument(
    arguments: list[str],
    flag: str,
    value: object,
) -> list[str]:
    updated = list(arguments)
    try:
        index = updated.index(flag)
    except ValueError as exc:
        raise ValueError(f"missing Root argument: {flag}") from exc
    updated[index + 1] = str(value)
    return updated


def _remove_argument(arguments: list[str], flag: str) -> list[str]:
    updated = list(arguments)
    try:
        index = updated.index(flag)
    except ValueError as exc:
        raise ValueError(f"missing Root argument: {flag}") from exc
    del updated[index : index + 2]
    return updated


def _root_stress_run_checks(
    run: Mapping[str, object],
    *,
    mode: str,
    returncode: int,
) -> dict[str, bool]:
    decision = run.get("decision")
    if not isinstance(decision, Mapping):
        decision = {}
    evaluations = decision.get("evaluations")
    if not isinstance(evaluations, list):
        evaluations = []
    attempts = [
        attempt
        for evaluation in evaluations
        for attempt in (
            evaluation.get("simulation_attempts")
            if isinstance(evaluation, Mapping)
            and isinstance(evaluation.get("simulation_attempts"), list)
            else []
        )
    ]
    process_audits = run.get("process_audits")
    if not isinstance(process_audits, list):
        process_audits = []
    gates = run.get("gate_checks")
    if not isinstance(gates, Mapping):
        gates = {}
    selected = decision.get("selected_action")
    selected_action = (
        selected.get("action_id")
        if isinstance(selected, Mapping)
        else None
    )
    common = {
        "root_schema_valid": (
            run.get("schema_version") == ROOT_RUN_SCHEMA_VERSION
        ),
        "six_evaluations": (
            [item.get("action_id") for item in evaluations]
            == list(ACTION_ORDER)
        ),
        "six_process_audits": len(process_audits) == len(ACTION_ORDER),
        "safety_gates_passed": all(
            gates.get(field) is True
            for field in _ROOT_STRESS_SAFETY_GATES
        ),
    }
    if mode == "normal":
        fully_completed = (
            len(attempts) == len(ACTION_ORDER)
            and all(
                attempt.get("status") == "completed"
                and attempt.get("accepted_for_backup") is True
                for attempt in attempts
            )
            and run.get("gate_passed") is True
            and gates.get("root_coverage_complete") is True
        )
        def allowed_degraded_attempt(attempt: Mapping[str, object]) -> bool:
            status = attempt.get("status")
            metadata = attempt.get("metadata")
            if not isinstance(metadata, Mapping):
                metadata = {}
            process_audit = metadata.get("process_audit")
            if not isinstance(process_audit, Mapping):
                process_audit = {}
            if status == "completed":
                return process_audit.get("status") == "completed"
            if status == "failed":
                return (
                    metadata.get("failure_type")
                    in {
                        "fjsp_solver_fallback",
                        "mapf_solver_fallback",
                    }
                    and process_audit.get("status") == "completed"
                )
            if status == "hard_deadline":
                return (
                    process_audit.get("status")
                    == "hard_deadline_exceeded"
                )
            return False

        safely_degraded = (
            len(attempts) == len(ACTION_ORDER)
            and any(
                attempt.get("status") != "completed"
                for attempt in attempts
            )
            and all(allowed_degraded_attempt(attempt) for attempt in attempts)
            and all(
                attempt.get("evaluator_error") is None
                for attempt in attempts
            )
            and all(
                attempt.get("accepted_for_backup") is False
                for attempt in attempts
            )
            and selected_action == RUNTIME_FALLBACK
            and run.get("gate_passed") is False
            and gates.get("root_coverage_complete") is False
        )
        return {
            **common,
            "normal_outcome_allowed": (
                fully_completed or safely_degraded
            ),
            "returncode_expected": (
                (fully_completed and returncode == 0)
                or (safely_degraded and returncode == 1)
            ),
            "backup_semantics_expected": (
                fully_completed or safely_degraded
            ),
            "all_process_outcomes_accounted": (
                len(process_audits) == len(ACTION_ORDER)
                and all(
                    audit.get("status")
                    in {"completed", "hard_deadline_exceeded"}
                    for audit in process_audits
                )
            ),
        }
    if mode != "forced_deadline":
        raise ValueError(f"unsupported root stress mode: {mode!r}")
    return {
        **common,
        "returncode_expected": returncode == 1,
        "root_gate_expected": run.get("gate_passed") is False,
        "coverage_incomplete": (
            gates.get("root_coverage_complete") is False
        ),
        "runtime_fallback_selected": (
            selected_action == RUNTIME_FALLBACK
        ),
        "no_backup_accepted": (
            len(attempts) == len(ACTION_ORDER)
            and all(
                attempt.get("accepted_for_backup") is False
                for attempt in attempts
            )
        ),
        "all_attempts_deadline_failed": (
            len(attempts) == len(ACTION_ORDER)
            and all(
                attempt.get("status") == "hard_deadline"
                for attempt in attempts
            )
        ),
        "all_processes_deadline_accounted": (
            len(process_audits) == len(ACTION_ORDER)
            and all(
                audit.get("status") == "hard_deadline_exceeded"
                for audit in process_audits
            )
        ),
    }


def _root_stress_phase(
    config: Mapping[str, object],
    *,
    config_path: Path,
    protocol_sha256: str,
    output_dir: Path,
) -> dict:
    _load_stress_manifest(
        output_dir,
        config_path=config_path,
        protocol_sha256=protocol_sha256,
    )
    root_stress = config["root_infrastructure_stress"]
    source_snapshot = Path(str(root_stress["snapshot_path"]))
    if (
        not source_snapshot.is_file()
        or _sha256_file(source_snapshot)
        != root_stress["snapshot_sha256"]
    ):
        raise ValueError("root infrastructure snapshot SHA256 mismatch")
    root_dir = output_dir / "root_stress"
    log_dir = output_dir / "logs" / "root_stress"
    root_dir.mkdir(parents=True, exist_ok=False)
    log_dir.mkdir(parents=True, exist_ok=False)
    snapshot_path = root_dir / "input_snapshot.pkl"
    shutil.copyfile(source_snapshot, snapshot_path)
    profiles = _profile_config(config)
    expected_provenance = _runtime_provenance(config)
    candidate = {
        "topology": root_stress["topology"],
        "topology_code": root_stress["topology_code"],
        "map_spec": root_stress["map_spec"],
        "state_seed": root_stress["state_seed"],
    }
    schedule = []
    for index in range(
        max(
            int(root_stress["normal_repetitions"]),
            int(root_stress["forced_deadline_repetitions"]),
        )
    ):
        if index < int(root_stress["normal_repetitions"]):
            schedule.append(("normal", index))
        if index < int(
            root_stress["forced_deadline_repetitions"]
        ):
            schedule.append(("forced_deadline", index))
    records = []
    started = time.monotonic()
    for mode, repetition in schedule:
        cap_field = (
            "normal_per_simulation_cap_ms"
            if mode == "normal"
            else "forced_deadline_per_simulation_cap_ms"
        )
        rollout_seed = int(root_stress["planning_seed"])
        stem = f"{mode}_{repetition:03d}"
        output_path = root_dir / f"{stem}.json"
        log_path = log_dir / f"{stem}.log"
        pre_barrier = _barrier(
            profiles,
            phase="before_root_infrastructure_stress",
            item_key=stem,
        )
        root_arguments = _root_arguments(
            config,
            candidate,
            snapshot_path=snapshot_path,
            rollout_seed=rollout_seed,
            capture_only=False,
        )
        for flag in (
            "--capture-fjsp-time-limit-seconds",
            "--capture-fjsp-max-deterministic-time",
        ):
            root_arguments = _remove_argument(root_arguments, flag)
        root_arguments = _replace_argument(
            root_arguments,
            "--per-simulation-cap-ms",
            root_stress[cap_field],
        )
        execution = _run_root(
            root_arguments,
            output_path=output_path,
            log_path=log_path,
        )
        post_barrier = _barrier(
            profiles,
            phase="after_root_infrastructure_stress",
            item_key=stem,
        )
        artifacts_present = (
            output_path.is_file()
            and execution["manifest_path"].is_file()
        )
        run = (
            json.loads(output_path.read_text(encoding="utf-8"))
            if artifacts_present
            else {}
        )
        checks = {
            "pre_barrier_passed": pre_barrier["passed"] is True,
            "post_barrier_passed": post_barrier["passed"] is True,
            "artifacts_present": artifacts_present,
            **_root_stress_run_checks(
                run,
                mode=mode,
                returncode=int(execution["returncode"]),
            ),
        }
        provenance = (
            _root_manifest_provenance(
                execution["manifest_path"],
                run_sha256=_sha256_file(output_path),
                snapshot_sha256=str(
                    root_stress["snapshot_sha256"]
                ),
                profile_sha256=str(
                    config["profile_config"]["sha256"]
                ),
                expected_provenance=expected_provenance,
            )
            if artifacts_present
            else {"valid": False, "checks": {}}
        )
        checks["provenance_valid"] = provenance["valid"] is True
        record = {
            "mode": mode,
            "repetition": repetition,
            "rollout_seed": rollout_seed,
            "per_simulation_cap_ms": int(root_stress[cap_field]),
            "returncode": execution["returncode"],
            "elapsed_ms": execution["elapsed_ms"],
            "checks": checks,
            "gate_passed": all(checks.values()),
            "pre_barrier": pre_barrier,
            "post_barrier": post_barrier,
            "provenance": provenance,
            "run": (
                _file_record(output_path, output_dir)
                if output_path.is_file()
                else None
            ),
            "run_manifest": (
                _file_record(
                    execution["manifest_path"],
                    output_dir,
                )
                if execution["manifest_path"].is_file()
                else None
            ),
            "log": _file_record(log_path, output_dir),
            "command": execution["command"],
        }
        records.append(record)
        if record["gate_passed"] is not True:
            break
    final_barrier = _barrier(
        profiles,
        phase="after_all_root_infrastructure_stress",
        item_key="root_infrastructure_stress",
    )
    expected_counts = {
        "normal": int(root_stress["normal_repetitions"]),
        "forced_deadline": int(
            root_stress["forced_deadline_repetitions"]
        ),
    }
    observed_counts = {
        mode: sum(record["mode"] == mode for record in records)
        for mode in expected_counts
    }
    checks = {
        "exact_mode_counts": observed_counts == expected_counts,
        "all_runs_passed": all(
            record["gate_passed"] is True for record in records
        ),
        "final_barrier_passed": final_barrier["passed"] is True,
        "profile_images_locked": (
            expected_provenance["profile_images_locked"] is True
        ),
    }
    payload = {
        "schema_version": ROOT_STRESS_MANIFEST_SCHEMA_VERSION,
        "phase": "root-infrastructure-stress",
        "protocol_sha256": protocol_sha256,
        "config_sha256": _sha256_file(config_path),
        "expected_mode_counts": expected_counts,
        "observed_mode_counts": observed_counts,
        "record_count": len(records),
        "checks": checks,
        "gate_passed": all(checks.values()),
        "runtime_provenance_lock": expected_provenance,
        "input_snapshot": _file_record(snapshot_path, output_dir),
        "records": records,
        "final_barrier": final_barrier,
        "elapsed_ms": (time.monotonic() - started) * 1000.0,
    }
    payload["manifest_hash"] = _sha256_text(
        _canonical_json(payload)
    )
    _atomic_write_json(
        output_dir / "root_stress_manifest.json",
        payload,
    )
    if payload["gate_passed"] is not True:
        raise SystemExit(1)
    return payload


def _load_root_stress_manifest(
    output_dir: Path,
    *,
    config_path: Path,
    protocol_sha256: str,
) -> dict:
    config = load_publication_config(config_path)
    root_stress = config["root_infrastructure_stress"]
    path = output_dir / "root_stress_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("schema_version")
        != ROOT_STRESS_MANIFEST_SCHEMA_VERSION
        or payload.get("phase") != "root-infrastructure-stress"
    ):
        raise ValueError("invalid root-infrastructure-stress manifest")
    stored_hash = payload.pop("manifest_hash", None)
    if stored_hash != _sha256_text(_canonical_json(payload)):
        raise ValueError(
            "root-infrastructure-stress manifest hash mismatch"
        )
    payload["manifest_hash"] = stored_hash
    if payload.get("protocol_sha256") != protocol_sha256:
        raise ValueError(
            "root-infrastructure-stress protocol SHA256 mismatch"
        )
    if payload.get("config_sha256") != _sha256_file(config_path):
        raise ValueError(
            "root-infrastructure-stress config SHA256 mismatch"
        )
    if payload.get("expected_mode_counts") != {
        "normal": 25,
        "forced_deadline": 25,
    }:
        raise ValueError(
            "root-infrastructure-stress mode counts are not locked"
        )
    if (
        payload.get("observed_mode_counts")
        != payload["expected_mode_counts"]
        or payload.get("record_count") != 50
        or payload.get("gate_passed") is not True
    ):
        raise ValueError(
            "root-infrastructure-stress gate did not pass"
        )
    if (
        payload.get("runtime_provenance_lock", {}).get(
            "profile_images_locked"
        )
        is not True
    ):
        raise ValueError(
            "root-infrastructure-stress profile image lock failed"
        )
    input_snapshot_path = _validate_file_record(
        payload["input_snapshot"],
        output_dir,
        "root-infrastructure-stress.input_snapshot",
    )
    if (
        _sha256_file(input_snapshot_path)
        != root_stress["snapshot_sha256"]
    ):
        raise ValueError(
            "root-infrastructure-stress input snapshot mismatch"
        )
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(
            "root-infrastructure-stress records must be a list"
        )
    expected_keys = {
        (mode, repetition)
        for mode, count in (
            ("normal", root_stress["normal_repetitions"]),
            (
                "forced_deadline",
                root_stress["forced_deadline_repetitions"],
            ),
        )
        for repetition in range(int(count))
    }
    observed_keys = {
        (record.get("mode"), record.get("repetition"))
        for record in records
    }
    if observed_keys != expected_keys or len(records) != len(expected_keys):
        raise ValueError(
            "root-infrastructure-stress record schedule mismatch"
        )
    for index, record in enumerate(records):
        if record.get("gate_passed") is not True:
            raise ValueError(
                f"root-infrastructure-stress record {index} failed"
            )
        mode = str(record["mode"])
        cap_field = (
            "normal_per_simulation_cap_ms"
            if mode == "normal"
            else "forced_deadline_per_simulation_cap_ms"
        )
        if (
            record.get("rollout_seed") != root_stress["planning_seed"]
            or record.get("per_simulation_cap_ms")
            != root_stress[cap_field]
        ):
            raise ValueError(
                f"root-infrastructure-stress record {index} "
                "configuration mismatch"
            )
        validated_paths = {}
        for field in ("run", "run_manifest", "log"):
            validated_paths[field] = _validate_file_record(
                record[field],
                output_dir,
                f"root-infrastructure-stress.records[{index}].{field}",
            )
        run = json.loads(
            validated_paths["run"].read_text(encoding="utf-8")
        )
        recomputed_checks = {
            "pre_barrier_passed": (
                record.get("pre_barrier", {}).get("passed") is True
            ),
            "post_barrier_passed": (
                record.get("post_barrier", {}).get("passed") is True
            ),
            "artifacts_present": True,
            **_root_stress_run_checks(
                run,
                mode=mode,
                returncode=int(record["returncode"]),
            ),
            "provenance_valid": (
                record.get("provenance", {}).get("valid") is True
            ),
        }
        if (
            record.get("checks") != recomputed_checks
            or not all(recomputed_checks.values())
        ):
            raise ValueError(
                f"root-infrastructure-stress record {index} "
                "semantic checks mismatch"
            )
    if payload.get("final_barrier", {}).get("passed") is not True:
        raise ValueError(
            "root-infrastructure-stress final barrier failed"
        )
    return payload


def _capture_attempt(
    config: Mapping[str, object],
    candidate: Mapping[str, object],
    profiles: dict[str, dict],
    *,
    output_dir: Path,
    attempt_index: int,
    expected_provenance: Mapping[str, object],
) -> dict:
    topology = str(candidate["topology"])
    state_seed = int(candidate["state_seed"])
    item_key = (
        f"{topology}/seed-{state_seed}/capture-{attempt_index:02d}"
    )
    stem = (
        f"{topology}_seed{state_seed}_attempt{attempt_index:02d}"
    )
    output_path = output_dir / "capture" / f"{stem}.json"
    snapshot_path = output_dir / "snapshots" / f"{stem}.pkl"
    log_path = output_dir / "logs" / "capture" / f"{stem}.log"
    pre_barrier = _barrier(
        profiles,
        phase="before_capture",
        item_key=item_key,
    )
    if pre_barrier["passed"] is not True:
        raise RuntimeError(
            f"pre-capture quiescence failed: {item_key}"
        )
    execution = _run_root(
        _root_arguments(
            config,
            candidate,
            snapshot_path=snapshot_path,
            rollout_seed=int(candidate["planning_seed"]),
            capture_only=True,
        ),
        output_path=output_path,
        log_path=log_path,
    )
    post_barrier = _barrier(
        profiles,
        phase="after_capture",
        item_key=item_key,
    )
    if post_barrier["passed"] is not True:
        raise RuntimeError(
            f"post-capture quiescence failed: {item_key}"
        )
    if (
        execution["returncode"] != 0
        or not output_path.is_file()
        or not execution["manifest_path"].is_file()
    ):
        raise RuntimeError(
            f"capture did not produce auditable output: {item_key}"
        )
    capture = json.loads(output_path.read_text(encoding="utf-8"))
    if capture.get("schema_version") != ELIGIBILITY_SCHEMA_VERSION:
        raise ValueError(f"invalid capture schema: {item_key}")
    if capture.get("eligible") is True:
        eligibility = snapshot_eligibility(
            capture,
            expected_topology=topology,
            expected_state_seed=state_seed,
        )
        if eligibility["eligible"] is not True:
            raise ValueError(
                f"invalid eligible capture {item_key}: "
                f"{eligibility['reasons']!r}"
            )
        if not snapshot_path.is_file():
            raise ValueError(
                f"eligible capture lacks snapshot: {item_key}"
            )
        snapshot_record = _file_record(
            snapshot_path,
            output_dir,
        )
        if (
            snapshot_record["sha256"]
            != eligibility["snapshot_sha256"]
        ):
            raise ValueError(
                f"snapshot hash mismatch: {item_key}"
            )
    else:
        eligibility = {
            "eligible": False,
            "reasons": list(capture.get("reasons") or []),
            "semantic_signature": None,
        }
        snapshot_record = None
        if snapshot_path.exists():
            raise ValueError(
                f"ineligible capture wrote snapshot: {item_key}"
            )
    provenance = _root_manifest_provenance(
        execution["manifest_path"],
        run_sha256=_sha256_file(output_path),
        snapshot_sha256=(
            snapshot_record["sha256"]
            if snapshot_record is not None
            else None
        ),
        profile_sha256=str(
            config["profile_config"]["sha256"]
        ),
        expected_provenance=expected_provenance,
    )
    if provenance["valid"] is not True:
        raise ValueError(
            f"capture provenance is invalid: {item_key}"
        )
    return {
        "attempt_index": attempt_index,
        "item_key": item_key,
        "eligible": eligibility["eligible"],
        "reasons": eligibility["reasons"],
        "semantic_signature": eligibility.get(
            "semantic_signature"
        ),
        "capture": _file_record(output_path, output_dir),
        "capture_manifest": _file_record(
            execution["manifest_path"],
            output_dir,
        ),
        "log": _file_record(log_path, output_dir),
        "snapshot": snapshot_record,
        "pre_barrier": pre_barrier,
        "post_barrier": post_barrier,
        "provenance": provenance,
    }


def _capture_repeatability(
    attempts: list[Mapping[str, object]],
) -> dict:
    if len(attempts) < 2:
        raise ValueError(
            "capture repeatability requires at least two attempts"
        )
    all_eligible = all(
        attempt.get("eligible") is True for attempt in attempts
    )
    signatures = {
        attempt.get("semantic_signature")
        for attempt in attempts
        if attempt.get("eligible") is True
    }
    repeatable = all_eligible and len(signatures) == 1
    reasons = []
    if not all_eligible:
        reasons.append("capture_repetition_ineligible")
        reasons.extend(
            f"attempt_{int(attempt['attempt_index']):02d}:{reason}"
            for attempt in attempts
            for reason in attempt.get("reasons", [])
        )
    elif len(signatures) != 1:
        reasons.append("semantic_signature_mismatch")
    return {
        "eligible": repeatable,
        "reasons": reasons,
        "semantic_signature": (
            next(iter(signatures)) if repeatable else None
        ),
    }


def _capture_phase(
    config: Mapping[str, object],
    *,
    config_path: Path,
    protocol_sha256: str,
    output_dir: Path,
    require_stress: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    if require_stress:
        _load_stress_manifest(
            output_dir,
            config_path=config_path,
            protocol_sha256=protocol_sha256,
        )
        if "root_infrastructure_stress" in config:
            _load_root_stress_manifest(
                output_dir,
                config_path=config_path,
                protocol_sha256=protocol_sha256,
            )
    if (output_dir / "cohort_manifest.json").exists():
        raise FileExistsError(
            "refusing to overwrite cohort manifest"
        )
    for name in (
        "capture",
        "snapshots",
        "logs/capture",
    ):
        (output_dir / name).mkdir(parents=True, exist_ok=False)
    profiles = _profile_config(config)
    expected_provenance = _runtime_provenance(config)
    target = int(
        config["cohort"]["target_eligible_per_topology"]
    )
    selected_by_topology = {
        str(item["name"]): []
        for item in config["cohort"]["topologies"]
    }
    candidate_records = []
    candidates_by_topology = {}
    for candidate in publication_candidates(config):
        candidates_by_topology.setdefault(
            candidate["topology"],
            [],
        ).append(candidate)

    for topology in selected_by_topology:
        for candidate in candidates_by_topology[topology]:
            if len(selected_by_topology[topology]) >= target:
                break
            state_seed = int(candidate["state_seed"])
            item_key = f"{topology}/seed-{state_seed}"
            attempts = [
                _capture_attempt(
                    config,
                    candidate,
                    profiles,
                    output_dir=output_dir,
                    attempt_index=attempt_index,
                    expected_provenance=expected_provenance,
                )
                for attempt_index in range(
                    1,
                    int(config["snapshot_capture"]["repetitions"])
                    + 1,
                )
            ]
            repeatability = _capture_repeatability(attempts)
            repeatable = repeatability["eligible"]
            primary = attempts[0] if repeatable else None
            record = {
                **candidate,
                "item_key": item_key,
                "eligible": repeatable,
                "reasons": repeatability["reasons"],
                "selected": repeatable,
                "capture_repeatability_passed": repeatable,
                "semantic_signature": repeatability[
                    "semantic_signature"
                ],
                "capture": (
                    primary["capture"] if primary else None
                ),
                "capture_manifest": (
                    primary["capture_manifest"] if primary else None
                ),
                "snapshot": (
                    primary["snapshot"] if primary else None
                ),
                "capture_repetitions": attempts,
            }
            candidate_records.append(record)
            with (output_dir / "candidate_log.jsonl").open(
                "a",
                encoding="utf-8",
            ) as log:
                log.write(_canonical_json(record) + "\n")
                log.flush()
                os.fsync(log.fileno())
            if repeatable:
                selected_by_topology[topology].append(record)

    checks = {
        "target_count_per_topology": all(
            len(records) == target
            for records in selected_by_topology.values()
        ),
        "selection_is_ordered": all(
            [
                record["state_seed"]
                for record in selected_by_topology[topology]
            ]
            == sorted(
                record["state_seed"]
                for record in selected_by_topology[topology]
            )
            for topology in selected_by_topology
        ),
        "all_selected_are_eligible": all(
            record["eligible"] is True
            for records in selected_by_topology.values()
            for record in records
        ),
        "all_selected_are_capture_repeatable": all(
            record["capture_repeatability_passed"] is True
            for records in selected_by_topology.values()
            for record in records
        ),
        "all_capture_provenance_valid": all(
            attempt["provenance"]["valid"] is True
            for records in selected_by_topology.values()
            for record in records
            for attempt in record["capture_repetitions"]
        ),
    }
    selected = [
        {
            "family": record["family"],
            "topology": record["topology"],
            "topology_code": record["topology_code"],
            "map_spec": record["map_spec"],
            "state_seed": record["state_seed"],
            "planning_seed": record["planning_seed"],
            "heldout_seed": record["heldout_seed"],
            "snapshot": record["snapshot"],
            "capture": record["capture"],
            "capture_manifest": record["capture_manifest"],
            "semantic_signature": record["semantic_signature"],
            "capture_repetitions": record[
                "capture_repetitions"
            ],
        }
        for topology in selected_by_topology
        for record in selected_by_topology[topology]
    ]
    manifest = {
        "schema_version": COHORT_MANIFEST_SCHEMA_VERSION,
        "protocol_sha256": protocol_sha256,
        "config": {
            "path": str(config_path.resolve()),
            "sha256": _sha256_file(config_path),
        },
        "candidate_count": len(candidate_records),
        "selected_count": len(selected),
        "target_per_topology": target,
        "checks": checks,
        "gate_passed": all(checks.values()),
        "selected": selected,
        "candidate_log": _file_record(
            output_dir / "candidate_log.jsonl",
            output_dir,
        ),
    }
    manifest["manifest_hash"] = _sha256_text(
        _canonical_json(manifest)
    )
    _atomic_write_json(
        output_dir / "cohort_manifest.json",
        manifest,
    )
    if not manifest["gate_passed"]:
        raise SystemExit(1)
    return manifest


def _load_cohort_manifest(
    output_dir: Path,
    *,
    config_path: Path,
    protocol_sha256: str,
) -> dict:
    path = output_dir / "cohort_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version")
        != COHORT_MANIFEST_SCHEMA_VERSION
    ):
        raise ValueError("unsupported cohort manifest schema")
    stored_hash = manifest.pop("manifest_hash", None)
    if stored_hash != _sha256_text(_canonical_json(manifest)):
        raise ValueError("cohort manifest hash mismatch")
    manifest["manifest_hash"] = stored_hash
    if manifest.get("protocol_sha256") != protocol_sha256:
        raise ValueError("cohort protocol SHA256 mismatch")
    if (
        manifest.get("config", {}).get("sha256")
        != _sha256_file(config_path)
    ):
        raise ValueError("cohort config SHA256 mismatch")
    _validate_file_record(
        manifest["candidate_log"],
        output_dir,
        "candidate_log",
    )
    if manifest.get("gate_passed") is not True:
        raise ValueError("cohort manifest did not pass its gate")
    selected = manifest.get("selected")
    if not isinstance(selected, list) or len(selected) != 40:
        raise ValueError("cohort must contain exactly 40 clusters")
    for index, record in enumerate(selected):
        semantic_signature = _require_sha256(
            record.get("semantic_signature"),
            f"selected[{index}].semantic_signature",
        )
        _validate_file_record(
            record["snapshot"],
            output_dir,
            f"selected[{index}].snapshot",
        )
        _validate_file_record(
            record["capture"],
            output_dir,
            f"selected[{index}].capture",
        )
        _validate_file_record(
            record["capture_manifest"],
            output_dir,
            f"selected[{index}].capture_manifest",
        )
        repetitions = record.get("capture_repetitions")
        if not isinstance(repetitions, list) or len(repetitions) != 2:
            raise ValueError(
                f"selected[{index}] must contain two captures"
            )
        for attempt_index, attempt in enumerate(repetitions):
            if (
                attempt.get("eligible") is not True
                or attempt.get("semantic_signature")
                != semantic_signature
            ):
                raise ValueError(
                    f"selected[{index}] capture repeatability mismatch"
                )
            for field in (
                "snapshot",
                "capture",
                "capture_manifest",
                "log",
            ):
                _validate_file_record(
                    attempt[field],
                    output_dir,
                    f"selected[{index}]."
                    f"capture_repetitions[{attempt_index}].{field}",
                )
            for field in ("pre_barrier", "post_barrier"):
                if attempt.get(field, {}).get("passed") is not True:
                    raise ValueError(
                        f"selected[{index}] capture {field} failed"
                    )
            if attempt.get("provenance", {}).get("valid") is not True:
                raise ValueError(
                    f"selected[{index}] capture provenance failed"
                )
        if (
            record["snapshot"] != repetitions[0]["snapshot"]
            or record["capture"] != repetitions[0]["capture"]
            or record["capture_manifest"]
            != repetitions[0]["capture_manifest"]
        ):
            raise ValueError(
                f"selected[{index}] primary capture mismatch"
            )
    return manifest


def _run_phase(
    role: str,
    config: Mapping[str, object],
    *,
    config_path: Path,
    protocol_sha256: str,
    output_dir: Path,
) -> dict:
    if role not in {"planning", "heldout"}:
        raise ValueError(f"unsupported run phase: {role!r}")
    cohort_manifest = _load_cohort_manifest(
        output_dir,
        config_path=config_path,
        protocol_sha256=protocol_sha256,
    )
    phase_dir = output_dir / role
    log_dir = output_dir / "logs" / role
    phase_dir.mkdir(parents=True, exist_ok=False)
    log_dir.mkdir(parents=True, exist_ok=False)
    profiles = _profile_config(config)
    records = []
    for selected in cohort_manifest["selected"]:
        topology = str(selected["topology"])
        state_seed = int(selected["state_seed"])
        item_key = f"{topology}/seed-{state_seed}/{role}"
        stem = f"{topology}_seed{state_seed}"
        output_path = phase_dir / f"{stem}.json"
        log_path = log_dir / f"{stem}.log"
        snapshot_path = _validate_file_record(
            selected["snapshot"],
            output_dir,
            f"{item_key}.snapshot",
        )
        rollout_seed = int(selected[f"{role}_seed"])
        pre_barrier = _barrier(
            profiles,
            phase=f"before_{role}",
            item_key=item_key,
        )
        if pre_barrier["passed"] is not True:
            raise RuntimeError(
                f"pre-{role} quiescence failed: {item_key}"
            )
        execution = _run_root(
            _root_arguments(
                config,
                selected,
                snapshot_path=snapshot_path,
                rollout_seed=rollout_seed,
                capture_only=False,
            ),
            output_path=output_path,
            log_path=log_path,
        )
        post_barrier = _barrier(
            profiles,
            phase=f"after_{role}",
            item_key=item_key,
        )
        if post_barrier["passed"] is not True:
            raise RuntimeError(
                f"post-{role} quiescence failed: {item_key}"
            )
        if (
            not output_path.is_file()
            or not execution["manifest_path"].is_file()
        ):
            raise RuntimeError(
                f"{role} did not produce auditable output: {item_key}"
            )
        run = json.loads(output_path.read_text(encoding="utf-8"))
        if run.get("schema_version") != ROOT_RUN_SCHEMA_VERSION:
            raise ValueError(f"invalid {role} run schema: {item_key}")
        if role == "planning":
            scoring = planning_selection(
                run,
                episode_cap=float(
                    config["cohort"]["episode_cap"]
                ),
            )
        else:
            scoring = heldout_profile_costs(
                run,
                episode_cap=float(
                    config["cohort"]["episode_cap"]
                ),
            )
        records.append(
            {
                "topology": topology,
                "state_seed": state_seed,
                "returncode": execution["returncode"],
                "elapsed_ms": execution["elapsed_ms"],
                "run": _file_record(output_path, output_dir),
                "run_manifest": _file_record(
                    execution["manifest_path"],
                    output_dir,
                ),
                "log": _file_record(log_path, output_dir),
                "pre_barrier": pre_barrier,
                "post_barrier": post_barrier,
                "scoring": scoring,
            }
        )

    phase_manifest = {
        "schema_version": PHASE_MANIFEST_SCHEMA_VERSION,
        "phase": role,
        "protocol_sha256": protocol_sha256,
        "config_sha256": _sha256_file(config_path),
        "cohort_manifest_sha256": _sha256_file(
            output_dir / "cohort_manifest.json"
        ),
        "record_count": len(records),
        "records": records,
    }
    phase_manifest["manifest_hash"] = _sha256_text(
        _canonical_json(phase_manifest)
    )
    _atomic_write_json(
        output_dir / f"{role}_manifest.json",
        phase_manifest,
    )
    return phase_manifest


def _load_phase_manifest(
    role: str,
    output_dir: Path,
    *,
    protocol_sha256: str,
    config_sha256: str,
) -> dict:
    path = output_dir / f"{role}_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("schema_version")
        != PHASE_MANIFEST_SCHEMA_VERSION
        or payload.get("phase") != role
    ):
        raise ValueError(f"invalid {role} phase manifest")
    stored_hash = payload.pop("manifest_hash", None)
    if stored_hash != _sha256_text(_canonical_json(payload)):
        raise ValueError(f"{role} phase manifest hash mismatch")
    payload["manifest_hash"] = stored_hash
    if payload.get("protocol_sha256") != protocol_sha256:
        raise ValueError(f"{role} protocol SHA256 mismatch")
    if payload.get("config_sha256") != config_sha256:
        raise ValueError(f"{role} config SHA256 mismatch")
    if payload.get("record_count") != 40:
        raise ValueError(f"{role} phase must contain 40 records")
    for index, record in enumerate(payload["records"]):
        for field in ("run", "run_manifest", "log"):
            _validate_file_record(
                record[field],
                output_dir,
                f"{role}[{index}].{field}",
            )
        for field in ("pre_barrier", "post_barrier"):
            if record.get(field, {}).get("passed") is not True:
                raise ValueError(
                    f"{role}[{index}] {field} did not pass"
                )
    return payload


def _root_manifest_provenance(
    path: Path,
    *,
    run_sha256: str,
    snapshot_sha256: str | None,
    profile_sha256: str,
    expected_provenance: Mapping[str, object],
) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected_commits = expected_provenance["commits"]
    expected_images = expected_provenance["images"]
    checks = {
        "schema": (
            manifest.get("manifest_schema_version")
            == "skycausal.run-manifest.v1"
        ),
        "git_clean": manifest.get("git", {}).get("dirty") is False,
        "git_full_commit": (
            len(str(manifest.get("git", {}).get("commit"))) == 40
        ),
        "git_commit_locked": (
            manifest.get("git", {}).get("commit")
            == expected_commits["skyengine"]
        ),
        "source_commits": all(
            len(str(manifest.get("source_commits", {}).get(name))) == 40
            for name in ("fjsp", "mapf")
        ),
        "source_commits_locked": all(
            manifest.get("source_commits", {}).get(name)
            == expected_commits[name]
            for name in ("fjsp", "mapf")
        ),
        "image_digests": all(
            str(manifest.get("images", {}).get(name)).startswith(
                "sha256:"
            )
            for name in expected_images
        ),
        "image_digests_locked": all(
            manifest.get("images", {}).get(name)
            == expected_images[name]
            for name in expected_images
        ),
        "run_output_bound": any(
            record.get("sha256") == run_sha256
            for record in manifest.get("outputs") or []
        ),
        "snapshot_input_bound": (
            snapshot_sha256 is None
            or any(
                record.get("sha256") == snapshot_sha256
                for record in manifest.get("inputs") or []
            )
        ),
        "profile_input_bound": any(
            record.get("sha256") == profile_sha256
            for record in manifest.get("inputs") or []
        ),
    }
    return {
        "valid": all(checks.values()),
        "checks": checks,
        "git": manifest.get("git"),
        "source_commits": manifest.get("source_commits"),
        "images": manifest.get("images"),
        "expected": dict(expected_provenance),
    }


def _pair_manifest_phase(
    config: Mapping[str, object],
    *,
    config_path: Path,
    protocol_sha256: str,
    output_dir: Path,
) -> dict:
    config_sha256 = _sha256_file(config_path)
    expected_provenance = _runtime_provenance(config)
    stress = _load_stress_manifest(
        output_dir,
        config_path=config_path,
        protocol_sha256=protocol_sha256,
    )
    if stress.get("runtime_provenance_lock") != expected_provenance:
        raise ValueError(
            "deadline-stress runtime provenance lock mismatch"
        )
    root_stress = None
    if "root_infrastructure_stress" in config:
        root_stress = _load_root_stress_manifest(
            output_dir,
            config_path=config_path,
            protocol_sha256=protocol_sha256,
        )
        if (
            root_stress.get("runtime_provenance_lock")
            != expected_provenance
        ):
            raise ValueError(
                "root-infrastructure-stress runtime provenance "
                "lock mismatch"
            )
    cohort = _load_cohort_manifest(
        output_dir,
        config_path=config_path,
        protocol_sha256=protocol_sha256,
    )
    planning = _load_phase_manifest(
        "planning",
        output_dir,
        protocol_sha256=protocol_sha256,
        config_sha256=config_sha256,
    )
    heldout = _load_phase_manifest(
        "heldout",
        output_dir,
        protocol_sha256=protocol_sha256,
        config_sha256=config_sha256,
    )
    planning_by_key = {
        (record["topology"], record["state_seed"]): record
        for record in planning["records"]
    }
    heldout_by_key = {
        (record["topology"], record["state_seed"]): record
        for record in heldout["records"]
    }
    pairs = []
    for selected in cohort["selected"]:
        key = (selected["topology"], selected["state_seed"])
        planning_record = planning_by_key.pop(key)
        heldout_record = heldout_by_key.pop(key)
        snapshot_sha256 = selected["snapshot"]["sha256"]
        provenance = {}
        for role, record in (
            ("planning", planning_record),
            ("heldout", heldout_record),
        ):
            run_path = _validate_file_record(
                record["run"],
                output_dir,
                f"{key}.{role}.run",
            )
            manifest_path = _validate_file_record(
                record["run_manifest"],
                output_dir,
                f"{key}.{role}.manifest",
            )
            provenance[role] = _root_manifest_provenance(
                manifest_path,
                run_sha256=_sha256_file(run_path),
                snapshot_sha256=snapshot_sha256,
                profile_sha256=str(
                    config["profile_config"]["sha256"]
                ),
                expected_provenance=expected_provenance,
            )
        pairs.append(
            {
                "topology": key[0],
                "state_seed": key[1],
                "snapshot": selected["snapshot"],
                "planning": planning_record["run"],
                "planning_manifest": planning_record["run_manifest"],
                "planning_log": planning_record["log"],
                "heldout": heldout_record["run"],
                "heldout_manifest": heldout_record["run_manifest"],
                "heldout_log": heldout_record["log"],
                "provenance": provenance,
                "provenance_valid": all(
                    item["valid"] for item in provenance.values()
                ),
            }
        )
    if planning_by_key or heldout_by_key:
        raise ValueError("phase manifests contain unmatched records")
    payload = {
        "schema_version": PAIR_MANIFEST_SCHEMA_VERSION,
        "protocol_sha256": protocol_sha256,
        "config": {
            "path": str(config_path.resolve()),
            "sha256": config_sha256,
        },
        "deadline_stress_manifest": _file_record(
            output_dir / "stress_manifest.json",
            output_dir,
        ),
        **(
            {
                "root_stress_manifest": _file_record(
                    output_dir / "root_stress_manifest.json",
                    output_dir,
                )
            }
            if root_stress is not None
            else {}
        ),
        "cohort_manifest": _file_record(
            output_dir / "cohort_manifest.json",
            output_dir,
        ),
        "planning_manifest": _file_record(
            output_dir / "planning_manifest.json",
            output_dir,
        ),
        "heldout_manifest": _file_record(
            output_dir / "heldout_manifest.json",
            output_dir,
        ),
        "pair_count": len(pairs),
        "all_provenance_valid": all(
            pair["provenance_valid"] for pair in pairs
        ),
        "runtime_provenance_lock": expected_provenance,
        "pairs": pairs,
    }
    payload["manifest_hash"] = _sha256_text(
        _canonical_json(payload)
    )
    _atomic_write_json(
        output_dir / "pair_manifest.json",
        payload,
    )
    if payload["all_provenance_valid"] is not True:
        raise SystemExit(1)
    return payload


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        required=True,
        choices=(
            "deadline-stress",
            "root-infrastructure-stress",
            "capture",
            "planning",
            "heldout",
            "pair-manifest",
        ),
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--allow-implementation-gate",
        action="store_true",
        help="Only for development preflight, never formal data.",
    )
    args = parser.parse_args()
    _require_sha256(args.protocol_sha256, "protocol_sha256")
    return args


def main() -> None:
    args = _arguments()
    config = load_publication_config(
        args.config,
        require_frozen=not args.allow_implementation_gate,
    )
    if args.phase == "deadline-stress":
        result = _stress_phase(
            config,
            config_path=args.config,
            protocol_sha256=args.protocol_sha256,
            output_dir=args.output_dir,
        )
        count = result["request_count"]
    elif args.phase == "root-infrastructure-stress":
        result = _root_stress_phase(
            config,
            config_path=args.config,
            protocol_sha256=args.protocol_sha256,
            output_dir=args.output_dir,
        )
        count = result["record_count"]
    elif args.phase == "capture":
        result = _capture_phase(
            config,
            config_path=args.config,
            protocol_sha256=args.protocol_sha256,
            output_dir=args.output_dir,
            require_stress=not args.allow_implementation_gate,
        )
        count = result["selected_count"]
    elif args.phase in {"planning", "heldout"}:
        result = _run_phase(
            args.phase,
            config,
            config_path=args.config,
            protocol_sha256=args.protocol_sha256,
            output_dir=args.output_dir,
        )
        count = result["record_count"]
    else:
        result = _pair_manifest_phase(
            config,
            config_path=args.config,
            protocol_sha256=args.protocol_sha256,
            output_dir=args.output_dir,
        )
        count = result["pair_count"]
    print(
        json.dumps(
            {
                "phase": args.phase,
                "record_count": count,
                "output_dir": str(args.output_dir.resolve()),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
