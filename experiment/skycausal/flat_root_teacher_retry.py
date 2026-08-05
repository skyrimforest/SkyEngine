#!/usr/bin/env python3
"""Auditable full-group retry orchestration for Flat Root Teacher v2."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from experiment.skycausal.reproducibility import sha256_file


ATTEMPT_BUNDLE_SCHEMA_VERSION = (
    "skycausal.flat-root-teacher-attempt-bundle.v1"
)
MAX_FULL_GROUP_ATTEMPTS = 2
QUIESCENCE_TIMEOUT_MS = 5000
QUIESCENCE_POLL_MS = 10
QUIESCENCE_STABLE_SAMPLES = 3
PROFILE_CONFIG_SHA256 = (
    "b6e35b5281d7a1bce0c83500e5f41ab3206489fb17ddf08d1b6684e41f4422ce"
)

_DEPENDENT_FAILURE_CHECKS = {
    "root_coverage_complete",
    "selected_lowest_mean_cost",
    "all_services_quiescent",
}
_RETRYABLE_ATTEMPT_STATUSES = {"hard_deadline"}


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        _canonical_json(dict(value)) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def health_is_quiescent(health: Mapping[str, Any]) -> bool:
    if set(health) != {"fjsp", "mapf"}:
        return False
    for component in ("fjsp", "mapf"):
        services = health.get(component)
        if not isinstance(services, Mapping) or not services:
            return False
        for payload in services.values():
            if not isinstance(payload, Mapping):
                return False
            if payload.get("status") != "ok":
                return False
            if int(payload.get("active_request_count", -1)) != 0:
                return False
            if (
                component == "mapf"
                and int(payload.get("session_count", -1)) != 0
            ):
                return False
    return True


def wait_for_quiescence(
    profiles: dict[str, dict],
    *,
    timeout_ms: int = QUIESCENCE_TIMEOUT_MS,
    poll_ms: int = QUIESCENCE_POLL_MS,
    stable_samples: int = QUIESCENCE_STABLE_SAMPLES,
    health_reader: Callable[[dict[str, dict]], dict] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    if timeout_ms <= 0 or poll_ms <= 0 or stable_samples <= 0:
        raise ValueError("quiescence settings must be positive")
    if health_reader is None:
        from experiment.skycausal.run_joint_profile_headroom import (
            _health_check,
        )

        health_reader = _health_check
    started = clock()
    deadline = started + timeout_ms / 1000.0
    consecutive = 0
    sample_count = 0
    latest: dict[str, Any] = {}
    errors = []
    while clock() <= deadline:
        sample_count += 1
        try:
            latest = health_reader(profiles)
            if health_is_quiescent(latest):
                consecutive += 1
                if consecutive >= stable_samples:
                    return {
                        "status": "quiescent",
                        "passed": True,
                        "timeout_ms": timeout_ms,
                        "poll_ms": poll_ms,
                        "required_stable_samples": stable_samples,
                        "observed_stable_samples": consecutive,
                        "sample_count": sample_count,
                        "elapsed_ms": (clock() - started) * 1000.0,
                        "final_health": latest,
                        "errors": errors,
                    }
            else:
                consecutive = 0
        except Exception as exc:
            consecutive = 0
            errors.append(f"{type(exc).__name__}: {exc}")
        sleep(poll_ms / 1000.0)
    return {
        "status": "quiescence_timeout",
        "passed": False,
        "timeout_ms": timeout_ms,
        "poll_ms": poll_ms,
        "required_stable_samples": stable_samples,
        "observed_stable_samples": consecutive,
        "sample_count": sample_count,
        "elapsed_ms": (clock() - started) * 1000.0,
        "final_health": latest,
        "errors": errors,
    }


def _all_attempts(run: Mapping[str, Any]) -> list[dict]:
    decision = run.get("decision")
    if not isinstance(decision, Mapping):
        return []
    evaluations = decision.get("evaluations")
    if not isinstance(evaluations, list):
        return []
    attempts = []
    for evaluation in evaluations:
        if not isinstance(evaluation, Mapping):
            continue
        raw_attempts = evaluation.get("simulation_attempts")
        if isinstance(raw_attempts, list):
            attempts.extend(
                dict(attempt)
                for attempt in raw_attempts
                if isinstance(attempt, Mapping)
            )
    return attempts


def classify_root_run(run: Mapping[str, Any]) -> dict:
    gate_checks = run.get("gate_checks")
    if not isinstance(gate_checks, Mapping):
        return {
            "classification": "nonretryable_invalid_gate_payload",
            "retryable": False,
            "accepted": False,
            "reasons": ["gate_checks_missing"],
        }
    if run.get("gate_passed") is True:
        if not gate_checks or not all(
            value is True for value in gate_checks.values()
        ):
            return {
                "classification": "nonretryable_inconsistent_gate",
                "retryable": False,
                "accepted": False,
                "reasons": ["gate_passed_with_failed_check"],
            }
        return {
            "classification": "accepted",
            "retryable": False,
            "accepted": True,
            "reasons": [],
        }

    attempts = _all_attempts(run)
    if not attempts:
        return {
            "classification": "nonretryable_missing_attempts",
            "retryable": False,
            "accepted": False,
            "reasons": ["simulation_attempts_missing"],
        }
    accepted_backup_count = sum(
        attempt.get("accepted_for_backup") is True for attempt in attempts
    )
    decision = run.get("decision")
    evaluations = (
        decision.get("evaluations")
        if isinstance(decision, Mapping)
        else None
    )
    completed_simulation_count = sum(
        int(evaluation.get("completed_simulations", 0))
        for evaluation in evaluations or ()
        if isinstance(evaluation, Mapping)
    )
    if accepted_backup_count or completed_simulation_count:
        return {
            "classification": "nonretryable_nonatomic_failure",
            "retryable": False,
            "accepted": False,
            "reasons": [
                f"accepted_backup_count={accepted_backup_count}",
                (
                    "completed_simulation_count="
                    f"{completed_simulation_count}"
                ),
            ],
        }

    failed_independent_checks = sorted(
        name
        for name, value in gate_checks.items()
        if value is not True and name not in _DEPENDENT_FAILURE_CHECKS
    )
    if failed_independent_checks:
        return {
            "classification": "nonretryable_semantic_gate_failure",
            "retryable": False,
            "accepted": False,
            "reasons": failed_independent_checks,
        }

    statuses = [str(attempt.get("status")) for attempt in attempts]
    retryable_statuses = sorted(
        set(statuses) & _RETRYABLE_ATTEMPT_STATUSES
    )
    if retryable_statuses:
        return {
            "classification": "retryable_atomic_hard_deadline",
            "retryable": True,
            "accepted": False,
            "reasons": retryable_statuses,
        }
    if (
        gate_checks.get("root_coverage_complete") is True
        and gate_checks.get("all_services_quiescent") is not True
    ):
        return {
            "classification": "retryable_postrun_quiescence",
            "retryable": True,
            "accepted": False,
            "reasons": ["all_services_quiescent"],
        }
    return {
        "classification": "nonretryable_unregistered_failure",
        "retryable": False,
        "accepted": False,
        "reasons": sorted(set(statuses)),
    }


def _metadata_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--family", default="j10")
    parser.add_argument("--fjsp-path", required=True)
    parser.add_argument("--topology", required=True)
    parser.add_argument("--map-spec", required=True)
    parser.add_argument("--profile-config", type=Path, required=True)
    parser.add_argument("--snapshot-artifact", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--planning-seed-base", type=int, required=True)
    parser.add_argument("--severity", default="high")
    parser.add_argument("--num-agv", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--due-factor", type=float, default=1.10)
    parser.add_argument(
        "--processing-time-preset",
        default="moderate_variance",
    )
    parser.add_argument("--rollout-horizon", default="terminal")
    parser.add_argument("--milestone-operations", type=int, default=5)
    parser.add_argument(
        "--execution-mode",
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
    return parser


def _seed_role(metadata: argparse.Namespace) -> str:
    topology_code = {"maze": 1, "maze-b": 2}.get(metadata.topology)
    if topology_code is None:
        raise ValueError(f"unsupported topology: {metadata.topology!r}")
    offset = topology_code * 10000 + metadata.seed
    expected = {
        2000000 + offset: "teacher_planning",
        3000000 + offset: "heldout_execution",
    }
    try:
        return expected[metadata.planning_seed_base]
    except KeyError as exc:
        raise ValueError(
            "planning seed does not match the frozen topology/state "
            "seed policy"
        ) from exc


def validate_protocol_root_arguments(
    metadata: argparse.Namespace,
    unknown_arguments: list[str],
) -> str:
    if unknown_arguments:
        raise ValueError(
            "unknown Root MC arguments: " + " ".join(unknown_arguments)
        )
    expected_map_name = {
        "maze": "medium-mazes-seed-0000",
        "maze-b": "medium-mazes-seed-0001",
    }.get(metadata.topology)
    expected = {
        "family": "j10",
        "fjsp_path": "/dataset/fjsp/J10P5M6.json",
        "map_spec": (
            f"{expected_map_name}@/dataset/mapf/medium_maps.yaml"
            if expected_map_name is not None
            else None
        ),
        "severity": "high",
        "num_agv": 4,
        "max_steps": 1000,
        "due_factor": 1.1,
        "processing_time_preset": "moderate_variance",
        "rollout_horizon": "terminal",
        "milestone_operations": 5,
        "execution_mode": "warm_profile_pool",
        "warmup_timeout_seconds": 30.0,
        "search_budget_ms": 12000,
        "per_simulation_cap_ms": 10000,
        "commit_reserve_ms": 100,
        "cancellation_grace_ms": 100,
        "simulation_limit": 6,
        "termination_grace_ms": 50,
    }
    mismatches = [
        f"{name}={getattr(metadata, name)!r}"
        for name, value in expected.items()
        if getattr(metadata, name) != value
    ]
    if mismatches:
        raise ValueError(
            "Root MC arguments do not match Teacher v2 protocol: "
            + ", ".join(mismatches)
        )
    if not 130 <= metadata.seed <= 149:
        raise ValueError("state seed is outside the frozen candidate range")
    if sha256_file(metadata.profile_config) != PROFILE_CONFIG_SHA256:
        raise ValueError("profile config hash does not match Teacher v2")
    if metadata.snapshot_artifact.name != (
        f"{metadata.topology}_seed{metadata.seed}.pkl"
    ):
        raise ValueError("snapshot filename does not match topology/seed")
    return _seed_role(metadata)


def _relative_file_record(path: Path, root: Path) -> dict:
    return {
        "path": str(path.relative_to(root)),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _bundle_payload(
    *,
    protocol_sha256: str,
    metadata: argparse.Namespace,
    snapshot_sha256: str,
    root_arguments: list[str],
    attempts: list[dict],
    barriers: list[dict],
    accepted_attempt_index: int | None,
    final_status: str,
) -> dict:
    payload = {
        "schema_version": ATTEMPT_BUNDLE_SCHEMA_VERSION,
        "protocol_sha256": protocol_sha256,
        "group_key": {
            "family": metadata.family,
            "topology": metadata.topology,
            "state_seed": metadata.seed,
            "rollout_seed": metadata.planning_seed_base,
            "seed_role": _seed_role(metadata),
            "snapshot_artifact": str(metadata.snapshot_artifact),
            "snapshot_artifact_sha256": snapshot_sha256,
        },
        "policy": {
            "max_full_group_attempts": MAX_FULL_GROUP_ATTEMPTS,
            "same_snapshot_required": True,
            "same_rollout_seed_required": True,
            "retry_scope": "entire_six_action_group",
            "retryable_attempt_statuses": sorted(
                _RETRYABLE_ATTEMPT_STATUSES
            ),
            "quiescence_timeout_ms": QUIESCENCE_TIMEOUT_MS,
            "quiescence_poll_ms": QUIESCENCE_POLL_MS,
            "quiescence_stable_samples": QUIESCENCE_STABLE_SAMPLES,
        },
        "root_command_arguments": root_arguments,
        "barriers": barriers,
        "attempts": attempts,
        "accepted_attempt_index": accepted_attempt_index,
        "final_status": final_status,
    }
    return {**payload, "bundle_hash": _canonical_sha256(payload)}


def validate_attempt_bundle(
    path: Path,
    *,
    expected_protocol_sha256: str | None = None,
) -> dict:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != ATTEMPT_BUNDLE_SCHEMA_VERSION:
        raise ValueError("unsupported attempt bundle schema")
    expected_hash = payload.get("bundle_hash")
    unsigned = {
        key: value for key, value in payload.items() if key != "bundle_hash"
    }
    if expected_hash != _canonical_sha256(unsigned):
        raise ValueError("attempt bundle hash mismatch")
    if (
        expected_protocol_sha256 is not None
        and payload.get("protocol_sha256") != expected_protocol_sha256
    ):
        raise ValueError("attempt bundle protocol hash mismatch")
    group_key = payload.get("group_key")
    expected_group_key_fields = {
        "family",
        "topology",
        "state_seed",
        "rollout_seed",
        "seed_role",
        "snapshot_artifact",
        "snapshot_artifact_sha256",
    }
    if (
        not isinstance(group_key, Mapping)
        or set(group_key) != expected_group_key_fields
    ):
        raise ValueError("attempt bundle group key fields are invalid")
    if group_key.get("seed_role") not in {
        "teacher_planning",
        "heldout_execution",
    }:
        raise ValueError("attempt bundle seed role is invalid")
    snapshot_sha256 = str(group_key.get("snapshot_artifact_sha256"))
    if (
        len(snapshot_sha256) != 64
        or any(value not in "0123456789abcdef" for value in snapshot_sha256)
    ):
        raise ValueError("attempt bundle snapshot SHA256 is invalid")
    policy = payload.get("policy")
    if not isinstance(policy, Mapping):
        raise ValueError("attempt bundle policy is missing")
    expected_policy = {
        "max_full_group_attempts": MAX_FULL_GROUP_ATTEMPTS,
        "same_snapshot_required": True,
        "same_rollout_seed_required": True,
        "retry_scope": "entire_six_action_group",
        "retryable_attempt_statuses": sorted(
            _RETRYABLE_ATTEMPT_STATUSES
        ),
        "quiescence_timeout_ms": QUIESCENCE_TIMEOUT_MS,
        "quiescence_poll_ms": QUIESCENCE_POLL_MS,
        "quiescence_stable_samples": QUIESCENCE_STABLE_SAMPLES,
    }
    if dict(policy) != expected_policy:
        raise ValueError("attempt bundle policy mismatch")
    attempts = payload.get("attempts")
    if (
        not isinstance(attempts, list)
        or len(attempts) > MAX_FULL_GROUP_ATTEMPTS
    ):
        raise ValueError("attempt bundle attempt count is invalid")
    barriers = payload.get("barriers")
    if not isinstance(barriers, list):
        raise ValueError("attempt bundle barriers are invalid")
    barrier_by_key = {}
    for barrier in barriers:
        if not isinstance(barrier, Mapping):
            raise ValueError("attempt bundle barrier must be a mapping")
        key = (barrier.get("phase"), barrier.get("attempt_index"))
        if key in barrier_by_key:
            raise ValueError("attempt bundle contains duplicate barriers")
        barrier_by_key[key] = dict(barrier)
    expected_barrier_keys = {
        (phase, index)
        for index in range(1, len(attempts) + 1)
        for phase in ("before_attempt", "after_attempt")
    }
    if attempts and set(barrier_by_key) != expected_barrier_keys:
        raise ValueError("attempt bundle barrier coverage mismatch")
    root = path.parent
    for index, attempt in enumerate(attempts, start=1):
        if attempt.get("attempt_index") != index:
            raise ValueError("attempt indices must be contiguous")
        pre_barrier = barrier_by_key[("before_attempt", index)]
        post_barrier_record = barrier_by_key[("after_attempt", index)]
        post_barrier = {
            key: value
            for key, value in post_barrier_record.items()
            if key not in {"phase", "attempt_index"}
        }
        if pre_barrier.get("passed") is not True:
            raise ValueError("executed attempt lacks pre-run quiescence")
        if attempt.get("post_attempt_barrier") != post_barrier:
            raise ValueError("attempt post-run barrier mismatch")
        for field_name in ("run", "manifest", "log"):
            record = attempt.get(field_name)
            if (
                record is None
                and field_name in {"run", "manifest"}
                and attempt.get("classification")
                == "nonretryable_source_run_missing"
            ):
                continue
            if not isinstance(record, Mapping):
                raise ValueError(f"attempt {field_name} record is missing")
            artifact_path = root / str(record.get("path"))
            if sha256_file(artifact_path) != record.get("sha256"):
                raise ValueError(f"attempt {field_name} hash mismatch")
        run_record = attempt.get("run")
        if isinstance(run_record, Mapping):
            run_path = root / str(run_record["path"])
            run = json.loads(run_path.read_text(encoding="utf-8"))
            observed = classify_root_run(run)
            classification = attempt.get("classification")
            post_passed = (
                isinstance(post_barrier, Mapping)
                and post_barrier.get("passed") is True
            )
            postrun_override = (
                observed["accepted"]
                and not post_passed
                and classification == "retryable_postrun_quiescence"
            )
            if (
                classification != observed["classification"]
                and not postrun_override
            ):
                raise ValueError("attempt classification mismatch")
            if attempt.get("accepted") is True and not post_passed:
                raise ValueError(
                    "accepted attempt lacks stable post-run quiescence"
                )
        if index > 1:
            previous = attempts[index - 2]
            previous_barrier = previous.get("post_attempt_barrier")
            if (
                previous.get("retryable") is not True
                or not isinstance(previous_barrier, Mapping)
                or previous_barrier.get("passed") is not True
            ):
                raise ValueError(
                    "second attempt requires retryable quiescent first "
                    "attempt"
                )
    accepted_index = payload.get("accepted_attempt_index")
    if accepted_index is None:
        if payload.get("final_status") == "accepted":
            raise ValueError("accepted bundle has no accepted attempt")
    else:
        if (
            not isinstance(accepted_index, int)
            or accepted_index < 1
            or accepted_index > len(attempts)
        ):
            raise ValueError("accepted attempt index is invalid")
        accepted = attempts[accepted_index - 1]
        if accepted.get("classification") != "accepted":
            raise ValueError("accepted attempt classification mismatch")
        if len(attempts) != accepted_index:
            raise ValueError("attempts continued after acceptance")
        if payload.get("final_status") != "accepted":
            raise ValueError("accepted bundle final status mismatch")
    return payload


def accepted_attempt_artifacts(
    path: Path,
    *,
    expected_protocol_sha256: str,
) -> tuple[Path, Path, dict]:
    path = Path(path)
    bundle = validate_attempt_bundle(
        path,
        expected_protocol_sha256=expected_protocol_sha256,
    )
    accepted_index = bundle.get("accepted_attempt_index")
    if accepted_index is None or bundle.get("final_status") != "accepted":
        raise ValueError("attempt bundle has no accepted complete group")
    attempt = bundle["attempts"][accepted_index - 1]
    root = path.parent
    run_path = root / attempt["run"]["path"]
    manifest_path = root / attempt["manifest"]["path"]
    return run_path, manifest_path, bundle


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run at most two auditable full-group Teacher attempts"
    )
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "root_arguments",
        nargs=argparse.REMAINDER,
        help="run_root_monte_carlo arguments after --",
    )
    args = parser.parse_args()
    if args.root_arguments and args.root_arguments[0] == "--":
        args.root_arguments = args.root_arguments[1:]
    if not args.root_arguments:
        parser.error("root arguments are required after --")
    if any(
        value == "--output" or value.startswith("--output=")
        for value in args.root_arguments
    ):
        parser.error("--output is owned by the retry orchestrator")
    if not (
        len(args.protocol_sha256) == 64
        and all(value in "0123456789abcdef" for value in args.protocol_sha256)
    ):
        parser.error("--protocol-sha256 must be lowercase SHA256")
    return args


def main() -> None:
    from experiment.skycausal.run_joint_profile_headroom import (
        _load_profile_config,
    )

    args = _arguments()
    metadata, unknown_arguments = _metadata_parser().parse_known_args(
        args.root_arguments
    )
    validate_protocol_root_arguments(metadata, unknown_arguments)
    if not metadata.snapshot_artifact.is_file():
        raise FileNotFoundError(
            "v2 requires a pre-existing frozen snapshot artifact: "
            f"{metadata.snapshot_artifact}"
        )
    snapshot_sha256 = sha256_file(metadata.snapshot_artifact)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    bundle_path = output_dir / "attempt_bundle.json"
    _, profiles = _load_profile_config(metadata.profile_config)

    attempts = []
    barriers = []
    accepted_attempt_index = None
    final_status = "no_attempt"
    for attempt_index in range(1, MAX_FULL_GROUP_ATTEMPTS + 1):
        pre_barrier = wait_for_quiescence(profiles)
        barriers.append(
            {
                "phase": "before_attempt",
                "attempt_index": attempt_index,
                **pre_barrier,
            }
        )
        if not pre_barrier["passed"]:
            final_status = "pre_attempt_quiescence_failed"
            break

        run_path = output_dir / f"attempt_{attempt_index:02d}.json"
        manifest_path = output_dir / (
            f"attempt_{attempt_index:02d}_manifest.json"
        )
        log_path = output_dir / f"attempt_{attempt_index:02d}.log"
        command = [
            sys.executable,
            "-m",
            "experiment.skycausal.run_root_monte_carlo",
            *args.root_arguments,
            "--output",
            str(run_path),
        ]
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
        if not run_path.is_file() or not manifest_path.is_file():
            post_barrier = wait_for_quiescence(profiles)
            barriers.append(
                {
                    "phase": "after_attempt",
                    "attempt_index": attempt_index,
                    **post_barrier,
                }
            )
            attempts.append(
                {
                    "attempt_index": attempt_index,
                    "returncode": completed.returncode,
                    "elapsed_ms": elapsed_ms,
                    "classification": "nonretryable_source_run_missing",
                    "retryable": False,
                    "accepted": False,
                    "run": None,
                    "manifest": None,
                    "log": _relative_file_record(log_path, output_dir),
                    "post_attempt_barrier": post_barrier,
                }
            )
            final_status = "source_run_missing"
            break

        run = json.loads(run_path.read_text(encoding="utf-8"))
        classification = classify_root_run(run)
        post_barrier = wait_for_quiescence(profiles)
        barriers.append(
            {
                "phase": "after_attempt",
                "attempt_index": attempt_index,
                **post_barrier,
            }
        )
        if classification["accepted"] and not post_barrier["passed"]:
            classification = {
                "classification": "retryable_postrun_quiescence",
                "retryable": True,
                "accepted": False,
                "reasons": ["stable_quiescence_barrier_failed"],
            }
        attempt_record = {
            "attempt_index": attempt_index,
            "returncode": completed.returncode,
            "elapsed_ms": elapsed_ms,
            **classification,
            "run": _relative_file_record(run_path, output_dir),
            "manifest": _relative_file_record(
                manifest_path,
                output_dir,
            ),
            "log": _relative_file_record(log_path, output_dir),
            "post_attempt_barrier": post_barrier,
        }
        attempts.append(attempt_record)
        if classification["accepted"]:
            accepted_attempt_index = attempt_index
            final_status = "accepted"
            break
        if not classification["retryable"]:
            final_status = classification["classification"]
            break
        if not post_barrier["passed"]:
            final_status = "post_attempt_quiescence_failed"
            break
        final_status = "retry_exhausted"

    bundle = _bundle_payload(
        protocol_sha256=args.protocol_sha256,
        metadata=metadata,
        snapshot_sha256=snapshot_sha256,
        root_arguments=args.root_arguments,
        attempts=attempts,
        barriers=barriers,
        accepted_attempt_index=accepted_attempt_index,
        final_status=final_status,
    )
    _atomic_write_json(bundle_path, bundle)
    validate_attempt_bundle(
        bundle_path,
        expected_protocol_sha256=args.protocol_sha256,
    )
    print(
        json.dumps(
            {
                "attempt_bundle": str(bundle_path),
                "bundle_hash": bundle["bundle_hash"],
                "attempt_count": len(attempts),
                "accepted_attempt_index": accepted_attempt_index,
                "final_status": final_status,
            },
            sort_keys=True,
        )
    )
    if final_status != "accepted":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
