"""Run a resumable paired online meta-search development cohort."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from experiment.skycausal.run_online_meta_episode import (
    _parse_assignments,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    payload_sha256,
)


COHORT_SCHEMA_VERSION = "skycausal.online-meta-cohort.v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG_DIR = (
    REPO_ROOT / "experiment/skycausal/manifests/fjsp"
)

_STRATEGIES = {
    "keep_current": ("keep_current", None),
    "fixed_cp_sat": ("fixed", "fjsp.cp_sat"),
    "fixed_de": ("fixed", "fjsp.de"),
    "fixed_pso": ("fixed", "fjsp.pso"),
    "successive_halving": ("successive_halving", None),
    "mcts": ("mcts", None),
    "mcts_calibrated": ("mcts_calibrated", None),
}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_verified_artifact(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    declared = payload.get("artifact_hash")
    unsigned = deepcopy(payload)
    unsigned.pop("artifact_hash", None)
    if declared != payload_sha256(unsigned):
        raise ValueError(f"artifact hash mismatch: {path}")
    episode = payload.get("episode")
    if not isinstance(episode, dict):
        raise ValueError(f"missing episode payload: {path}")
    result_hash = episode.get("result_hash")
    if result_hash is not None:
        unsigned_episode = deepcopy(episode)
        unsigned_episode.pop("result_hash", None)
        if result_hash != payload_sha256(unsigned_episode):
            raise ValueError(
                f"episode result hash mismatch: {path}"
            )
    return payload


def _artifact_record(
    *,
    path: Path,
    output_dir: Path,
    strategy: str,
    seed: int,
) -> dict:
    payload = _load_verified_artifact(path)
    episode = payload["episode"]
    if int(episode["seed"]) != int(seed):
        raise ValueError(f"artifact seed mismatch: {path}")
    allocator, fixed_solver_id = _STRATEGIES[strategy]
    if episode["allocator"] != allocator:
        raise ValueError(f"artifact allocator mismatch: {path}")
    if episode.get("fixed_solver_id") != fixed_solver_id:
        raise ValueError(f"artifact fixed solver mismatch: {path}")
    decision = episode.get("decision") or {}
    terminal = episode.get("episode") or {}
    return {
        "strategy": strategy,
        "allocator": allocator,
        "fixed_solver_id": fixed_solver_id,
        "seed": int(seed),
        "path": str(path.relative_to(output_dir)),
        "file_sha256": _file_sha256(path),
        "artifact_hash": payload["artifact_hash"],
        "status": payload["status"],
        "decision_status": decision.get("status"),
        "selected_action_id": decision.get("selected_action_id"),
        "selected_action_kind": decision.get(
            "selected_action_kind"
        ),
        "selected_solver_id": decision.get("selected_solver_id"),
        "event_timeline": (
            None
            if episode.get("target") is None
            else episode["target"].get("branch_step")
        ),
        "terminal_timeline": terminal.get("terminal_timeline"),
        "physical_advanced_steps": (
            decision.get("physical_clock") or {}
        ).get("advanced_steps"),
        "fallback_preserved_current_plan": decision.get(
            "fallback_preserved_current_plan"
        ),
    }


def _write_manifest(path: Path, payload: dict) -> None:
    unsigned = deepcopy(payload)
    unsigned.pop("cohort_hash", None)
    payload = {
        **unsigned,
        "cohort_hash": payload_sha256(unsigned),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _build_command(
    *,
    args,
    strategy: str,
    seed: int,
    output_path: Path,
) -> list[str]:
    allocator, fixed_solver_id = _STRATEGIES[strategy]
    command = [
        sys.executable,
        "-m",
        "experiment.skycausal.run_online_meta_instance",
        "--fjsp-path",
        str(args.fjsp_path),
        "--map-spec",
        str(args.map_spec),
        "--catalog-dir",
        str(args.catalog_dir),
        "--allocator",
        allocator,
        "--seed",
        str(seed),
        "--num-agv",
        str(args.num_agv),
        "--max-steps",
        str(args.max_steps),
        "--min-event-step",
        str(args.min_event_step),
        "--event-duration-steps",
        str(args.event_duration_steps),
        "--processing-time-preset",
        str(args.processing_time_preset),
        "--initial-fjsp-time-limit-seconds",
        str(args.initial_fjsp_time_limit_seconds),
        "--initial-fjsp-max-deterministic-time",
        str(args.initial_fjsp_max_deterministic_time),
        "--total-wall-ms",
        str(args.total_wall_ms),
        "--probe-schedule-ms",
        str(args.probe_schedule_ms),
        "--max-probes",
        str(args.max_probes),
        "--commit-reserve-ms",
        str(args.commit_reserve_ms),
        "--physical-step-ms",
        str(args.physical_step_ms),
        "--execution-value-mode",
        str(args.execution_value_mode),
        "--output",
        str(output_path),
    ]
    if fixed_solver_id is not None:
        command.extend(
            ["--fixed-solver-id", fixed_solver_id]
        )
    for value in args.endpoint:
        command.extend(["--endpoint", value])
    for value in args.image_digest:
        command.extend(["--image-digest", value])
    for value in args.minimum_informative_probe_ms:
        command.extend(
            ["--minimum-informative-probe-ms", value]
        )
    return command


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a paired online meta-search development cohort"
    )
    parser.add_argument("--fjsp-path", type=Path, required=True)
    parser.add_argument("--map-spec", required=True)
    parser.add_argument(
        "--catalog-dir",
        type=Path,
        default=DEFAULT_CATALOG_DIR,
    )
    parser.add_argument(
        "--endpoint",
        action="append",
        required=True,
    )
    parser.add_argument(
        "--image-digest",
        action="append",
        required=True,
    )
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seed-count", type=int, required=True)
    parser.add_argument(
        "--strategy",
        action="append",
        choices=tuple(_STRATEGIES),
    )
    parser.add_argument("--num-agv", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--min-event-step", type=int, default=100)
    parser.add_argument(
        "--event-duration-steps",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--processing-time-preset",
        default="moderate_variance",
    )
    parser.add_argument(
        "--initial-fjsp-time-limit-seconds",
        type=float,
        default=5.0,
    )
    parser.add_argument(
        "--initial-fjsp-max-deterministic-time",
        type=float,
        default=0.1,
    )
    parser.add_argument("--total-wall-ms", type=int, default=4000)
    parser.add_argument(
        "--probe-schedule-ms",
        default="500,1000",
    )
    parser.add_argument("--max-probes", type=int, default=5)
    parser.add_argument("--commit-reserve-ms", type=int, default=500)
    parser.add_argument(
        "--physical-step-ms",
        type=float,
        default=1000.0,
    )
    parser.add_argument(
        "--minimum-informative-probe-ms",
        action="append",
        default=[],
    )
    parser.add_argument(
        "--execution-value-mode",
        choices=("off", "shadow"),
        default="shadow",
    )
    parser.add_argument(
        "--episode-timeout-seconds",
        type=float,
        default=90.0,
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.seed_count <= 0:
        raise ValueError("seed-count must be positive")
    if args.episode_timeout_seconds <= 0:
        raise ValueError("episode timeout must be positive")
    _parse_assignments(args.endpoint, "endpoint")
    _parse_assignments(args.image_digest, "image-digest")
    strategies = tuple(args.strategy or _STRATEGIES)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / (
        f"cohort_manifest_seed{args.seed_start}"
        f"_count{args.seed_count}.json"
    )
    source_paths = (
        REPO_ROOT / "experiment/skycausal/meta_action.py",
        REPO_ROOT / "experiment/skycausal/online_meta_controller.py",
        REPO_ROOT / "experiment/skycausal/portfolio_sampling.py",
        REPO_ROOT
        / "experiment/skycausal/run_online_meta_instance.py",
        Path(__file__).resolve(),
    )
    manifest = {
        "schema_version": COHORT_SCHEMA_VERSION,
        "development_only": True,
        "quality_claim_authorized": False,
        "seed_start": int(args.seed_start),
        "seed_count": int(args.seed_count),
        "seeds": list(
            range(
                int(args.seed_start),
                int(args.seed_start) + int(args.seed_count),
            )
        ),
        "strategies": list(strategies),
        "configuration": {
            "fjsp_path": str(args.fjsp_path.resolve()),
            "map_spec": str(args.map_spec),
            "catalog_dir": str(args.catalog_dir.resolve()),
            "endpoints": _parse_assignments(
                args.endpoint,
                "endpoint",
            ),
            "image_digests": _parse_assignments(
                args.image_digest,
                "image-digest",
            ),
            "num_agv": int(args.num_agv),
            "max_steps": int(args.max_steps),
            "min_event_step": int(args.min_event_step),
            "event_duration_steps": int(
                args.event_duration_steps
            ),
            "processing_time_preset": str(
                args.processing_time_preset
            ),
            "total_wall_ms": int(args.total_wall_ms),
            "probe_schedule_ms": str(args.probe_schedule_ms),
            "max_probes": int(args.max_probes),
            "commit_reserve_ms": int(args.commit_reserve_ms),
            "physical_step_ms": float(args.physical_step_ms),
            "execution_value_mode": str(
                args.execution_value_mode
            ),
            "minimum_informative_probe_ms": (
                _parse_assignments(
                    args.minimum_informative_probe_ms,
                    "minimum-informative-probe-ms",
                )
            ),
        },
        "source_sha256": {
            str(path.relative_to(REPO_ROOT)): _file_sha256(path)
            for path in source_paths
        },
        "started_at_unix_ns": time.time_ns(),
        "completed_at_unix_ns": None,
        "run_error_count": 0,
        "records": [],
    }
    records = []
    error_count = 0
    for seed in manifest["seeds"]:
        for strategy in strategies:
            output_path = (
                output_dir
                / f"seed{seed}"
                / f"{strategy}.json"
            )
            if args.resume and output_path.exists():
                try:
                    record = _artifact_record(
                        path=output_path,
                        output_dir=output_dir,
                        strategy=strategy,
                        seed=seed,
                    )
                    record["resumed"] = True
                    records.append(record)
                    continue
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            command = _build_command(
                args=args,
                strategy=strategy,
                seed=seed,
                output_path=output_path,
            )
            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            try:
                completed = subprocess.run(
                    command,
                    cwd=REPO_ROOT,
                    capture_output=True,
                    check=False,
                    text=True,
                    timeout=float(args.episode_timeout_seconds),
                )
                if completed.returncode != 0:
                    raise RuntimeError(
                        completed.stderr.strip()
                        or completed.stdout.strip()
                        or (
                            "episode process failed with return code "
                            f"{completed.returncode}"
                        )
                    )
                record = _artifact_record(
                    path=output_path,
                    output_dir=output_dir,
                    strategy=strategy,
                    seed=seed,
                )
                record["resumed"] = False
                records.append(record)
                print(
                    json.dumps(
                        {
                            "seed": seed,
                            "strategy": strategy,
                            "status": record["status"],
                            "decision_status": record[
                                "decision_status"
                            ],
                            "terminal_timeline": record[
                                "terminal_timeline"
                            ],
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    flush=True,
                )
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
                subprocess.TimeoutExpired,
            ) as exc:
                error_count += 1
                records.append(
                    {
                        "strategy": strategy,
                        "seed": seed,
                        "path": str(
                            output_path.relative_to(output_dir)
                        ),
                        "run_error": {
                            "type": type(exc).__name__,
                            "message": str(exc),
                        },
                    }
                )
            manifest["records"] = records
            manifest["run_error_count"] = error_count
            _write_manifest(manifest_path, manifest)
    manifest["records"] = records
    manifest["run_error_count"] = error_count
    manifest["completed_at_unix_ns"] = time.time_ns()
    _write_manifest(manifest_path, manifest)
    summary = {
        "status": "PASS" if error_count == 0 else "FAIL",
        "seed_count": args.seed_count,
        "record_count": len(records),
        "run_error_count": error_count,
        "manifest": str(manifest_path),
    }
    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if error_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
