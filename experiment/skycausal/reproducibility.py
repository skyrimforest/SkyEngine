"""Reproducibility metadata for formal SkyCausal runs."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


METRIC_SCHEMA_VERSION = "skycausal.metrics.r0.v1"
STATE_SCHEMA_VERSION = "skycausal.counterfactual-state.v1"
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")

METRIC_SCHEMA = {
    "delivery": [
        "throughput_jobs",
        "due_job_count",
        "due_job_completion_rate",
        "on_time_delivery_rate",
        "tardy_job_count",
        "total_tardiness",
        "mean_tardiness",
        "max_tardiness",
        "total_weighted_tardiness",
    ],
    "resource_recovery": [
        "machine_availability_ratio",
        "agv_availability_ratio",
        "active_disruption_count",
        "resource_recovery_completed_count",
        "resource_time_to_recover_mean",
        "resource_time_to_recover_max",
        "active_recovery_age_max",
        "machine_down_steps_total",
        "agv_down_steps_total",
        "obstacle_blocked_steps_total",
        "resource_disruption_loss_area",
        "event_derived_resource_loss_area",
        "resource_loss_recompute_matches",
    ],
    "paired_performance_recovery": [
        "cumulative_performance_loss",
        "max_performance_loss",
        "performance_recovered_at",
        "performance_time_to_recover",
    ],
    "schedule_nervousness": [
        "schedule_revision_count",
        "changed_operation_count",
        "machine_assignment_change_count",
        "operation_sequence_change_count",
        "start_time_shift_total",
        "start_time_shift_max",
    ],
}


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_records(paths: Iterable[Path]) -> list[dict]:
    records = []
    for path in paths:
        resolved = Path(path).resolve()
        records.append(
            {
                "path": str(resolved),
                "exists": resolved.exists(),
                "size_bytes": (
                    resolved.stat().st_size if resolved.exists() else None
                ),
                "sha256": (
                    sha256_file(resolved) if resolved.exists() else None
                ),
            }
        )
    return records


def _git_metadata(repo_root: Path) -> dict:
    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "branch": run("branch", "--show-current"),
            "dirty": bool(run("status", "--porcelain")),
        }
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = os.getenv("SKYENGINE_CODE_COMMIT", "").strip()
        if not _COMMIT_RE.fullmatch(commit):
            raise RuntimeError(
                "Git metadata is unavailable and SKYENGINE_CODE_COMMIT "
                "is not a full commit"
            )
        return {
            "commit": commit,
            "branch": "immutable-container-image",
            "dirty": False,
        }


def build_run_manifest(
    repo_root: Path,
    config: dict,
    input_files: Iterable[Path],
    output_files: Iterable[Path],
) -> dict:
    return {
        "manifest_schema_version": "skycausal.run-manifest.v1",
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "state_schema_version": STATE_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": list(sys.argv),
        "config": _json_value(config),
        "git": _git_metadata(repo_root),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
        },
        "images": {
            "skyengine": os.getenv("SKYENGINE_IMAGE_DIGEST"),
            "fjsp": os.getenv("FJSP_IMAGE_DIGEST"),
            "fjsp_cp_sat": os.getenv(
                "FJSP_CP_SAT_IMAGE_DIGEST"
            ),
            "fjsp_de": os.getenv("FJSP_DE_IMAGE_DIGEST"),
            "fjsp_pso": os.getenv("FJSP_PSO_IMAGE_DIGEST"),
            "mapf": os.getenv("MAPF_IMAGE_DIGEST"),
        },
        "source_commits": {
            "fjsp": os.getenv("FJSP_CODE_COMMIT"),
            "mapf": os.getenv("MAPF_CODE_COMMIT"),
        },
        "metric_schema": METRIC_SCHEMA,
        "inputs": _file_records(input_files),
        "outputs": _file_records(output_files),
    }


def write_run_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
