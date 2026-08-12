"""Protocol-gated runner for FJSP probe calibration preparation."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import time
import traceback
from typing import Any

import requests

from experiment.skycausal.orchestration_probe_evaluator import (
    FJSPOrchestrationProbeEvaluator,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    ResidualFJSPProblem,
)


PROTOCOL_SCHEMA_VERSION = "skycausal.fjsp-probe-calibration.v1"
PREFLIGHT_SCHEMA_VERSION = (
    "skycausal.fjsp-probe-historical-preflight.v1"
)
PREFLIGHT_MANIFEST_SCHEMA_VERSION = (
    "skycausal.fjsp-probe-preflight-manifest.v1"
)
PREFLIGHT_RECORD_SCHEMA_VERSION = (
    "skycausal.fjsp-probe-preflight-record.v1"
)
PREFLIGHT_SUMMARY_SCHEMA_VERSION = (
    "skycausal.fjsp-probe-preflight-summary.v1"
)
CHECKSUM_SCHEMA_VERSION = "skycausal.checksums.v1"

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = (
    REPO_ROOT
    / "experiment/skycausal/protocols/"
    "fjsp_probe_calibration_v0.json"
)
DEFAULT_CATALOG_DIR = (
    REPO_ROOT / "experiment/skycausal/manifests/fjsp"
)
ARTIFACTS_ROOT = (REPO_ROOT / "../../artifacts").resolve()

_SHA256_RE = re.compile(r"^(?:sha256:)?[0-9a-f]{64}$")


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


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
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
    temporary.replace(path)


def _normalized_digest(value: Any, name: str) -> str:
    normalized = str(value).strip().lower()
    if not _SHA256_RE.fullmatch(normalized):
        raise ValueError(f"{name} must be a SHA256 digest")
    if not normalized.startswith("sha256:"):
        normalized = f"sha256:{normalized}"
    return normalized


def _parse_range(value: str) -> tuple[int, int]:
    parts = str(value).split("..", 1)
    if len(parts) != 2:
        raise ValueError(f"invalid seed range: {value!r}")
    start, stop = (int(item) for item in parts)
    if start > stop:
        raise ValueError(f"invalid seed range: {value!r}")
    return start, stop


def _ranges_overlap(
    first: tuple[int, int],
    second: tuple[int, int],
) -> bool:
    return first[0] <= second[1] and second[0] <= first[1]


def _load_protocol_and_catalog(
    protocol_path: Path,
    catalog_dir: Path,
) -> tuple[dict, str, SolverCatalog]:
    try:
        protocol = json.loads(
            protocol_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("cannot load calibration protocol") from exc
    if protocol.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise ValueError("unsupported calibration protocol schema")
    if protocol.get("status") != (
        "PREFLIGHT_FROZEN_CALIBRATION_BLOCKED"
    ):
        raise ValueError("unexpected calibration protocol status")
    implementation = protocol.get("implementation")
    if not isinstance(implementation, Mapping):
        raise ValueError("protocol implementation must be a mapping")
    implementation_files = implementation.get("files")
    if (
        not isinstance(implementation_files, Mapping)
        or not implementation_files
    ):
        raise ValueError(
            "protocol implementation files must not be empty"
        )
    for relative_path, expected_hash in implementation_files.items():
        path = REPO_ROOT / str(relative_path)
        if (
            not path.is_file()
            or _file_sha256(path) != str(expected_hash)
        ):
            raise ValueError(
                "implementation SHA256 mismatch: "
                f"{relative_path}"
            )
    authorization = protocol.get("authorization")
    if not isinstance(authorization, Mapping):
        raise ValueError("protocol authorization must be a mapping")
    if not all(
        bool(authorization.get(name))
        for name in (
            "validate_protocol",
            "estimate_workload",
            "historical_preflight",
        )
    ):
        raise ValueError("preflight operations are not authorized")
    if any(
        bool(authorization.get(name))
        for name in (
            "capture_calibration_cohort",
            "execute_calibration",
            "analyze_calibration",
            "quality_claim",
        )
    ):
        raise ValueError(
            "calibration or quality authorization must remain false"
        )

    catalog = SolverCatalog.load_directory(catalog_dir, domain="fjsp")
    catalog_spec = protocol.get("catalog")
    if not isinstance(catalog_spec, Mapping):
        raise ValueError("protocol catalog must be a mapping")
    if catalog.catalog_hash != catalog_spec.get("catalog_hash"):
        raise ValueError("catalog hash does not match protocol")
    expected_solvers = catalog_spec.get("solvers")
    if not isinstance(expected_solvers, list):
        raise ValueError("protocol catalog solvers must be a list")
    expected_ids = []
    for expected in expected_solvers:
        if not isinstance(expected, Mapping):
            raise ValueError("protocol solver entry must be a mapping")
        solver_id = str(expected.get("solver_id", ""))
        manifest = catalog.get(solver_id)
        expected_ids.append(solver_id)
        if manifest.manifest_hash != expected.get("manifest_hash"):
            raise ValueError(
                f"manifest hash mismatch for {solver_id}"
            )
        if manifest.image_digest != _normalized_digest(
            expected.get("image_digest"),
            f"{solver_id} image_digest",
        ):
            raise ValueError(
                f"image digest mismatch for {solver_id}"
            )
        if manifest.admission_tier != catalog_spec.get(
            "required_admission_tier"
        ):
            raise ValueError(
                f"admission tier mismatch for {solver_id}"
            )
    if tuple(expected_ids) != catalog.solver_ids:
        raise ValueError(
            "protocol solver order must equal catalog solver order"
        )

    preflight = protocol.get("historical_preflight")
    if not isinstance(preflight, Mapping) or preflight.get(
        "schema_version"
    ) != PREFLIGHT_SCHEMA_VERSION:
        raise ValueError("invalid historical preflight contract")
    order = tuple(preflight.get("solver_order", ()))
    if set(order) != set(catalog.solver_ids):
        raise ValueError(
            "historical preflight must cover every catalog solver"
        )
    repetitions = int(preflight["repetitions_per_solver"])
    expected_count = len(order) * repetitions
    if expected_count != int(
        preflight["requirements"]["record_count"]
    ):
        raise ValueError("preflight record count is inconsistent")
    seeds = {
        _preflight_seed(preflight, solver_id, repetition)
        for repetition in range(repetitions)
        for solver_id in order
    }
    if len(seeds) != expected_count:
        raise ValueError("preflight solver seeds are not unique")

    cohort = protocol.get("calibration_cohort")
    if not isinstance(cohort, Mapping) or cohort.get("status") != (
        "DRAFT_RESERVED_NOT_AUTHORIZED"
    ):
        raise ValueError("calibration cohort must remain blocked")
    candidate_range = (
        int(cohort["candidate_state_seed_start"]),
        int(cohort["candidate_state_seed_stop"]),
    )
    if candidate_range[0] > candidate_range[1]:
        raise ValueError("calibration candidate seed range is invalid")
    exclusions = protocol.get("historical_exclusions", {})
    for value in exclusions.get("state_seed_ranges", []):
        if _ranges_overlap(candidate_range, _parse_range(value)):
            raise ValueError(
                "calibration candidate range overlaps exclusion"
            )
    topologies = cohort.get("topologies")
    if not isinstance(topologies, list) or not topologies:
        raise ValueError("calibration topologies must be non-empty")
    expected_clusters = len(topologies) * int(
        cohort["target_eligible_per_topology"]
    )
    if expected_clusters != int(cohort["expected_cluster_count"]):
        raise ValueError(
            "calibration expected cluster count is inconsistent"
        )

    design = protocol.get("calibration_design")
    if not isinstance(design, Mapping):
        raise ValueError("calibration design must be a mapping")
    budgets = tuple(
        int(item)
        for item in design.get(
            "candidate_probe_budget_grid_ms",
            (),
        )
    )
    if (
        not budgets
        or tuple(sorted(set(budgets))) != budgets
        or any(value <= 0 for value in budgets)
    ):
        raise ValueError(
            "candidate probe budget grid must be positive and sorted"
        )
    for manifest in catalog.manifests:
        for budget in budgets:
            manifest.validate_budget(budget)
            reserve = int(
                manifest.runtime[
                    "cooperative_finalize_reserve_ms"
                ]
            )
            if budget <= reserve:
                raise ValueError(
                    f"{budget} ms does not leave a finalize reserve "
                    f"for {manifest.solver_id}"
                )
    if design.get("planning_seed_policy") != (
        "paired_by_state_and_replicate_across_solver_and_budget"
    ):
        raise ValueError("calibration planning seed policy is unsafe")
    if "solver_code" in str(protocol["seeds"].get("formula", "")):
        raise ValueError(
            "calibration planning seed must not depend on solver"
        )

    return protocol, _file_sha256(protocol_path), catalog


def _preflight_seed(
    preflight: Mapping[str, Any],
    solver_id: str,
    repetition: int,
) -> int:
    return (
        int(preflight["solver_seed_base"])
        + int(repetition) * int(preflight["replicate_stride"])
        + int(preflight["solver_codes"][solver_id])
    )


def estimate_workload(protocol: Mapping[str, Any]) -> dict:
    preflight = protocol["historical_preflight"]
    design = protocol["calibration_design"]
    cohort = protocol["calibration_cohort"]
    solver_count = len(preflight["solver_order"])
    preflight_requests = (
        solver_count * int(preflight["repetitions_per_solver"])
    )
    cluster_count = int(cohort["expected_cluster_count"])
    replicates = int(design["replicates_per_cluster"])
    budgets = [
        int(item)
        for item in design["candidate_probe_budget_grid_ms"]
    ]
    calibration_requests = (
        cluster_count
        * replicates
        * solver_count
        * len(budgets)
    )
    maximum_service_ms = (
        cluster_count
        * replicates
        * solver_count
        * sum(budgets)
    )
    return {
        "historical_preflight_requests": preflight_requests,
        "calibration_cluster_count": cluster_count,
        "calibration_replicates_per_cluster": replicates,
        "calibration_solver_count": solver_count,
        "calibration_budget_count": len(budgets),
        "maximum_calibration_requests": calibration_requests,
        "maximum_solver_service_ms": maximum_service_ms,
        "maximum_solver_service_hours": (
            maximum_service_ms / 3_600_000.0
        ),
        "calibration_execution_authorized": bool(
            protocol["authorization"]["execute_calibration"]
        ),
    }


def _parse_assignments(
    values: list[str] | None,
    *,
    name: str,
) -> dict[str, str]:
    assignments = {}
    for value in values or []:
        solver_id, separator, payload = str(value).partition("=")
        solver_id = solver_id.strip()
        payload = payload.strip()
        if not separator or not solver_id or not payload:
            raise ValueError(
                f"{name} entries must use solver_id=value"
            )
        if solver_id in assignments:
            raise ValueError(
                f"duplicate {name} entry for {solver_id}"
            )
        assignments[solver_id] = payload
    return assignments


def _health(service_url: str) -> dict:
    response = requests.get(
        f"{service_url.rstrip('/')}/health",
        timeout=(1.0, 1.0),
    )
    response.raise_for_status()
    payload = response.json()
    active_ids = payload.get("active_request_ids", [])
    if not isinstance(active_ids, list):
        active_ids = []
    return {
        "status": payload.get("status"),
        "solver": payload.get("solver"),
        "active_request_count": int(
            payload.get("active_request_count", len(active_ids))
        ),
        "active_request_ids": list(active_ids),
        "passed": (
            payload.get("status") == "ok"
            and int(
                payload.get(
                    "active_request_count",
                    len(active_ids),
                )
            )
            == 0
            and not active_ids
        ),
    }


def _record_from_result(
    *,
    protocol_sha256: str,
    base_catalog_hash: str,
    execution_catalog_hash: str,
    problem_hash: str,
    solver_id: str,
    repetition: int,
    solver_seed: int,
    endpoint: str,
    image_digest: str,
    pre_health: Mapping[str, Any] | None,
    post_health: Mapping[str, Any] | None,
    result,
    failure: Mapping[str, Any] | None,
) -> dict:
    result_payload = None if result is None else result.to_dict()
    instrumentation = (
        {}
        if result_payload is None
        else result_payload.get("metadata", {}).get(
            "instrumentation",
            {},
        )
    )
    budget_audit = instrumentation.get("budget_audit", {})
    certificate = (
        {}
        if result_payload is None
        else result_payload.get("metadata", {}).get(
            "feasibility_certificate",
            {},
        )
    )
    deadline_overrun = bool(
        budget_audit.get("deadline_overrun", False)
    )
    schedule_passed = bool(certificate.get("passed"))
    pre_health_passed = bool(
        pre_health is not None and pre_health.get("passed")
    )
    post_health_passed = bool(
        post_health is not None and post_health.get("passed")
    )
    orphan_count = (
        1
        if post_health is None
        else int(post_health.get("active_request_count", 0))
        + len(post_health.get("active_request_ids", []))
    )
    passed = bool(
        failure is None
        and result is not None
        and result.status == "completed"
        and result.feasible
        and not deadline_overrun
        and schedule_passed
        and pre_health_passed
        and post_health_passed
        and orphan_count == 0
    )
    unsigned = {
        "schema_version": PREFLIGHT_RECORD_SCHEMA_VERSION,
        "protocol_sha256": protocol_sha256,
        "base_catalog_hash": base_catalog_hash,
        "execution_catalog_hash": execution_catalog_hash,
        "residual_problem_hash": problem_hash,
        "solver_id": solver_id,
        "repetition": int(repetition),
        "solver_seed": int(solver_seed),
        "endpoint": endpoint,
        "image_digest": image_digest,
        "pre_health": (
            None if pre_health is None else deepcopy(dict(pre_health))
        ),
        "post_health": (
            None if post_health is None else deepcopy(dict(post_health))
        ),
        "result": result_payload,
        "status": (
            None if result is None else result.status
        ),
        "feasible": bool(
            result is not None and result.feasible
        ),
        "objective_value": (
            None if result is None else result.objective_value
        ),
        "end_to_end_wall_ms": (
            None if result is None else result.elapsed_ms
        ),
        "deadline_overrun": deadline_overrun,
        "schedule_audit_passed": schedule_passed,
        "orphan_request_count": orphan_count,
        "health_passed": pre_health_passed and post_health_passed,
        "failure": (
            None if failure is None else deepcopy(dict(failure))
        ),
        "passed": passed,
    }
    return _signed_payload(unsigned, "record_hash")


def evaluate_preflight_gate(
    records: list[Mapping[str, Any]],
    preflight: Mapping[str, Any],
) -> dict:
    requirements = preflight["requirements"]
    metrics = {
        "record_count": len(records),
        "completed_count": sum(
            record.get("status") == "completed"
            for record in records
        ),
        "feasible_count": sum(
            bool(record.get("feasible")) for record in records
        ),
        "deadline_overrun_count": sum(
            bool(record.get("deadline_overrun"))
            for record in records
        ),
        "schedule_audit_failure_count": sum(
            not bool(record.get("schedule_audit_passed"))
            for record in records
        ),
        "orphan_request_count": sum(
            int(record.get("orphan_request_count", 0))
            for record in records
        ),
        "health_failure_count": sum(
            not bool(record.get("health_passed"))
            for record in records
        ),
        "record_pass_count": sum(
            bool(record.get("passed")) for record in records
        ),
    }
    checks = {
        name: metrics[name] == int(expected)
        for name, expected in requirements.items()
    }
    checks["all_records_passed"] = (
        metrics["record_pass_count"]
        == int(requirements["record_count"])
    )
    return {
        **metrics,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _load_records(
    records_dir: Path,
    *,
    protocol_sha256: str,
    execution_catalog_hash: str,
    problem_hash: str,
) -> dict[tuple[str, int], dict]:
    records = {}
    if not records_dir.is_dir():
        return records
    for path in sorted(records_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        record = _validate_signed_payload(payload, "record_hash")
        if record.get("schema_version") != (
            PREFLIGHT_RECORD_SCHEMA_VERSION
        ):
            raise ValueError(f"invalid preflight record: {path}")
        if (
            record.get("protocol_sha256") != protocol_sha256
            or record.get("execution_catalog_hash")
            != execution_catalog_hash
            or record.get("residual_problem_hash") != problem_hash
        ):
            raise ValueError(
                f"incompatible preflight record: {path}"
            )
        key = (str(record["solver_id"]), int(record["repetition"]))
        if key in records:
            raise ValueError(f"duplicate preflight record: {key}")
        records[key] = record
    return records


def _write_checksums(
    output_dir: Path,
    paths: list[Path],
) -> dict:
    unsigned = {
        "schema_version": CHECKSUM_SCHEMA_VERSION,
        "files": {
            str(path.relative_to(output_dir)): _file_sha256(path)
            for path in sorted(paths)
        },
    }
    payload = _signed_payload(unsigned, "checksums_hash")
    _atomic_write_json(output_dir / "checksums.json", payload)
    return payload


def _validate_checksums(output_dir: Path) -> dict:
    path = output_dir / "checksums.json"
    if not path.is_file():
        raise ValueError("completed preflight requires checksums.json")
    payload = _validate_signed_payload(
        json.loads(path.read_text(encoding="utf-8")),
        "checksums_hash",
    )
    if payload.get("schema_version") != CHECKSUM_SCHEMA_VERSION:
        raise ValueError("unsupported checksums schema")
    files = payload.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ValueError("checksums file list must not be empty")
    for relative_path, expected_hash in files.items():
        artifact = output_dir / str(relative_path)
        if (
            not artifact.is_file()
            or _file_sha256(artifact) != str(expected_hash)
        ):
            raise ValueError(
                f"artifact checksum mismatch: {relative_path}"
            )
    return payload


def run_historical_preflight(
    *,
    protocol_path: Path,
    protocol: Mapping[str, Any],
    protocol_sha256: str,
    base_catalog: SolverCatalog,
    residual_problem_path: Path,
    output_dir: Path,
    endpoints: Mapping[str, str],
    image_digests: Mapping[str, str],
    resume: bool,
    evaluator_factory: Callable[..., Any] = (
        FJSPOrchestrationProbeEvaluator
    ),
    health_check: Callable[[str], Mapping[str, Any]] = _health,
) -> dict:
    preflight = protocol["historical_preflight"]
    solver_order = tuple(preflight["solver_order"])
    if set(endpoints) != set(solver_order):
        raise ValueError(
            "endpoint assignments must exactly cover solver_order"
        )
    if set(image_digests) != set(solver_order):
        raise ValueError(
            "image digest assignments must exactly cover solver_order"
        )
    normalized_endpoints = {
        solver_id: str(endpoints[solver_id]).rstrip("/")
        for solver_id in solver_order
    }
    normalized_images = {
        solver_id: _normalized_digest(
            image_digests[solver_id],
            f"{solver_id} image digest",
        )
        for solver_id in solver_order
    }
    expected_images = {
        entry["solver_id"]: _normalized_digest(
            entry["image_digest"],
            f"{entry['solver_id']} expected image digest",
        )
        for entry in protocol["catalog"]["solvers"]
    }
    if normalized_images != expected_images:
        raise ValueError(
            "runtime image digests do not match frozen protocol"
        )

    fixture = preflight["fixture"]
    if _file_sha256(residual_problem_path) != (
        fixture["file_sha256"]
    ):
        raise ValueError("historical residual problem SHA256 mismatch")
    problem_payload = json.loads(
        residual_problem_path.read_text(encoding="utf-8")
    )
    problem = ResidualFJSPProblem.from_dict(problem_payload)
    if problem.input_hash != fixture["residual_problem_hash"]:
        raise ValueError("historical residual problem hash mismatch")

    execution_catalog = SolverCatalog(
        replace(
            manifest,
            service_url=normalized_endpoints[manifest.solver_id],
        )
        for manifest in base_catalog.manifests
    )
    start_health = {
        solver_id: dict(
            health_check(normalized_endpoints[solver_id])
        )
        for solver_id in solver_order
    }
    if not all(
        bool(payload.get("passed"))
        for payload in start_health.values()
    ):
        raise RuntimeError(
            "historical preflight requires quiescent services"
        )

    start_unsigned = {
        "schema_version": PREFLIGHT_MANIFEST_SCHEMA_VERSION,
        "protocol_path": str(protocol_path.resolve()),
        "protocol_sha256": protocol_sha256,
        "implementation": deepcopy(
            dict(protocol["implementation"])
        ),
        "base_catalog_hash": base_catalog.catalog_hash,
        "execution_catalog_hash": execution_catalog.catalog_hash,
        "residual_problem_path": str(
            residual_problem_path.resolve()
        ),
        "residual_problem_file_sha256": _file_sha256(
            residual_problem_path
        ),
        "residual_problem_hash": problem.input_hash,
        "snapshot_hash": fixture["snapshot_hash"],
        "scope_hash": fixture["scope_hash"],
        "endpoints": normalized_endpoints,
        "image_digests": normalized_images,
        "start_health": start_health,
        "execution_order": preflight["execution_order"],
        "started_at_unix_ns": time.time_ns(),
        "status": "running",
    }
    start_manifest = _signed_payload(
        start_unsigned,
        "manifest_hash",
    )
    effective_start_manifest = start_manifest
    start_path = output_dir / "manifest.start.json"
    manifest_path = output_dir / "manifest.json"
    records_dir = output_dir / "records"
    summary_path = output_dir / "summary.json"

    if output_dir.exists():
        if not resume:
            raise FileExistsError(
                "preflight output exists; pass --resume to continue"
            )
        if not start_path.is_file():
            raise ValueError("resume requires manifest.start.json")
        existing = _validate_signed_payload(
            json.loads(start_path.read_text(encoding="utf-8")),
            "manifest_hash",
        )
        invariant_fields = (
            "protocol_sha256",
            "implementation",
            "base_catalog_hash",
            "execution_catalog_hash",
            "residual_problem_file_sha256",
            "residual_problem_hash",
            "snapshot_hash",
            "scope_hash",
            "endpoints",
            "image_digests",
            "execution_order",
        )
        if any(
            existing.get(name) != start_manifest.get(name)
            for name in invariant_fields
        ):
            raise ValueError(
                "resume manifest does not match invocation"
            )
        effective_start_manifest = existing
        if summary_path.is_file():
            summary = _validate_signed_payload(
                json.loads(
                    summary_path.read_text(encoding="utf-8")
                ),
                "summary_hash",
            )
            if summary.get("gate", {}).get("passed"):
                _validate_checksums(output_dir)
                completed_records = _load_records(
                    records_dir,
                    protocol_sha256=protocol_sha256,
                    execution_catalog_hash=(
                        execution_catalog.catalog_hash
                    ),
                    problem_hash=problem.input_hash,
                )
                if len(completed_records) != int(
                    preflight["requirements"]["record_count"]
                ):
                    raise ValueError(
                        "completed preflight record count mismatch"
                    )
                return summary
    else:
        if resume:
            raise FileNotFoundError(
                "cannot resume missing preflight output"
            )
        output_dir.mkdir(parents=True, exist_ok=False)
        records_dir.mkdir()
        _atomic_write_json(start_path, start_manifest)
        _atomic_write_json(manifest_path, start_manifest)

    records = _load_records(
        records_dir,
        protocol_sha256=protocol_sha256,
        execution_catalog_hash=execution_catalog.catalog_hash,
        problem_hash=problem.input_hash,
    )
    if any(not record.get("passed") for record in records.values()):
        raise RuntimeError(
            "preflight contains a failed record; use a new protocol "
            "instead of overwriting it"
        )

    evaluator = evaluator_factory(
        catalog=execution_catalog,
        problem=problem,
        snapshot_hash=fixture["snapshot_hash"],
        scope_hash=fixture["scope_hash"],
        experiment_id=f"{protocol['protocol_id']}-historical-preflight",
        cluster_id="historical/maze/seed-140",
    )
    budget_ms = int(preflight["probe_budget_ms"])
    repetitions = int(preflight["repetitions_per_solver"])
    for repetition in range(repetitions):
        for solver_index, solver_id in enumerate(solver_order):
            key = (solver_id, repetition)
            if key in records:
                continue
            solver_seed = _preflight_seed(
                preflight,
                solver_id,
                repetition,
            )
            pre_health = None
            post_health = None
            result = None
            failure = None
            try:
                pre_health = dict(
                    health_check(normalized_endpoints[solver_id])
                )
                if not pre_health.get("passed"):
                    raise RuntimeError(
                        "service is not quiescent before probe"
                    )
                option = execution_catalog.create_option(
                    solver_id,
                    budget_ms=budget_ms,
                )
                result = evaluator(
                    option,
                    budget_ms,
                    solver_seed,
                    repetition * len(solver_order) + solver_index,
                )
            except Exception as exc:
                failure = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
            finally:
                try:
                    post_health = dict(
                        health_check(
                            normalized_endpoints[solver_id]
                        )
                    )
                except Exception as exc:
                    if failure is None:
                        failure = {
                            "type": type(exc).__name__,
                            "message": str(exc),
                            "traceback": traceback.format_exc(),
                        }
            record = _record_from_result(
                protocol_sha256=protocol_sha256,
                base_catalog_hash=base_catalog.catalog_hash,
                execution_catalog_hash=execution_catalog.catalog_hash,
                problem_hash=problem.input_hash,
                solver_id=solver_id,
                repetition=repetition,
                solver_seed=solver_seed,
                endpoint=normalized_endpoints[solver_id],
                image_digest=normalized_images[solver_id],
                pre_health=pre_health,
                post_health=post_health,
                result=result,
                failure=failure,
            )
            path = records_dir / (
                f"{repetition:03d}_{solver_id.replace('.', '_')}.json"
            )
            _atomic_write_json(path, record)
            records[key] = record
            if preflight.get("fail_fast") and not record["passed"]:
                raise RuntimeError(
                    "historical probe preflight failed at "
                    f"{solver_id}/{repetition}"
                )

    ordered_records = [
        records[(solver_id, repetition)]
        for repetition in range(repetitions)
        for solver_id in solver_order
    ]
    gate = evaluate_preflight_gate(
        ordered_records,
        preflight,
    )
    summary = _signed_payload(
        {
            "schema_version": PREFLIGHT_SUMMARY_SCHEMA_VERSION,
            "protocol_sha256": protocol_sha256,
            "start_manifest_hash": effective_start_manifest[
                "manifest_hash"
            ],
            "base_catalog_hash": base_catalog.catalog_hash,
            "execution_catalog_hash": execution_catalog.catalog_hash,
            "residual_problem_hash": problem.input_hash,
            "record_hashes": [
                record["record_hash"] for record in ordered_records
            ],
            "gate": gate,
            "status": "PASS" if gate["passed"] else "FAIL",
        },
        "summary_hash",
    )
    _atomic_write_json(summary_path, summary)
    record_paths = sorted(records_dir.glob("*.json"))
    checksums = _write_checksums(
        output_dir,
        [start_path, summary_path, *record_paths],
    )
    final_unsigned = deepcopy(effective_start_manifest)
    final_unsigned.pop("manifest_hash", None)
    final_manifest = _signed_payload(
        {
            **final_unsigned,
            "status": (
                "completed_pass" if gate["passed"] else "completed_fail"
            ),
            "completed_at_unix_ns": time.time_ns(),
            "summary_hash": summary["summary_hash"],
            "checksums_hash": checksums["checksums_hash"],
        },
        "manifest_hash",
    )
    _atomic_write_json(manifest_path, final_manifest)
    if not gate["passed"]:
        raise RuntimeError("historical probe preflight Gate failed")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and preflight the FJSP probe calibration protocol"
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=DEFAULT_PROTOCOL,
    )
    parser.add_argument(
        "--catalog-dir",
        type=Path,
        default=DEFAULT_CATALOG_DIR,
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--validate-only",
        action="store_const",
        const="validate",
        dest="mode",
    )
    modes.add_argument(
        "--estimate-workload",
        action="store_const",
        const="estimate",
        dest="mode",
    )
    modes.add_argument(
        "--historical-preflight",
        action="store_const",
        const="historical_preflight",
        dest="mode",
    )
    modes.add_argument(
        "--capture-only",
        action="store_const",
        const="capture",
        dest="mode",
    )
    modes.add_argument(
        "--execute",
        action="store_const",
        const="execute",
        dest="mode",
    )
    modes.add_argument(
        "--analyze-only",
        action="store_const",
        const="analyze",
        dest="mode",
    )
    parser.add_argument("--residual-problem", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--endpoint",
        action="append",
        help="solver_id=http://host:port",
    )
    parser.add_argument(
        "--image-digest",
        action="append",
        help="solver_id=sha256:...",
    )
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    protocol_path = args.protocol.resolve()
    catalog_dir = args.catalog_dir.resolve()
    protocol, protocol_sha256, catalog = (
        _load_protocol_and_catalog(
            protocol_path,
            catalog_dir,
        )
    )
    if args.mode == "validate":
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "protocol_sha256": protocol_sha256,
                    "catalog_hash": catalog.catalog_hash,
                    "authorization": protocol["authorization"],
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.mode == "estimate":
        print(
            json.dumps(
                estimate_workload(protocol),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.mode in {"capture", "execute", "analyze"}:
        authorization_field = {
            "capture": "capture_calibration_cohort",
            "execute": "execute_calibration",
            "analyze": "analyze_calibration",
        }[args.mode]
        if not protocol["authorization"][authorization_field]:
            raise RuntimeError(
                f"{args.mode} is blocked by the frozen protocol"
            )
        raise NotImplementedError(
            f"{args.mode} runner is not implemented"
        )

    endpoints = _parse_assignments(
        args.endpoint,
        name="endpoint",
    )
    images = _parse_assignments(
        args.image_digest,
        name="image-digest",
    )
    preflight = protocol["historical_preflight"]
    residual_path = (
        (
            REPO_ROOT
            / preflight["fixture"]["relative_path"]
        ).resolve()
        if args.residual_problem is None
        else args.residual_problem.resolve()
    )
    output_dir = (
        ARTIFACTS_ROOT
        / (
            "skycausal_fjsp_probe_preflight_v0_"
            f"{protocol_sha256[:8]}"
        )
        if args.output_dir is None
        else args.output_dir.resolve()
    )
    summary = run_historical_preflight(
        protocol_path=protocol_path,
        protocol=protocol,
        protocol_sha256=protocol_sha256,
        base_catalog=catalog,
        residual_problem_path=residual_path,
        output_dir=output_dir,
        endpoints=endpoints,
        image_digests=images,
        resume=bool(args.resume),
    )
    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
