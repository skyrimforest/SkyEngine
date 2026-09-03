#!/usr/bin/env python3
"""Build the frozen Phase 4 horizon-calibration pilot dataset."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys

import requests


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiment.skycausal.candidate_admission import CandidateAdmissionPolicy
from experiment.skycausal.sequential.calibration_dataset import (
    CalibrationDataset,
    CalibrationRecord,
)
from experiment.skycausal.sequential.dynamic_fjsp import (
    PHASE4_CP_SAT_IMAGE_DIGEST,
    phase4_candidate_allowlist,
    phase4_online_fjsp_gate,
)
from experiment.skycausal.sequential.horizon_calibration import (
    CalibrationContext,
    HorizonCalibrationCollector,
    calibration_report,
)
from experiment.skycausal.sequential.search_state import (
    semantic_snapshot_hash,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)
from sky_executor.grid_factory.factory.snapshot import (
    ExogenousTape,
)


DEFAULT_CONFIG = (
    REPO_ROOT
    / "experiment/skycausal/protocols/phase3_multi_factory_v0.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase4_calibration_20260813"
)


def _load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _make_env(config: dict, seed: int):
    env = create_env_from_config(
        deepcopy(config),
        mapf_algorithm="reservation_astar",
    )
    env.reset(seed=seed)
    return env


def _coordinator():
    return Coordinator(
        job_solver="greedy",
        assigner="nearest",
        route_solver="reservation_astar",
        job_solver_kwargs={"priority_rule": "SPT"},
        route_solver_kwargs={"seed": 42, "max_time": 128},
    )


def _advance(env, steps: int) -> None:
    coordinator = _coordinator()
    observation = env.observe()
    for _ in range(int(steps)):
        actions = coordinator.decide(observation)
        observation, _rewards, terminations, _truncations, _info = (
            env.step(actions)
        )
        if terminations.get("job_done", False):
            break


def _processing_times(env) -> tuple[dict, ...]:
    rows = []
    for job in env.pogema_env.jobs:
        for operation in job.ops:
            options = operation.machine_options_with_time or [
                (machine_id, operation.proc_time)
                for machine_id in operation.machine_options
            ]
            for machine_id, value in options:
                rows.append(
                    {
                        "job_id": int(job.job_id),
                        "op_id": int(operation.op_id),
                        "machine_id": int(machine_id),
                        "value": float(value),
                    }
                )
    return tuple(rows)


def _tapes(env) -> tuple[tuple[str, ExogenousTape], ...]:
    processing = _processing_times(env)
    scenarios = (
        ("no_failure", ()),
        (
            "single_machine_early",
            (
                {
                    "step_offset": 8,
                    "type": "machine_breakdown",
                    "machine_id": 0,
                    "duration_steps": 4,
                },
            ),
        ),
        (
            "single_agv_early",
            (
                {
                    "step_offset": 12,
                    "type": "agv_breakdown",
                    "agv_id": 0,
                    "duration_steps": 4,
                },
            ),
        ),
        (
            "combined_early",
            (
                {
                    "step_offset": 6,
                    "type": "machine_breakdown",
                    "machine_id": 1,
                    "duration_steps": 5,
                },
                {
                    "step_offset": 14,
                    "type": "agv_breakdown",
                    "agv_id": 1,
                    "duration_steps": 4,
                },
            ),
        ),
        (
            "combined_late",
            (
                {
                    "step_offset": 30,
                    "type": "machine_breakdown",
                    "machine_id": 0,
                    "duration_steps": 6,
                },
                {
                    "step_offset": 42,
                    "type": "agv_breakdown",
                    "agv_id": 1,
                    "duration_steps": 5,
                },
            ),
        ),
    )
    return tuple(
        (
            tape_id,
            ExogenousTape(
                exception_events=events,
                processing_times=processing,
                strict_processing_times=True,
            ),
        )
        for tape_id, events in scenarios
    )


def build_contexts(config: dict) -> tuple[CalibrationContext, ...]:
    specs = (
        ("normal", 0),
        ("normal", 2),
        ("normal", 4),
        ("normal", 6),
        ("high_machine_utilization", 10),
        ("high_machine_utilization", 14),
        ("high_machine_utilization", 18),
        ("transport_congestion", 7),
        ("transport_congestion", 9),
        ("transport_congestion", 12),
        ("active_agv_failure", 0),
        ("active_agv_failure", 6),
        ("active_agv_failure", 12),
        ("active_machine_failure", 0),
        ("active_machine_failure", 0),
        ("active_machine_failure", 0),
        ("post_failure_recovery", 5),
        ("post_failure_recovery", 10),
        ("late_stage_workload", 35),
        ("late_stage_workload", 50),
    )
    contexts = []
    for index, (category, step) in enumerate(specs):
        env = _make_env(config, 1000 + index)
        if category == "post_failure_recovery":
            env.exception_injector.inject_manual(
                env.pogema_env,
                env.env_timeline,
                {
                    "type": "machine_breakdown",
                    "machine_id": index % 2,
                    "duration_steps": 2,
                    "reason": "phase4-context-recovery",
                },
            )
        _advance(env, step)
        if category == "active_agv_failure":
            env.exception_injector.inject_manual(
                env.pogema_env,
                env.env_timeline,
                {
                    "type": "agv_breakdown",
                    "agv_id": index % 2,
                    "duration_steps": 8,
                    "reason": "phase4-context-active-agv",
                },
            )
        if category == "active_machine_failure":
            env.exception_injector.inject_manual(
                env.pogema_env,
                env.env_timeline,
                {
                    "type": "machine_breakdown",
                    "machine_id": index % 2,
                    "duration_steps": 8,
                    "reason": "phase4-context-active-machine",
                },
            )
        contexts.append(
            CalibrationContext(
                context_id=f"context-{index:03d}-{category}",
                state_category=category,
                env_snapshot=env.export_snapshot(),
                tapes=_tapes(env),
            )
        )
    return tuple(contexts)


def _write_snapshot_artifacts(contexts, output_dir: Path) -> list[dict]:
    snapshot_dir = output_dir / "snapshots"
    tape_dir = output_dir / "tapes"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    tape_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for context in contexts:
        path = snapshot_dir / f"{context.context_id}.pkl"
        snapshot_payload = pickle.dumps(context.env_snapshot, protocol=4)
        path.write_bytes(snapshot_payload)
        tape_rows = []
        for tape_id, tape in context.tapes:
            tape_path = tape_dir / f"{context.context_id}__{tape_id}.json"
            tape_path.write_text(
                json.dumps(tape.to_dict(), indent=2, sort_keys=True),
                encoding="utf-8",
            )
            tape_rows.append(
                {
                    "tape_id": tape_id,
                    "tape_hash": tape.digest,
                    "tape_path": str(tape_path.relative_to(output_dir)),
                }
            )
        rows.append(
            {
                "context_id": context.context_id,
                "state_category": context.state_category,
                "snapshot_path": str(path.relative_to(output_dir)),
                "snapshot_hash": semantic_snapshot_hash(
                    context.env_snapshot
                ),
                "snapshot_artifact_hash": hashlib.sha256(
                    snapshot_payload
                ).hexdigest(),
                "active_recipe": None,
                "active_runtime_hash": None,
                "root_semantics": "offline_initialize",
                "tapes": tape_rows,
            }
        )
    return rows


def _write_context_manifest(
    path: Path,
    *,
    contexts: list[dict],
    generation: dict,
) -> dict:
    payload = {
        "schema_version": "skycausal.phase4-contexts.v1",
        "manifest_hash": canonical_hash(contexts),
        "generation": deepcopy(generation),
        "contexts": deepcopy(contexts),
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)
    return payload


def _load_context_artifacts(
    output_dir: Path,
    payload: dict,
) -> tuple[CalibrationContext, ...]:
    if payload.get("schema_version") != "skycausal.phase4-contexts.v1":
        raise ValueError("unsupported Phase 4 context manifest")
    rows = payload.get("contexts", [])
    if payload.get("manifest_hash") != canonical_hash(rows):
        raise ValueError("Phase 4 context manifest hash mismatch")

    contexts = []
    for row in rows:
        snapshot_path = output_dir / row["snapshot_path"]
        snapshot_payload = snapshot_path.read_bytes()
        if hashlib.sha256(snapshot_payload).hexdigest() != row.get(
            "snapshot_artifact_hash"
        ):
            raise ValueError(
                "snapshot artifact hash mismatch for "
                f"{row.get('context_id')!r}"
            )
        snapshot = pickle.loads(snapshot_payload)
        if semantic_snapshot_hash(snapshot) != row.get("snapshot_hash"):
            raise ValueError(
                f"snapshot semantic hash mismatch for "
                f"{row.get('context_id')!r}"
            )

        tapes = []
        for tape_row in row.get("tapes", []):
            tape = ExogenousTape.from_dict(
                json.loads(
                    (output_dir / tape_row["tape_path"]).read_text(
                        encoding="utf-8"
                    )
                )
            )
            if tape.digest != tape_row.get("tape_hash"):
                raise ValueError(
                    "Tape hash mismatch for "
                    f"{(row.get('context_id'), tape_row.get('tape_id'))!r}"
                )
            tapes.append((str(tape_row["tape_id"]), tape))
        contexts.append(
            CalibrationContext(
                context_id=str(row["context_id"]),
                state_category=str(row["state_category"]),
                env_snapshot=snapshot,
                tapes=tuple(tapes),
            )
        )
    return tuple(contexts)


def _verify_fjsp_provenance(
    *,
    service_url: str,
    image: str,
) -> dict:
    response = requests.get(
        f"{service_url.rstrip('/')}/health",
        timeout=5,
    )
    response.raise_for_status()
    health = response.json()
    if health.get("status") != "ok":
        raise RuntimeError(f"FJSP service is not healthy: {health!r}")
    if int(health.get("active_request_count", 0)) != 0:
        raise RuntimeError(
            "FJSP service must be quiescent before calibration"
        )

    completed = subprocess.run(
        [
            "docker",
            "image",
            "inspect",
            image,
            "--format",
            "{{json .RepoDigests}}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    repo_digests = json.loads(completed.stdout)
    actual_digests = sorted(
        item.split("@", 1)[1]
        for item in repo_digests
        if "@" in item
    )
    if PHASE4_CP_SAT_IMAGE_DIGEST not in actual_digests:
        raise RuntimeError(
            "FJSP image digest mismatch: "
            f"expected={PHASE4_CP_SAT_IMAGE_DIGEST}, "
            f"actual={actual_digests!r}"
        )
    return {
        "service_health": health,
        "image": image,
        "image_repo_digests": repo_digests,
        "verified_digest": PHASE4_CP_SAT_IMAGE_DIGEST,
    }


def _checkpoint_fingerprint(
    *,
    contexts,
    recipes,
    horizons,
    terminal_max_steps: int,
) -> str:
    return canonical_hash(
        {
            "contexts": [
                {
                    "context_id": context.context_id,
                    "state_category": context.state_category,
                    "snapshot_hash": semantic_snapshot_hash(
                        context.env_snapshot
                    ),
                    "tapes": [
                        {
                            "tape_id": tape_id,
                            "tape_hash": tape.digest,
                        }
                        for tape_id, tape in context.tapes
                    ],
                }
                for context in contexts
            ],
            "recipes": [
                {
                    "recipe_id": recipe.recipe_id,
                    "recipe_hash": recipe.recipe_hash,
                }
                for recipe in recipes
            ],
            "horizons": sorted(int(value) for value in horizons),
            "terminal_max_steps": int(terminal_max_steps),
            "fjsp_image_digest": PHASE4_CP_SAT_IMAGE_DIGEST,
        }
    )


def _load_checkpoint(
    checkpoint_path: Path,
    *,
    contexts,
    recipes,
    horizons,
    fingerprint: str,
) -> tuple[list[CalibrationRecord], int]:
    if not checkpoint_path.exists():
        return [], 0

    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    schema = payload.get("schema_version")
    if schema not in {
        "skycausal.calibration-checkpoint.v1",
        "skycausal.calibration-checkpoint.v2",
    }:
        raise ValueError(
            f"unsupported calibration checkpoint schema: {schema!r}"
        )
    stored_fingerprint = payload.get("config_fingerprint")
    if stored_fingerprint is not None and stored_fingerprint != fingerprint:
        raise ValueError("calibration checkpoint configuration changed")

    completed_count = int(payload.get("completed_context_count", -1))
    completed_ids = [
        str(value) for value in payload.get("completed_context_ids", [])
    ]
    if not 0 <= completed_count <= len(contexts):
        raise ValueError("invalid completed context count in checkpoint")
    expected_ids = [
        context.context_id for context in contexts[:completed_count]
    ]
    if completed_ids != expected_ids:
        raise ValueError(
            "checkpoint contexts are not a strict manifest prefix"
        )

    records = [
        CalibrationRecord.from_dict(row)
        for row in payload.get("records", [])
    ]
    if int(payload.get("record_count", -1)) != len(records):
        raise ValueError("checkpoint record count does not match payload")
    if completed_count == 0:
        if records:
            raise ValueError("empty checkpoint prefix contains records")
        return [], 0

    completed_contexts = contexts[:completed_count]
    CalibrationDataset(
        records=tuple(records),
        horizons=tuple(horizons),
        metadata={
            "expected_context_tapes": [
                {
                    "context_id": context.context_id,
                    "tape_id": tape_id,
                }
                for context in completed_contexts
                for tape_id, _tape in context.tapes
            ],
            "recipe_ids": [recipe.recipe_id for recipe in recipes],
        },
    )

    context_hashes = {
        context.context_id: semantic_snapshot_hash(context.env_snapshot)
        for context in completed_contexts
    }
    tape_hashes = {
        (context.context_id, tape_id): tape.digest
        for context in completed_contexts
        for tape_id, tape in context.tapes
    }
    recipe_hashes = {
        recipe.recipe_id: recipe.recipe_hash for recipe in recipes
    }
    for record in records:
        if record.snapshot_hash != context_hashes.get(record.context_id):
            raise ValueError(
                f"checkpoint snapshot changed for {record.context_id!r}"
            )
        if record.tape_hash != tape_hashes.get(
            (record.context_id, record.tape_id)
        ):
            raise ValueError(
                "checkpoint Tape changed for "
                f"{(record.context_id, record.tape_id)!r}"
            )
        if record.recipe_hash != recipe_hashes.get(record.recipe_id):
            raise ValueError(
                f"checkpoint recipe changed for {record.recipe_id!r}"
            )
    return records, completed_count


def run(args) -> tuple[CalibrationDataset, dict]:
    config = _load_config(args.config)
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "phase4_contexts_v1.json"
    generation = {
        "config_hash": canonical_hash(config),
        "context_limit": int(args.context_limit),
        "tape_limit": args.tape_limit,
    }
    if manifest_path.exists():
        manifest_payload = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        if manifest_payload.get("generation") != generation:
            raise ValueError(
                "frozen context generation configuration changed"
            )
        contexts = _load_context_artifacts(
            output_dir,
            manifest_payload,
        )
        context_manifest = manifest_payload["contexts"]
    else:
        contexts = build_contexts(config)[: args.context_limit]
        if args.tape_limit is not None:
            contexts = tuple(
                CalibrationContext(
                    context_id=context.context_id,
                    state_category=context.state_category,
                    env_snapshot=context.env_snapshot,
                    tapes=context.tapes[: args.tape_limit],
                )
                for context in contexts
            )
        context_manifest = _write_snapshot_artifacts(contexts, output_dir)
        manifest_payload = _write_context_manifest(
            manifest_path,
            contexts=context_manifest,
            generation=generation,
        )
    context_manifest_hash = manifest_payload["manifest_hash"]
    provenance = _verify_fjsp_provenance(
        service_url=args.fjsp_service_url,
        image=args.fjsp_image,
    )

    template = _make_env(config, 42)
    catalog = SolverCatalog.from_runtime_factories()
    recipes = phase4_candidate_allowlist(
        service_url=args.fjsp_service_url
    ).recipes
    if args.recipe_limit is not None:
        recipes = recipes[: args.recipe_limit]
    collector = HorizonCalibrationCollector(
        env_template=template,
        catalog=catalog,
        policy=CandidateAdmissionPolicy(),
        recipes=recipes,
        horizons=args.horizons,
        terminal_max_steps=args.terminal_max_steps,
        external_gates={
            "fjsp.online_fjsp": phase4_online_fjsp_gate()
        },
    )
    checkpoint_path = output_dir / "calibration_checkpoint.json"
    checkpoint_fingerprint = _checkpoint_fingerprint(
        contexts=contexts,
        recipes=recipes,
        horizons=args.horizons,
        terminal_max_steps=args.terminal_max_steps,
    )
    all_records, completed_count = _load_checkpoint(
        checkpoint_path,
        contexts=contexts,
        recipes=recipes,
        horizons=args.horizons,
        fingerprint=checkpoint_fingerprint,
    )
    if completed_count:
        print(
            f"[calibration] resumed {completed_count}/{len(contexts)} "
            f"contexts with {len(all_records)} records",
            flush=True,
        )
    for index, context in enumerate(
        contexts[completed_count:],
        start=completed_count + 1,
    ):
        partial = collector.collect(
            [context],
            metadata={"partial": True},
        )
        all_records.extend(partial.records)
        checkpoint_temp = checkpoint_path.with_suffix(".json.tmp")
        checkpoint_temp.write_text(
            json.dumps(
                {
                    "schema_version": (
                        "skycausal.calibration-checkpoint.v2"
                    ),
                    "config_fingerprint": checkpoint_fingerprint,
                    "completed_context_count": index,
                    "completed_context_ids": [
                        item.context_id for item in contexts[:index]
                    ],
                    "record_count": len(all_records),
                    "records": [
                        record.to_dict() for record in all_records
                    ],
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        checkpoint_temp.replace(checkpoint_path)
        print(
            f"[calibration] {index}/{len(contexts)} "
            f"{context.context_id}: {len(partial.records)} records",
            flush=True,
        )
    dataset = CalibrationDataset(
        records=tuple(all_records),
        horizons=tuple(args.horizons),
        metadata={
            "protocol": "phase4-calibration-pilot-v1",
            "context_count": len(contexts),
            "tape_count_per_context": len(contexts[0].tapes),
            "recipe_count": len(recipes),
            "recipe_ids": [recipe.recipe_id for recipe in recipes],
            "recipe_hashes": {
                recipe.recipe_id: recipe.recipe_hash
                for recipe in recipes
            },
            "expected_context_tapes": [
                {
                    "context_id": context.context_id,
                    "tape_id": tape_id,
                }
                for context in contexts
                for tape_id, _tape in context.tapes
            ],
            "context_manifest_hash": context_manifest_hash,
            "fjsp_service_url": args.fjsp_service_url,
            "fjsp_image_digest": PHASE4_CP_SAT_IMAGE_DIGEST,
            "fjsp_provenance": provenance,
            "no_heuristic_tuning": True,
        },
    )
    report = calibration_report(dataset)
    (output_dir / "calibration_dataset.json").write_text(
        json.dumps(dataset.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_dir / "calibration_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return dataset, report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--fjsp-service-url",
        default="http://localhost:18120",
    )
    parser.add_argument(
        "--fjsp-image",
        default="skyengine-fjsp-best:two-stage-freeze-v0",
    )
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=[5, 10, 20, 50],
    )
    parser.add_argument("--terminal-max-steps", type=int, default=200)
    parser.add_argument("--context-limit", type=int, default=20)
    parser.add_argument("--tape-limit", type=int)
    parser.add_argument("--recipe-limit", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    dataset, report = run(parse_args())
    print(
        json.dumps(
            {
                "dataset_hash": dataset.digest,
                "record_count": len(dataset.records),
                "recommended_horizon": report["recommended_horizon"],
            },
            indent=2,
        )
    )
