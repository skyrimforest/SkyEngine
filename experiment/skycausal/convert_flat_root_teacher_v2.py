#!/usr/bin/env python3
"""Convert one accepted v2 attempt bundle into a Teacher group."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from uuid import uuid4

from experiment.skycausal.flat_root_teacher_retry import (
    accepted_attempt_artifacts,
)
from trainer.decision_backend.contracts import (
    read_json,
    sha256_file,
    write_json,
)
from trainer.decision_backend.flat_root_teacher import (
    HELDOUT_EXECUTION_ROLE,
    TEACHER_PLANNING_ROLE,
    flat_root_teacher_group_from_run,
    validate_flat_root_teacher_directory,
    write_flat_root_teacher_group,
)


ATTEMPT_REFERENCE_SCHEMA_VERSION = (
    "skycausal.flat-root-teacher-attempt-reference.v1"
)
ATTEMPT_REFERENCE_FILE = "attempt_bundle_ref.json"


def validate_v2_teacher_directory(
    directory: Path,
    *,
    attempt_bundle: Path,
    protocol_sha256: str,
) -> dict:
    directory = Path(directory)
    attempt_bundle = Path(attempt_bundle)
    branches, group, transitions = (
        validate_flat_root_teacher_directory(directory)
    )
    run_path, manifest_path, bundle = accepted_attempt_artifacts(
        attempt_bundle,
        expected_protocol_sha256=protocol_sha256,
    )
    reference = read_json(directory / ATTEMPT_REFERENCE_FILE)
    expected_fields = {
        "schema_version",
        "protocol_sha256",
        "attempt_bundle_path",
        "attempt_bundle_sha256",
        "attempt_bundle_hash",
        "accepted_attempt_index",
        "accepted_run_sha256",
        "accepted_manifest_sha256",
        "counterfactual_group_id",
        "teacher_group_hash",
        "seed_role",
    }
    if set(reference) != expected_fields:
        raise ValueError("attempt bundle reference fields are invalid")
    if (
        reference["schema_version"]
        != ATTEMPT_REFERENCE_SCHEMA_VERSION
    ):
        raise ValueError("attempt bundle reference schema mismatch")
    expected = {
        "protocol_sha256": protocol_sha256,
        "attempt_bundle_sha256": sha256_file(attempt_bundle),
        "attempt_bundle_hash": bundle["bundle_hash"],
        "accepted_attempt_index": bundle["accepted_attempt_index"],
        "accepted_run_sha256": sha256_file(run_path),
        "accepted_manifest_sha256": sha256_file(manifest_path),
        "counterfactual_group_id": group.counterfactual_group_id,
        "teacher_group_hash": group.group_hash,
        "seed_role": group.seed_role,
    }
    mismatches = [
        name
        for name, value in expected.items()
        if reference.get(name) != value
    ]
    if mismatches:
        raise ValueError(
            "attempt bundle reference mismatch: "
            + ", ".join(mismatches)
        )
    if any(
        branch.protocol_sha256 != protocol_sha256
        or branch.source_run_sha256 != expected["accepted_run_sha256"]
        or branch.source_manifest_sha256
        != expected["accepted_manifest_sha256"]
        for branch in branches
    ):
        raise ValueError("Teacher branches do not bind accepted attempt")
    group_key = bundle["group_key"]
    first = branches[0]
    if (
        first.state_seed != group_key["state_seed"]
        or first.rollout_seed != group_key["rollout_seed"]
        or first.seed_role != group_key["seed_role"]
        or first.snapshot_artifact_sha256
        != group_key["snapshot_artifact_sha256"]
    ):
        raise ValueError("Teacher group and attempt bundle key mismatch")
    return {
        "status": "valid",
        "counterfactual_group_id": group.counterfactual_group_id,
        "teacher_group_hash": group.group_hash,
        "attempt_bundle_hash": bundle["bundle_hash"],
        "accepted_attempt_index": bundle["accepted_attempt_index"],
        "branch_count": len(branches),
        "transition_count": len(transitions),
    }


def create_v2_teacher_group(args: argparse.Namespace) -> dict:
    bundle_path = Path(args.attempt_bundle)
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    run_path, manifest_path, bundle = accepted_attempt_artifacts(
        bundle_path,
        expected_protocol_sha256=args.protocol_sha256,
    )
    feature_schema_path = Path(args.feature_schema)
    action_schema_path = Path(args.action_schema)
    branches, _group = flat_root_teacher_group_from_run(
        read_json(run_path),
        read_json(manifest_path),
        protocol_sha256=args.protocol_sha256,
        feature_schema=read_json(feature_schema_path),
        feature_schema_sha256=sha256_file(feature_schema_path),
        action_schema=read_json(action_schema_path),
        action_schema_sha256=sha256_file(action_schema_path),
        instance_descriptors={
            "num_jobs": args.num_jobs,
            "num_machines": args.num_machines,
            "num_agv": args.num_agv,
            "total_operation_count": args.total_operation_count,
            "episode_cap": args.episode_cap,
        },
        reserved_execution_seed=args.reserved_execution_seed,
        mapf_commit=args.mapf_commit,
        fjsp_commit=args.fjsp_commit,
        source_run_sha256=sha256_file(run_path),
        source_manifest_sha256=sha256_file(manifest_path),
        seed_role=args.seed_role,
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_dir.parent / (
        f".{output_dir.name}.tmp-{uuid4().hex}"
    )
    try:
        written_group = write_flat_root_teacher_group(
            temporary,
            branches,
        )
        reference = {
            "schema_version": ATTEMPT_REFERENCE_SCHEMA_VERSION,
            "protocol_sha256": args.protocol_sha256,
            "attempt_bundle_path": str(bundle_path),
            "attempt_bundle_sha256": sha256_file(bundle_path),
            "attempt_bundle_hash": bundle["bundle_hash"],
            "accepted_attempt_index": bundle[
                "accepted_attempt_index"
            ],
            "accepted_run_sha256": sha256_file(run_path),
            "accepted_manifest_sha256": sha256_file(manifest_path),
            "counterfactual_group_id": (
                written_group.counterfactual_group_id
            ),
            "teacher_group_hash": written_group.group_hash,
            "seed_role": written_group.seed_role,
        }
        write_json(temporary / ATTEMPT_REFERENCE_FILE, reference)
        validate_v2_teacher_directory(
            temporary,
            attempt_bundle=bundle_path,
            protocol_sha256=args.protocol_sha256,
        )
        os.replace(temporary, output_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return validate_v2_teacher_directory(
        output_dir,
        attempt_bundle=bundle_path,
        protocol_sha256=args.protocol_sha256,
    )


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--attempt-bundle", type=Path, required=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create")
    create.add_argument("output_dir", type=Path)
    _add_common_arguments(create)
    create.add_argument("--feature-schema", type=Path, required=True)
    create.add_argument("--action-schema", type=Path, required=True)
    create.add_argument(
        "--reserved-execution-seed",
        type=int,
        required=True,
    )
    create.add_argument("--mapf-commit", required=True)
    create.add_argument("--fjsp-commit", required=True)
    create.add_argument("--num-jobs", type=int, required=True)
    create.add_argument("--num-machines", type=int, required=True)
    create.add_argument("--num-agv", type=int, default=4)
    create.add_argument(
        "--total-operation-count",
        type=int,
        required=True,
    )
    create.add_argument("--episode-cap", type=int, default=1000)
    create.add_argument(
        "--seed-role",
        choices=(TEACHER_PLANNING_ROLE, HELDOUT_EXECUTION_ROLE),
        required=True,
    )

    validate = commands.add_parser("validate")
    validate.add_argument("teacher_dir", type=Path)
    _add_common_arguments(validate)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "create":
        result = create_v2_teacher_group(args)
    else:
        result = validate_v2_teacher_directory(
            args.teacher_dir,
            attempt_bundle=args.attempt_bundle,
            protocol_sha256=args.protocol_sha256,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
