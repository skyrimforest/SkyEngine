"""CLI for decision dataset and model artifact contract operations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .artifact import (
    build_model_artifact_manifest,
    validate_model_artifact,
)
from .contracts import DecisionTransition, read_json, sha256_file
from .dataset import (
    build_cluster_split,
    validate_dataset_directory,
    validate_transitions,
    write_decision_dataset,
)
from .flat_root_teacher import (
    HELDOUT_EXECUTION_ROLE,
    TEACHER_PLANNING_ROLE,
    flat_root_teacher_group_from_run,
    validate_flat_root_teacher_directory,
    write_flat_root_teacher_group,
)


def _print(value) -> None:
    print(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


def _read_raw_transitions(path: Path):
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read input JSONL: {path}") from exc
    transitions = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(
                f"blank JSONL record at line {line_number}"
            )
        try:
            value = json.loads(line)
            transitions.append(DecisionTransition.from_dict(value))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(
                f"invalid transition at line {line_number}: {exc}"
            ) from exc
    return validate_transitions(transitions)


def _create_dataset(args) -> None:
    input_path = Path(args.input)
    transitions = _read_raw_transitions(input_path)
    split_manifest = build_cluster_split(
        transitions,
        ratios={
            "train": args.train_ratio,
            "development": args.development_ratio,
            "locked_validation": args.locked_validation_ratio,
        },
        seed=args.seed,
    )
    manifest = write_decision_dataset(
        Path(args.output_dir),
        transitions,
        split_manifest,
        source_artifacts={
            str(input_path): sha256_file(input_path),
        },
        metadata={"created_by": "decision_backend.cli create-dataset"},
    )
    _print(
        {
            "dataset_dir": str(Path(args.output_dir)),
            "dataset_id": manifest.dataset_id,
            "dataset_manifest_hash": manifest.manifest_hash,
            "record_count": manifest.record_count,
            "split_record_counts": manifest.split_record_counts,
        }
    )


def _validate_dataset(args) -> None:
    transitions, split_manifest, manifest = (
        validate_dataset_directory(Path(args.dataset_dir))
    )
    _print(
        {
            "dataset_dir": str(Path(args.dataset_dir)),
            "dataset_id": manifest.dataset_id,
            "dataset_manifest_hash": manifest.manifest_hash,
            "record_count": len(transitions),
            "split_manifest_hash": split_manifest.manifest_hash,
            "split_record_counts": manifest.split_record_counts,
            "status": "valid",
        }
    )


def _build_artifact(args) -> None:
    manifest = build_model_artifact_manifest(
        Path(args.artifact_dir),
        code_commit=args.code_commit,
        container_digest=args.container_digest,
        promotion_status=args.promotion_status,
    )
    _print(
        {
            "artifact_dir": str(Path(args.artifact_dir)),
            "artifact_hash": manifest.artifact_hash,
            "promotion_status": manifest.promotion_status,
            "status": "created",
        }
    )


def _validate_artifact(args) -> None:
    manifest = validate_model_artifact(Path(args.artifact_dir))
    _print(
        {
            "artifact_dir": str(Path(args.artifact_dir)),
            "artifact_hash": manifest.artifact_hash,
            "promotion_status": manifest.promotion_status,
            "status": "valid",
        }
    )


def _create_teacher_group(args) -> None:
    run_path = Path(args.run)
    manifest_path = Path(args.manifest)
    feature_schema_path = Path(args.feature_schema)
    action_schema_path = Path(args.action_schema)
    branches, group = flat_root_teacher_group_from_run(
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
    written_group = write_flat_root_teacher_group(
        Path(args.output_dir),
        branches,
    )
    _print(
        {
            "output_dir": str(Path(args.output_dir)),
            "counterfactual_group_id": (
                written_group.counterfactual_group_id
            ),
            "group_hash": written_group.group_hash,
            "branch_count": len(branches),
            "selected_action": group.teacher_selected_action_id,
            "seed_role": group.seed_role,
            "status": "created",
        }
    )


def _validate_teacher_group(args) -> None:
    branches, group, transitions = (
        validate_flat_root_teacher_directory(
            Path(args.teacher_dir)
        )
    )
    _print(
        {
            "teacher_dir": str(Path(args.teacher_dir)),
            "counterfactual_group_id": (
                group.counterfactual_group_id
            ),
            "group_hash": group.group_hash,
            "branch_count": len(branches),
            "transition_count": len(transitions),
            "status": "valid",
        }
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DecisionBackend training-plane contracts"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    create_dataset = subparsers.add_parser(
        "create-dataset",
        help="validate raw transition JSONL and freeze a split dataset",
    )
    create_dataset.add_argument("input")
    create_dataset.add_argument("output_dir")
    create_dataset.add_argument("--seed", type=int, default=20260805)
    create_dataset.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
    )
    create_dataset.add_argument(
        "--development-ratio",
        type=float,
        default=0.15,
    )
    create_dataset.add_argument(
        "--locked-validation-ratio",
        type=float,
        default=0.15,
    )
    create_dataset.set_defaults(handler=_create_dataset)

    validate_dataset = subparsers.add_parser(
        "validate-dataset",
        help="verify dataset schemas, hashes, and cluster isolation",
    )
    validate_dataset.add_argument("dataset_dir")
    validate_dataset.set_defaults(handler=_validate_dataset)

    build_artifact = subparsers.add_parser(
        "build-artifact-manifest",
        help="bind model files and gate evidence into artifact.json",
    )
    build_artifact.add_argument("artifact_dir")
    build_artifact.add_argument("--code-commit", required=True)
    build_artifact.add_argument("--container-digest", required=True)
    build_artifact.add_argument(
        "--promotion-status",
        default="candidate",
    )
    build_artifact.set_defaults(handler=_build_artifact)

    validate_artifact = subparsers.add_parser(
        "validate-artifact",
        help="verify all artifact hashes and cross-contract links",
    )
    validate_artifact.add_argument("artifact_dir")
    validate_artifact.set_defaults(handler=_validate_artifact)

    create_teacher = subparsers.add_parser(
        "create-teacher-group",
        help=(
            "convert one complete Flat Root MC run into an immutable "
            "six-branch Teacher group"
        ),
    )
    create_teacher.add_argument("run")
    create_teacher.add_argument("manifest")
    create_teacher.add_argument("output_dir")
    create_teacher.add_argument("--protocol-sha256", required=True)
    create_teacher.add_argument("--feature-schema", required=True)
    create_teacher.add_argument("--action-schema", required=True)
    create_teacher.add_argument(
        "--reserved-execution-seed",
        type=int,
        required=True,
    )
    create_teacher.add_argument("--mapf-commit", required=True)
    create_teacher.add_argument("--fjsp-commit", required=True)
    create_teacher.add_argument("--num-jobs", type=int, required=True)
    create_teacher.add_argument(
        "--num-machines",
        type=int,
        required=True,
    )
    create_teacher.add_argument("--num-agv", type=int, default=4)
    create_teacher.add_argument(
        "--total-operation-count",
        type=int,
        required=True,
    )
    create_teacher.add_argument(
        "--episode-cap",
        type=int,
        default=1000,
    )
    create_teacher.add_argument(
        "--seed-role",
        choices=(TEACHER_PLANNING_ROLE, HELDOUT_EXECUTION_ROLE),
        default=TEACHER_PLANNING_ROLE,
    )
    create_teacher.set_defaults(handler=_create_teacher_group)

    validate_teacher = subparsers.add_parser(
        "validate-teacher-group",
        help="verify Flat Root Teacher branches, labels, and transitions",
    )
    validate_teacher.add_argument("teacher_dir")
    validate_teacher.set_defaults(handler=_validate_teacher_group)
    return parser


def main() -> None:
    args = _parser().parse_args()
    try:
        args.handler(args)
    except (FileExistsError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc


if __name__ == "__main__":
    main()
