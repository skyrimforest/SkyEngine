#!/usr/bin/env python3
"""Run the frozen Fixed/Depth-1/Exact-Depth-2 Phase 4 comparison."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle
import random
from statistics import mean, median, pstdev
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiment.skycausal.run_phase4_calibration import (
    DEFAULT_CONFIG,
    _load_config,
    _make_env,
    _verify_fjsp_provenance,
)
from experiment.skycausal.sequential.dynamic_fjsp import (
    phase4_candidate_allowlist,
    phase4_online_fjsp_gate,
)
from experiment.skycausal.sequential.exact_depth2 import ExactDepth2Search
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.sequential_admission import (
    SequentialAdmissionPolicy,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


DEFAULT_CALIBRATION = (
    REPO_ROOT
    / "experiment/skycausal/results/phase4_calibration_20260813"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase4_exact_depth2_20260813"
)
EXACT_IMPLEMENTATION_FILES = (
    "experiment/skycausal/counterfactual_evaluation.py",
    "experiment/skycausal/run_phase4_exact_depth2.py",
    "experiment/skycausal/sequential/exact_depth2.py",
    "experiment/skycausal/sequential/search_state.py",
    "experiment/skycausal/sequential/sequential_admission.py",
    "experiment/skycausal/sequential/transition.py",
    "sky_executor/grid_factory/factory/Component/JobSolver/http_solver/"
    "replayable_http_job_solver.py",
    "sky_executor/grid_factory/factory/Component/RouteSolver/"
    "reservation_astar_solver.py",
    "sky_executor/grid_factory/factory/snapshot.py",
)


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _select_contexts(manifest: dict, args) -> list[dict]:
    contexts = list(manifest["contexts"])
    if args.context_ids:
        wanted = set(args.context_ids)
        contexts = [
            item for item in contexts if item["context_id"] in wanted
        ]
        missing = wanted - {item["context_id"] for item in contexts}
        if missing:
            raise ValueError(f"unknown context ids: {sorted(missing)!r}")
    elif args.state_categories:
        selected = []
        for category in args.state_categories:
            match = next(
                (
                    item
                    for item in contexts
                    if item["state_category"] == category
                ),
                None,
            )
            if match is None:
                raise ValueError(f"unknown state category: {category!r}")
            selected.append(match)
        contexts = selected
    else:
        contexts = contexts[:1]
    return contexts


def _depth1_recipe(
    dataset: dict,
    *,
    context_id: str,
    tape_id: str,
    horizon: int,
    allowed_recipe_ids: set[str],
) -> str:
    priority = {
        recipe_id: index
        for index, recipe_id in enumerate(
            dataset["metadata"]["recipe_ids"]
        )
    }
    rows = [
        row
        for row in dataset["records"]
        if row["context_id"] == context_id
        and row["tape_id"] == tape_id
        and row["horizon"] == horizon
        and row["recipe_id"] in allowed_recipe_ids
        and row["truncated_score"] is not None
    ]
    if not rows:
        raise ValueError(
            "no frozen Depth-1 calibration rows for "
            f"{context_id}/{tape_id}/H={horizon}"
        )
    return min(
        rows,
        key=lambda row: (
            float(row["truncated_score"]),
            priority.get(row["recipe_id"], len(priority)),
            row["recipe_id"],
        ),
    )["recipe_id"]


def _bootstrap_mean_ci(
    values: list[float],
    *,
    seed: int = 42,
    samples: int = 5000,
) -> list[float] | None:
    if not values:
        return None
    if len(values) == 1:
        return [float(values[0]), float(values[0])]
    rng = random.Random(seed)
    estimates = sorted(
        mean(rng.choice(values) for _ in values)
        for _ in range(samples)
    )
    return [
        float(estimates[int(0.025 * (samples - 1))]),
        float(estimates[int(0.975 * (samples - 1))]),
    ]


def _paired_summary(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": float(mean(values)) if values else None,
        "median": float(median(values)) if values else None,
        "standard_deviation": (
            float(pstdev(values)) if len(values) > 1 else 0.0
        ),
        "bootstrap_95_ci_mean": _bootstrap_mean_ci(values),
    }


def _implementation_hashes() -> dict[str, str]:
    return {
        relative_path: hashlib.sha256(
            (REPO_ROOT / relative_path).read_bytes()
        ).hexdigest()
        for relative_path in EXACT_IMPLEMENTATION_FILES
    }


def _selected_work_items(contexts, args):
    work_items = []
    for context in contexts:
        tape_rows = list(context["tapes"])
        if args.tape_ids:
            wanted_tapes = set(args.tape_ids)
            tape_rows = [
                item
                for item in tape_rows
                if item["tape_id"] in wanted_tapes
            ]
        work_items.extend((context, tape_row) for tape_row in tape_rows)
    return work_items


def _experiment_fingerprint(
    *,
    dataset: dict,
    manifest: dict,
    work_items,
    recipes,
    horizon: int,
    terminal_max_steps: int,
) -> str:
    return canonical_hash(
        {
            "calibration_dataset_hash": dataset["dataset_hash"],
            "context_manifest_hash": manifest["manifest_hash"],
            "work_items": [
                {
                    "context_id": context["context_id"],
                    "snapshot_hash": context["snapshot_hash"],
                    "tape_id": tape["tape_id"],
                    "tape_hash": tape["tape_hash"],
                }
                for context, tape in work_items
            ],
            "recipes": [
                {
                    "recipe_id": recipe.recipe_id,
                    "recipe_hash": recipe.recipe_hash,
                }
                for recipe in recipes
            ],
            "decision_interval": int(horizon),
            "terminal_max_steps": int(terminal_max_steps),
            "implementation_hashes": _implementation_hashes(),
        }
    )


def _load_checkpoint(path: Path, *, fingerprint: str, work_items):
    if not path.exists():
        return []
    payload = _load_json(path)
    if payload.get("schema_version") != (
        "skycausal.phase4-exact-depth2-checkpoint.v1"
    ):
        raise ValueError("unsupported Exact Depth-2 checkpoint schema")
    if payload.get("experiment_fingerprint") != fingerprint:
        raise ValueError("Exact Depth-2 checkpoint experiment changed")
    rows = list(payload.get("rows", []))
    if int(payload.get("completed_count", -1)) != len(rows):
        raise ValueError("Exact Depth-2 checkpoint count mismatch")
    expected_prefix = [
        (context["context_id"], tape["tape_id"])
        for context, tape in work_items[: len(rows)]
    ]
    actual_prefix = [
        (row.get("context_id"), row.get("tape_id")) for row in rows
    ]
    if actual_prefix != expected_prefix:
        raise ValueError(
            "Exact Depth-2 checkpoint is not a strict work-item prefix"
        )
    for row in rows:
        artifact_path = path.parent / row["artifact_path"]
        artifact_hash = hashlib.sha256(
            artifact_path.read_bytes()
        ).hexdigest()
        if artifact_hash != row.get("artifact_sha256"):
            raise ValueError(
                "Exact Depth-2 result artifact hash mismatch for "
                f"{(row.get('context_id'), row.get('tape_id'))!r}"
            )
    return rows


def _write_checkpoint(
    path: Path,
    *,
    fingerprint: str,
    rows,
) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(
            {
                "schema_version": (
                    "skycausal.phase4-exact-depth2-checkpoint.v1"
                ),
                "experiment_fingerprint": fingerprint,
                "completed_count": len(rows),
                "rows": rows,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def run(args) -> dict:
    calibration_dir = args.calibration_dir
    dataset = _load_json(calibration_dir / "calibration_dataset.json")
    report = _load_json(calibration_dir / "calibration_report.json")
    manifest = _load_json(calibration_dir / "phase4_contexts_v1.json")
    horizon = (
        int(args.decision_interval)
        if args.decision_interval is not None
        else int(report["recommended_horizon"])
    )
    config = _load_config(args.config)
    service_url = dataset["metadata"]["fjsp_service_url"]
    provenance = _verify_fjsp_provenance(
        service_url=service_url,
        image=args.fjsp_image,
    )
    contexts = _select_contexts(manifest, args)
    recipes = phase4_candidate_allowlist(
        service_url=service_url
    ).recipes
    if args.recipe_ids:
        wanted = set(args.recipe_ids)
        recipes = tuple(
            recipe for recipe in recipes if recipe.recipe_id in wanted
        )
        missing = wanted - {recipe.recipe_id for recipe in recipes}
        if missing:
            raise ValueError(f"unknown recipe ids: {sorted(missing)!r}")
    allowed_recipe_ids = {recipe.recipe_id for recipe in recipes}
    if not recipes:
        raise ValueError("exact search requires at least one recipe")

    output_dir = args.output
    context_output = output_dir / "contexts"
    context_output.mkdir(parents=True, exist_ok=True)
    work_items = _selected_work_items(contexts, args)
    if not work_items:
        raise ValueError("no context/tape pairs selected for exact search")
    experiment_fingerprint = _experiment_fingerprint(
        dataset=dataset,
        manifest=manifest,
        work_items=work_items,
        recipes=recipes,
        horizon=horizon,
        terminal_max_steps=args.terminal_max_steps,
    )
    checkpoint_path = output_dir / "summary_checkpoint.json"
    rows = _load_checkpoint(
        checkpoint_path,
        fingerprint=experiment_fingerprint,
        work_items=work_items,
    )
    if rows:
        print(
            f"[exact-depth2] resumed {len(rows)}/{len(work_items)} "
            "context/tape pairs",
            flush=True,
        )
    template = _make_env(config, 42)
    catalog = SolverCatalog.from_runtime_factories()
    policy = SequentialAdmissionPolicy(
        catalog=catalog,
        env_template=template,
        external_gates={
            "fjsp.online_fjsp": phase4_online_fjsp_gate()
        },
    )
    search = ExactDepth2Search(
        env_template=template,
        catalog=catalog,
        admission_policy=policy,
        terminal_max_steps=args.terminal_max_steps,
    )

    remaining_work_items = work_items[len(rows):]
    for context in contexts:
        tape_rows = [
            tape_row
            for selected_context, tape_row in remaining_work_items
            if selected_context["context_id"] == context["context_id"]
        ]
        for tape_row in tape_rows:
            context_id = context["context_id"]
            tape_id = tape_row["tape_id"]
            snapshot_path = calibration_dir / context["snapshot_path"]
            if hashlib.sha256(snapshot_path.read_bytes()).hexdigest() != (
                context["snapshot_artifact_hash"]
            ):
                raise ValueError(
                    f"snapshot artifact hash mismatch for {context_id}"
                )
            with snapshot_path.open("rb") as file:
                snapshot = pickle.load(file)
            tape = ExogenousTape.from_dict(
                _load_json(calibration_dir / tape_row["tape_path"])
            )
            if tape.digest != tape_row["tape_hash"]:
                raise ValueError(
                    f"tape artifact hash mismatch for {context_id}/{tape_id}"
                )
            selected_recipe_id = _depth1_recipe(
                dataset,
                context_id=context_id,
                tape_id=tape_id,
                horizon=horizon,
                allowed_recipe_ids=allowed_recipe_ids,
            )
            root = SearchNodeState(
                env_snapshot=deepcopy(snapshot),
                active_recipe=None,
                runtime_snapshot=None,
                tape_hash=tape.digest,
                tape_offset=0,
                physical_step=int(snapshot["env_timeline"]),
                search_depth=0,
            )
            if root.env_snapshot_hash != context["snapshot_hash"]:
                raise ValueError(
                    f"snapshot semantic hash mismatch for {context_id}"
                )
            result = search.search(
                root,
                candidate_recipes=recipes,
                exogenous_tape=tape,
                decision_interval_steps=horizon,
                depth1_selected_recipe_id=selected_recipe_id,
            )
            artifact_path = (
                context_output / f"{context_id}__{tape_id}.json"
            )
            artifact_payload = json.dumps(
                result.to_dict(),
                indent=2,
                sort_keys=True,
            ).encode("utf-8")
            artifact_temporary = artifact_path.with_suffix(".json.tmp")
            artifact_temporary.write_bytes(artifact_payload)
            artifact_temporary.replace(artifact_path)
            artifact_sha256 = hashlib.sha256(
                artifact_payload
            ).hexdigest()
            best_fixed_score = (
                result.fixed_baselines[result.best_fixed_recipe_id]
                if result.best_fixed_recipe_id is not None
                else None
            )
            depth1_score = (
                result.depth1_baseline.score
                if result.depth1_baseline is not None
                else None
            )
            depth2_score = (
                result.winner.score if result.winner is not None else None
            )
            row = {
                "context_id": context_id,
                "state_category": context["state_category"],
                "tape_id": tape_id,
                "tape_hash": tape.digest,
                "decision_interval": horizon,
                "fixed_baselines": result.fixed_baselines,
                "best_fixed_recipe_id": result.best_fixed_recipe_id,
                "best_fixed_score": best_fixed_score,
                "depth1_selected_recipe_id": selected_recipe_id,
                "depth1_score": depth1_score,
                "depth2_path_id": result.winner_path_id,
                "depth2_score": depth2_score,
                "depth2_switch_count": (
                    result.winner.switch_count
                    if result.winner is not None
                    else None
                ),
                "adaptive_gain_vs_context_best_fixed": (
                    float(best_fixed_score - depth2_score)
                    if best_fixed_score is not None
                    and depth2_score is not None
                    else None
                ),
                "adaptive_gain_vs_depth1": (
                    float(depth1_score - depth2_score)
                    if depth1_score is not None
                    and depth2_score is not None
                    else None
                ),
                "terminal_status_counts": {
                    status: sum(
                        path.terminal_status == status
                        for path in result.paths
                    )
                    for status in sorted(
                        {path.terminal_status for path in result.paths}
                    )
                },
                "path_count": len(result.paths),
                "root_unchanged": result.root_unchanged,
                "compute": deepcopy(result.diagnostics),
                "artifact_path": str(
                    artifact_path.relative_to(output_dir)
                ),
                "artifact_sha256": artifact_sha256,
            }
            rows.append(row)
            _write_checkpoint(
                checkpoint_path,
                fingerprint=experiment_fingerprint,
                rows=rows,
            )
            print(
                f"[exact-depth2] {context_id}/{tape_id}: "
                f"fixed={best_fixed_score}, depth1={depth1_score}, "
                f"depth2={depth2_score}, paths={len(result.paths)}",
                flush=True,
            )

    globally_eligible = set.intersection(
        *(
            {
                recipe_id
                for recipe_id, score in row["fixed_baselines"].items()
                if score is not None
            }
            for row in rows
        )
    )
    global_fixed_recipe_id = min(
        globally_eligible,
        key=lambda recipe_id: (
            mean(
                float(row["fixed_baselines"][recipe_id])
                for row in rows
            ),
            recipe_id,
        ),
        default=None,
    )
    for row in rows:
        global_fixed_score = (
            row["fixed_baselines"][global_fixed_recipe_id]
            if global_fixed_recipe_id is not None
            else None
        )
        row["global_fixed_recipe_id"] = global_fixed_recipe_id
        row["global_fixed_score"] = global_fixed_score
        row["adaptive_gain_vs_global_fixed"] = (
            float(global_fixed_score - row["depth2_score"])
            if global_fixed_score is not None
            and row["depth2_score"] is not None
            else None
        )

    def values(name):
        return [
            float(row[name])
            for row in rows
            if row[name] is not None
        ]

    summary = {
        "schema_version": "skycausal.phase4-exact-depth2-experiment.v1",
        "calibration_dataset_hash": dataset["dataset_hash"],
        "calibration_terminal_label_hash": dataset["terminal_label_hash"],
        "decision_interval": horizon,
        "recipe_ids": [recipe.recipe_id for recipe in recipes],
        "context_tape_count": len(rows),
        "fjsp_provenance": provenance,
        "implementation_hashes": _implementation_hashes(),
        "global_best_fixed_recipe_id": global_fixed_recipe_id,
        "paired_improvement": {
            "depth2_vs_context_best_fixed": _paired_summary(
                values("adaptive_gain_vs_context_best_fixed")
            ),
            "depth2_vs_global_best_fixed": _paired_summary(
                values("adaptive_gain_vs_global_fixed")
            ),
            "depth2_vs_depth1": _paired_summary(
                values("adaptive_gain_vs_depth1")
            ),
        },
        "adaptive_strictly_beats_context_best_count": sum(
            (row["adaptive_gain_vs_context_best_fixed"] or 0) > 0
            for row in rows
        ),
        "rows": rows,
    }
    (output_dir / "exact_depth2_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=DEFAULT_CALIBRATION,
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--fjsp-image",
        default="skyengine-fjsp-best:two-stage-freeze-v0",
    )
    parser.add_argument("--decision-interval", type=int)
    parser.add_argument("--terminal-max-steps", type=int, default=200)
    parser.add_argument("--context-ids", nargs="*")
    parser.add_argument("--state-categories", nargs="*")
    parser.add_argument(
        "--tape-ids",
        nargs="*",
        default=["no_failure", "combined_early"],
    )
    parser.add_argument("--recipe-ids", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    result = run(parse_args())
    print(
        json.dumps(
            {
                "context_tape_count": result["context_tape_count"],
                "decision_interval": result["decision_interval"],
                "global_best_fixed_recipe_id": (
                    result["global_best_fixed_recipe_id"]
                ),
                "paired_improvement": result["paired_improvement"],
            },
            indent=2,
        )
    )
