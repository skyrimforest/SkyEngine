#!/usr/bin/env python3
"""Run the frozen Phase 4E trigger calibration and paired policy benchmark."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys
from typing import Any

import requests


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiment.skycausal.counterfactual_evaluation import RecipeRuntime
from experiment.skycausal.monitoring.search_opportunity import (
    SearchOpportunityDetector,
    TriggerThresholds,
)
from experiment.skycausal.monitoring.trigger_benchmark import (
    OnlineTriggerBenchmark,
    PolicyRunResult,
    TriggerMethod,
)
from experiment.skycausal.monitoring.trigger_dataset import (
    SearchTriggerDataset,
    SearchTriggerRecord,
    dataset_label_counts,
)
from experiment.skycausal.monitoring.trigger_evaluation import (
    aggregate_policy_results,
    evaluate_trigger_decisions,
    method_pareto_frontier,
    select_threshold,
    threshold_sweep,
    trigger_pareto_frontier,
)
from experiment.skycausal.sequential.dynamic_fjsp import (
    PHASE4_CP_SAT_IMAGE_DIGEST,
    phase4_online_fjsp_gate,
)
from experiment.skycausal.sequential.horizon_calibration import (
    spearman_rank_correlation,
)
from experiment.skycausal.sequential.search_state import (
    SearchNodeState,
    semantic_snapshot_hash,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
    canonical_hash,
)
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


DEFAULT_CONTEXT_ROOT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase4_calibration_20260813"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase4e_trigger_20260813"
)
DEFAULT_CONFIG = (
    REPO_ROOT
    / "experiment/skycausal/protocols/phase3_multi_factory_v0.json"
)

WINDOW_STEPS = 10
DECISION_INTERVAL_STEPS = 10
PERIODIC_STEPS = 20
COOLDOWN_STEPS = 20
TERMINAL_MAX_STEPS = 180
MAX_EXECUTION_STEPS = 180
ORACLE_GAIN_DELTA = 2.0
THRESHOLD_GRID = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
TAPE_IDS = ("no_failure", "single_agv_early")


@dataclass(frozen=True)
class ContextSpec:
    context_id: str
    active_recipe_id: str
    split: str


CONTEXT_SPECS = (
    ContextSpec(
        "context-000-normal",
        "recipe.greedy_nearest_liveness",
        "calibration",
    ),
    ContextSpec(
        "context-004-high_machine_utilization",
        "recipe.greedy_hungarian_resastar",
        "calibration",
    ),
    ContextSpec(
        "context-007-transport_congestion",
        "recipe.greedy_hungarian_resastar",
        "evaluation",
    ),
    ContextSpec(
        "context-016-post_failure_recovery",
        "recipe.greedy_hungarian_resastar",
        "evaluation",
    ),
)

IMPLEMENTATION_FILES = (
    "experiment/skycausal/monitoring/feature_schema.py",
    "experiment/skycausal/monitoring/state_monitor.py",
    "experiment/skycausal/monitoring/traffic_heatmap.py",
    "experiment/skycausal/monitoring/congestion_metrics.py",
    "experiment/skycausal/monitoring/progress_metrics.py",
    "experiment/skycausal/monitoring/solver_behavior_metrics.py",
    "experiment/skycausal/monitoring/feature_extractor.py",
    "experiment/skycausal/monitoring/search_opportunity.py",
    "experiment/skycausal/monitoring/trigger_policy.py",
    "experiment/skycausal/monitoring/search_invocation.py",
    "experiment/skycausal/monitoring/trigger_dataset.py",
    "experiment/skycausal/monitoring/trigger_evaluation.py",
    "experiment/skycausal/monitoring/trigger_benchmark.py",
    "experiment/skycausal/run_phase4e_search_trigger.py",
)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _implementation_hashes() -> dict[str, str]:
    return {
        path: _sha256(REPO_ROOT / path)
        for path in IMPLEMENTATION_FILES
    }


def _verify_service(
    *,
    service_url: str,
    image: str,
) -> dict[str, Any]:
    response = requests.get(f"{service_url.rstrip('/')}/health", timeout=5)
    response.raise_for_status()
    health = response.json()
    if health.get("status") != "ok":
        raise RuntimeError(f"FJSP health is not ok: {health}")
    if int(health.get("active_request_count", 0)) != 0:
        raise RuntimeError("FJSP service must be quiescent before Phase 4E")
    inspect = subprocess.run(
        ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
        check=True,
        capture_output=True,
        text=True,
    )
    image_id = inspect.stdout.strip()
    if image_id != PHASE4_CP_SAT_IMAGE_DIGEST:
        raise RuntimeError(
            f"FJSP image digest mismatch: {image_id}"
        )
    return {
        "service_url": service_url,
        "health": health,
        "image": image,
        "image_digest": image_id,
    }


def _manifest_rows(context_root: Path) -> dict[str, dict[str, Any]]:
    manifest = _load_json(context_root / "phase4_contexts_v1.json")
    if manifest.get("schema_version") != "skycausal.phase4-contexts.v1":
        raise ValueError("unsupported Phase 4 context manifest")
    if canonical_hash(manifest["contexts"]) != manifest["manifest_hash"]:
        raise ValueError("Phase 4 context manifest hash mismatch")
    return {
        str(row["context_id"]): row
        for row in manifest["contexts"]
    }


def _load_context(
    *,
    context_root: Path,
    manifest_row: dict[str, Any],
    tape_id: str,
    config: dict[str, Any],
):
    snapshot_path = context_root / manifest_row["snapshot_path"]
    snapshot_payload = snapshot_path.read_bytes()
    if hashlib.sha256(snapshot_payload).hexdigest() != (
        manifest_row["snapshot_artifact_hash"]
    ):
        raise ValueError("snapshot artifact hash mismatch")
    snapshot = pickle.loads(snapshot_payload)
    if semantic_snapshot_hash(snapshot) != manifest_row["snapshot_hash"]:
        raise ValueError("snapshot semantic hash mismatch")
    tape_row = next(
        item
        for item in manifest_row["tapes"]
        if item["tape_id"] == tape_id
    )
    tape = ExogenousTape.from_dict(
        _load_json(context_root / tape_row["tape_path"])
    )
    if tape.digest != tape_row["tape_hash"]:
        raise ValueError("Tape digest mismatch")
    env = create_env_from_config(
        deepcopy(config),
        mapf_algorithm="reservation_astar",
    )
    env.reset(seed=42)
    env.import_snapshot(snapshot)
    return env, tape


def _root_state(
    *,
    env,
    tape: ExogenousTape,
    recipe,
    catalog,
    namespace: str,
) -> SearchNodeState:
    runtime = RecipeRuntime(recipe, catalog=catalog)
    runtime.set_request_namespace(namespace)
    return SearchNodeState(
        env_snapshot=env.export_snapshot(),
        active_recipe=recipe,
        runtime_snapshot=runtime.export_snapshot(),
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=int(env.env_timeline),
        search_depth=0,
    )


def _runner(
    *,
    env,
    catalog,
    recipes,
):
    return OnlineTriggerBenchmark(
        env_template=env,
        catalog=catalog,
        candidate_recipes=recipes,
        external_gates={
            "fjsp.online_fjsp": phase4_online_fjsp_gate(),
        },
        monitoring_window_steps=WINDOW_STEPS,
        decision_interval_steps=DECISION_INTERVAL_STEPS,
        periodic_steps=PERIODIC_STEPS,
        terminal_max_steps=TERMINAL_MAX_STEPS,
    )


def _dataset_pair(
    *,
    output: Path,
    fingerprint: str,
    spec: ContextSpec,
    tape_id: str,
    context_root: Path,
    manifest_row: dict[str, Any],
    config: dict[str, Any],
    catalog,
    recipes,
) -> tuple[PolicyRunResult, list[SearchTriggerRecord]]:
    path = (
        output
        / "dataset_pairs"
        / f"{spec.context_id}__{tape_id}.json"
    )
    if path.exists():
        payload = _load_json(path)
        if payload.get("experiment_fingerprint") != fingerprint:
            raise ValueError(f"stale dataset pair artifact: {path}")
        records = [
            SearchTriggerRecord.from_dict(item)
            for item in payload["records"]
        ]
        return payload["run"], records

    env, tape = _load_context(
        context_root=context_root,
        manifest_row=manifest_row,
        tape_id=tape_id,
        config=config,
    )
    recipe = next(
        item for item in recipes if item.recipe_id == spec.active_recipe_id
    )
    root = _root_state(
        env=env,
        tape=tape,
        recipe=recipe,
        catalog=catalog,
        namespace=f"phase4e-dataset-{spec.context_id}-{tape_id}",
    )
    result = _runner(
        env=env,
        catalog=catalog,
        recipes=recipes,
    ).run(
        method=TriggerMethod.NEVER_SEARCH,
        context_id=spec.context_id,
        tape_id=tape_id,
        state_category=manifest_row["state_category"],
        root_state=root,
        exogenous_tape=tape,
        collect_oracle_labels=True,
        max_execution_steps=MAX_EXECUTION_STEPS,
    )
    payload = {
        "schema_version": "skycausal.phase4e-dataset-pair.v1",
        "experiment_fingerprint": fingerprint,
        "run": result.to_dict(),
        "records": [record.to_dict() for record in result.label_records],
    }
    _atomic_json(path, payload)
    return result, result.label_records


def _policy_pair(
    *,
    output: Path,
    fingerprint: str,
    spec: ContextSpec,
    tape_id: str,
    method: TriggerMethod,
    context_root: Path,
    manifest_row: dict[str, Any],
    config: dict[str, Any],
    catalog,
    recipes,
    thresholds: TriggerThresholds,
) -> tuple[dict[str, Any], list[SearchTriggerRecord]]:
    path = (
        output
        / "policy_pairs"
        / f"{spec.context_id}__{tape_id}__{method.value}.json"
    )
    if path.exists():
        payload = _load_json(path)
        if payload.get("experiment_fingerprint") != fingerprint:
            raise ValueError(f"stale policy artifact: {path}")
        return payload["run"], [
            SearchTriggerRecord.from_dict(item)
            for item in payload.get("label_records") or ()
        ]

    env, tape = _load_context(
        context_root=context_root,
        manifest_row=manifest_row,
        tape_id=tape_id,
        config=config,
    )
    recipe = next(
        item for item in recipes if item.recipe_id == spec.active_recipe_id
    )
    root = _root_state(
        env=env,
        tape=tape,
        recipe=recipe,
        catalog=catalog,
        namespace=(
            f"phase4e-policy-{spec.context_id}-{tape_id}-{method.value}"
        ),
    )
    trigger_policy = None
    if method is TriggerMethod.STATE_TRIGGERED:
        from experiment.skycausal.monitoring.trigger_policy import TriggerPolicy

        trigger_policy = TriggerPolicy(
            detector=SearchOpportunityDetector(thresholds),
            cooldown_steps=COOLDOWN_STEPS,
        )
    result = _runner(
        env=env,
        catalog=catalog,
        recipes=recipes,
    ).run(
        method=method,
        context_id=spec.context_id,
        tape_id=tape_id,
        state_category=manifest_row["state_category"],
        root_state=root,
        exogenous_tape=tape,
        trigger_policy=trigger_policy,
        collect_oracle_labels=(
            method is TriggerMethod.STATE_TRIGGERED
        ),
        max_execution_steps=MAX_EXECUTION_STEPS,
    )
    payload = {
        "schema_version": "skycausal.phase4e-policy-pair.v1",
        "experiment_fingerprint": fingerprint,
        "run": result.to_dict(),
        "label_records": [
            record.to_dict() for record in result.label_records
        ],
    }
    _atomic_json(path, payload)
    return result.to_dict(), result.label_records


def _compact_threshold_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if key not in {"decisions", "scores"}
    }


def _gain_relationship(
    records: list[SearchTriggerRecord],
    *,
    threshold: TriggerThresholds,
) -> dict[str, Any]:
    detector = SearchOpportunityDetector(threshold)
    rows = []
    for record in records:
        if record.oracle_gain is None:
            continue
        signals = detector.signals(record.feature_vector)
        decision = detector.evaluate(
            record.feature_vector,
            context=__import__(
                "experiment.skycausal.monitoring.search_opportunity",
                fromlist=["TriggerContext"],
            ).TriggerContext(active_recipe_id=record.active_recipe_id),
        )
        rows.append(
            {
                "record_id": record.record_id,
                "score": decision.score,
                "oracle_gain": record.oracle_gain,
                "signals": signals,
            }
        )
    return {
        "record_count": len(rows),
        "spearman_score_vs_oracle_gain": spearman_rank_correlation(
            [row["score"] for row in rows],
            [row["oracle_gain"] for row in rows],
        ),
        "rows": rows,
    }


def _top_edges(heatmap: dict[str, Any], limit: int = 10) -> list[dict[str, Any]]:
    return [
        {"edge": edge, "count": count}
        for edge, count in sorted(
            (heatmap.get("edge_count") or {}).items(),
            key=lambda item: (-int(item[1]), item[0]),
        )[:limit]
    ]


def _case_study(
    policy_rows: list[dict[str, Any]],
    label_records: list[SearchTriggerRecord],
) -> dict[str, Any] | None:
    labels = {
        (record.context_id, record.tape_id, record.step): record
        for record in label_records
    }
    candidates = []
    for row in policy_rows:
        if (
            row["method"] != TriggerMethod.STATE_TRIGGERED.value
            or row["tape_id"] != "no_failure"
        ):
            continue
        for decision in row["decision_trace"]:
            record = labels.get(
                (row["context_id"], row["tape_id"], decision["step"])
            )
            if (
                decision["search_invoked"]
                and record is not None
                and record.oracle_gain is not None
                and record.oracle_gain > 0
                and str(decision["search_best_action"]).startswith("SWITCH:")
            ):
                candidates.append((record.oracle_gain, row, decision, record))
    if not candidates:
        return None
    _gain, row, before, record = max(
        candidates,
        key=lambda item: (item[0], -item[2]["step"]),
    )
    later = next(
        (
            item
            for item in row["decision_trace"]
            if item["step"] > before["step"]
        ),
        None,
    )
    before_heatmap = before.get("heatmap") or {}
    after_heatmap = (later or {}).get("heatmap") or {}
    before_edges = set(before_heatmap.get("edge_count") or {})
    after_edges = set(after_heatmap.get("edge_count") or {})
    union = before_edges | after_edges
    return {
        "context_id": row["context_id"],
        "tape_id": row["tape_id"],
        "failure_free": True,
        "trigger_step": before["step"],
        "trigger": before["trigger"],
        "feature_vector": before["features"],
        "keep_terminal_outcome": record.keep_terminal_outcome,
        "oracle_best_outcome": record.oracle_best_outcome,
        "oracle_gain": record.oracle_gain,
        "chosen_action": before["search_best_action"],
        "post_switch_step": later.get("step") if later else None,
        "post_switch_features": (
            later.get("features") if later else None
        ),
        "before_top_edges": _top_edges(before_heatmap),
        "after_top_edges": _top_edges(after_heatmap),
        "edge_set_jaccard": (
            len(before_edges & after_edges) / len(union)
            if union
            else 1.0
        ),
        "terminal_makespan": row["terminal_makespan"],
        "before_heatmap": before_heatmap,
        "after_heatmap": after_heatmap,
    }


def run(args) -> dict[str, Any]:
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    context_root = Path(args.context_root).resolve()
    config = _load_json(Path(args.config))
    manifest = _manifest_rows(context_root)
    provenance = {
        "optimization_candidate_pool": "phase3_local_only",
        "external_solver_used": False,
        "exclusion_reason": (
            "wall-clock CP-SAT changed a step-40 winner after long "
            "same-process request sequences; optimization labels require "
            "strict order-independent replay"
        ),
        "dynamic_fjsp_scope": (
            "retained only in the separate SafetyTrigger diagnostic"
        ),
    }
    catalog = SolverCatalog.from_runtime_factories()
    allowlist = ResearchCandidateAllowlist.phase3_default()
    recipes = allowlist.recipes
    implementation_hashes = _implementation_hashes()
    protocol = {
        "context_specs": [vars(item) for item in CONTEXT_SPECS],
        "tape_ids": list(TAPE_IDS),
        "window_steps": WINDOW_STEPS,
        "decision_interval_steps": DECISION_INTERVAL_STEPS,
        "periodic_steps": PERIODIC_STEPS,
        "cooldown_steps": COOLDOWN_STEPS,
        "terminal_max_steps": TERMINAL_MAX_STEPS,
        "max_execution_steps": MAX_EXECUTION_STEPS,
        "oracle_gain_delta": ORACLE_GAIN_DELTA,
        "threshold_grid": list(THRESHOLD_GRID),
        "allowlist_hash": allowlist.digest,
        "context_manifest_hash": _load_json(
            context_root / "phase4_contexts_v1.json"
        )["manifest_hash"],
        "implementation_hashes": implementation_hashes,
        "external_optimization_solver": None,
    }
    fingerprint = canonical_hash(protocol)

    records = []
    dataset_runs = []
    for spec in CONTEXT_SPECS:
        for tape_id in TAPE_IDS:
            result, pair_records = _dataset_pair(
                output=output,
                fingerprint=fingerprint,
                spec=spec,
                tape_id=tape_id,
                context_root=context_root,
                manifest_row=manifest[spec.context_id],
                config=config,
                catalog=catalog,
                recipes=recipes,
            )
            dataset_runs.append(
                result if isinstance(result, dict) else result.to_dict()
            )
            records.extend(pair_records)
            print(
                f"[dataset] {spec.context_id}/{tape_id}: "
                f"{len(pair_records)} labels",
                flush=True,
            )

    dataset = SearchTriggerDataset(
        records=tuple(records),
        metadata={
            "expected_record_count": len(records),
            "experiment_fingerprint": fingerprint,
            "oracle_gain_delta": ORACLE_GAIN_DELTA,
            "window_steps": WINDOW_STEPS,
            "decision_interval_steps": DECISION_INTERVAL_STEPS,
            "context_splits": {
                spec.context_id: spec.split for spec in CONTEXT_SPECS
            },
        },
    )
    _atomic_json(output / "search_trigger_dataset.json", dataset.to_dict())

    calibration_ids = {
        spec.context_id
        for spec in CONTEXT_SPECS
        if spec.split == "calibration"
    }
    calibration_records = [
        record for record in records if record.context_id in calibration_ids
    ]
    evaluation_records = [
        record for record in records if record.context_id not in calibration_ids
    ]
    sweep = threshold_sweep(
        calibration_records,
        thresholds=THRESHOLD_GRID,
        cooldown_steps=COOLDOWN_STEPS,
        delta=ORACLE_GAIN_DELTA,
    )
    selected = select_threshold(sweep, minimum_recall=0.8)
    frozen_thresholds = TriggerThresholds(
        opportunity_threshold=selected["opportunity_threshold"],
        release_threshold=selected["release_threshold"],
    )
    evaluation_threshold = next(
        row
        for row in threshold_sweep(
            evaluation_records,
            thresholds=(selected["opportunity_threshold"],),
            cooldown_steps=COOLDOWN_STEPS,
            delta=ORACLE_GAIN_DELTA,
            release_ratio=(
                selected["release_threshold"]
                / max(selected["opportunity_threshold"], 1e-12)
            ),
        )
    )

    policy_rows = []
    triggered_labels = []
    evaluation_specs = [
        spec for spec in CONTEXT_SPECS if spec.split == "evaluation"
    ]
    for spec in evaluation_specs:
        for tape_id in TAPE_IDS:
            for method in TriggerMethod:
                row, pair_labels = _policy_pair(
                    output=output,
                    fingerprint=fingerprint,
                    spec=spec,
                    tape_id=tape_id,
                    method=method,
                    context_root=context_root,
                    manifest_row=manifest[spec.context_id],
                    config=config,
                    catalog=catalog,
                    recipes=recipes,
                    thresholds=frozen_thresholds,
                )
                policy_rows.append(row)
                triggered_labels.extend(pair_labels)
                print(
                    f"[policy] {spec.context_id}/{tape_id}/{method.value}: "
                    f"makespan={row['terminal_makespan']} "
                    f"searches={row['search_invocations']}",
                    flush=True,
                )

    aggregate = aggregate_policy_results(policy_rows)
    triggered_decisions = {}
    for row in policy_rows:
        if row["method"] != TriggerMethod.STATE_TRIGGERED.value:
            continue
        for decision in row["decision_trace"]:
            record = next(
                (
                    item
                    for item in triggered_labels
                    if item.context_id == row["context_id"]
                    and item.tape_id == row["tape_id"]
                    and item.step == decision["step"]
                ),
                None,
            )
            if record is not None:
                triggered_decisions[record.record_id] = bool(
                    decision["search_invoked"]
                )
    online_trigger_metrics = evaluate_trigger_decisions(
        triggered_labels,
        triggered_decisions,
        delta=ORACLE_GAIN_DELTA,
    )
    case = _case_study(policy_rows, triggered_labels)
    if case is not None:
        _atomic_json(output / "case_study.json", case)
        _atomic_json(
            output / "node_heatmap_before.json",
            {
                "context_id": case["context_id"],
                "step": case["trigger_step"],
                "node_count": case["before_heatmap"].get("node_count", {}),
                "occupancy_count": case["before_heatmap"].get(
                    "occupancy_count", {}
                ),
            },
        )
        _atomic_json(
            output / "edge_heatmap_before.json",
            {
                "context_id": case["context_id"],
                "step": case["trigger_step"],
                "directed": True,
                "edge_count": case["before_heatmap"].get("edge_count", {}),
            },
        )
        _atomic_json(
            output / "edge_heatmap_after.json",
            {
                "context_id": case["context_id"],
                "step": case["post_switch_step"],
                "directed": True,
                "edge_count": case["after_heatmap"].get("edge_count", {}),
            },
        )

    report = {
        "schema_version": "skycausal.phase4e-trigger-report.v1",
        "experiment_fingerprint": fingerprint,
        "protocol": protocol,
        "provenance": provenance,
        "dataset": {
            "dataset_hash": dataset.dataset_hash,
            "record_count": len(records),
            "label_counts": dataset_label_counts(
                records,
                delta=ORACLE_GAIN_DELTA,
            ),
            "calibration_record_count": len(calibration_records),
            "evaluation_record_count": len(evaluation_records),
        },
        "threshold_calibration": {
            "sweep": [_compact_threshold_row(row) for row in sweep],
            "pareto_frontier": [
                _compact_threshold_row(row)
                for row in trigger_pareto_frontier(sweep)
            ],
            "selected": _compact_threshold_row(selected),
            "heldout_evaluation": _compact_threshold_row(
                evaluation_threshold
            ),
            "selection_rule": (
                "minimum search calls with calibration recall >= 0.8; "
                "fallback to minimum missed continuous oracle gain"
            ),
        },
        "opportunity_gain_relationship": _gain_relationship(
            evaluation_records,
            threshold=frozen_thresholds,
        ),
        "policy_rows": policy_rows,
        "policy_aggregate": aggregate,
        "online_trigger_metrics": online_trigger_metrics.to_dict(),
        "method_pareto_frontier": method_pareto_frontier(aggregate),
        "nonfailure_case_study": case,
        "all_roots_unchanged": all(
            row["root_unchanged"]
            for row in dataset_runs + policy_rows
        ),
        "implementation_hashes": implementation_hashes,
    }
    _atomic_json(output / "phase4e_trigger_report.json", report)
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-root", default=str(DEFAULT_CONTEXT_ROOT))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--service-url",
        default="http://localhost:18120",
    )
    parser.add_argument(
        "--image",
        default="skyengine-fjsp-best:two-stage-freeze-v0",
    )
    return parser.parse_args()


if __name__ == "__main__":
    result = run(parse_args())
    print(
        json.dumps(
            {
                "dataset_hash": result["dataset"]["dataset_hash"],
                "selected_threshold": result[
                    "threshold_calibration"
                ]["selected"]["opportunity_threshold"],
                "policy_aggregate": result["policy_aggregate"],
                "pareto_frontier": result["method_pareto_frontier"],
            },
            indent=2,
            sort_keys=True,
        )
    )
