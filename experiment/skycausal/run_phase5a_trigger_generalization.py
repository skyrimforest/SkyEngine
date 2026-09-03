"""Formal Phase 5A multi-workload trigger and route-pair benchmark."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
from typing import Any

import numpy as np

from experiment.skycausal.counterfactual_evaluation import RecipeRuntime
from experiment.skycausal.explanation.paired_execution import (
    PairedBranchExecutor,
)
from experiment.skycausal.monitoring.search_opportunity import (
    SearchOpportunityDetector,
    SafetyTrigger,
    TriggerContext,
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
)
from experiment.skycausal.monitoring.trigger_evaluation import (
    evaluate_trigger_decisions,
)
from experiment.skycausal.monitoring.trigger_policy import TriggerPolicy
from experiment.skycausal.phase5a.route_pairing import run_route_pair
from experiment.skycausal.phase5a.workloads import (
    Phase5WorkloadSpec,
    phase5_workloads,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
    canonical_hash,
)
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase5a_trigger_20260814"
)
WINDOW_STEPS = 10
DECISION_INTERVAL_STEPS = 10
COOLDOWN_STEPS = 20
DELTA = 2.0
PERIODIC_INTERVALS = (10, 20, 30, 40)
ROUTE_HORIZON = 20
ACTIVE_RECIPE_ID = "recipe.greedy_nearest_liveness"
CANDIDATE_RECIPE_IDS = (
    "recipe.greedy_nearest_liveness",
    "recipe.greedy_nearest_resastar",
    "recipe.greedy_hungarian_resastar",
    "recipe.greedy_urgency_resastar",
)
IMPLEMENTATION_FILES = (
    "experiment/skycausal/run_phase5a_trigger_generalization.py",
    "experiment/skycausal/phase5a/workloads.py",
    "experiment/skycausal/phase5a/route_pairing.py",
    "experiment/skycausal/monitoring/trigger_benchmark.py",
    "experiment/skycausal/monitoring/trigger_dataset.py",
    "experiment/skycausal/monitoring/trigger_evaluation.py",
    "experiment/skycausal/monitoring/search_opportunity.py",
    "experiment/skycausal/monitoring/trigger_policy.py",
    "experiment/skycausal/counterfactual_evaluation.py",
    "experiment/skycausal/sequential/transition.py",
    "experiment/skycausal/explanation/paired_execution.py",
    "experiment/skycausal/explanation/counterfactual_explainer.py",
)


@dataclass(frozen=True)
class TapeSpec:
    tape_id: str
    exception_events: tuple[dict[str, Any], ...]


TAPES = (
    TapeSpec("no_failure", ()),
    TapeSpec(
        "single_agv_early",
        (
            {
                "type": "agv_breakdown",
                "step_offset": 25,
                "agv_id": 0,
                "duration_steps": 5,
            },
        ),
    ),
)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _source_hashes() -> dict[str, str]:
    return {
        path: hashlib.sha256(
            (REPO_ROOT / path).read_bytes()
        ).hexdigest()
        for path in IMPLEMENTATION_FILES
    }


def _processing_tape(
    env,
    *,
    exception_events: tuple[dict[str, Any], ...],
) -> ExogenousTape:
    processing_times = []
    for job in env.pogema_env.jobs:
        for operation in job.ops:
            options = operation.machine_options_with_time or [
                (machine_id, operation.proc_time)
                for machine_id in operation.machine_options
            ]
            for machine_id, value in options:
                processing_times.append(
                    {
                        "job_id": int(job.job_id),
                        "op_id": int(operation.op_id),
                        "machine_id": int(machine_id),
                        "value": float(value),
                    }
                )
    return ExogenousTape(
        exception_events=exception_events,
        processing_times=tuple(processing_times),
        strict_processing_times=True,
    )


def _env(spec: Phase5WorkloadSpec):
    random.seed(42)
    np.random.seed(42)
    env = create_env_from_config(
        deepcopy(spec.config),
        mapf_algorithm="reservation_astar",
    )
    env.reset(seed=42)
    env.exception_injector.set_exogenous_seed(42)
    return env


def _root(
    *,
    env,
    tape: ExogenousTape,
    recipe,
    catalog,
) -> SearchNodeState:
    runtime = RecipeRuntime(recipe, catalog=catalog)
    return SearchNodeState(
        env_snapshot=env.export_snapshot(),
        active_recipe=recipe,
        runtime_snapshot=runtime.export_snapshot(),
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=int(env.env_timeline),
        search_depth=0,
    )


def _cold_root(env, tape: ExogenousTape) -> SearchNodeState:
    return SearchNodeState(
        env_snapshot=env.export_snapshot(),
        active_recipe=None,
        runtime_snapshot=None,
        tape_hash=tape.digest,
        tape_offset=0,
        physical_step=int(env.env_timeline),
        search_depth=0,
    )


def _recipes():
    by_id = {
        item.recipe_id: item
        for item in ResearchCandidateAllowlist.phase3_default().recipes
    }
    return tuple(by_id[recipe_id] for recipe_id in CANDIDATE_RECIPE_IDS)


def _thresholds() -> TriggerThresholds:
    return TriggerThresholds(
        opportunity_threshold=0.4,
        release_threshold=0.24,
    )


def _trigger_policy() -> TriggerPolicy:
    return TriggerPolicy(
        detector=SearchOpportunityDetector(_thresholds()),
        safety_trigger=SafetyTrigger(),
        cooldown_steps=COOLDOWN_STEPS,
    )


def _runner(
    *,
    env,
    catalog,
    recipes,
    periodic_steps: int,
    terminal_max_steps: int,
) -> OnlineTriggerBenchmark:
    return OnlineTriggerBenchmark(
        env_template=env,
        catalog=catalog,
        candidate_recipes=recipes,
        external_gates={},
        monitoring_window_steps=WINDOW_STEPS,
        decision_interval_steps=DECISION_INTERVAL_STEPS,
        periodic_steps=periodic_steps,
        terminal_max_steps=terminal_max_steps,
    )


def _pair_identity(
    workload: Phase5WorkloadSpec,
    tape_spec: TapeSpec,
) -> str:
    return f"{workload.workload_id}__{tape_spec.tape_id}"


def _run_policy(
    *,
    output: Path,
    fingerprint: str,
    workload: Phase5WorkloadSpec,
    tape_spec: TapeSpec,
    method_label: str,
    method: TriggerMethod,
    periodic_steps: int,
    collect_labels: bool,
    catalog,
    recipes,
) -> tuple[dict[str, Any], list[SearchTriggerRecord]]:
    pair_id = _pair_identity(workload, tape_spec)
    path = output / "policy_pairs" / f"{pair_id}__{method_label}.json"
    if path.exists():
        payload = _load_json(path)
        if payload.get("experiment_fingerprint") != fingerprint:
            raise ValueError(f"stale Phase 5A policy artifact: {path}")
        return payload, [
            SearchTriggerRecord.from_dict(item)
            for item in payload.get("records", ())
        ]

    env = _env(workload)
    tape = _processing_tape(
        env,
        exception_events=tape_spec.exception_events,
    )
    active_recipe = next(
        item for item in recipes if item.recipe_id == ACTIVE_RECIPE_ID
    )
    root = _root(
        env=env,
        tape=tape,
        recipe=active_recipe,
        catalog=catalog,
    )
    result = _runner(
        env=env,
        catalog=catalog,
        recipes=recipes,
        periodic_steps=periodic_steps,
        terminal_max_steps=workload.terminal_max_steps,
    ).run(
        method=method,
        context_id=workload.workload_id,
        tape_id=tape_spec.tape_id,
        state_category=workload.family,
        root_state=root,
        exogenous_tape=tape,
        trigger_policy=(
            _trigger_policy()
            if method is TriggerMethod.STATE_TRIGGERED
            else None
        ),
        collect_oracle_labels=collect_labels,
        max_execution_steps=workload.terminal_max_steps,
    )
    payload = {
        "schema_version": "skycausal.phase5a-policy-pair.v1",
        "experiment_fingerprint": fingerprint,
        "pair_id": pair_id,
        "method_label": method_label,
        "periodic_steps": (
            periodic_steps
            if method is TriggerMethod.PERIODIC_SEARCH
            else None
        ),
        "workload": workload.identity_dict(),
        "tape": {
            "tape_id": tape_spec.tape_id,
            "tape_hash": tape.digest,
            "exception_events": list(tape_spec.exception_events),
        },
        "root": {
            "snapshot_hash": root.env_snapshot_hash,
            "runtime_hash": root.runtime_snapshot.digest,
            "search_state_hash": root.search_state_hash,
        },
        "run": result.to_dict(),
        "records": [
            record.to_dict() for record in result.label_records
        ],
    }
    _atomic_json(path, payload)
    print(
        f"[policy] {pair_id} {method_label} "
        f"makespan={result.terminal_makespan} "
        f"calls={result.search_invocations}",
        flush=True,
    )
    return payload, list(result.label_records)


def _run_route_pair(
    *,
    output: Path,
    fingerprint: str,
    workload: Phase5WorkloadSpec,
    tape_spec: TapeSpec,
    catalog,
    recipes,
) -> dict[str, Any]:
    pair_id = _pair_identity(workload, tape_spec)
    path = output / "route_pairs" / f"{pair_id}.json"
    if path.exists():
        payload = _load_json(path)
        if payload.get("experiment_fingerprint") != fingerprint:
            raise ValueError(f"stale Phase 5A route artifact: {path}")
        return payload

    env = _env(workload)
    tape = _processing_tape(
        env,
        exception_events=tape_spec.exception_events,
    )
    reservation = next(
        item
        for item in recipes
        if item.recipe_id == "recipe.greedy_nearest_resastar"
    )
    liveness = next(
        item
        for item in recipes
        if item.recipe_id == "recipe.greedy_nearest_liveness"
    )
    result = run_route_pair(
        context_id=workload.workload_id,
        node_state=_cold_root(env, tape),
        exogenous_tape=tape,
        executor=PairedBranchExecutor(
            env_template=env,
            catalog=catalog,
            mechanism_interval_steps=10,
            terminal_max_steps=workload.terminal_max_steps,
        ),
        actual_recipe=reservation,
        alternative_recipe=liveness,
        route_horizon=ROUTE_HORIZON,
        terminal_max_steps=workload.terminal_max_steps,
    )
    payload = {
        "schema_version": "skycausal.phase5a-route-artifact.v1",
        "experiment_fingerprint": fingerprint,
        "pair_id": pair_id,
        "workload": workload.identity_dict(),
        "tape_id": tape_spec.tape_id,
        "result": result.to_dict(),
    }
    _atomic_json(path, payload)
    print(
        f"[route] {pair_id} "
        f"edge_l1={result.heatmap_distances['edge_l1']:.3f}",
        flush=True,
    )
    return payload


def _aggregate_policy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    aggregate = {}
    labels = sorted({str(row["method_label"]) for row in rows})
    for label in labels:
        selected = [row for row in rows if row["method_label"] == label]
        makespans = [
            float(row["run"]["terminal_makespan"])
            for row in selected
            if row["run"]["terminal_makespan"] is not None
        ]
        aggregate[label] = {
            "episode_count": len(selected),
            "terminal_count": len(makespans),
            "mean_makespan": (
                mean(makespans) if makespans else None
            ),
            "search_calls": sum(
                int(row["run"]["search_invocations"])
                for row in selected
            ),
            "rollout_count": sum(
                int(row["run"]["rollout_count"])
                for row in selected
            ),
            "simulated_physical_steps": sum(
                int(row["run"]["simulated_physical_steps"])
                for row in selected
            ),
            "search_runtime_ms": sum(
                float(row["run"]["search_runtime_ms"])
                for row in selected
            ),
            "monitoring_runtime_ms": sum(
                float(row["run"]["monitor_runtime_ms"])
                + float(row["run"]["feature_runtime_ms"])
                + float(row["run"]["trigger_runtime_ms"])
                for row in selected
            ),
            "all_roots_unchanged": all(
                bool(row["run"]["root_unchanged"])
                for row in selected
            ),
        }
    return aggregate


def _paired_regret(
    rows: list[dict[str, Any]],
    *,
    baseline: str,
) -> dict[str, Any]:
    baseline_by_pair = {
        row["pair_id"]: row["run"]["terminal_makespan"]
        for row in rows
        if row["method_label"] == baseline
    }
    result = {}
    for label in sorted({row["method_label"] for row in rows}):
        differences = []
        for row in rows:
            if row["method_label"] != label:
                continue
            current = row["run"]["terminal_makespan"]
            base = baseline_by_pair.get(row["pair_id"])
            if current is not None and base is not None:
                differences.append(float(current) - float(base))
        result[label] = {
            "paired_count": len(differences),
            "mean_regret": (
                mean(differences) if differences else None
            ),
            "max_regret": max(differences) if differences else None,
            "zero_regret_pairs": sum(
                abs(value) <= 1e-9 for value in differences
            ),
        }
    return result


def _trigger_analysis(
    records: tuple[SearchTriggerRecord, ...],
) -> dict[str, Any]:
    detector = SearchOpportunityDetector(_thresholds())
    decisions = {}
    scored = []
    for record in records:
        decision = detector.evaluate(
            record.feature_vector,
            context=TriggerContext(
                active_recipe_id=record.active_recipe_id
            ),
        )
        decisions[record.record_id] = decision.trigger
        scored.append(
            {
                "record_id": record.record_id,
                "workload_id": record.context_id,
                "tape_id": record.tape_id,
                "step": record.step,
                "score": decision.score,
                "trigger": decision.trigger,
                "oracle_gain": record.oracle_gain,
                "reasons": list(decision.reasons),
            }
        )
    metrics = evaluate_trigger_decisions(
        records,
        decisions,
        delta=DELTA,
    )
    hard_positive = sorted(
        (
            row
            for row in scored
            if (
                row["oracle_gain"] is not None
                and float(row["oracle_gain"]) >= DELTA
            )
        ),
        key=lambda row: (
            bool(row["trigger"]),
            abs(
                float(row["score"])
                - _thresholds().opportunity_threshold
            ),
            -float(row["oracle_gain"]),
            row["record_id"],
        ),
    )
    false_negative = [
        row for row in hard_positive if not bool(row["trigger"])
    ]
    hard_negative = sorted(
        (
            row
            for row in scored
            if (
                (
                    row["oracle_gain"] is None
                    or float(row["oracle_gain"]) < DELTA
                )
                and row["trigger"]
            )
        ),
        key=lambda row: (-float(row["score"]), row["record_id"]),
    )
    return {
        "thresholds": _thresholds().to_dict(),
        "metrics": metrics.to_dict(),
        "hard_positive_definition": (
            f"oracle_gain >= {DELTA:g}; ranked by false-negative status, "
            "distance to the frozen threshold, and oracle gain"
        ),
        "hard_positive_count": len(hard_positive),
        "false_negative_count": len(false_negative),
        "hard_negative_count": len(hard_negative),
        "hard_positives": hard_positive[:20],
        "false_negatives": false_negative[:20],
        "hard_negatives": hard_negative[:20],
        "scored_records": scored,
    }


def _route_analysis(rows: list[dict[str, Any]]) -> dict[str, Any]:
    route_rows = [row["result"] for row in rows]
    by_workload: dict[str, list[dict[str, Any]]] = {}
    for row, payload in zip(route_rows, rows):
        by_workload.setdefault(
            payload["workload"]["workload_id"],
            [],
        ).append(row)
    stability = {}
    for workload_id, items in sorted(by_workload.items()):
        hhi_deltas = [
            float(
                item["alternative_checkpoint"]["values"].get(
                    "traffic.edge_hhi",
                    0.0,
                )
            )
            - float(
                item["actual_checkpoint"]["values"].get(
                    "traffic.edge_hhi",
                    0.0,
                )
            )
            for item in items
        ]
        nonzero_signs = {
            1 if value > 0 else -1
            for value in hhi_deltas
            if abs(value) > 1e-12
        }
        stability[workload_id] = {
            "pair_count": len(items),
            "hhi_deltas_liveness_minus_reservation": hhi_deltas,
            "stable_nonzero_direction": len(nonzero_signs) == 1,
            "mean_edge_l1": mean(
                float(item["heatmap_distances"]["edge_l1"])
                for item in items
            ),
            "mean_edge_jensen_shannon": mean(
                float(
                    item["heatmap_distances"][
                        "edge_jensen_shannon"
                    ]
                )
                for item in items
            ),
        }
    return {
        "pair_count": len(route_rows),
        "nonidentical_edge_pairs": sum(
            float(item["heatmap_distances"]["edge_l1"]) > 1e-12
            for item in route_rows
        ),
        "by_workload": stability,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    workloads = phase5_workloads(REPO_ROOT)
    if args.workload:
        selected = set(args.workload)
        workloads = tuple(
            item for item in workloads if item.workload_id in selected
        )
    periodic_intervals = tuple(
        int(value)
        for value in (
            args.periodic.split(",")
            if isinstance(args.periodic, str)
            else args.periodic
        )
    )
    source_hashes = _source_hashes()
    protocol = {
        "schema_version": "skycausal.phase5a-protocol.v1",
        "workloads": [item.identity_dict() for item in workloads],
        "tapes": [
            {
                "tape_id": item.tape_id,
                "exception_events": list(item.exception_events),
            }
            for item in TAPES
        ],
        "window_steps": WINDOW_STEPS,
        "decision_interval_steps": DECISION_INTERVAL_STEPS,
        "cooldown_steps": COOLDOWN_STEPS,
        "periodic_intervals": list(periodic_intervals),
        "oracle_delta": DELTA,
        "route_horizon": ROUTE_HORIZON,
        "active_recipe_id": ACTIVE_RECIPE_ID,
        "candidate_recipe_ids": list(CANDIDATE_RECIPE_IDS),
        "trigger_thresholds": _thresholds().to_dict(),
        "source_hashes": source_hashes,
    }
    fingerprint = canonical_hash(protocol)
    _atomic_json(
        output / "phase5a_protocol.json",
        {
            **protocol,
            "experiment_fingerprint": fingerprint,
        },
    )

    catalog = SolverCatalog.from_runtime_factories()
    recipes = _recipes()
    policy_rows = []
    all_records: list[SearchTriggerRecord] = []
    route_rows = []
    for workload in workloads:
        for tape_spec in TAPES:
            row, records = _run_policy(
                output=output,
                fingerprint=fingerprint,
                workload=workload,
                tape_spec=tape_spec,
                method_label="never_search",
                method=TriggerMethod.NEVER_SEARCH,
                periodic_steps=20,
                collect_labels=True,
                catalog=catalog,
                recipes=recipes,
            )
            policy_rows.append(row)
            all_records.extend(records)
            methods = [
                (
                    "always_search",
                    TriggerMethod.ALWAYS_SEARCH,
                    20,
                ),
                (
                    "state_triggered",
                    TriggerMethod.STATE_TRIGGERED,
                    20,
                ),
                *[
                    (
                        f"periodic_{interval}",
                        TriggerMethod.PERIODIC_SEARCH,
                        interval,
                    )
                    for interval in periodic_intervals
                ],
            ]
            for label, method, interval in methods:
                row, _ = _run_policy(
                    output=output,
                    fingerprint=fingerprint,
                    workload=workload,
                    tape_spec=tape_spec,
                    method_label=label,
                    method=method,
                    periodic_steps=interval,
                    collect_labels=False,
                    catalog=catalog,
                    recipes=recipes,
                )
                policy_rows.append(row)
            route_rows.append(
                _run_route_pair(
                    output=output,
                    fingerprint=fingerprint,
                    workload=workload,
                    tape_spec=tape_spec,
                    catalog=catalog,
                    recipes=recipes,
                )
            )

    dataset = SearchTriggerDataset(
        records=tuple(all_records),
        metadata={
            "experiment_fingerprint": fingerprint,
            "expected_workload_tape_pairs": len(workloads) * len(TAPES),
            "group_split": {
                item.workload_id: item.split for item in workloads
            },
            "group_key": "workload_id",
            "oracle_delta": DELTA,
        },
    )
    _atomic_json(output / "trigger_dataset.json", dataset.to_dict())
    aggregate = _aggregate_policy(policy_rows)
    trigger_calls = aggregate.get(
        "state_triggered",
        {},
    ).get("search_calls", 0)
    periodic_labels = [
        label for label in aggregate if label.startswith("periodic_")
    ]
    compute_matched = (
        min(
            periodic_labels,
            key=lambda label: (
                abs(aggregate[label]["search_calls"] - trigger_calls),
                aggregate[label]["search_calls"],
                label,
            ),
        )
        if periodic_labels
        else None
    )
    report = {
        "schema_version": "skycausal.phase5a-report.v1",
        "experiment_fingerprint": fingerprint,
        "implementation_hashes": source_hashes,
        "protocol": protocol,
        "dataset": {
            "record_count": len(dataset.records),
            "dataset_hash": dataset.dataset_hash,
            "positive_count": sum(
                record.oracle_gain is not None
                and record.oracle_gain >= DELTA
                for record in dataset.records
            ),
            "negative_count": sum(
                record.oracle_gain is None
                or record.oracle_gain < DELTA
                for record in dataset.records
            ),
        },
        "trigger_analysis": _trigger_analysis(dataset.records),
        "policy_aggregate": aggregate,
        "regret_to_always": _paired_regret(
            policy_rows,
            baseline="always_search",
        ),
        "compute_matched_periodic": {
            "selected_method": compute_matched,
            "trigger_search_calls": trigger_calls,
            "periodic_search_calls": (
                aggregate[compute_matched]["search_calls"]
                if compute_matched is not None
                else None
            ),
            "trigger_mean_makespan": aggregate.get(
                "state_triggered",
                {},
            ).get("mean_makespan"),
            "periodic_mean_makespan": (
                aggregate[compute_matched]["mean_makespan"]
                if compute_matched is not None
                else None
            ),
        },
        "route_preference": _route_analysis(route_rows),
        "all_roots_unchanged": all(
            bool(row["run"]["root_unchanged"])
            for row in policy_rows
        )
        and all(row["result"]["root_unchanged"] for row in route_rows),
        "external_solver_used": False,
        "mcts_used": False,
    }
    _atomic_json(output / "phase5a_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
    )
    parser.add_argument("--workload", action="append")
    parser.add_argument(
        "--periodic",
        default=",".join(str(item) for item in PERIODIC_INTERVALS),
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
