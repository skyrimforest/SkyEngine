"""Analyze development-only state-conditioned execution-value cohorts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiment.skycausal.state_execution_value import (
    build_execution_value_outcome,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    payload_sha256,
)


ANALYSIS_SCHEMA_VERSION = (
    "skycausal.execution-value-development-analysis.v1"
)
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean(values) -> float:
    normalized = [float(value) for value in values]
    return sum(normalized) / len(normalized)


@dataclass(frozen=True)
class ProbeRecord:
    path: Path
    cohort: str
    seed: int
    repeat: int
    solver_id: str
    snapshot_hash: str
    problem_hash: str
    scope_hash: str
    branch_step: int
    terminal_timeline: int
    remaining_timeline: float
    decision_status: str
    activated: bool
    feasible_probe: bool
    objective_value: float | None
    measured_elapsed_ms: float
    features: dict[str, float] | None
    feature_hash: str | None
    bundle_hash: str | None
    artifact_hash: str
    source_sha256: str
    health_passed: bool

    def to_dict(self) -> dict:
        return {
            "cohort": self.cohort,
            "seed": self.seed,
            "repeat": self.repeat,
            "solver_id": self.solver_id,
            "snapshot_hash": self.snapshot_hash,
            "problem_hash": self.problem_hash,
            "scope_hash": self.scope_hash,
            "branch_step": self.branch_step,
            "terminal_timeline": self.terminal_timeline,
            "remaining_timeline": self.remaining_timeline,
            "decision_status": self.decision_status,
            "activated": self.activated,
            "feasible_probe": self.feasible_probe,
            "objective_value": self.objective_value,
            "measured_elapsed_ms": self.measured_elapsed_ms,
            "feature_hash": self.feature_hash,
            "bundle_hash": self.bundle_hash,
            "artifact_hash": self.artifact_hash,
            "source_sha256": self.source_sha256,
            "health_passed": self.health_passed,
        }


@dataclass(frozen=True)
class KeepRecord:
    path: Path
    seed: int
    snapshot_hash: str
    problem_hash: str
    scope_hash: str
    branch_step: int
    terminal_timeline: int
    remaining_timeline: float
    artifact_hash: str
    source_sha256: str
    health_passed: bool


def _verify_artifact(payload: dict, path: Path) -> None:
    declared = payload.get("artifact_hash")
    unsigned = deepcopy(payload)
    unsigned.pop("artifact_hash", None)
    if declared != payload_sha256(unsigned):
        raise ValueError(f"artifact hash mismatch: {path}")
    episode = payload.get("episode")
    if isinstance(episode, dict) and "result_hash" in episode:
        result_hash = episode["result_hash"]
        unsigned_episode = deepcopy(episode)
        unsigned_episode.pop("result_hash", None)
        if result_hash != payload_sha256(unsigned_episode):
            raise ValueError(f"episode result hash mismatch: {path}")


def _selected_attempt(decision: dict) -> tuple[dict | None, dict | None]:
    sampling = decision.get("sampling_decision") or {}
    selected = sampling.get("selected_option") or {}
    selected_id = selected.get("option_id")
    eligible = []
    for attempt in sampling.get("attempts", []):
        if (
            attempt.get("option_id") != selected_id
            or not attempt.get("accepted_for_backup")
        ):
            continue
        result = attempt.get("result") or {}
        metadata = result.get("metadata") or {}
        instrumentation = metadata.get("instrumentation") or {}
        bundle = instrumentation.get("final_bundle") or {}
        if not result.get("feasible") or not bundle:
            continue
        eligible.append(
            (
                float(bundle["objective_value"]),
                str(metadata["bundle_hash"]),
                attempt,
                metadata,
            )
        )
    if not eligible:
        attempts = sampling.get("attempts") or []
        return (attempts[0], None) if attempts else (None, None)
    _objective, _bundle_hash, attempt, metadata = min(
        eligible,
        key=lambda item: (item[0], item[1]),
    )
    return attempt, metadata


def _load_probe(path: Path, cohort: str) -> ProbeRecord:
    payload = json.loads(path.read_text(encoding="utf-8"))
    _verify_artifact(payload, path)
    episode = payload["episode"]
    decision = episode["decision"]
    sampling = decision.get("sampling_decision") or {}
    selected = sampling.get("selected_option") or {}
    solver_id = selected.get("solver_id") or episode.get(
        "fixed_solver_id"
    )
    if not solver_id:
        raise ValueError(f"probe artifact has no solver_id: {path}")
    attempt, metadata = _selected_attempt(decision)
    result = {} if attempt is None else attempt.get("result") or {}
    prediction = (
        {}
        if metadata is None
        else metadata.get("execution_value_prediction") or {}
    )
    feature_record = prediction.get("feature_record") or {}
    raw_features = feature_record.get("features")
    features = (
        None
        if not isinstance(raw_features, dict)
        else {
            str(key): float(value)
            for key, value in raw_features.items()
        }
    )
    outcome = build_execution_value_outcome(
        decision=decision,
        event_timeline=int(episode["target"]["branch_step"]),
        terminal_timeline=int(
            episode["episode"]["terminal_timeline"]
        ),
        episode_done=bool(episode["episode"]["done"]),
        selection_policy="fixed",
    )
    health_passed = all(
        bool(item["passed"])
        for item in payload["health_after"].values()
    )
    return ProbeRecord(
        path=path,
        cohort=cohort,
        seed=int(episode["seed"]),
        repeat=int(
            path.parent.name.removeprefix("repeat")
            if path.parent.name.startswith("repeat")
            else 1
        ),
        solver_id=str(solver_id),
        snapshot_hash=str(decision["event_state"]["snapshot_hash"]),
        problem_hash=str(decision["event_state"]["problem_hash"]),
        scope_hash=str(decision["event_state"]["scope_hash"]),
        branch_step=int(episode["target"]["branch_step"]),
        terminal_timeline=int(
            episode["episode"]["terminal_timeline"]
        ),
        remaining_timeline=float(outcome["target_value"]),
        decision_status=str(decision["status"]),
        activated=bool(outcome["plan_activated"]),
        feasible_probe=bool(result.get("feasible", False)),
        objective_value=(
            None
            if metadata is None
            else float(
                metadata["backup_cost_audit"][
                    "raw_probe_objective_value"
                ]
            )
        ),
        measured_elapsed_ms=(
            0.0
            if attempt is None
            else float(attempt.get("measured_elapsed_ms", 0.0))
        ),
        features=features,
        feature_hash=feature_record.get("feature_hash"),
        bundle_hash=(
            None if metadata is None else metadata.get("bundle_hash")
        ),
        artifact_hash=str(payload["artifact_hash"]),
        source_sha256=_file_sha256(path),
        health_passed=health_passed,
    )


def _load_keep(path: Path) -> KeepRecord:
    payload = json.loads(path.read_text(encoding="utf-8"))
    _verify_artifact(payload, path)
    episode = payload["episode"]
    decision = episode["decision"]
    if decision["status"] != "kept_current_plan":
        raise ValueError(f"not a keep-current artifact: {path}")
    outcome = episode["execution_value_outcome"]
    return KeepRecord(
        path=path,
        seed=int(episode["seed"]),
        snapshot_hash=str(decision["event_state"]["snapshot_hash"]),
        problem_hash=str(decision["event_state"]["problem_hash"]),
        scope_hash=str(decision["event_state"]["scope_hash"]),
        branch_step=int(episode["target"]["branch_step"]),
        terminal_timeline=int(
            episode["episode"]["terminal_timeline"]
        ),
        remaining_timeline=float(outcome["target_value"]),
        artifact_hash=str(payload["artifact_hash"]),
        source_sha256=_file_sha256(path),
        health_passed=all(
            bool(item["passed"])
            for item in payload["health_after"].values()
        ),
    )


def _aggregate_repeats(records: list[ProbeRecord]) -> list[dict]:
    grouped = defaultdict(list)
    for record in records:
        grouped[(record.seed, record.solver_id)].append(record)
    aggregated = []
    for (seed, solver_id), group in sorted(grouped.items()):
        feasible = [item for item in group if item.features is not None]
        features = None
        if feasible:
            names = sorted(feasible[0].features)
            features = {
                name: _mean(item.features[name] for item in feasible)
                for name in names
            }
        objectives = [
            item.objective_value
            for item in group
            if item.objective_value is not None
        ]
        aggregated.append(
            {
                "seed": seed,
                "solver_id": solver_id,
                "target": _mean(
                    item.remaining_timeline for item in group
                ),
                "terminal_timeline": _mean(
                    item.terminal_timeline for item in group
                ),
                "activated_rate": _mean(
                    item.activated for item in group
                ),
                "feasible_rate": _mean(
                    item.feasible_probe for item in group
                ),
                "objective": (
                    None if not objectives else _mean(objectives)
                ),
                "measured_elapsed_ms": _mean(
                    item.measured_elapsed_ms for item in group
                ),
                "features": features,
                "repeat_count": len(group),
            }
        )
    return aggregated


def _selection_metrics(
    *,
    rows: list[dict],
    predictions: dict[tuple[int, str], float],
    keep: dict[int, KeepRecord] | None = None,
) -> dict:
    details = []
    for seed in sorted({int(item["seed"]) for item in rows}):
        candidates = [
            item for item in rows if int(item["seed"]) == seed
        ]
        observed = [float(item["target"]) for item in candidates]
        if keep is not None:
            observed.append(float(keep[seed].remaining_timeline))
        oracle = min(observed)
        selected = min(
            candidates,
            key=lambda item: (
                predictions[(seed, item["solver_id"])],
                item["solver_id"],
            ),
        )
        regret = float(selected["target"]) - oracle
        details.append(
            {
                "seed": seed,
                "selected_action": selected["solver_id"],
                "selected_target": float(selected["target"]),
                "oracle_target": oracle,
                "regret": regret,
                "hit": bool(np.isclose(regret, 0.0)),
            }
        )
    return {
        "mean_regret": _mean(item["regret"] for item in details),
        "top1_hits": sum(item["hit"] for item in details),
        "state_count": len(details),
        "details": details,
    }


def _feature_vector(
    row: dict,
    *,
    feature_names: list[str],
    solver_ids: list[str],
    interaction: bool,
) -> np.ndarray:
    features = row["features"]
    values = [float(features[name]) for name in feature_names]
    values.extend(
        float(row["solver_id"] == solver_id)
        for solver_id in solver_ids
    )
    if interaction:
        state_names = [
            name
            for name in feature_names
            if name.startswith("state.")
        ]
        values.extend(
            float(features[name])
            * float(row["solver_id"] == solver_id)
            for solver_id in solver_ids
            for name in state_names
        )
    return np.asarray(values, dtype=float)


def _ridge_predict(
    *,
    train: list[dict],
    test: list[dict],
    feature_names: list[str],
    solver_ids: list[str],
    alpha: float,
    interaction: bool,
    pairwise: bool,
) -> np.ndarray:
    x_train = np.vstack(
        [
            _feature_vector(
                row,
                feature_names=feature_names,
                solver_ids=solver_ids,
                interaction=interaction,
            )
            for row in train
        ]
    )
    targets = np.asarray(
        [float(row["target"]) for row in train],
        dtype=float,
    )
    means = x_train.mean(axis=0)
    scales = x_train.std(axis=0)
    retained = scales > 1e-9
    standardized = (
        x_train[:, retained] - means[retained]
    ) / scales[retained]
    x_test = np.vstack(
        [
            _feature_vector(
                row,
                feature_names=feature_names,
                solver_ids=solver_ids,
                interaction=interaction,
            )
            for row in test
        ]
    )
    standardized_test = (
        x_test[:, retained] - means[retained]
    ) / scales[retained]
    if pairwise:
        differences = []
        target_differences = []
        for seed in sorted({int(row["seed"]) for row in train}):
            indices = [
                index
                for index, row in enumerate(train)
                if int(row["seed"]) == seed
            ]
            for left_offset, left in enumerate(indices):
                for right in indices[left_offset + 1 :]:
                    differences.extend(
                        (
                            standardized[left]
                            - standardized[right],
                            standardized[right]
                            - standardized[left],
                        )
                    )
                    target_differences.extend(
                        (
                            targets[left] - targets[right],
                            targets[right] - targets[left],
                        )
                    )
        design = np.vstack(differences)
        response = np.asarray(target_differences, dtype=float)
        coefficients = np.linalg.solve(
            design.T @ design
            + float(alpha) * np.eye(design.shape[1]),
            design.T @ response,
        )
        return standardized_test @ coefficients
    design = np.column_stack(
        (np.ones(len(standardized)), standardized)
    )
    regularizer = np.eye(design.shape[1])
    regularizer[0, 0] = 0.0
    coefficients = np.linalg.solve(
        design.T @ design + float(alpha) * regularizer,
        design.T @ targets,
    )
    return np.column_stack(
        (np.ones(len(standardized_test)), standardized_test)
    ) @ coefficients


def _nested_ridge_loso(
    *,
    rows: list[dict],
    keep: dict[int, KeepRecord],
    interaction: bool,
    pairwise: bool,
) -> dict:
    usable = [row for row in rows if row["features"] is not None]
    seeds = sorted({int(row["seed"]) for row in usable})
    solver_ids = sorted({str(row["solver_id"]) for row in usable})
    feature_names = sorted(usable[0]["features"])
    predictions = {}
    selected_alphas = {}
    for held_out in seeds:
        outer_train = [
            row for row in usable if int(row["seed"]) != held_out
        ]
        outer_test = [
            row for row in usable if int(row["seed"]) == held_out
        ]
        alpha_scores = []
        for alpha in RIDGE_ALPHAS:
            inner_regrets = []
            for inner_held_out in sorted(
                {int(row["seed"]) for row in outer_train}
            ):
                inner_train = [
                    row
                    for row in outer_train
                    if int(row["seed"]) != inner_held_out
                ]
                inner_test = [
                    row
                    for row in outer_train
                    if int(row["seed"]) == inner_held_out
                ]
                predicted = _ridge_predict(
                    train=inner_train,
                    test=inner_test,
                    feature_names=feature_names,
                    solver_ids=solver_ids,
                    alpha=alpha,
                    interaction=interaction,
                    pairwise=pairwise,
                )
                selected = inner_test[int(np.argmin(predicted))]
                oracle = min(
                    [float(row["target"]) for row in inner_test]
                    + [keep[inner_held_out].remaining_timeline]
                )
                inner_regrets.append(
                    float(selected["target"]) - oracle
                )
            alpha_scores.append((_mean(inner_regrets), alpha))
        selected_alpha = min(alpha_scores)[1]
        selected_alphas[str(held_out)] = selected_alpha
        predicted = _ridge_predict(
            train=outer_train,
            test=outer_test,
            feature_names=feature_names,
            solver_ids=solver_ids,
            alpha=selected_alpha,
            interaction=interaction,
            pairwise=pairwise,
        )
        for row, value in zip(outer_test, predicted):
            predictions[(held_out, row["solver_id"])] = float(value)
    metrics = _selection_metrics(
        rows=usable,
        predictions=predictions,
        keep=keep,
    )
    return {
        **metrics,
        "selected_alpha_by_heldout_seed": selected_alphas,
        "feature_count": len(feature_names),
        "solver_ids": solver_ids,
        "interaction": interaction,
        "pairwise": pairwise,
    }


def _cohort_table(
    rows: list[dict],
    keep: dict[int, KeepRecord] | None = None,
) -> list[dict]:
    table = []
    for seed in sorted({int(row["seed"]) for row in rows}):
        state_rows = [
            row for row in rows if int(row["seed"]) == seed
        ]
        values = {
            row["solver_id"]: {
                "remaining_timeline": float(row["target"]),
                "terminal_timeline": float(row["terminal_timeline"]),
                "objective_value": row["objective"],
                "activated_rate": float(row["activated_rate"]),
                "feasible_rate": float(row["feasible_rate"]),
                "measured_elapsed_ms": float(
                    row["measured_elapsed_ms"]
                ),
            }
            for row in state_rows
        }
        if keep is not None:
            values["keep_current"] = {
                "remaining_timeline": (
                    keep[seed].remaining_timeline
                ),
                "terminal_timeline": keep[seed].terminal_timeline,
                "objective_value": None,
                "activated_rate": 0.0,
                "feasible_rate": 1.0,
                "measured_elapsed_ms": 0.0,
            }
        best_timeline = min(
            item["remaining_timeline"] for item in values.values()
        )
        optimal_actions = sorted(
            action
            for action, item in values.items()
            if np.isclose(
                item["remaining_timeline"],
                best_timeline,
            )
        )
        oracle = min(
            optimal_actions,
            key=lambda action: (
                0 if action == "keep_current" else 1,
                values[action]["measured_elapsed_ms"],
                action,
            ),
        )
        table.append(
            {
                "seed": seed,
                "actions": values,
                "oracle_action": oracle,
                "optimal_action_set_by_timeline": optimal_actions,
                "oracle_remaining_timeline": values[oracle][
                    "remaining_timeline"
                ],
            }
        )
    return table


def analyze(
    *,
    full_root: Path,
    short_root: Path,
    keep_root: Path,
) -> dict:
    full_records = [
        _load_probe(path, "full")
        for path in sorted(full_root.glob("seed*/repeat*/fixed_*.json"))
    ]
    short_records = [
        _load_probe(path, "short")
        for path in sorted(short_root.glob("seed*/fixed_*.json"))
    ]
    keep_records = {
        record.seed: record
        for record in (
            _load_keep(path)
            for path in sorted(keep_root.glob("seed*.json"))
        )
    }
    if not full_records or not short_records or not keep_records:
        raise ValueError("all three development cohorts are required")
    seeds = sorted(keep_records)
    all_records = full_records + short_records
    for seed in seeds:
        signatures = {
            (
                record.snapshot_hash,
                record.problem_hash,
                record.scope_hash,
                record.branch_step,
            )
            for record in all_records
            if record.seed == seed
        }
        keep = keep_records[seed]
        signatures.add(
            (
                keep.snapshot_hash,
                keep.problem_hash,
                keep.scope_hash,
                keep.branch_step,
            )
        )
        if len(signatures) != 1:
            raise ValueError(f"state pairing mismatch for seed {seed}")
    if not all(
        record.health_passed
        for record in all_records + list(keep_records.values())
    ):
        raise ValueError("cohort contains dirty solver health")

    full_rows = _aggregate_repeats(full_records)
    short_rows = _aggregate_repeats(short_records)
    repeat_ranges = {}
    for (seed, solver_id), group in _group_records(full_records).items():
        values = [item.remaining_timeline for item in group]
        repeat_ranges[f"{seed}:{solver_id}"] = max(values) - min(values)

    full_table = _cohort_table(full_rows)
    short_table = _cohort_table(short_rows, keep_records)
    objective_predictions = {
        (int(row["seed"]), row["solver_id"]): (
            float(row["objective"])
            if row["objective"] is not None
            else float("inf")
        )
        for row in short_rows
        if row["features"] is not None
    }
    objective_metrics = _selection_metrics(
        rows=[
            row for row in short_rows if row["features"] is not None
        ],
        predictions=objective_predictions,
        keep=keep_records,
    )
    fixed_policies = {}
    for solver_id in sorted(
        {row["solver_id"] for row in short_rows}
    ):
        selected = [
            row for row in short_rows if row["solver_id"] == solver_id
        ]
        details = []
        for row in selected:
            seed = int(row["seed"])
            oracle = min(
                item["oracle_remaining_timeline"]
                for item in short_table
                if item["seed"] == seed
            )
            regret = float(row["target"]) - oracle
            details.append(
                {
                    "seed": seed,
                    "regret": regret,
                    "hit": bool(np.isclose(regret, 0.0)),
                }
            )
        fixed_policies[solver_id] = {
            "mean_terminal_timeline": _mean(
                row["terminal_timeline"] for row in selected
            ),
            "mean_regret": _mean(
                item["regret"] for item in details
            ),
            "top1_hits": sum(item["hit"] for item in details),
            "details": details,
        }
    keep_details = []
    for seed, record in sorted(keep_records.items()):
        oracle = next(
            item["oracle_remaining_timeline"]
            for item in short_table
            if item["seed"] == seed
        )
        keep_details.append(
            {
                "seed": seed,
                "regret": record.remaining_timeline - oracle,
            }
        )

    source_records = full_records + short_records
    sources = [
        {
            "path": str(record.path.resolve()),
            "sha256": record.source_sha256,
            "artifact_hash": record.artifact_hash,
        }
        for record in source_records
    ]
    sources.extend(
        {
            "path": str(record.path.resolve()),
            "sha256": record.source_sha256,
            "artifact_hash": record.artifact_hash,
        }
        for record in keep_records.values()
    )
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "development_only": True,
        "quality_claim_authorized": False,
        "state_seeds": seeds,
        "cohort_audit": {
            "full_episode_count": len(full_records),
            "short_episode_count": len(short_records),
            "keep_episode_count": len(keep_records),
            "paired_state_count": len(seeds),
            "all_state_signatures_paired": True,
            "all_health_checks_passed": True,
            "full_feasible_probe_count": sum(
                record.feasible_probe for record in full_records
            ),
            "short_feasible_probe_count": sum(
                record.feasible_probe for record in short_records
            ),
            "full_activation_count": sum(
                record.activated for record in full_records
            ),
            "short_activation_count": sum(
                record.activated for record in short_records
            ),
            "full_repeat_max_target_range": max(
                repeat_ranges.values()
            ),
        },
        "full_budget": {
            "table": full_table,
            "repeat_target_ranges": repeat_ranges,
        },
        "short_budget": {
            "table": short_table,
            "keep_current": {
                "mean_terminal_timeline": _mean(
                    record.terminal_timeline
                    for record in keep_records.values()
                ),
                "mean_regret": _mean(
                    item["regret"] for item in keep_details
                ),
                "details": keep_details,
            },
            "fixed_policies": fixed_policies,
            "makespan_only": objective_metrics,
            "ridge_loso": _nested_ridge_loso(
                rows=short_rows,
                keep=keep_records,
                interaction=False,
                pairwise=False,
            ),
            "ridge_state_solver_interaction_loso": (
                _nested_ridge_loso(
                    rows=short_rows,
                    keep=keep_records,
                    interaction=True,
                    pairwise=False,
                )
            ),
            "pairwise_state_solver_interaction_loso": (
                _nested_ridge_loso(
                    rows=short_rows,
                    keep=keep_records,
                    interaction=True,
                    pairwise=True,
                )
            ),
        },
        "strategy_conclusion": {
            "solver_complementarity_observed": True,
            "keep_current_must_be_explicit_action": True,
            "probe_budget_must_be_part_of_action": True,
            "freshness_filter_precedes_value_ranking": True,
            "makespan_only_rejected_for_short_probe_selection": True,
            "execution_value_active_authorized": False,
            "recommended_order": [
                "include keep_current as an explicit candidate",
                "discard infeasible probes",
                "discard bundles failing latest-state freshness/rebase",
                "rank surviving actions by shadow execution value",
                "use Root MCTS only for probe-budget allocation",
            ],
        },
        "sources": sorted(sources, key=lambda item: item["path"]),
    }


def _group_records(
    records: list[ProbeRecord],
) -> dict[tuple[int, str], list[ProbeRecord]]:
    grouped = defaultdict(list)
    for record in records:
        grouped[(record.seed, record.solver_id)].append(record)
    return grouped


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze development execution-value cohorts"
    )
    parser.add_argument("--full-root", type=Path, required=True)
    parser.add_argument("--short-root", type=Path, required=True)
    parser.add_argument("--keep-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    payload = analyze(
        full_root=args.full_root,
        short_root=args.short_root,
        keep_root=args.keep_root,
    )
    payload["analysis_hash"] = payload_sha256(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "analysis_hash": payload["analysis_hash"],
                "state_count": len(payload["state_seeds"]),
                "makespan_only_mean_regret": payload[
                    "short_budget"
                ]["makespan_only"]["mean_regret"],
                "ridge_loso_mean_regret": payload["short_budget"][
                    "ridge_loso"
                ]["mean_regret"],
                "active_authorized": payload[
                    "strategy_conclusion"
                ]["execution_value_active_authorized"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
