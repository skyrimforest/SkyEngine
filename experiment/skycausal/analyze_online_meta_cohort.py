"""Analyze a paired development cohort of unified online meta actions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    payload_sha256,
)


ANALYSIS_SCHEMA_VERSION = (
    "skycausal.online-meta-cohort-analysis.v1"
)
EXPECTED_ARTIFACT_SCHEMA = "skycausal.online-meta-instance.v2"
EXPECTED_STRATEGIES = (
    "keep_current",
    "fixed_cp_sat",
    "fixed_de",
    "fixed_pso",
    "successive_halving",
    "mcts",
    "mcts_calibrated",
)
FIXED_STRATEGIES = (
    "fixed_cp_sat",
    "fixed_de",
    "fixed_pso",
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean(values) -> float:
    normalized = [float(value) for value in values]
    return sum(normalized) / len(normalized)


def _paired_mean(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("paired summary requires observations")
    rng = np.random.default_rng(20260811)
    if array.size == 1:
        lower = upper = float(array[0])
    else:
        samples = rng.choice(
            array,
            size=(10000, array.size),
            replace=True,
        )
        means = samples.mean(axis=1)
        lower, upper = (
            float(value)
            for value in np.percentile(means, [2.5, 97.5])
        )
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "bootstrap_95_ci": [lower, upper],
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def _verify_artifact(path: Path, payload: dict) -> None:
    if payload.get("schema_version") != EXPECTED_ARTIFACT_SCHEMA:
        raise ValueError(f"unexpected artifact schema: {path}")
    if payload.get("development_only") is not True:
        raise ValueError(f"artifact is not development-only: {path}")
    if payload.get("quality_claim_authorized") is not False:
        raise ValueError(f"artifact authorizes quality claim: {path}")
    declared = payload.get("artifact_hash")
    unsigned = deepcopy(payload)
    unsigned.pop("artifact_hash", None)
    if declared != payload_sha256(unsigned):
        raise ValueError(f"artifact hash mismatch: {path}")
    episode = payload.get("episode")
    if not isinstance(episode, dict):
        raise ValueError(f"missing episode: {path}")
    result_hash = episode.get("result_hash")
    unsigned_episode = deepcopy(episode)
    unsigned_episode.pop("result_hash", None)
    if result_hash != payload_sha256(unsigned_episode):
        raise ValueError(f"episode result hash mismatch: {path}")


def _strategy(episode: dict) -> str:
    allocator = episode["allocator"]
    if allocator != "fixed":
        if allocator not in EXPECTED_STRATEGIES:
            raise ValueError(f"unknown allocator: {allocator}")
        return str(allocator)
    solver_id = episode.get("fixed_solver_id")
    mapping = {
        "fjsp.cp_sat": "fixed_cp_sat",
        "fjsp.de": "fixed_de",
        "fjsp.pso": "fixed_pso",
    }
    try:
        return mapping[solver_id]
    except KeyError as exc:
        raise ValueError(
            f"unknown fixed solver: {solver_id}"
        ) from exc


def _record(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    _verify_artifact(path, payload)
    episode = payload["episode"]
    strategy = _strategy(episode)
    target = episode.get("target")
    terminal = episode.get("episode")
    decision = episode.get("decision")
    if not isinstance(target, dict):
        raise ValueError(f"episode has no eligible target: {path}")
    if not isinstance(terminal, dict):
        raise ValueError(f"episode has no terminal record: {path}")
    if not isinstance(decision, dict):
        raise ValueError(f"episode has no decision: {path}")
    event_state = decision.get("event_state") or {}
    outcome = episode.get("execution_value_outcome") or {}
    selected_action = decision.get("selected_action") or {}
    freshness = decision.get("freshness") or {}
    selection = freshness.get("selection") or {}
    transport = terminal.get("transport_audit") or {}
    health_passed = all(
        item.get("passed") is True
        for item in payload.get("health_after", {}).values()
    )
    physical_clock = decision.get("physical_clock") or {}
    return {
        "path": path,
        "file_sha256": _file_sha256(path),
        "artifact_hash": payload["artifact_hash"],
        "seed": int(episode["seed"]),
        "strategy": strategy,
        "status": str(payload["status"]),
        "decision_status": str(decision["status"]),
        "decision_reason": str(decision["reason"]),
        "episode_done": bool(terminal.get("done")),
        "event_timeline": int(target["branch_step"]),
        "terminal_timeline": int(terminal["terminal_timeline"]),
        "remaining_timeline": (
            int(terminal["terminal_timeline"])
            - int(target["branch_step"])
        ),
        "state_key": (
            int(target["branch_step"]),
            str(event_state.get("snapshot_hash")),
            str(event_state.get("problem_hash")),
            str(event_state.get("scope_hash")),
        ),
        "selected_action_id": selected_action.get("action_id"),
        "selected_action_kind": selected_action.get("action_kind"),
        "selected_solver_id": selected_action.get("solver_id"),
        "selected_probe_budget_ms": selected_action.get(
            "probe_budget_ms"
        ),
        "outcome_action_id": outcome.get("selected_action_id"),
        "outcome_action_kind": outcome.get("selected_action_kind"),
        "fallback_preserved_current_plan": bool(
            decision.get("fallback_preserved_current_plan")
        ),
        "physical_clock_passed": (
            True
            if strategy == "keep_current"
            else physical_clock.get("passed") is True
        ),
        "physical_advanced_steps": int(
            physical_clock.get("advanced_steps", 0)
        ),
        "deadline_overrun": bool(
            decision.get("deadline_overrun", False)
        ),
        "commit_reserve_overrun": bool(
            decision.get("commit_reserve_overrun", False)
        ),
        "fresh_candidate_count": int(
            selection.get("fresh_candidate_count", 0)
        ),
        "stale_candidate_count": int(
            selection.get("stale_candidate_count", 0)
        ),
        "ranking_source": selection.get("ranking_source"),
        "health_passed": health_passed,
        "transport_passed": bool(
            transport.get("unique_finished_task_ids")
            and transport.get("unique_operation_delivery")
        ),
        "live_task_count": int(
            transport.get("live_task_count", -1)
        ),
    }


def _strategy_summary(
    strategy: str,
    rows: list[dict],
    oracle_by_seed: dict[int, int],
    keep_by_seed: dict[int, int],
) -> dict:
    deltas = [
        row["terminal_timeline"] - keep_by_seed[row["seed"]]
        for row in rows
    ]
    regrets = [
        row["terminal_timeline"] - oracle_by_seed[row["seed"]]
        for row in rows
    ]
    selected_solver = Counter(
        row["selected_solver_id"]
        for row in rows
        if row["selected_solver_id"] is not None
    )
    selected_budget = Counter(
        str(row["selected_probe_budget_ms"])
        for row in rows
        if row["selected_probe_budget_ms"] is not None
    )
    return {
        "strategy": strategy,
        "episode_count": len(rows),
        "pass_count": sum(row["status"] == "PASS" for row in rows),
        "episode_completion_count": sum(
            row["episode_done"] for row in rows
        ),
        "decision_status_counts": dict(
            sorted(Counter(row["decision_status"] for row in rows).items())
        ),
        "mean_terminal_timeline": _mean(
            row["terminal_timeline"] for row in rows
        ),
        "mean_remaining_timeline": _mean(
            row["remaining_timeline"] for row in rows
        ),
        "paired_delta_vs_keep_current": _paired_mean(deltas),
        "mean_oracle_regret": _mean(regrets),
        "oracle_hit_count": sum(value == 0 for value in regrets),
        "improved_vs_keep_count": sum(value < 0 for value in deltas),
        "tied_vs_keep_count": sum(value == 0 for value in deltas),
        "worse_vs_keep_count": sum(value > 0 for value in deltas),
        "selected_solver_counts": dict(sorted(selected_solver.items())),
        "selected_probe_budget_counts": dict(
            sorted(selected_budget.items())
        ),
        "fallback_count": sum(
            row["fallback_preserved_current_plan"] for row in rows
        ),
        "mean_physical_advanced_steps": _mean(
            row["physical_advanced_steps"] for row in rows
        ),
        "fresh_candidate_count": sum(
            row["fresh_candidate_count"] for row in rows
        ),
        "stale_candidate_count": sum(
            row["stale_candidate_count"] for row in rows
        ),
        "ranking_source_counts": dict(
            sorted(
                Counter(
                    row["ranking_source"]
                    for row in rows
                    if row["ranking_source"] is not None
                ).items()
            )
        ),
    }


def analyze(paths: list[Path]) -> dict:
    records = [_record(path) for path in sorted(paths)]
    grouped = defaultdict(dict)
    for record in records:
        seed = record["seed"]
        strategy = record["strategy"]
        if strategy in grouped[seed]:
            raise ValueError(
                f"duplicate seed/strategy artifact: {seed}/{strategy}"
            )
        grouped[seed][strategy] = record
    if not grouped:
        raise ValueError("no cohort artifacts found")
    for seed, by_strategy in grouped.items():
        missing = sorted(set(EXPECTED_STRATEGIES) - set(by_strategy))
        extra = sorted(set(by_strategy) - set(EXPECTED_STRATEGIES))
        if missing or extra:
            raise ValueError(
                f"incomplete strategy set for seed {seed}: "
                f"missing={missing}, extra={extra}"
            )
        state_keys = {
            record["state_key"] for record in by_strategy.values()
        }
        if len(state_keys) != 1:
            raise ValueError(
                f"action-independent state mismatch for seed {seed}"
            )
        for record in by_strategy.values():
            if (
                record["selected_action_id"]
                != record["outcome_action_id"]
                or record["selected_action_kind"]
                != record["outcome_action_kind"]
            ):
                raise ValueError(
                    "decision/outcome action mismatch: "
                    f"{record['path']}"
                )

    oracle_by_seed = {
        seed: min(
            record["terminal_timeline"]
            for record in by_strategy.values()
        )
        for seed, by_strategy in grouped.items()
    }
    keep_by_seed = {
        seed: by_strategy["keep_current"]["terminal_timeline"]
        for seed, by_strategy in grouped.items()
    }
    summaries = {}
    for strategy in EXPECTED_STRATEGIES:
        rows = [
            grouped[seed][strategy] for seed in sorted(grouped)
        ]
        summaries[strategy] = _strategy_summary(
            strategy,
            rows,
            oracle_by_seed,
            keep_by_seed,
        )

    state_details = []
    for seed, by_strategy in sorted(grouped.items()):
        terminal = {
            strategy: int(record["terminal_timeline"])
            for strategy, record in sorted(by_strategy.items())
        }
        oracle = oracle_by_seed[seed]
        winners = sorted(
            strategy
            for strategy, value in terminal.items()
            if value == oracle
        )
        state_details.append(
            {
                "seed": seed,
                "state_key": list(
                    next(iter(by_strategy.values()))["state_key"]
                ),
                "terminal_timeline": terminal,
                "oracle_timeline": oracle,
                "oracle_strategies": winners,
                "mcts_minus_successive_halving": (
                    terminal["mcts"]
                    - terminal["successive_halving"]
                ),
                "mcts_minus_keep_current": (
                    terminal["mcts"] - terminal["keep_current"]
                ),
                "best_fixed_timeline": min(
                    terminal[strategy]
                    for strategy in FIXED_STRATEGIES
                ),
            }
        )

    mcts_minus_halving = [
        item["mcts_minus_successive_halving"]
        for item in state_details
    ]
    best_fixed_minus_keep = [
        item["best_fixed_timeline"]
        - item["terminal_timeline"]["keep_current"]
        for item in state_details
    ]
    safety = {
        "health_failure_count": sum(
            not record["health_passed"] for record in records
        ),
        "transport_failure_count": sum(
            not record["transport_passed"] for record in records
        ),
        "unfinished_episode_count": sum(
            not record["episode_done"] for record in records
        ),
        "physical_clock_failure_count": sum(
            not record["physical_clock_passed"] for record in records
        ),
        "deadline_overrun_count": sum(
            record["deadline_overrun"] for record in records
        ),
        "commit_reserve_overrun_count": sum(
            record["commit_reserve_overrun"] for record in records
        ),
    }
    payload = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "development_only": True,
        "quality_claim_authorized": False,
        "state_count": len(grouped),
        "episode_count": len(records),
        "strategy_order": list(EXPECTED_STRATEGIES),
        "pairing_audit": {
            "complete_strategy_matrix": True,
            "action_independent_state_match": True,
            "decision_outcome_action_match": True,
        },
        "safety_audit": safety,
        "strategy_summaries": summaries,
        "comparisons": {
            "mcts_minus_successive_halving": _paired_mean(
                mcts_minus_halving
            ),
            "calibrated_mcts_minus_mcts": _paired_mean(
                [
                    item["terminal_timeline"][
                        "mcts_calibrated"
                    ]
                    - item["terminal_timeline"]["mcts"]
                    for item in state_details
                ]
            ),
            "calibrated_mcts_minus_fixed_cp_sat": _paired_mean(
                [
                    item["terminal_timeline"][
                        "mcts_calibrated"
                    ]
                    - item["terminal_timeline"]["fixed_cp_sat"]
                    for item in state_details
                ]
            ),
            "best_fixed_minus_keep_current": _paired_mean(
                best_fixed_minus_keep
            ),
        },
        "oracle_winner_counts": dict(
            sorted(
                Counter(
                    winner
                    for item in state_details
                    for winner in item["oracle_strategies"]
                ).items()
            )
        ),
        "state_details": state_details,
        "source_artifacts": [
            {
                "path": str(record["path"]),
                "file_sha256": record["file_sha256"],
                "artifact_hash": record["artifact_hash"],
            }
            for record in records
        ],
    }
    payload["analysis_hash"] = payload_sha256(payload)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze a unified online meta-search cohort"
    )
    parser.add_argument(
        "--cohort-dir",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    paths = [
        path
        for cohort_dir in args.cohort_dir
        for path in cohort_dir.glob("seed*/*.json")
    ]
    payload = analyze(paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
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
    summary = {
        "state_count": payload["state_count"],
        "episode_count": payload["episode_count"],
        "safety_audit": payload["safety_audit"],
        "mcts": payload["strategy_summaries"]["mcts"],
        "successive_halving": payload["strategy_summaries"][
            "successive_halving"
        ],
        "analysis_hash": payload["analysis_hash"],
        "output": str(args.output.resolve()),
    }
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
