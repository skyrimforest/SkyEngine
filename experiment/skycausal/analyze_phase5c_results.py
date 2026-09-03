"""Independent integrity and metric analysis for Phase 5C artifacts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean, median, pstdev
from typing import Any

from experiment.skycausal.budgeted_search.search_tree_artifact import (
    SearchTreeArtifact,
)
from experiment.skycausal.solver_recipe import canonical_hash


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = (
    REPO_ROOT
    / "experiment/skycausal/results/phase5c_budgeted_search_20260814"
)
BASELINE_METHODS = ("random", "uniform", "mcts")
TOLERANCE = 1e-9


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, payload: Any) -> None:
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _semantic(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _semantic(item)
            for key, item in value.items()
            if (
                key not in {"runtime_ms", "wall_clock_ms"}
                and not key.endswith("_runtime_ms")
            )
        }
    if isinstance(value, list):
        return [_semantic(item) for item in value]
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _close(left: Any, right: Any, *, label: str) -> None:
    if left is None or right is None:
        _require(left is right, f"{label}: {left!r} != {right!r}")
        return
    _require(
        math.isclose(
            float(left),
            float(right),
            rel_tol=0.0,
            abs_tol=TOLERANCE,
        ),
        f"{label}: {left!r} != {right!r}",
    )


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = int(math.ceil(probability * len(ordered))) - 1
    return ordered[max(0, min(index, len(ordered) - 1))]


def _bootstrap_mean_ci(
    values: list[float],
    *,
    seed: int = 42,
    samples: int = 2000,
) -> list[float]:
    _require(bool(values), "cannot bootstrap an empty sample")
    if len(values) == 1:
        return [values[0], values[0]]
    rng = random.Random(int(seed))
    estimates = sorted(
        mean(rng.choice(values) for _ in values)
        for _ in range(int(samples))
    )
    return [
        estimates[int(0.025 * (len(estimates) - 1))],
        estimates[int(0.975 * (len(estimates) - 1))],
    ]


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    _require(bool(rows), "cannot summarize an empty record group")
    regrets = [float(row["regret"]) for row in rows]
    return {
        "sample_count": len(rows),
        "mean_regret": mean(regrets),
        "median_regret": median(regrets),
        "standard_deviation_regret": (
            pstdev(regrets) if len(regrets) > 1 else 0.0
        ),
        "p90_regret": _percentile(regrets, 0.90),
        "max_regret": max(regrets),
        "failure_count": sum(bool(row["failure"]) for row in rows),
        "first_action_recovery_rate": mean(
            float(bool(row["first_action_recovery"])) for row in rows
        ),
        "path_recovery_rate": mean(
            float(bool(row["path_recovery"])) for row in rows
        ),
        "mean_rollouts": mean(float(row["rollout_count"]) for row in rows),
        "mean_transition_calls": mean(
            float(row["transition_count"]) for row in rows
        ),
        "mean_simulated_steps": mean(
            float(row["simulated_steps"]) for row in rows
        ),
        "mean_solver_calls": mean(
            float(row["solver_calls"]) for row in rows
        ),
    }


def _compare_summary(
    actual: dict[str, Any],
    recorded: dict[str, Any],
    *,
    label: str,
) -> None:
    for key, value in actual.items():
        if isinstance(value, int):
            _require(
                value == int(recorded[key]),
                f"{label}.{key}: {value} != {recorded[key]}",
            )
        else:
            _close(value, recorded[key], label=f"{label}.{key}")


def _transition_values(path: dict[str, Any], leaf_mode: str):
    names = (
        ("first", "second", "terminal")
        if leaf_mode == "terminal"
        else ("first", "second")
    )
    return tuple(
        path[name]
        for name in names
        if isinstance(path.get(name), dict)
    )


def _exact_roots(
    exact_root: Path,
    protocol: dict[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    summary_path = exact_root / "exact_depth2_summary.json"
    _require(
        _sha256(summary_path) == protocol["exact_summary_sha256"],
        "frozen Exact summary hash mismatch",
    )
    summary = _load(summary_path)
    roots = {}
    for row in summary["rows"]:
        artifact_path = exact_root / row["artifact_path"]
        _require(
            _sha256(artifact_path) == row["artifact_sha256"],
            f"frozen Exact artifact hash mismatch: {artifact_path}",
        )
        payload = _load(artifact_path)
        raw_paths = tuple(payload["paths"])
        valid_scores = [
            float(path["score"])
            for path in raw_paths
            if path.get("score") is not None
        ]
        _require(bool(valid_scores), f"no valid paths: {artifact_path}")
        failure_cap = max(valid_scores) + 1000.0
        paths = {}
        for path in raw_paths:
            path_id = str(path["path_id"])
            _require(path_id not in paths, f"duplicate Exact path: {path_id}")
            score = (
                float(path["score"])
                if path.get("score") is not None
                else failure_cap
            )
            paths[path_id] = {
                "terminal_cost": score,
                "switch_count": int(path.get("switch_count", 0)),
                "first_action_id": str(path["first"]["action"]["action_id"]),
                "transitions": {
                    leaf_mode: _transition_values(path, leaf_mode)
                    for leaf_mode in ("terminal", "h50")
                },
            }
        key = str(row["context_id"]), str(row["tape_id"])
        _require(key not in roots, f"duplicate Exact root: {key}")
        roots[key] = {
            "path_count": len(paths),
            "root_state_hash": str(payload["root_state_hash"]),
            "paths": paths,
        }
    _require(
        len(roots) == int(protocol["root_count"]),
        "Exact root count does not match protocol",
    )
    _require(
        sum(root["path_count"] for root in roots.values())
        == int(protocol["path_count"]),
        "Exact path count does not match protocol",
    )
    return roots


def _optimal(
    root: dict[str, Any],
    penalty: float,
) -> tuple[float, tuple[str, ...], tuple[str, ...]]:
    costs = {
        path_id: (
            float(path["terminal_cost"])
            + float(penalty) * int(path["switch_count"])
        )
        for path_id, path in root["paths"].items()
    }
    optimum = min(costs.values())
    optimal_paths = tuple(
        sorted(
            path_id
            for path_id, cost in costs.items()
            if math.isclose(
                cost,
                optimum,
                rel_tol=0.0,
                abs_tol=TOLERANCE,
            )
        )
    )
    optimal_actions = tuple(
        sorted(
            {
                root["paths"][path_id]["first_action_id"]
                for path_id in optimal_paths
            }
        )
    )
    return optimum, optimal_paths, optimal_actions


def _validate_protocol(
    protocol: dict[str, Any],
    report: dict[str, Any],
    records_payload: dict[str, Any],
) -> dict[str, Any]:
    signature = dict(protocol)
    recorded_fingerprint = str(signature.pop("experiment_fingerprint"))
    fingerprint = canonical_hash(signature)
    _require(
        fingerprint == recorded_fingerprint,
        "protocol experiment fingerprint mismatch",
    )
    _require(
        report["experiment_fingerprint"] == fingerprint,
        "report experiment fingerprint mismatch",
    )
    _require(
        records_payload["experiment_fingerprint"] == fingerprint,
        "records experiment fingerprint mismatch",
    )
    current_hashes = {}
    for relative, expected in protocol["source_hashes"].items():
        path = REPO_ROOT / relative
        actual = _sha256(path)
        _require(actual == expected, f"stale source hash: {relative}")
        current_hashes[relative] = actual
    _require(
        report["implementation_hashes"] == current_hashes,
        "report implementation hashes differ from protocol",
    )
    return {
        "experiment_fingerprint": fingerprint,
        "source_file_count": len(current_hashes),
        "source_hashes_current": True,
    }


def _validate_records_hash(
    records_payload: dict[str, Any],
    report: dict[str, Any],
) -> str:
    semantic_hash = canonical_hash(
        {
            "experiment_fingerprint": report["experiment_fingerprint"],
            "records": _semantic(records_payload["records"]),
            "development_selection": _semantic(
                report["development_sweep"]["selected"]
            ),
            "gate": report["formal_terminal"]["gate"],
        }
    )
    _require(
        semantic_hash == records_payload["semantic_hash"],
        "records semantic hash mismatch",
    )
    _require(
        semantic_hash == report["records_semantic_hash"],
        "report records semantic hash mismatch",
    )
    return semantic_hash


def _validate_trees(
    results: Path,
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, SearchTreeArtifact]]:
    tree_files = sorted((results / "trees").glob("*.json"))
    artifacts = {}
    for path in tree_files:
        payload = _load(path)
        artifact = SearchTreeArtifact.from_dict(payload)
        _require(
            path.stem == artifact.digest,
            f"tree filename digest mismatch: {path.name}",
        )
        _require(
            payload == artifact.to_dict(),
            f"tree round-trip mismatch: {path.name}",
        )
        artifacts[str(path.relative_to(results))] = artifact

    referenced = set()
    for index, row in enumerate(records):
        relative = str(row["search_tree_path"])
        referenced.add(relative)
        _require(
            relative in artifacts,
            f"record {index} references missing tree: {relative}",
        )
        artifact = artifacts[relative]
        _require(
            artifact.digest == row["search_tree_digest"],
            f"record {index} tree digest mismatch",
        )
        expected_method = (
            "mcts" if str(row["method"]).startswith("mcts") else row["method"]
        )
        _require(
            artifact.method == expected_method,
            f"record {index} tree method mismatch",
        )
        _require(
            len(artifact.evaluated_path_ids) == row["rollout_count"],
            f"record {index} rollout/tree count mismatch",
        )
        _require(
            len(set(artifact.evaluated_path_ids))
            == len(artifact.evaluated_path_ids),
            f"record {index} repeats an evaluated path",
        )
        _require(
            row["selected_path_id"] in artifact.evaluated_path_ids,
            f"record {index} selected an unevaluated path",
        )
        terminal_entries = {
            str(entry["path_id"]): entry
            for node in artifact.nodes
            for entry in node.terminal_evaluations
        }
        _require(
            set(terminal_entries) == set(artifact.evaluated_path_ids),
            f"record {index} tree terminal evaluations mismatch",
        )
        selected = terminal_entries[row["selected_path_id"]]
        _close(
            selected["predicted_cost"],
            row["predicted_terminal_cost"],
            label=f"record {index} predicted cost",
        )
        _close(
            selected["terminal_cost"],
            row["selected_terminal_cost"],
            label=f"record {index} terminal cost",
        )
    _require(
        referenced == set(artifacts),
        "tree directory contains unreferenced artifacts",
    )
    return (
        {
            "tree_file_count": len(tree_files),
            "referenced_tree_count": len(referenced),
            "all_tree_digests_valid": True,
            "all_tree_round_trips_valid": True,
        },
        artifacts,
    )


def _validate_record_semantics(
    records: list[dict[str, Any]],
    roots: dict[tuple[str, str], dict[str, Any]],
    trees: dict[str, SearchTreeArtifact],
) -> dict[str, Any]:
    full_budget_convergence = 0
    failed_terminal_path_count = 0
    for index, row in enumerate(records):
        key = str(row["context_id"]), str(row["tape_id"])
        _require(key in roots, f"record {index} references unknown root")
        root = roots[key]
        path_count = int(root["path_count"])
        budget = int(row["budget"])
        rollout_count = int(row["rollout_count"])
        _require(budget > 0, f"record {index} has invalid budget")
        _require(
            rollout_count == min(budget, path_count),
            f"record {index} violates rollout budget/accounting",
        )
        selected_id = str(row["selected_path_id"])
        _require(
            selected_id in root["paths"],
            f"record {index} selected an unknown path",
        )
        penalty = float(row["switch_penalty"])
        optimum, optimal_paths, optimal_actions = _optimal(root, penalty)
        selected = root["paths"][selected_id]
        selected_cost = (
            float(selected["terminal_cost"])
            + penalty * int(selected["switch_count"])
        )
        regret = selected_cost - optimum
        _require(
            regret >= -TOLERANCE,
            f"record {index} has negative independently derived regret",
        )
        _close(
            selected_cost,
            row["selected_terminal_cost"],
            label=f"record {index} selected terminal cost",
        )
        _close(optimum, row["oracle_cost"], label=f"record {index} oracle")
        _close(max(0.0, regret), row["regret"], label=f"record {index} regret")
        _require(
            tuple(row["optimal_path_ids"]) == optimal_paths,
            f"record {index} optimal path set mismatch",
        )
        _require(
            tuple(row["optimal_first_action_ids"]) == optimal_actions,
            f"record {index} optimal first-action set mismatch",
        )
        _require(
            bool(row["path_recovery"]) == (selected_id in optimal_paths),
            f"record {index} path recovery mismatch",
        )
        first_action = selected["first_action_id"]
        _require(
            row["selected_action_id"] == first_action,
            f"record {index} selected action/path mismatch",
        )
        _require(
            bool(row["first_action_recovery"])
            == (first_action in optimal_actions),
            f"record {index} first-action recovery mismatch",
        )

        leaf_mode = str(row["leaf_mode"])
        _require(
            leaf_mode in {"terminal", "h50"},
            f"record {index} has unsupported leaf mode",
        )
        evaluated_ids = trees[str(row["search_tree_path"])].evaluated_path_ids
        transitions = [
            transition
            for path_id in evaluated_ids
            for transition in root["paths"][path_id]["transitions"][leaf_mode]
        ]
        transition_count = len(transitions)
        simulated_steps = sum(
            int(transition.get("executed_steps", 0))
            for transition in transitions
        )
        _require(
            transition_count == int(row["transition_count"]),
            f"record {index} transition accounting mismatch",
        )
        _require(
            simulated_steps == int(row["simulated_steps"]),
            f"record {index} simulated-step accounting mismatch",
        )
        _require(
            simulated_steps == int(row["solver_calls"]),
            f"record {index} solver-call accounting mismatch",
        )
        if (
            leaf_mode == "terminal"
            and penalty == 0.0
            and row["method"] in {"exact", *BASELINE_METHODS}
            and budget >= path_count
        ):
            _require(
                math.isclose(float(row["regret"]), 0.0, abs_tol=TOLERANCE),
                f"record {index} failed full-budget Exact convergence",
            )
            _require(
                bool(row["first_action_recovery"])
                and bool(row["path_recovery"]),
                f"record {index} failed full-budget recovery",
            )
            full_budget_convergence += 1
        if float(selected["terminal_cost"]) >= 1000.0 + optimum:
            failed_terminal_path_count += 1
    return {
        "record_count": len(records),
        "all_regrets_nonnegative": True,
        "all_budget_limits_respected": True,
        "all_compute_accounting_valid": True,
        "full_budget_convergence_record_count": full_budget_convergence,
        "selected_failure_path_count": failed_terminal_path_count,
    }


def _baseline_analysis(
    records: list[dict[str, Any]],
    protocol: dict[str, Any],
    report: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    formal_contexts = set(protocol["formal_test_contexts"])
    budgets = tuple(int(value) for value in protocol["budgets"])
    seeds = tuple(int(value) for value in protocol["seeds"])
    baseline = [
        row
        for row in records
        if row["context_id"] in formal_contexts
        and row["method"] in BASELINE_METHODS
        and row["leaf_mode"] == "terminal"
        and float(row["switch_penalty"]) == 0.0
    ]
    formal_roots = {
        (str(row["context_id"]), str(row["tape_id"]))
        for row in baseline
    }
    _require(
        {context for context, _tape in formal_roots} == formal_contexts,
        "formal baseline contexts do not match the protocol",
    )
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in baseline:
        grouped[str(row["method"]), int(row["budget"])].append(row)
    aggregate = {}
    for method in BASELINE_METHODS:
        aggregate[method] = {}
        for budget in budgets:
            rows = grouped[method, budget]
            expected = len(formal_roots) * (
                1 if method == "uniform" else len(seeds)
            )
            _require(
                len(rows) == expected,
                f"{method} budget {budget} sample count mismatch",
            )
            summary = _summarize(rows)
            aggregate[method][str(budget)] = summary
            _compare_summary(
                summary,
                report["formal_terminal"]["aggregate"][method][str(budget)],
                label=f"formal_terminal.{method}.{budget}",
            )

    useful = []
    for budget in budgets:
        key = str(budget)
        mcts = aggregate["mcts"][key]
        random_row = aggregate["random"][key]
        uniform = aggregate["uniform"][key]
        if (
            mcts["mean_regret"] < random_row["mean_regret"]
            and mcts["mean_regret"] < uniform["mean_regret"]
            and mcts["first_action_recovery_rate"]
            > random_row["first_action_recovery_rate"]
            and mcts["first_action_recovery_rate"]
            > uniform["first_action_recovery_rate"]
        ):
            useful.append(budget)
    consecutive = any(
        right == left * 2 for left, right in zip(useful, useful[1:])
    )
    gate = {
        "verdict": "GO" if consecutive else "NO-GO",
        "advantage_budgets": useful,
        "consecutive_advantage": consecutive,
    }
    recorded_gate = report["formal_terminal"]["gate"]
    _require(
        gate["verdict"] == recorded_gate["verdict"],
        "Gate 1 verdict mismatch",
    )
    _require(
        gate["advantage_budgets"]
        == recorded_gate["advantage_budgets"],
        "Gate 1 advantage budgets mismatch",
    )
    _require(
        gate["consecutive_advantage"]
        == recorded_gate["consecutive_advantage"],
        "Gate 1 consecutive-budget result mismatch",
    )
    return aggregate, gate


def _development_selection(report: dict[str, Any]) -> dict[str, Any]:
    sweep = report["development_sweep"]
    expected = min(
        sweep["candidates"],
        key=lambda item: (
            item["summary"]["mean_regret"],
            -item["summary"]["first_action_recovery_rate"],
            item["exploration_constant"],
            item["root_selection_policy"],
        ),
    )
    _require(expected == sweep["selected"], "development selection mismatch")
    return {
        "candidate_count": len(sweep["candidates"]),
        "selected_exploration_constant": expected["exploration_constant"],
        "selected_root_policy": expected["root_selection_policy"],
        "selection_rule_reproduced": True,
    }


def _paired_analysis(
    records: list[dict[str, Any]],
    protocol: dict[str, Any],
    report: dict[str, Any],
) -> dict[str, Any]:
    formal_contexts = set(protocol["formal_test_contexts"])
    terminal = [
        row
        for row in records
        if row["context_id"] in formal_contexts
        and row["method"] in BASELINE_METHODS
        and row["leaf_mode"] == "terminal"
        and float(row["switch_penalty"]) == 0.0
    ]
    by_key = {
        (
            str(row["context_id"]),
            str(row["tape_id"]),
            int(row["budget"]),
            int(row["seed"]),
            str(row["method"]),
        ): row
        for row in terminal
    }
    output = {}
    for baseline, report_key in (
        ("random", "mcts_minus_random"),
        ("uniform", "mcts_minus_uniform"),
    ):
        output[report_key] = {}
        for budget in protocol["budgets"]:
            differences = []
            for key, row in by_key.items():
                context, tape, row_budget, seed, method = key
                if method != "mcts" or row_budget != int(budget):
                    continue
                baseline_seed = 0 if baseline == "uniform" else seed
                other = by_key.get(
                    (
                        context,
                        tape,
                        row_budget,
                        baseline_seed,
                        baseline,
                    )
                )
                _require(
                    other is not None,
                    f"missing paired {baseline} row for {key}",
                )
                differences.append(
                    float(row["regret"]) - float(other["regret"])
                )
            summary = {
                "sample_count": len(differences),
                "mean_regret_difference": mean(differences),
                "bootstrap_95_ci_mean_regret_difference": (
                    _bootstrap_mean_ci(
                        differences,
                        seed=42 + int(budget),
                    )
                ),
                "mcts_better_count": sum(value < 0 for value in differences),
                "tie_count": sum(value == 0 for value in differences),
                "mcts_worse_count": sum(value > 0 for value in differences),
            }
            recorded = report["formal_terminal"]["paired"][report_key][
                str(budget)
            ]
            for field in (
                "sample_count",
                "mcts_better_count",
                "tie_count",
                "mcts_worse_count",
            ):
                _require(
                    summary[field] == int(recorded[field]),
                    f"{report_key}.{budget}.{field} mismatch",
                )
            _close(
                summary["mean_regret_difference"],
                recorded["mean_regret_difference"],
                label=f"{report_key}.{budget}.mean",
            )
            output[report_key][str(budget)] = summary
    return output


def _h50_analysis(
    records: list[dict[str, Any]],
    gate: dict[str, Any],
    report: dict[str, Any],
) -> dict[str, Any]:
    recorded = report["h50_ablation"]
    if gate["verdict"] != "GO":
        _require(not recorded["executed"], "H50 ran after Gate 1 NO-GO")
        return {"executed": False}
    _require(recorded["executed"], "H50 missing after Gate 1 GO")
    rows_by_key = {
        (
            row["context_id"],
            row["tape_id"],
            int(row["budget"]),
            int(row["seed"]),
            row["method"],
        ): row
        for row in records
        if row["method"] in {"mcts", "mcts_h50"}
    }
    comparisons = {}
    all_terminal = []
    all_h50 = []
    for budget in gate["advantage_budgets"]:
        terminal = []
        h50 = []
        for key, row in rows_by_key.items():
            context, tape, row_budget, seed, method = key
            if row_budget != budget or method != "mcts_h50":
                continue
            paired = rows_by_key.get(
                (context, tape, row_budget, seed, "mcts")
            )
            _require(paired is not None, "H50 row lacks terminal pair")
            h50.append(row)
            terminal.append(paired)
        _require(bool(h50), f"H50 budget {budget} has no records")
        terminal_summary = _summarize(terminal)
        h50_summary = _summarize(h50)
        _compare_summary(
            terminal_summary,
            recorded["aggregate"]["mcts"][str(budget)],
            label=f"h50.terminal.{budget}",
        )
        _compare_summary(
            h50_summary,
            recorded["aggregate"]["mcts_h50"][str(budget)],
            label=f"h50.h50.{budget}",
        )
        savings = 1.0 - (
            h50_summary["mean_simulated_steps"]
            / terminal_summary["mean_simulated_steps"]
        )
        comparisons[str(budget)] = {
            "terminal_mean_regret": terminal_summary["mean_regret"],
            "h50_mean_regret": h50_summary["mean_regret"],
            "regret_delta": (
                h50_summary["mean_regret"]
                - terminal_summary["mean_regret"]
            ),
            "terminal_first_action_recovery": terminal_summary[
                "first_action_recovery_rate"
            ],
            "h50_first_action_recovery": h50_summary[
                "first_action_recovery_rate"
            ],
            "first_action_recovery_delta": (
                h50_summary["first_action_recovery_rate"]
                - terminal_summary["first_action_recovery_rate"]
            ),
            "terminal_mean_simulated_steps": terminal_summary[
                "mean_simulated_steps"
            ],
            "h50_mean_simulated_steps": h50_summary[
                "mean_simulated_steps"
            ],
            "simulated_step_savings_fraction": savings,
        }
        all_terminal.extend(terminal)
        all_h50.extend(h50)
    terminal_all = _summarize(all_terminal)
    h50_all = _summarize(all_h50)
    worse_regret = h50_all["mean_regret"] > terminal_all["mean_regret"]
    worse_recovery = (
        h50_all["first_action_recovery_rate"]
        < terminal_all["first_action_recovery_rate"]
    )
    return {
        "executed": True,
        "by_budget": comparisons,
        "overall_simulated_step_savings_fraction": 1.0
        - (
            h50_all["mean_simulated_steps"]
            / terminal_all["mean_simulated_steps"]
        ),
        "overall_regret_delta": (
            h50_all["mean_regret"] - terminal_all["mean_regret"]
        ),
        "overall_first_action_recovery_delta": (
            h50_all["first_action_recovery_rate"]
            - terminal_all["first_action_recovery_rate"]
        ),
        "replacement_verdict": (
            "NO-GO" if worse_regret and worse_recovery else "INCONCLUSIVE"
        ),
    }


def _switch_analysis(
    roots: dict[tuple[str, str], dict[str, Any]],
    protocol: dict[str, Any],
    report: dict[str, Any],
) -> dict[str, Any]:
    recorded = report["switch_penalty_sensitivity"]
    if report["formal_terminal"]["gate"]["verdict"] != "GO":
        _require(
            not recorded["executed"],
            "switch sensitivity ran after Gate 1 NO-GO",
        )
        return {"executed": False}
    _require(recorded["executed"], "switch sensitivity missing")
    penalties = tuple(float(value) for value in protocol["switch_penalties"])
    recorded_rows = {
        (
            str(row["context_id"]),
            str(row["tape_id"]),
            float(row["switch_penalty"]),
        ): row
        for row in recorded["exact_rows"]
    }
    baseline = {}
    changes = 0
    switch_available_roots = defaultdict(int)
    switch_required_roots = defaultdict(int)
    derived_rows = []
    for key, root in sorted(roots.items()):
        for penalty in penalties:
            optimum, optimal_paths, optimal_actions = _optimal(root, penalty)
            minimum_switches = min(
                int(root["paths"][path_id]["switch_count"])
                for path_id in optimal_paths
            )
            if any(
                int(root["paths"][path_id]["switch_count"]) > 0
                for path_id in optimal_paths
            ):
                switch_available_roots[penalty] += 1
            if minimum_switches > 0:
                switch_required_roots[penalty] += 1
            signature = key[0], key[1], penalty
            row = recorded_rows.get(signature)
            _require(row is not None, f"missing switch row: {signature}")
            _close(
                optimum,
                row["optimal_cost"],
                label=f"switch {signature} optimum",
            )
            _require(
                tuple(row["optimal_path_ids"]) == optimal_paths,
                f"switch {signature} optimal paths mismatch",
            )
            _require(
                tuple(row["optimal_first_action_ids"]) == optimal_actions,
                f"switch {signature} optimal actions mismatch",
            )
            _require(
                int(row["minimum_optimal_switch_count"])
                == minimum_switches,
                f"switch {signature} minimum switch count mismatch",
            )
            if penalty == 0.0:
                baseline[key] = optimal_paths
            elif optimal_paths != baseline[key]:
                changes += 1
            derived_rows.append(signature)
    _require(
        len(derived_rows) == len(recorded_rows),
        "switch sensitivity contains unexpected rows",
    )
    _require(
        changes == int(recorded["optimal_path_set_change_count"]),
        "switch optimal-path change count mismatch",
    )
    return {
        "executed": True,
        "optimal_path_set_change_count": changes,
        "switch_available_in_optimal_set_root_count": {
            str(penalty): switch_available_roots[penalty]
            for penalty in penalties
        },
        "switch_required_by_every_optimal_path_root_count": {
            str(penalty): switch_required_roots[penalty]
            for penalty in penalties
        },
    }


def analyze(results: Path = DEFAULT_RESULTS) -> dict[str, Any]:
    results = results.resolve()
    protocol_path = results / "phase5c_protocol.json"
    report_path = results / "phase5c_report.json"
    records_path = results / "budgeted_search_records.json"
    protocol = _load(protocol_path)
    report = _load(report_path)
    records_payload = _load(records_path)
    records = list(records_payload["records"])

    identity = _validate_protocol(protocol, report, records_payload)
    exact_root = REPO_ROOT / str(protocol["exact_root"])
    roots = _exact_roots(exact_root, protocol)
    semantic_hash = _validate_records_hash(records_payload, report)
    tree_checks, trees = _validate_trees(results, records)
    record_checks = _validate_record_semantics(records, roots, trees)
    aggregate, gate = _baseline_analysis(records, protocol, report)
    development = _development_selection(report)
    paired = _paired_analysis(records, protocol, report)
    h50 = _h50_analysis(records, gate, report)
    switch = _switch_analysis(roots, protocol, report)

    _require(
        report["tree_artifact_count"] == tree_checks["tree_file_count"],
        "report tree artifact count mismatch",
    )
    _require(
        report["depth3_gate"]["executed"] is False,
        "Depth-3 execution crossed the Phase 5C stop boundary",
    )
    _require(
        report["phase6_gate"]["executed"] is False,
        "Phase 6 execution crossed the Phase 5C stop boundary",
    )
    analysis = {
        "schema_version": "skycausal.phase5c-analysis.v1",
        **identity,
        "records_semantic_hash": semantic_hash,
        "artifact_sha256": {
            path.name: _sha256(path)
            for path in (
                protocol_path,
                report_path,
                records_path,
                results / "switch_case_study.json",
            )
        },
        "exact_benchmark": {
            "root_count": len(roots),
            "path_count": sum(
                int(root["path_count"]) for root in roots.values()
            ),
        },
        "integrity_checks": {
            **tree_checks,
            **record_checks,
            "records_semantic_hash_valid": True,
            "protocol_fingerprint_valid": True,
            "depth3_not_executed": True,
            "phase6_not_executed": True,
        },
        "development_selection": development,
        "formal_terminal_aggregate": aggregate,
        "paired_comparison": paired,
        "gate1": gate,
        "h50_ablation": h50,
        "switch_penalty_sensitivity": switch,
        "conclusion": {
            "budgeted_mcts": gate["verdict"],
            "h50_replacement": h50.get("replacement_verdict"),
            "depth3_eligible_not_executed": bool(
                report["depth3_gate"]["eligible"]
            ),
            "phase6_eligible_not_executed": bool(
                report["phase6_gate"]["eligible_after_phase5c_audit"]
            ),
        },
    }
    _atomic_json(results / "phase5c_analysis.json", analysis)
    return analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    return parser.parse_args()


if __name__ == "__main__":
    result = analyze(parse_args().results)
    print(
        json.dumps(
            {
                "experiment_fingerprint": result[
                    "experiment_fingerprint"
                ],
                "records_semantic_hash": result[
                    "records_semantic_hash"
                ],
                "gate1": result["gate1"],
                "h50_replacement": result["conclusion"][
                    "h50_replacement"
                ],
                "tree_file_count": result["integrity_checks"][
                    "tree_file_count"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
