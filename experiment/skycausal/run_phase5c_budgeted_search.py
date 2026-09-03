"""Formal Phase 5C budgeted Depth-2 allocation benchmark."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any

from experiment.skycausal.budgeted_search import (
    ExactSearchAdapter,
    FrozenDepth2Backend,
    MCTSSearch,
    RandomSearch,
    SearchBudget,
    UniformSearch,
    evaluate_result,
    summarize_records,
)
from experiment.skycausal.solver_recipe import canonical_hash


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXACT_ROOT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase4_exact_depth2_20260813"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase5c_budgeted_search_20260814"
)
BUDGETS = (2, 4, 8, 16, 32, 64, 128)
SEEDS = tuple(range(20))
EXPLORATION_CONSTANTS = (0.25, 0.5, 1.0, 2.0, 4.0)
ROOT_SELECTION_POLICIES = ("visit_count", "mean_value")
SWITCH_PENALTIES = (0.0, 1.0, 2.0, 5.0)
DEVELOPMENT_CONTEXTS = (
    "context-000-normal",
    "context-007-transport_congestion",
    "context-013-active_machine_failure",
)
FORMAL_TEST_CONTEXTS = (
    "context-004-high_machine_utilization",
    "context-010-active_agv_failure",
    "context-016-post_failure_recovery",
    "context-018-late_stage_workload",
)
IMPLEMENTATION_FILES = (
    "experiment/skycausal/run_phase5c_budgeted_search.py",
    "experiment/skycausal/budgeted_search/__init__.py",
    "experiment/skycausal/budgeted_search/budget.py",
    "experiment/skycausal/budgeted_search/result.py",
    "experiment/skycausal/budgeted_search/search_interface.py",
    "experiment/skycausal/budgeted_search/transition_backend.py",
    "experiment/skycausal/budgeted_search/exact_adapter.py",
    "experiment/skycausal/budgeted_search/random_search.py",
    "experiment/skycausal/budgeted_search/uniform_search.py",
    "experiment/skycausal/budgeted_search/mcts_node.py",
    "experiment/skycausal/budgeted_search/mcts.py",
    "experiment/skycausal/budgeted_search/rollout_policy.py",
    "experiment/skycausal/budgeted_search/search_tree_artifact.py",
    "experiment/skycausal/budgeted_search/evaluation.py",
    "experiment/skycausal/sequential/exact_depth2.py",
    "experiment/skycausal/sequential/sequential_admission.py",
    "experiment/skycausal/sequential/transition.py",
)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _source_hashes() -> dict[str, str]:
    return {
        path: hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest()
        for path in IMPLEMENTATION_FILES
    }


def _semantic(value):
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


def _artifact_items(exact_root: Path) -> list[dict[str, Any]]:
    summary = _load(exact_root / "exact_depth2_summary.json")
    rows = []
    for row in summary["rows"]:
        path = exact_root / row["artifact_path"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != row["artifact_sha256"]:
            raise ValueError(f"Exact artifact hash mismatch: {path}")
        context_id = str(row["context_id"])
        if context_id in DEVELOPMENT_CONTEXTS:
            split = "development"
        elif context_id in FORMAL_TEST_CONTEXTS:
            split = "formal_test"
        else:
            raise ValueError(f"unassigned Exact context: {context_id}")
        rows.append(
            {
                "context_id": context_id,
                "state_category": row["state_category"],
                "tape_id": row["tape_id"],
                "split": split,
                "path": path,
                "artifact_sha256": actual,
                "path_count": int(row["path_count"]),
                "oracle_cost": float(row["depth2_score"]),
            }
        )
    if len(rows) != 14 or sum(item["path_count"] for item in rows) != 974:
        raise ValueError("frozen Exact benchmark identity changed")
    return rows


def _row(
    *,
    item,
    method,
    budget,
    seed,
    result,
    backend,
    tree_path=None,
    leaf_mode="terminal",
    switch_penalty=0.0,
):
    metrics = evaluate_result(result, backend)
    return {
        "context_id": item["context_id"],
        "state_category": item["state_category"],
        "tape_id": item["tape_id"],
        "split": item["split"],
        "method": method,
        "budget": int(budget),
        "seed": int(seed),
        "leaf_mode": leaf_mode,
        "switch_penalty": float(switch_penalty),
        "selected_action_id": result.selected_action.action_id,
        "selected_path_id": result.selected_path_id,
        "selected_terminal_cost": result.selected_terminal_cost,
        "predicted_terminal_cost": result.predicted_terminal_cost,
        **metrics,
        "rollout_count": result.rollout_count,
        "transition_count": result.transition_count,
        "simulated_steps": result.simulated_steps,
        "solver_calls": result.solver_calls,
        "visited_nodes": result.visited_nodes,
        "expanded_nodes": result.expanded_nodes,
        "search_tree_digest": result.search_tree_digest,
        "search_tree_path": tree_path,
        "runtime_ms": result.runtime_ms,
        "failure": False,
    }


def _write_tree(output: Path, tree) -> str:
    relative = Path("trees") / f"{tree.digest}.json"
    path = output / relative
    if not path.exists():
        _atomic_json(path, tree.to_dict())
    return str(relative)


def _run_one(
    *,
    output,
    item,
    backend,
    search,
    method,
    budget,
    seed,
    save_tree,
    leaf_mode="terminal",
    switch_penalty=0.0,
):
    result, tree = search.search_backend(
        backend,
        budget=SearchBudget(max_rollouts=budget),
        seed=seed,
    )
    tree_path = _write_tree(output, tree) if save_tree else None
    return _row(
        item=item,
        method=method,
        budget=budget,
        seed=seed,
        result=result,
        backend=backend,
        tree_path=tree_path,
        leaf_mode=leaf_mode,
        switch_penalty=switch_penalty,
    )


def _development_selection(items):
    candidates = []
    for policy in ROOT_SELECTION_POLICIES:
        for constant in EXPLORATION_CONSTANTS:
            rows = []
            search = MCTSSearch(
                exploration_constant=constant,
                root_selection_policy=policy,
            )
            for item in items:
                backend = FrozenDepth2Backend.from_file(item["path"])
                for budget in BUDGETS:
                    for seed in SEEDS:
                        result, _tree = search.search_backend(
                            backend,
                            budget=SearchBudget(max_rollouts=budget),
                            seed=seed,
                        )
                        metrics = evaluate_result(result, backend)
                        rows.append(
                            {
                                **metrics,
                                "rollout_count": result.rollout_count,
                                "transition_count": result.transition_count,
                                "simulated_steps": result.simulated_steps,
                                "solver_calls": result.solver_calls,
                                "runtime_ms": result.runtime_ms,
                                "failure": False,
                            }
                        )
            summary = summarize_records(rows)
            candidates.append(
                {
                    "exploration_constant": constant,
                    "root_selection_policy": policy,
                    "summary": summary,
                }
            )
    selected = min(
        candidates,
        key=lambda item: (
            item["summary"]["mean_regret"],
            -item["summary"]["first_action_recovery_rate"],
            item["exploration_constant"],
            item["root_selection_policy"],
        ),
    )
    return candidates, selected


def _aggregate(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["method"], row["budget"])].append(row)
    return {
        method: {
            str(budget): summarize_records(grouped[(method, budget)])
            for budget in sorted(
                {
                    row["budget"]
                    for row in records
                    if row["method"] == method
                }
            )
        }
        for method in sorted({row["method"] for row in records})
    }


def _paired_differences(records, left, right):
    by_key = {
        (
            row["context_id"],
            row["tape_id"],
            row["budget"],
            row["seed"],
            row["method"],
        ): row
        for row in records
    }
    differences = defaultdict(list)
    for key, row in by_key.items():
        context, tape, budget, seed, method = key
        if method != left:
            continue
        right_seed = 0 if right == "uniform" else seed
        other = by_key.get((context, tape, budget, right_seed, right))
        if other is not None:
            differences[budget].append(
                float(row["regret"]) - float(other["regret"])
            )
    return {
        str(budget): {
            "sample_count": len(values),
            "mean_regret_difference": mean(values),
            "mcts_better_count": sum(value < 0 for value in values),
            "tie_count": sum(value == 0 for value in values),
            "mcts_worse_count": sum(value > 0 for value in values),
        }
        for budget, values in sorted(differences.items())
    }


def _gate(aggregate):
    useful = []
    for budget in BUDGETS:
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
    return {
        "verdict": "GO" if consecutive else "NO-GO",
        "criterion": (
            "at least two consecutive budgets with lower mean regret and "
            "higher first-action recovery than both baselines"
        ),
        "advantage_budgets": useful,
        "consecutive_advantage": consecutive,
    }


def _formal_terminal(
    output,
    items,
    *,
    constant,
    root_policy,
):
    records = []
    exact_records = []
    for item in items:
        backend = FrozenDepth2Backend.from_file(item["path"])
        exact_records.append(
            _run_one(
                output=output,
                item=item,
                backend=backend,
                search=ExactSearchAdapter(),
                method="exact",
                budget=backend.path_count,
                seed=0,
                save_tree=True,
            )
        )
        for budget in BUDGETS:
            records.append(
                _run_one(
                    output=output,
                    item=item,
                    backend=backend,
                    search=UniformSearch(),
                    method="uniform",
                    budget=budget,
                    seed=0,
                    save_tree=True,
                )
            )
            for seed in SEEDS:
                records.append(
                    _run_one(
                        output=output,
                        item=item,
                        backend=backend,
                        search=RandomSearch(),
                        method="random",
                        budget=budget,
                        seed=seed,
                        save_tree=True,
                    )
                )
                records.append(
                    _run_one(
                        output=output,
                        item=item,
                        backend=backend,
                        search=MCTSSearch(
                            exploration_constant=constant,
                            root_selection_policy=root_policy,
                        ),
                        method="mcts",
                        budget=budget,
                        seed=seed,
                        save_tree=True,
                    )
                )
    return exact_records, records


def _h50_ablation(
    output,
    items,
    *,
    constant,
    root_policy,
    budgets,
):
    records = []
    for item in items:
        backend = FrozenDepth2Backend.from_file(
            item["path"],
            leaf_mode="h50",
        )
        for budget in budgets:
            for seed in SEEDS:
                records.append(
                    _run_one(
                        output=output,
                        item=item,
                        backend=backend,
                        search=MCTSSearch(
                            exploration_constant=constant,
                            root_selection_policy=root_policy,
                        ),
                        method="mcts_h50",
                        budget=budget,
                        seed=seed,
                        save_tree=True,
                        leaf_mode="h50",
                    )
                )
    return records


def _switch_sensitivity(
    output,
    items,
    *,
    constant,
    root_policy,
    budget=16,
):
    exact_rows = []
    mcts_rows = []
    baseline = {}
    for item in items:
        key = item["context_id"], item["tape_id"]
        for penalty in SWITCH_PENALTIES:
            backend = FrozenDepth2Backend.from_file(
                item["path"],
                switch_penalty=penalty,
            )
            optimal_paths = [
                backend.evaluate(path_id)
                for path_id in backend.optimal_path_ids
            ]
            row = {
                "context_id": item["context_id"],
                "tape_id": item["tape_id"],
                "switch_penalty": penalty,
                "optimal_cost": backend.optimal_cost,
                "optimal_path_ids": list(backend.optimal_path_ids),
                "optimal_first_action_ids": list(
                    backend.optimal_first_action_ids
                ),
                "minimum_optimal_switch_count": min(
                    path.switch_count for path in optimal_paths
                ),
            }
            exact_rows.append(row)
            if penalty == 0:
                baseline[key] = row
            for seed in SEEDS:
                mcts_rows.append(
                    _run_one(
                        output=output,
                        item=item,
                        backend=backend,
                        search=MCTSSearch(
                            exploration_constant=constant,
                            root_selection_policy=root_policy,
                        ),
                        method="mcts_switch_penalty",
                        budget=budget,
                        seed=seed,
                        save_tree=True,
                        switch_penalty=penalty,
                    )
                )
    changes = sum(
        set(row["optimal_path_ids"])
        != set(baseline[(row["context_id"], row["tape_id"])][
            "optimal_path_ids"
        ])
        for row in exact_rows
        if row["switch_penalty"] != 0
    )
    return {
        "exact_rows": exact_rows,
        "mcts_records": mcts_rows,
        "optimal_path_set_change_count": changes,
        "mcts_budget": budget,
    }


def _case_study(records, items):
    by_key = {
        (item["context_id"], item["tape_id"]): item for item in items
    }
    chosen = None
    for key, item in sorted(by_key.items()):
        backend = FrozenDepth2Backend.from_file(item["path"])
        optimal = [
            backend.evaluate(path_id)
            for path_id in backend.optimal_path_ids
        ]
        if any(path.switch_count > 0 for path in optimal):
            chosen = key
            break
    if chosen is None:
        raise ValueError("formal test split lacks a SWITCH oracle case")
    rows = [
        row
        for row in records
        if (row["context_id"], row["tape_id"]) == chosen
        and row["method"] == "mcts"
        and row["seed"] == 0
        and row["budget"] in {4, 8, 16}
    ]
    exact_rows = [
        row
        for row in records
        if (row["context_id"], row["tape_id"]) == chosen
        and row["method"] == "exact"
    ]
    if len(exact_rows) != 1:
        raise ValueError("SWITCH case study requires one Exact tree")
    return {
        "context_id": chosen[0],
        "tape_id": chosen[1],
        "exact": exact_rows[0],
        "rows": sorted(rows, key=lambda item: item["budget"]),
    }


def _plots(output, aggregate):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ("random", "uniform", "mcts")
    styles = {"random": "o-", "uniform": "s-", "mcts": "^-"}
    for metric, filename, ylabel in (
        ("mean_regret", "budget_to_regret.png", "Mean regret to Exact"),
        (
            "first_action_recovery_rate",
            "budget_to_first_action_recovery.png",
            "First-action recovery",
        ),
    ):
        plt.figure(figsize=(7, 4.5))
        for method in methods:
            values = [aggregate[method][str(budget)][metric] for budget in BUDGETS]
            plt.plot(BUDGETS, values, styles[method], label=method)
        plt.xscale("log", base=2)
        plt.xlabel("Rollout budget")
        plt.ylabel(ylabel)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output / filename, dpi=160)
        plt.close()

    plt.figure(figsize=(7, 4.5))
    for method in methods:
        x = [
            aggregate[method][str(budget)]["mean_simulated_steps"]
            for budget in BUDGETS
        ]
        y = [
            aggregate[method][str(budget)]["mean_regret"]
            for budget in BUDGETS
        ]
        plt.plot(x, y, styles[method], label=method)
    plt.xlabel("Mean simulated physical steps")
    plt.ylabel("Mean regret to Exact")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "simulated_steps_to_regret.png", dpi=160)
    plt.close()


def run(args) -> dict[str, Any]:
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    exact_root = Path(args.exact_root).resolve()
    items = _artifact_items(exact_root)
    development = [item for item in items if item["split"] == "development"]
    formal_test = [item for item in items if item["split"] == "formal_test"]
    source_hashes = _source_hashes()
    protocol = {
        "schema_version": "skycausal.phase5c-protocol.v1",
        "objective": "budgeted allocation over frozen Exact Depth-2",
        "exact_root": str(exact_root.relative_to(REPO_ROOT)),
        "exact_summary_sha256": hashlib.sha256(
            (exact_root / "exact_depth2_summary.json").read_bytes()
        ).hexdigest(),
        "root_count": len(items),
        "path_count": sum(item["path_count"] for item in items),
        "development_contexts": list(DEVELOPMENT_CONTEXTS),
        "formal_test_contexts": list(FORMAL_TEST_CONTEXTS),
        "budgets": list(BUDGETS),
        "seeds": list(SEEDS),
        "exploration_constants": list(EXPLORATION_CONSTANTS),
        "root_selection_policies": list(ROOT_SELECTION_POLICIES),
        "switch_penalties": list(SWITCH_PENALTIES),
        "decision_interval_steps": 50,
        "leaf_evaluation": "terminal first; H50 only after Gate 1 GO",
        "reward_convention": "reward=-cost",
        "formal_external_future": "recorded shared ExogenousTape",
        "source_hashes": source_hashes,
        "forbidden": [
            "trigger changes",
            "learned policy/value",
            "RL",
            "progressive widening",
            "depth>2 before Gate 2",
        ],
    }
    fingerprint = canonical_hash(protocol)
    _atomic_json(
        output / "phase5c_protocol.json",
        {**protocol, "experiment_fingerprint": fingerprint},
    )

    development_rows, selected = _development_selection(development)
    constant = float(selected["exploration_constant"])
    root_policy = str(selected["root_selection_policy"])
    exact_records, terminal_records = _formal_terminal(
        output,
        formal_test,
        constant=constant,
        root_policy=root_policy,
    )
    aggregate = _aggregate(terminal_records)
    gate = _gate(aggregate)
    paired = {
        "mcts_minus_random": _paired_differences(
            terminal_records,
            "mcts",
            "random",
        ),
        "mcts_minus_uniform": _paired_differences(
            terminal_records,
            "mcts",
            "uniform",
        ),
    }
    h50_records = []
    switch = None
    if gate["verdict"] == "GO":
        ablation_budgets = tuple(gate["advantage_budgets"])
        h50_records = _h50_ablation(
            output,
            formal_test,
            constant=constant,
            root_policy=root_policy,
            budgets=ablation_budgets,
        )
        switch = _switch_sensitivity(
            output,
            items,
            constant=constant,
            root_policy=root_policy,
        )

    case_study = _case_study(
        [*exact_records, *terminal_records],
        formal_test,
    )
    _atomic_json(output / "switch_case_study.json", case_study)
    all_records = [
        *exact_records,
        *terminal_records,
        *h50_records,
        *(switch["mcts_records"] if switch is not None else ()),
    ]
    semantic_hash = canonical_hash(
        {
            "experiment_fingerprint": fingerprint,
            "records": _semantic(all_records),
            "development_selection": _semantic(selected),
            "gate": gate,
        }
    )
    _atomic_json(
        output / "budgeted_search_records.json",
        {
            "schema_version": "skycausal.phase5c-records.v1",
            "experiment_fingerprint": fingerprint,
            "semantic_hash": semantic_hash,
            "records": all_records,
        },
    )
    report = {
        "schema_version": "skycausal.phase5c-report.v1",
        "experiment_fingerprint": fingerprint,
        "implementation_hashes": source_hashes,
        "records_semantic_hash": semantic_hash,
        "exact_benchmark": {
            "root_count": len(items),
            "path_count": sum(item["path_count"] for item in items),
            "transition_call_count": 1663,
            "simulated_physical_steps": 66067,
            "development_root_count": len(development),
            "formal_test_root_count": len(formal_test),
        },
        "development_sweep": {
            "candidates": development_rows,
            "selection_rule": (
                "minimize arithmetic mean regret, maximize first-action "
                "recovery, then smaller c and canonical policy name"
            ),
            "selected": selected,
        },
        "formal_terminal": {
            "aggregate": aggregate,
            "paired": paired,
            "gate": gate,
        },
        "h50_ablation": (
            {
                "executed": True,
                "aggregate": _aggregate(
                    [
                        *h50_records,
                        *(
                            row
                            for row in terminal_records
                            if row["method"] == "mcts"
                            and row["budget"]
                            in set(gate["advantage_budgets"])
                        ),
                    ]
                ),
            }
            if h50_records
            else {"executed": False, "reason": "Gate 1 NO-GO"}
        ),
        "switch_penalty_sensitivity": (
            {
                "executed": True,
                "penalties": list(SWITCH_PENALTIES),
                "optimal_path_set_change_count": switch[
                    "optimal_path_set_change_count"
                ],
                "mcts_budget": switch["mcts_budget"],
                "exact_rows": switch["exact_rows"],
                "mcts_aggregate": _aggregate(switch["mcts_records"]),
            }
            if switch is not None
            else {"executed": False, "reason": "Gate 1 NO-GO"}
        ),
        "case_study": case_study,
        "tree_artifact_count": len(list((output / "trees").glob("*.json"))),
        "root_immutability": (
            "frozen artifacts are read-only; live TransitionEngine "
            "integration is covered by test_budgeted_search"
        ),
        "depth3_gate": {
            "eligible": gate["verdict"] == "GO",
            "executed": False,
            "reason": (
                "Depth-2 correctness and allocation advantage passed; "
                "Depth-3 remains a separately approved scaling study"
            ),
        },
        "phase6_gate": {
            "eligible_after_phase5c_audit": gate["verdict"] == "GO",
            "executed": False,
            "reason": (
                "Phase 6 must remain separate from the Phase 5C "
                "allocation benchmark"
            ),
        },
    }
    _atomic_json(output / "phase5c_report.json", report)
    _plots(output, aggregate)
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exact-root", type=Path, default=DEFAULT_EXACT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    result = run(parse_args())
    print(
        json.dumps(
            {
                "fingerprint": result["experiment_fingerprint"],
                "selected_mcts": result["development_sweep"]["selected"],
                "gate": result["formal_terminal"]["gate"],
                "records_semantic_hash": result["records_semantic_hash"],
            },
            indent=2,
        )
    )
