"""Decision-level diagnostics and policy evaluation for Phase 7.6B."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Mapping, Sequence

import numpy as np

from experiment.skycausal.phase7.integrity import atomic_json, semantic_value
from experiment.skycausal.phase76b.protocol import (
    PHASE76B_BOOTSTRAP_SAMPLES,
    PHASE76B_BOOTSTRAP_SEED,
    PHASE76B_DEFAULT_OUTPUT,
    PHASE76B_K_DEV,
    PHASE76B_K_EVAL,
    PHASE76B_PRACTICAL_TIE_FRACTIONS,
    protocol_payload,
)
from experiment.skycausal.phase76b.runner import _load_outcome, _manifests
from experiment.skycausal.solver_recipe import canonical_hash


_TOLERANCE = 1e-9


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _hashed(payload: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(payload))
    value["semantic_hash"] = canonical_hash(semantic_value(value))
    return value


def _bootstrap_mean(
    values: Sequence[float],
    *,
    label: str,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    seed = (
        int(
            canonical_hash(
                {
                    "base_seed": PHASE76B_BOOTSTRAP_SEED,
                    "label": label,
                    "count": len(array),
                }
            )[:16],
            16,
        )
        % (2**63 - 1)
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        len(array),
        size=(PHASE76B_BOOTSTRAP_SAMPLES, len(array)),
    )
    means = array[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std()),
        "bootstrap_95_ci": [float(low), float(high)],
        "bootstrap_samples": PHASE76B_BOOTSTRAP_SAMPLES,
        "bootstrap_seed": seed,
    }


def load_population_outcomes(
    output: Path,
    *,
    population_split: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output = Path(output)
    roots, futures = _manifests(output)
    population_roots = [
        item
        for item in roots["rows"]
        if item["population_split"] == population_split
    ]
    expected = {
        "development": len(population_roots) * PHASE76B_K_DEV,
        "evaluation": len(population_roots) * PHASE76B_K_EVAL,
    }
    grouped = {"development": [], "evaluation": []}
    for future in futures["rows"]:
        if future["population_split"] != population_split:
            continue
        path = (
            output
            / "outcomes"
            / population_split
            / f"{future['future_id']}.json"
        )
        if not path.exists():
            raise FileNotFoundError(f"missing Phase 7.6B outcome: {path}")
        outcome = _load_outcome(path)
        for key in (
            "population_split",
            "context_id",
            "future_id",
            "tape_hash",
            "physical_snapshot_hash",
            "runtime_snapshot_hash",
            "feature_hash",
        ):
            if outcome[key] != future[key]:
                raise ValueError(
                    f"outcome/manifest mismatch {key}: "
                    f"{future['future_id']}"
                )
        if not outcome["root_unchanged"] or not outcome["exact_converged"]:
            raise ValueError(
                f"inexact action table: {future['future_id']}"
            )
        if len(outcome["action_outcomes"]) != 4:
            raise ValueError(
                f"candidate contract drift: {future['future_id']}"
            )
        grouped[outcome["future_split"]].append(outcome)
    for split in grouped:
        grouped[split].sort(
            key=lambda item: (
                int(item["context_index"]),
                int(item["future_index"]),
            )
        )
        if len(grouped[split]) != expected[split]:
            raise ValueError(
                f"Phase 7.6B {population_split}/{split} count mismatch"
            )
    return grouped["development"], grouped["evaluation"]


def build_expected_q_table(
    development: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for outcome in development:
        grouped[str(outcome["context_id"])].append(outcome)
    rows = []
    for context_id, outcomes in sorted(grouped.items()):
        if len(outcomes) != PHASE76B_K_DEV:
            raise ValueError(f"incomplete K_dev table: {context_id}")
        costs: dict[str, list[float]] = defaultdict(list)
        recipes = {}
        completion: dict[str, int] = defaultdict(int)
        for outcome in sorted(
            outcomes,
            key=lambda item: int(item["future_index"]),
        ):
            for action in outcome["action_outcomes"]:
                action_id = str(action["action_id"])
                costs[action_id].append(float(action["evaluation_cost"]))
                recipes[action_id] = str(action["target_recipe_id"])
                completion[action_id] += (
                    action["terminal_status"] == "TERMINAL"
                )
        action_rows = []
        for action_id in sorted(costs):
            values = costs[action_id]
            action_rows.append(
                {
                    "action_id": action_id,
                    "solver_id": recipes[action_id],
                    "future_costs": values,
                    "mean_q": mean(values),
                    "std_q": pstdev(values),
                    "se_q": pstdev(values) / math.sqrt(len(values)),
                    "completion_rate": completion[action_id] / len(values),
                }
            )
        ordered = sorted(
            action_rows,
            key=lambda item: (item["mean_q"], item["action_id"]),
        )
        best = ordered[0]
        second = ordered[1]
        rows.append(
            {
                "context_id": context_id,
                "context_index": int(outcomes[0]["context_index"]),
                "cell_index": int(outcomes[0]["cell_index"]),
                "context_slot": int(outcomes[0]["context_slot"]),
                "population_split": outcomes[0]["population_split"],
                "workload_family": outcomes[0]["workload_family"],
                "topology_family": outcomes[0]["topology_family"],
                "expected_action_id": best["action_id"],
                "expected_solver_id": best["solver_id"],
                "best_mean_q": best["mean_q"],
                "second_mean_q": second["mean_q"],
                "action_margin": second["mean_q"] - best["mean_q"],
                "relative_action_margin": (
                    (second["mean_q"] - best["mean_q"])
                    / best["mean_q"]
                    if best["mean_q"] > 0
                    else 0.0
                ),
                "actions": action_rows,
            }
        )
    rows.sort(key=lambda item: int(item["context_index"]))
    return _hashed(
        {
            "schema_version": "skycausal.phase76b-expected-q-table.v1",
            "population_split": rows[0]["population_split"],
            "root_count": len(rows),
            "k_dev": PHASE76B_K_DEV,
            "action_count": 4,
            "rows": rows,
        }
    )


def workload_best_mapping(
    expected_q: Mapping[str, Any],
    *,
    context_ids: set[str] | None = None,
) -> dict[str, str]:
    costs: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in expected_q["rows"]:
        if context_ids is not None and row["context_id"] not in context_ids:
            continue
        for action in row["actions"]:
            costs[row["workload_family"]][action["action_id"]].append(
                float(action["mean_q"])
            )
    return {
        workload: min(
            action_costs,
            key=lambda action_id: (
                mean(action_costs[action_id]),
                action_id,
            ),
        )
        for workload, action_costs in sorted(costs.items())
    }


def add_delta_targets(
    expected_q: Mapping[str, Any],
    mapping: Mapping[str, str],
) -> dict[str, Any]:
    payload = deepcopy(dict(expected_q))
    for row in payload["rows"]:
        baseline_action = mapping[row["workload_family"]]
        by_action = {
            action["action_id"]: action for action in row["actions"]
        }
        baseline_q = float(by_action[baseline_action]["mean_q"])
        row["context_best_action_id"] = baseline_action
        row["context_best_mean_q"] = baseline_q
        for action in row["actions"]:
            action["delta_vs_context_best"] = (
                float(action["mean_q"]) - baseline_q
            )
            action["relative_delta_vs_context_best"] = (
                (float(action["mean_q"]) - baseline_q) / baseline_q
                if baseline_q > 0
                else 0.0
            )
    payload.pop("semantic_hash", None)
    return _hashed(payload)


def practical_tie_analysis(
    expected_q: Mapping[str, Any],
) -> dict[str, Any]:
    rows = []
    for root in expected_q["rows"]:
        best = min(float(item["mean_q"]) for item in root["actions"])
        counts = {}
        sets = {}
        for epsilon in PHASE76B_PRACTICAL_TIE_FRACTIONS:
            key = f"{epsilon:.2f}"
            optimal = sorted(
                item["action_id"]
                for item in root["actions"]
                if float(item["mean_q"])
                <= (1.0 + epsilon) * best + _TOLERANCE
            )
            counts[key] = len(optimal)
            sets[key] = optimal
        rows.append(
            {
                "context_id": root["context_id"],
                "context_index": root["context_index"],
                "workload_family": root["workload_family"],
                "topology_family": root["topology_family"],
                "action_margin": root["action_margin"],
                "relative_action_margin": root[
                    "relative_action_margin"
                ],
                "practical_optimal_counts": counts,
                "practical_optimal_action_ids": sets,
            }
        )
    margins = [float(item["action_margin"]) for item in rows]
    relative = [
        float(item["relative_action_margin"]) for item in rows
    ]
    return _hashed(
        {
            "schema_version": "skycausal.phase76b-practical-ties.v1",
            "root_count": len(rows),
            "tie_rates": {
                f"{epsilon:.2f}": {
                    "multiple_optimal_count": sum(
                        item["practical_optimal_counts"][
                            f"{epsilon:.2f}"
                        ]
                        > 1
                        for item in rows
                    ),
                    "multiple_optimal_rate": (
                        sum(
                            item["practical_optimal_counts"][
                                f"{epsilon:.2f}"
                            ]
                            > 1
                            for item in rows
                        )
                        / len(rows)
                    ),
                }
                for epsilon in PHASE76B_PRACTICAL_TIE_FRACTIONS
            },
            "action_margin": {
                "mean": mean(margins),
                "median": median(margins),
                "p75": float(np.quantile(margins, 0.75)),
                "p90": float(np.quantile(margins, 0.90)),
            },
            "relative_action_margin": {
                "mean": mean(relative),
                "median": median(relative),
                "p75": float(np.quantile(relative, 0.75)),
                "p90": float(np.quantile(relative, 0.90)),
            },
            "rows": rows,
        }
    )


def _evaluation_costs(
    evaluation: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for outcome in evaluation:
        grouped[str(outcome["context_id"])].append(outcome)
    result = {}
    for context_id, outcomes in grouped.items():
        costs: dict[str, list[float]] = defaultdict(list)
        statuses: dict[str, list[str]] = defaultdict(list)
        for outcome in sorted(
            outcomes,
            key=lambda item: int(item["future_index"]),
        ):
            for action in outcome["action_outcomes"]:
                costs[action["action_id"]].append(
                    float(action["evaluation_cost"])
                )
                statuses[action["action_id"]].append(
                    str(action["terminal_status"])
                )
        result[context_id] = {
            action_id: {
                "mean_cost": mean(values),
                "future_costs": values,
                "terminal_count": sum(
                    item == "TERMINAL" for item in statuses[action_id]
                ),
            }
            for action_id, values in costs.items()
        }
    return result


def evaluate_policy_actions(
    *,
    label: str,
    expected_q: Mapping[str, Any],
    evaluation: Sequence[Mapping[str, Any]],
    policy_actions: Mapping[str, str],
    context_best_actions: Mapping[str, str],
) -> dict[str, Any]:
    evaluation_by_context = _evaluation_costs(evaluation)
    expected_by_context = {
        row["context_id"]: row for row in expected_q["rows"]
    }
    rows = []
    completion_regressions = 0
    for context_id, policy_action in sorted(policy_actions.items()):
        root = expected_by_context[context_id]
        baseline_action = (
            context_best_actions[context_id]
            if context_id in context_best_actions
            else context_best_actions[root["workload_family"]]
        )
        oracle_action = root["expected_action_id"]
        costs = evaluation_by_context[context_id]
        baseline = costs[baseline_action]
        policy = costs[policy_action]
        oracle = costs[oracle_action]
        difference = policy["mean_cost"] - baseline["mean_cost"]
        regret = policy["mean_cost"] - oracle["mean_cost"]
        completion_regressions += max(
            0,
            baseline["terminal_count"] - policy["terminal_count"],
        )
        rows.append(
            {
                "context_id": context_id,
                "context_index": root["context_index"],
                "context_slot": root["context_slot"],
                "workload_family": root["workload_family"],
                "topology_family": root["topology_family"],
                "context_best_action_id": baseline_action,
                "policy_action_id": policy_action,
                "expected_oracle_action_id": oracle_action,
                "context_best_cost": baseline["mean_cost"],
                "policy_cost": policy["mean_cost"],
                "expected_oracle_cost": oracle["mean_cost"],
                "difference_policy_minus_context_best": difference,
                "relative_gain": (
                    -difference / baseline["mean_cost"]
                    if baseline["mean_cost"] > 0
                    else 0.0
                ),
                "decision_regret": regret,
                "context_best_terminal_count": baseline[
                    "terminal_count"
                ],
                "policy_terminal_count": policy["terminal_count"],
            }
        )
    rows.sort(key=lambda item: int(item["context_index"]))
    differences = [
        float(item["difference_policy_minus_context_best"])
        for item in rows
    ]
    gains = [float(item["relative_gain"]) for item in rows]
    regrets = [float(item["decision_regret"]) for item in rows]
    aggregate_baseline = mean(
        float(item["context_best_cost"]) for item in rows
    )
    aggregate_policy = mean(float(item["policy_cost"]) for item in rows)
    aggregate_oracle = mean(
        float(item["expected_oracle_cost"]) for item in rows
    )
    denominator = aggregate_baseline - aggregate_oracle
    headroom_capture = (
        (aggregate_baseline - aggregate_policy) / denominator
        if denominator > _TOLERANCE
        else None
    )
    better = sum(item < -_TOLERANCE for item in differences)
    worse = sum(item > _TOLERANCE for item in differences)
    return _hashed(
        {
            "schema_version": (
                "skycausal.phase76b-policy-evaluation.v1"
            ),
            "policy_id": label,
            "statistical_unit": "root_context",
            "root_count": len(rows),
            "future_count_per_root": PHASE76B_K_EVAL,
            "paired_difference": {
                **_bootstrap_mean(
                    differences,
                    label=f"{label}:difference",
                ),
                "convention": (
                    "policy minus Context-Best; negative is better"
                ),
                "better_count": better,
                "tie_count": len(rows) - better - worse,
                "worse_count": worse,
            },
            "relative_gain": _bootstrap_mean(
                gains,
                label=f"{label}:relative_gain",
            ),
            "decision_regret": {
                "mean": mean(regrets),
                "median": median(regrets),
                "p90": float(np.quantile(regrets, 0.90)),
                "p95": float(np.quantile(regrets, 0.95)),
                "maximum": max(regrets),
            },
            "aggregate_costs": {
                "context_best": aggregate_baseline,
                "policy": aggregate_policy,
                "expected_oracle": aggregate_oracle,
            },
            "headroom_capture": headroom_capture,
            "completion_regression_count": completion_regressions,
            "rows": rows,
        }
    )


def run_development_diagnostics(
    output: Path = PHASE76B_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    development, evaluation = load_population_outcomes(
        output,
        population_split="development",
    )
    expected_q = build_expected_q_table(development)
    context_best = workload_best_mapping(expected_q)
    expected_q = add_delta_targets(expected_q, context_best)
    practical = practical_tie_analysis(expected_q)
    expected_actions = {
        row["context_id"]: row["expected_action_id"]
        for row in expected_q["rows"]
    }
    stable = evaluate_policy_actions(
        label="expected_q_oracle",
        expected_q=expected_q,
        evaluation=evaluation,
        policy_actions=expected_actions,
        context_best_actions=context_best,
    )
    stable["context_best_mapping"] = dict(sorted(context_best.items()))
    stable["stable_headroom_replicated"] = (
        stable["relative_gain"]["mean"] > 0.0
        and stable["completion_regression_count"] == 0
    )
    stable.pop("semantic_hash", None)
    stable = _hashed(stable)
    atomic_json(output / "phase76b_expected_q_table.json", expected_q)
    atomic_json(output / "phase76b_practical_ties.json", practical)
    atomic_json(output / "phase76b_stable_headroom.json", stable)
    report = _hashed(
        {
            "schema_version": (
                "skycausal.phase76b-development-diagnostics.v1"
            ),
            "protocol_fingerprint": protocol_payload()[
                "protocol_fingerprint"
            ],
            "root_count": expected_q["root_count"],
            "stable_headroom_replicated": stable[
                "stable_headroom_replicated"
            ],
            "mean_stable_relative_gain": stable["relative_gain"]["mean"],
            "completion_regression_count": stable[
                "completion_regression_count"
            ],
            "stop_root_selector_work": not stable[
                "stable_headroom_replicated"
            ],
        }
    )
    atomic_json(
        output / "phase76b_development_diagnostics.json",
        report,
    )
    return report
