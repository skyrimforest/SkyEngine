"""Frozen post-processing for the bounded Phase 7.6 pilot."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment.skycausal.phase7.integrity import atomic_json, semantic_value
from experiment.skycausal.phase76.protocol import (
    PHASE76_BOOTSTRAP_SAMPLES,
    PHASE76_BOOTSTRAP_SEED,
    PHASE76_DEFAULT_OUTPUT,
    PHASE76_DEV_K_OPTIONS,
    PHASE76_HELD_FUTURES,
    PHASE76_MIN_WINNER_STABILITY,
    PHASE76_PRACTICAL_TIE_FRACTION,
    PHASE76_PRECISION_ROOT_RATE,
    PHASE76_PRECISION_SE_FRACTION,
    protocol_payload,
)
from experiment.skycausal.phase76.runner import _load_outcome, _manifests
from experiment.skycausal.solver_recipe import canonical_hash


ANALYSIS_SCHEMA_VERSION = "skycausal.phase76-pilot-analysis.v1"
_COST_TOLERANCE = 1e-9


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _hashed(payload: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(payload))
    value["semantic_hash"] = canonical_hash(semantic_value(value))
    return value


def _action_key(row: Mapping[str, Any]) -> tuple[float, int, str]:
    return (
        float(row["evaluation_cost"]),
        int(row["switch_count"]),
        str(row["action_id"]),
    )


def _mean_action_key(
    action_id: str,
    costs: Mapping[str, Sequence[float]],
    switches: Mapping[str, Sequence[int]],
) -> tuple[float, float, str]:
    return (
        mean(float(item) for item in costs[action_id]),
        mean(float(item) for item in switches[action_id]),
        action_id,
    )


def _bootstrap_mean(
    values: Sequence[float],
    *,
    label: str,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    if not len(array):
        return {
            "mean": None,
            "median": None,
            "bootstrap_95_ci": [None, None],
            "bootstrap_samples": PHASE76_BOOTSTRAP_SAMPLES,
        }
    seed = (
        int(
            canonical_hash(
                {
                    "base_seed": PHASE76_BOOTSTRAP_SEED,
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
        size=(PHASE76_BOOTSTRAP_SAMPLES, len(array)),
    )
    means = array[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std()),
        "bootstrap_95_ci": [float(low), float(high)],
        "bootstrap_samples": PHASE76_BOOTSTRAP_SAMPLES,
        "bootstrap_seed": seed,
    }


def _entropy(labels: Sequence[str]) -> float:
    if not labels:
        return 0.0
    counts = Counter(labels)
    total = len(labels)
    return -sum(
        (count / total) * math.log2(count / total)
        for count in counts.values()
    )


def _conditional_entropy(
    rows: Sequence[Mapping[str, Any]],
    group_keys: Sequence[str],
) -> float:
    grouped: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for row in rows:
        key = tuple(str(row[item]) for item in group_keys)
        grouped[key].append(str(row["expected_action_id"]))
    total = len(rows)
    return sum(
        len(labels) / total * _entropy(labels)
        for labels in grouped.values()
    )


def _outcomes_for_prefix(
    output: Path,
    *,
    development_k: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    roots, futures = _manifests(output)
    future_rows = [
        item
        for item in futures["rows"]
        if (
            item["split"] == "development"
            and int(item["future_index"]) < development_k
        )
        or item["split"] == "held"
    ]
    outcomes = []
    for future in future_rows:
        path = output / "outcomes" / f"{future['future_id']}.json"
        if not path.exists():
            raise FileNotFoundError(f"missing Phase 7.6 outcome: {path}")
        outcome = _load_outcome(path)
        if outcome["protocol_fingerprint"] != protocol_payload()[
            "protocol_fingerprint"
        ]:
            raise ValueError("outcome protocol fingerprint drift")
        for key in (
            "context_id",
            "future_id",
            "tape_hash",
            "physical_snapshot_hash",
            "runtime_snapshot_hash",
            "feature_hash",
        ):
            if outcome[key] != future[key]:
                raise ValueError(
                    f"outcome/manifest mismatch for {key}: "
                    f"{future['future_id']}"
                )
        if not outcome["root_unchanged"] or not outcome["exact_converged"]:
            raise ValueError(
                f"incomplete exact enumeration: {future['future_id']}"
            )
        if len(outcome["action_outcomes"]) != 4:
            raise ValueError(
                f"non-four-action outcome: {future['future_id']}"
            )
        for action in outcome["action_outcomes"]:
            expected_status = (
                "TERMINAL"
                if action["raw_terminal_status"] == "TERMINAL"
                else "MAX_STEPS"
            )
            if action["terminal_status"] != expected_status:
                raise ValueError(
                    f"terminal status incoherence: {future['future_id']}"
                )
            if not math.isfinite(float(action["evaluation_cost"])):
                raise ValueError(
                    f"non-finite evaluation cost: {future['future_id']}"
                )
        outcomes.append(outcome)
    development = sorted(
        (
            item
            for item in outcomes
            if item["future_split"] == "development"
        ),
        key=lambda item: (item["context_id"], item["future_index"]),
    )
    held = sorted(
        (item for item in outcomes if item["future_split"] == "held"),
        key=lambda item: (item["context_id"], item["future_index"]),
    )
    expected_dev = int(roots["root_count"]) * development_k
    expected_held = int(roots["root_count"]) * PHASE76_HELD_FUTURES
    if len(development) != expected_dev or len(held) != expected_held:
        raise ValueError("Phase 7.6 outcome count mismatch")
    return development, held


def expected_q_targets(
    development: Sequence[Mapping[str, Any]],
    *,
    development_k: int,
) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for outcome in development:
        grouped[str(outcome["context_id"])].append(outcome)
    rows = []
    for context_id, outcomes in sorted(grouped.items()):
        if len(outcomes) != development_k:
            raise ValueError(f"incomplete development prefix: {context_id}")
        costs: dict[str, list[float]] = defaultdict(list)
        switches: dict[str, list[int]] = defaultdict(list)
        recipes: dict[str, str] = {}
        statuses: dict[str, list[str]] = defaultdict(list)
        for outcome in sorted(
            outcomes,
            key=lambda item: int(item["future_index"]),
        ):
            for action in outcome["action_outcomes"]:
                action_id = str(action["action_id"])
                costs[action_id].append(float(action["evaluation_cost"]))
                switches[action_id].append(int(action["switch_count"]))
                recipes[action_id] = str(action["target_recipe_id"])
                statuses[action_id].append(str(action["terminal_status"]))
        action_ids = sorted(costs)
        if len(action_ids) != 4:
            raise ValueError(f"candidate contract drift: {context_id}")
        ordered = sorted(
            action_ids,
            key=lambda item: _mean_action_key(item, costs, switches),
        )
        best, second = ordered[:2]
        expected_costs = {
            action_id: mean(costs[action_id]) for action_id in action_ids
        }
        root_mean_cost = mean(
            cost for action_id in action_ids for cost in costs[action_id]
        )
        paired_top2_differences = [
            second_cost - best_cost
            for best_cost, second_cost in zip(costs[best], costs[second])
        ]
        top2_mc_se = (
            stdev(paired_top2_differences) / math.sqrt(development_k)
            if development_k > 1
            else None
        )
        precision_threshold = (
            PHASE76_PRECISION_SE_FRACTION * root_mean_cost
        )
        exact_winner_matches = 0
        exact_or_tied_matches = 0
        practical_matches = 0
        clairvoyant_winners = []
        future_rows = []
        for outcome in sorted(
            outcomes,
            key=lambda item: int(item["future_index"]),
        ):
            by_action = {
                str(item["action_id"]): item
                for item in outcome["action_outcomes"]
            }
            winner = min(by_action.values(), key=_action_key)
            minimum = float(winner["evaluation_cost"])
            exact_optimal = sorted(
                action_id
                for action_id, action in by_action.items()
                if math.isclose(
                    float(action["evaluation_cost"]),
                    minimum,
                    rel_tol=0.0,
                    abs_tol=_COST_TOLERANCE,
                )
            )
            practical_optimal = sorted(
                action_id
                for action_id, action in by_action.items()
                if float(action["evaluation_cost"]) - minimum
                < PHASE76_PRACTICAL_TIE_FRACTION * minimum
                + _COST_TOLERANCE
            )
            exact_winner_matches += str(winner["action_id"]) == best
            exact_or_tied_matches += best in exact_optimal
            practical_matches += best in practical_optimal
            clairvoyant_winners.append(str(winner["action_id"]))
            future_rows.append(
                {
                    "future_id": outcome["future_id"],
                    "future_index": int(outcome["future_index"]),
                    "tape_family": outcome["tape_family"],
                    "clairvoyant_action_id": winner["action_id"],
                    "exact_optimal_action_ids": exact_optimal,
                    "practical_optimal_action_ids": practical_optimal,
                    "action_costs": {
                        action_id: float(action["evaluation_cost"])
                        for action_id, action in sorted(
                            by_action.items()
                        )
                    },
                }
            )
        expected_best = expected_costs[best]
        exact_expected_optimal = sorted(
            action_id
            for action_id in action_ids
            if math.isclose(
                expected_costs[action_id],
                expected_best,
                rel_tol=0.0,
                abs_tol=_COST_TOLERANCE,
            )
        )
        practical_expected_optimal = sorted(
            action_id
            for action_id in action_ids
            if expected_costs[action_id] - expected_best
            < PHASE76_PRACTICAL_TIE_FRACTION * expected_best
            + _COST_TOLERANCE
        )
        rows.append(
            {
                "context_id": context_id,
                "context_index": int(outcomes[0]["context_index"]),
                "workload_family": outcomes[0]["workload_family"],
                "topology_family": outcomes[0]["topology_family"],
                "development_k": development_k,
                "expected_action_id": best,
                "expected_recipe_id": recipes[best],
                "second_action_id": second,
                "action_expected_costs": expected_costs,
                "action_completion_rates": {
                    action_id: (
                        sum(
                            item == "TERMINAL"
                            for item in statuses[action_id]
                        )
                        / development_k
                    )
                    for action_id in action_ids
                },
                "expected_winner_margin": (
                    expected_costs[second] - expected_costs[best]
                ),
                "relative_expected_winner_margin": (
                    (expected_costs[second] - expected_costs[best])
                    / root_mean_cost
                ),
                "root_mean_cost": root_mean_cost,
                "top2_paired_difference_mc_se": top2_mc_se,
                "precision_threshold": precision_threshold,
                "precision_passed": (
                    top2_mc_se is not None
                    and top2_mc_se <= precision_threshold
                ),
                "exact_expected_optimal_action_ids": (
                    exact_expected_optimal
                ),
                "practical_expected_optimal_action_ids": (
                    practical_expected_optimal
                ),
                "exact_expected_tie": len(exact_expected_optimal) > 1,
                "practical_expected_tie": (
                    len(practical_expected_optimal) > 1
                ),
                "strict_winner_stability": (
                    exact_winner_matches / development_k
                ),
                "exact_tie_aware_winner_stability": (
                    exact_or_tied_matches / development_k
                ),
                "practical_winner_stability": (
                    practical_matches / development_k
                ),
                "clairvoyant_winner_counts": dict(
                    sorted(Counter(clairvoyant_winners).items())
                ),
                "future_rows": future_rows,
            }
        )
    rows.sort(key=lambda item: int(item["context_index"]))
    return _hashed(
        {
            "schema_version": "skycausal.phase76-expected-q-targets.v1",
            "development_k": development_k,
            "root_count": len(rows),
            "action_count_per_root": 4,
            "future_count": len(development),
            "rows": rows,
        }
    )


def precision_summary(targets: Mapping[str, Any]) -> dict[str, Any]:
    rows = list(targets["rows"])
    passed = sum(bool(item["precision_passed"]) for item in rows)
    rate = passed / len(rows)
    return {
        "development_k": int(targets["development_k"]),
        "root_count": len(rows),
        "precision_pass_count": passed,
        "precision_pass_rate": rate,
        "required_pass_rate": PHASE76_PRECISION_ROOT_RATE,
        "passed": rate >= PHASE76_PRECISION_ROOT_RATE,
    }


def context_best_mapping(
    development: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for outcome in development:
        grouped[str(outcome["workload_family"])].append(outcome)
    mapping = {}
    for workload, outcomes in sorted(grouped.items()):
        costs: dict[str, list[float]] = defaultdict(list)
        switches: dict[str, list[int]] = defaultdict(list)
        recipes = {}
        for outcome in outcomes:
            for action in outcome["action_outcomes"]:
                action_id = str(action["action_id"])
                costs[action_id].append(float(action["evaluation_cost"]))
                switches[action_id].append(int(action["switch_count"]))
                recipes[action_id] = str(action["target_recipe_id"])
        selected = min(
            costs,
            key=lambda item: _mean_action_key(item, costs, switches),
        )
        mapping[workload] = {
            "action_id": selected,
            "recipe_id": recipes[selected],
            "development_expected_cost": mean(costs[selected]),
            "action_expected_costs": {
                action_id: mean(values)
                for action_id, values in sorted(costs.items())
            },
            "development_observation_count_per_action": len(
                costs[selected]
            ),
        }
    return mapping


def stable_headroom(
    targets: Mapping[str, Any],
    development: Sequence[Mapping[str, Any]],
    held: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    target_by_context = {
        str(item["context_id"]): item for item in targets["rows"]
    }
    context_mapping = context_best_mapping(development)
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for outcome in held:
        grouped[str(outcome["context_id"])].append(outcome)
    rows = []
    future_completion_regressions = 0
    for context_id, outcomes in sorted(grouped.items()):
        target = target_by_context[context_id]
        expected_action = str(target["expected_action_id"])
        workload = str(outcomes[0]["workload_family"])
        baseline_action = str(context_mapping[workload]["action_id"])
        baseline_costs = []
        expected_costs = []
        clairvoyant_costs = []
        baseline_terminal = 0
        expected_terminal = 0
        future_rows = []
        for outcome in sorted(
            outcomes,
            key=lambda item: int(item["future_index"]),
        ):
            actions = {
                str(item["action_id"]): item
                for item in outcome["action_outcomes"]
            }
            baseline = actions[baseline_action]
            expected = actions[expected_action]
            clairvoyant = min(actions.values(), key=_action_key)
            baseline_costs.append(float(baseline["evaluation_cost"]))
            expected_costs.append(float(expected["evaluation_cost"]))
            clairvoyant_costs.append(
                float(clairvoyant["evaluation_cost"])
            )
            baseline_ok = baseline["terminal_status"] == "TERMINAL"
            expected_ok = expected["terminal_status"] == "TERMINAL"
            baseline_terminal += baseline_ok
            expected_terminal += expected_ok
            future_completion_regressions += baseline_ok and not expected_ok
            future_rows.append(
                {
                    "future_id": outcome["future_id"],
                    "future_index": int(outcome["future_index"]),
                    "tape_family": outcome["tape_family"],
                    "context_best_cost": float(
                        baseline["evaluation_cost"]
                    ),
                    "expected_q_cost": float(
                        expected["evaluation_cost"]
                    ),
                    "clairvoyant_cost": float(
                        clairvoyant["evaluation_cost"]
                    ),
                    "context_best_status": baseline["terminal_status"],
                    "expected_q_status": expected["terminal_status"],
                }
            )
        baseline_mean = mean(baseline_costs)
        expected_mean = mean(expected_costs)
        difference = expected_mean - baseline_mean
        rows.append(
            {
                "context_id": context_id,
                "context_index": int(outcomes[0]["context_index"]),
                "workload_family": workload,
                "topology_family": outcomes[0]["topology_family"],
                "context_best_action_id": baseline_action,
                "expected_q_action_id": expected_action,
                "context_best_held_cost": baseline_mean,
                "expected_q_held_cost": expected_mean,
                "clairvoyant_held_cost": mean(clairvoyant_costs),
                "paired_difference_expected_minus_context_best": (
                    difference
                ),
                "stable_relative_gain": (
                    (baseline_mean - expected_mean) / baseline_mean
                    if baseline_mean > 0
                    else 0.0
                ),
                "context_best_terminal_count": baseline_terminal,
                "expected_q_terminal_count": expected_terminal,
                "completion_regression": (
                    expected_terminal < baseline_terminal
                ),
                "future_rows": future_rows,
            }
        )
    rows.sort(key=lambda item: int(item["context_index"]))
    gains = [float(item["stable_relative_gain"]) for item in rows]
    clairvoyant_gains = [
        (
            float(item["context_best_held_cost"])
            - float(item["clairvoyant_held_cost"])
        )
        / float(item["context_best_held_cost"])
        if float(item["context_best_held_cost"]) > 0
        else 0.0
        for item in rows
    ]
    differences = [
        float(item["paired_difference_expected_minus_context_best"])
        for item in rows
    ]
    better = sum(item < -_COST_TOLERANCE for item in differences)
    worse = sum(item > _COST_TOLERANCE for item in differences)
    ties = len(rows) - better - worse
    strict_stability = mean(
        float(item["strict_winner_stability"])
        for item in targets["rows"]
    )
    tie_aware_stability = mean(
        float(item["exact_tie_aware_winner_stability"])
        for item in targets["rows"]
    )
    relative = _bootstrap_mean(gains, label="pilot_stable_relative_gain")
    absolute = _bootstrap_mean(
        differences,
        label="pilot_expected_q_minus_context_best",
    )
    clairvoyant_relative = _bootstrap_mean(
        clairvoyant_gains,
        label="pilot_clairvoyant_relative_gain",
    )
    mean_baseline_cost = mean(
        float(item["context_best_held_cost"]) for item in rows
    )
    mean_expected_cost = mean(
        float(item["expected_q_held_cost"]) for item in rows
    )
    mean_clairvoyant_cost = mean(
        float(item["clairvoyant_held_cost"]) for item in rows
    )
    stable_absolute_headroom = mean_baseline_cost - mean_expected_cost
    clairvoyant_absolute_headroom = (
        mean_baseline_cost - mean_clairvoyant_cost
    )
    headroom_capture = (
        stable_absolute_headroom / clairvoyant_absolute_headroom
        if clairvoyant_absolute_headroom > 0
        else None
    )
    stratified = {}
    for workload in sorted(
        {str(item["workload_family"]) for item in rows}
    ):
        subset = [
            item for item in rows if item["workload_family"] == workload
        ]
        subset_differences = [
            float(
                item["paired_difference_expected_minus_context_best"]
            )
            for item in subset
        ]
        stratified[workload] = {
            "root_count": len(subset),
            "mean_stable_relative_gain": mean(
                float(item["stable_relative_gain"]) for item in subset
            ),
            "mean_context_best_held_cost": mean(
                float(item["context_best_held_cost"]) for item in subset
            ),
            "mean_expected_q_held_cost": mean(
                float(item["expected_q_held_cost"]) for item in subset
            ),
            "better_count": sum(
                item < -_COST_TOLERANCE
                for item in subset_differences
            ),
            "tie_count": sum(
                abs(item) <= _COST_TOLERANCE
                for item in subset_differences
            ),
            "worse_count": sum(
                item > _COST_TOLERANCE
                for item in subset_differences
            ),
        }
    gate_checks = {
        "mean_held_relative_gain_strictly_positive": (
            float(relative["mean"]) > 0.0
        ),
        "global_winner_stability_at_least_minimum": (
            strict_stability >= PHASE76_MIN_WINNER_STABILITY
        ),
        "completion_regression_is_zero": (
            future_completion_regressions == 0
        ),
    }
    return _hashed(
        {
            "schema_version": (
                "skycausal.phase76-pilot-stable-headroom.v1"
            ),
            "statistical_unit": "root_context",
            "root_count": len(rows),
            "held_futures_per_root": PHASE76_HELD_FUTURES,
            "context_best_mapping_source": (
                "Phase 7.6 development evidence only"
            ),
            "context_best_mapping": context_mapping,
            "paired_difference": {
                **absolute,
                "convention": (
                    "Expected-Q minus Context-Best; negative is better"
                ),
                "better_count": better,
                "tie_count": ties,
                "worse_count": worse,
            },
            "stable_relative_gain": relative,
            "clairvoyant_relative_gain": clairvoyant_relative,
            "held_cost_means": {
                "context_best": mean_baseline_cost,
                "expected_q": mean_expected_cost,
                "same_future_clairvoyant": mean_clairvoyant_cost,
            },
            "stable_headroom_capture_of_clairvoyant": headroom_capture,
            "stable_absolute_headroom": stable_absolute_headroom,
            "clairvoyant_absolute_headroom": (
                clairvoyant_absolute_headroom
            ),
            "strict_global_winner_stability": strict_stability,
            "exact_tie_aware_global_winner_stability": (
                tie_aware_stability
            ),
            "minimum_global_winner_stability": (
                PHASE76_MIN_WINNER_STABILITY
            ),
            "future_completion_regression_count": (
                future_completion_regressions
            ),
            "gate_checks": gate_checks,
            "gate_passed": all(gate_checks.values()),
            "verdict": (
                "DEPLOYABLE_ROOT_HEADROOM=GO"
                if all(gate_checks.values())
                else "DEPLOYABLE_ROOT_HEADROOM=NO-GO"
            ),
            "stratified_by_workload": stratified,
            "rows": rows,
        }
    )


def label_stability(
    targets: Mapping[str, Any],
    *,
    precision_by_k: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    rows = list(targets["rows"])
    pairwise: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in rows:
        expected_costs = row["action_expected_costs"]
        action_ids = sorted(expected_costs)
        for left_index, left in enumerate(action_ids):
            for right in action_ids[left_index + 1 :]:
                for future in row["future_rows"]:
                    left_cost = float(future["action_costs"][left])
                    right_cost = float(future["action_costs"][right])
                    relation = (
                        "left_better"
                        if left_cost < right_cost - _COST_TOLERANCE
                        else (
                            "right_better"
                            if left_cost > right_cost + _COST_TOLERANCE
                            else "exact_tie"
                        )
                    )
                    pairwise[(left, right)][relation] += 1
    strict = mean(
        float(item["strict_winner_stability"]) for item in rows
    )
    exact_tie_aware = mean(
        float(item["exact_tie_aware_winner_stability"])
        for item in rows
    )
    practical = mean(
        float(item["practical_winner_stability"]) for item in rows
    )
    margins = [
        float(item["relative_expected_winner_margin"]) for item in rows
    ]
    selected_k = next(
        (
            int(item["development_k"])
            for item in precision_by_k
            if item["passed"]
        ),
        None,
    )
    selected_prefix = int(targets["development_k"])
    return _hashed(
        {
            "schema_version": "skycausal.phase76-label-stability.v1",
            "selected_development_k": selected_k,
            "analyzed_development_k": selected_prefix,
            "precision_by_k": list(precision_by_k),
            "adaptive_k_passed": selected_k is not None,
            "adaptive_k_verdict": (
                f"EXPECTED_Q_LABEL_STABILITY=ACCEPTABLE;K={selected_k}"
                if selected_k is not None
                else "EXPECTED_Q_LABEL_STABILITY=WEAK"
            ),
            "strict_global_winner_stability": strict,
            "exact_tie_aware_global_winner_stability": exact_tie_aware,
            "practical_global_winner_stability": practical,
            "expected_winner_margin": {
                "relative_mean": mean(margins),
                "relative_median": median(margins),
                "relative_p90": float(np.quantile(margins, 0.90)),
            },
            "exact_expected_tie_count": sum(
                bool(item["exact_expected_tie"]) for item in rows
            ),
            "practical_expected_tie_count": sum(
                bool(item["practical_expected_tie"]) for item in rows
            ),
            "expected_action_frequency": dict(
                sorted(
                    Counter(
                        str(item["expected_action_id"]) for item in rows
                    ).items()
                )
            ),
            "pairwise_sign_stability": [
                {
                    "left_action_id": left,
                    "right_action_id": right,
                    "observation_count": sum(counts.values()),
                    "left_better_rate": (
                        counts["left_better"] / sum(counts.values())
                    ),
                    "exact_tie_rate": (
                        counts["exact_tie"] / sum(counts.values())
                    ),
                    "right_better_rate": (
                        counts["right_better"] / sum(counts.values())
                    ),
                }
                for (left, right), counts in sorted(pairwise.items())
            ],
            "rows": [
                {
                    key: deepcopy(row[key])
                    for key in (
                        "context_id",
                        "context_index",
                        "workload_family",
                        "topology_family",
                        "expected_action_id",
                        "expected_winner_margin",
                        "relative_expected_winner_margin",
                        "top2_paired_difference_mc_se",
                        "precision_threshold",
                        "precision_passed",
                        "strict_winner_stability",
                        "exact_tie_aware_winner_stability",
                        "practical_winner_stability",
                        "exact_expected_tie",
                        "practical_expected_tie",
                    )
                }
                for row in rows
            ],
        }
    )


def predictability_audit(targets: Mapping[str, Any]) -> dict[str, Any]:
    rows = list(targets["rows"])
    labels = [str(item["expected_action_id"]) for item in rows]
    return _hashed(
        {
            "schema_version": (
                "skycausal.phase76-pilot-predictability-audit.v1"
            ),
            "pilot_only": True,
            "model_training_performed": False,
            "root_count": len(rows),
            "entropy_bits": {
                "H_A": _entropy(labels),
                "H_A_given_workload": _conditional_entropy(
                    rows,
                    ("workload_family",),
                ),
                "H_A_given_workload_topology": _conditional_entropy(
                    rows,
                    ("workload_family", "topology_family"),
                ),
            },
            "expected_action_frequency": dict(
                sorted(Counter(labels).items())
            ),
            "winner_frequency_within_workload": {
                workload: dict(
                    sorted(
                        Counter(
                            str(item["expected_action_id"])
                            for item in rows
                            if item["workload_family"] == workload
                        ).items()
                    )
                )
                for workload in sorted(
                    {str(item["workload_family"]) for item in rows}
                )
            },
            "exact_expected_tie_count": sum(
                bool(item["exact_expected_tie"]) for item in rows
            ),
            "practical_expected_tie_count": sum(
                bool(item["practical_expected_tie"]) for item in rows
            ),
            "identifiability_limit": (
                "The pilot has one root per workload-topology cell, so "
                "H(A|W,T)=0 mechanically and cannot establish "
                "generalization or fine-grained predictability."
            ),
            "fine_grained_predictability_claim_authorized": False,
        }
    )


def _write_figures(
    output: Path,
    *,
    targets: Mapping[str, Any],
    stable: Mapping[str, Any],
    predictability: Mapping[str, Any],
) -> list[dict[str, Any]]:
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    evidence = []

    rows = stable["rows"]
    x = np.arange(len(rows))
    figure, axis = plt.subplots(figsize=(11, 5.5))
    axis.plot(
        x,
        [item["context_best_held_cost"] for item in rows],
        "o",
        markersize=4,
        label="Context-Best",
    )
    axis.plot(
        x,
        [item["expected_q_held_cost"] for item in rows],
        "o",
        markersize=4,
        label="Expected-Q",
    )
    axis.plot(
        x,
        [item["clairvoyant_held_cost"] for item in rows],
        ".",
        markersize=4,
        label="Same-future oracle",
    )
    axis.set_xlabel("Pilot root context")
    axis.set_ylabel("Mean held-future cost")
    axis.set_title("Clairvoyant and stable root headroom")
    axis.legend()
    axis.grid(alpha=0.2)
    figure.tight_layout()
    path = figure_dir / "figure1_clairvoyant_vs_stable_headroom.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})

    action_ids = sorted(
        {
            action_id
            for row in targets["rows"]
            for action_id in row["action_expected_costs"]
        }
    )
    action_code = {
        action_id: index for index, action_id in enumerate(action_ids)
    }
    matrix = np.asarray(
        [
            [
                action_code[str(item["clairvoyant_action_id"])]
                for item in row["future_rows"]
            ]
            for row in targets["rows"]
        ],
        dtype=float,
    )
    figure, axis = plt.subplots(figsize=(8, 8))
    image = axis.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=plt.get_cmap("viridis", len(action_ids)),
        vmin=-0.5,
        vmax=len(action_ids) - 0.5,
    )
    axis.set_xlabel("Development future index")
    axis.set_ylabel("Pilot root context")
    axis.set_title("Clairvoyant solver winner across futures")
    colorbar = figure.colorbar(image, ax=axis, ticks=range(len(action_ids)))
    colorbar.ax.set_yticklabels(
        [
            (
                "KEEP"
                if action_id == "KEEP"
                else action_id.split(":")[1].removeprefix("recipe.")
            )
            for action_id in action_ids
        ],
        fontsize=7,
    )
    figure.tight_layout()
    path = figure_dir / "figure2_winner_stability.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})

    entropies = predictability["entropy_bits"]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.bar(
        ["H(A)", "H(A|W)", "H(A|W,T)"],
        [
            entropies["H_A"],
            entropies["H_A_given_workload"],
            entropies["H_A_given_workload_topology"],
        ],
        color=["#2f6f8f", "#6b8e23", "#b5654d"],
    )
    axis.set_ylabel("Entropy (bits)")
    axis.set_title("Pilot conditional solver entropy")
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    path = figure_dir / "figure3_conditional_solver_entropy.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    evidence.append({"path": str(path.relative_to(output))})
    return evidence


def _cost_report(
    output: Path,
    development: Sequence[Mapping[str, Any]],
    held: Sequence[Mapping[str, Any]],
    *,
    development_k: int,
) -> dict[str, Any]:
    outcomes = [*development, *held]
    calibration = _load_json(output / "phase76_calibration.json")
    artifact_bytes = sum(
        item.stat().st_size
        for item in output.rglob("*")
        if item.is_file()
    )
    return _hashed(
        {
            "schema_version": "skycausal.phase76-pilot-cost-report.v1",
            "development_k": development_k,
            "root_future_outcome_count": len(outcomes),
            "action_evaluation_count": 4 * len(outcomes),
            "simulated_steps": sum(
                int(item["simulated_steps"]) for item in outcomes
            ),
            "summed_worker_wall_seconds": sum(
                float(item["wall_seconds"]) for item in outcomes
            ),
            "artifact_bytes": artifact_bytes,
            "artifact_megabytes_decimal": artifact_bytes / 1_000_000,
            "artifact_measurement_scope": (
                "output tree before writing this cost report"
            ),
            "max_workers": calibration["max_workers"],
            "calibrated_full_development_projection": calibration[
                "full_development_projections"
            ][str(development_k)],
            "compute_gate_passed": all(
                (
                    calibration["full_development_projections"][
                        str(development_k)
                    ]["wall_gate_passed"],
                    calibration["full_development_projections"][
                        str(development_k)
                    ]["artifact_gate_passed"],
                )
            ),
        }
    )


def analyze_prefix(
    output: Path = PHASE76_DEFAULT_OUTPUT,
    *,
    development_k: int,
) -> dict[str, Any]:
    if development_k not in PHASE76_DEV_K_OPTIONS:
        raise ValueError("development_k must be one of 4, 6, 8")
    output = Path(output)
    development, held = _outcomes_for_prefix(
        output,
        development_k=development_k,
    )
    targets = expected_q_targets(
        development,
        development_k=development_k,
    )
    precision_rows = []
    for k in PHASE76_DEV_K_OPTIONS:
        if k > development_k:
            break
        prefix_development = [
            item
            for item in development
            if int(item["future_index"]) < k
        ]
        prefix_targets = expected_q_targets(
            prefix_development,
            development_k=k,
        )
        precision_rows.append(precision_summary(prefix_targets))
    selected_k = next(
        (
            int(item["development_k"])
            for item in precision_rows
            if item["passed"]
        ),
        None,
    )
    if selected_k is not None and selected_k != development_k:
        raise ValueError(
            f"analysis must use smallest passing K={selected_k}, "
            f"not K={development_k}"
        )
    stability = label_stability(
        targets,
        precision_by_k=precision_rows,
    )
    stable = stable_headroom(targets, development, held)
    predictability = predictability_audit(targets)
    consolidated = _hashed(
        {
            "schema_version": "skycausal.phase76-action-outcomes.v1",
            "development_k": development_k,
            "development_outcome_count": len(development),
            "held_outcome_count": len(held),
            "action_evaluation_count": 4
            * (len(development) + len(held)),
            "rows": [
                {
                    key: deepcopy(item[key])
                    for key in (
                        "context_id",
                        "context_index",
                        "workload_family",
                        "topology_family",
                        "future_id",
                        "future_split",
                        "future_index",
                        "tape_family",
                        "tape_hash",
                        "candidate_action_ids",
                        "action_outcomes",
                        "selected_action_id",
                        "selected_recipe_id",
                        "selected_terminal_status",
                        "selected_evaluation_cost",
                        "root_unchanged",
                        "exact_converged",
                        "semantic_hash",
                    )
                }
                for item in [*development, *held]
            ],
        }
    )
    atomic_json(output / "phase76_action_outcomes.json", consolidated)
    atomic_json(output / "phase76_expected_q_targets.json", targets)
    atomic_json(output / "phase76_label_stability.json", stability)
    atomic_json(
        output / "phase76_pilot_stable_headroom.json",
        stable,
    )
    atomic_json(
        output / "phase76_predictability_audit.json",
        predictability,
    )
    figures = _write_figures(
        output,
        targets=targets,
        stable=stable,
        predictability=predictability,
    )
    cost = _cost_report(
        output,
        development,
        held,
        development_k=development_k,
    )
    atomic_json(output / "phase76_cost_report.json", cost)
    report = _hashed(
        {
            "schema_version": ANALYSIS_SCHEMA_VERSION,
            "development_k": development_k,
            "adaptive_k_passed": stability["adaptive_k_passed"],
            "adaptive_k_verdict": stability["adaptive_k_verdict"],
            "stable_headroom_verdict": stable["verdict"],
            "stable_headroom_gate_passed": stable["gate_passed"],
            "integrity_passed": True,
            "figures": figures,
            "full_development_authorized": False,
            "stop_and_review": True,
        }
    )
    atomic_json(output / "phase76_pilot_analysis.json", report)
    return report
