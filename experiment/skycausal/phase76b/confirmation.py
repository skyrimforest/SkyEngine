"""Untouched confirmation evaluation for the frozen Phase 7.6B selector."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean
from typing import Any, Mapping

from experiment.skycausal.phase7.integrity import atomic_json, semantic_value
from experiment.skycausal.phase76b.analysis import (
    add_delta_targets,
    build_expected_q_table,
    evaluate_policy_actions,
    load_population_outcomes,
    practical_tie_analysis,
)
from experiment.skycausal.phase76b.modeling import predict_frozen_selector
from experiment.skycausal.phase76b.protocol import (
    PHASE76B_DEFAULT_OUTPUT,
    protocol_payload,
)
from experiment.skycausal.phase76b.runner import _load_outcome, _manifests
from experiment.skycausal.solver_recipe import canonical_hash


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _hashed(payload: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(payload))
    value["semantic_hash"] = canonical_hash(semantic_value(value))
    return value


def _confirmation_roots(output: Path) -> dict[str, dict[str, Any]]:
    roots, _futures = _manifests(output)
    return {
        row["context_id"]: row
        for row in roots["rows"]
        if row["population_split"] == "confirmation"
    }


def _policy_rows(result: Mapping[str, Any]):
    return {
        row["context_id"]: row for row in result["rows"]
    }


def _workload_summary(
    oracle: Mapping[str, Any],
    selected: Mapping[str, Any],
) -> dict[str, Any]:
    oracle_rows = _policy_rows(oracle)
    selected_rows = _policy_rows(selected)
    grouped: dict[str, list[str]] = defaultdict(list)
    for context_id, row in oracle_rows.items():
        grouped[row["workload_family"]].append(context_id)
    result = {}
    for workload, context_ids in sorted(grouped.items()):
        baseline = mean(
            float(oracle_rows[item]["context_best_cost"])
            for item in context_ids
        )
        oracle_cost = mean(
            float(oracle_rows[item]["policy_cost"])
            for item in context_ids
        )
        model_cost = mean(
            float(selected_rows[item]["policy_cost"])
            for item in context_ids
        )
        denominator = baseline - oracle_cost
        result[workload] = {
            "root_count": len(context_ids),
            "context_best_cost": baseline,
            "expected_q_oracle_cost": oracle_cost,
            "selected_policy_cost": model_cost,
            "expected_q_oracle_headroom": (
                (baseline - oracle_cost) / baseline
                if baseline > 0
                else 0.0
            ),
            "selected_policy_gain": (
                (baseline - model_cost) / baseline
                if baseline > 0
                else 0.0
            ),
            "headroom_capture": (
                (baseline - model_cost) / denominator
                if denominator > 1e-9
                else None
            ),
            "mean_decision_regret": mean(
                float(selected_rows[item]["decision_regret"])
                for item in context_ids
            ),
            "selected_solver_distribution": dict(
                sorted(
                    Counter(
                        selected_rows[item]["policy_action_id"]
                        for item in context_ids
                    ).items()
                )
            ),
        }
    return result


def _consolidate_outcomes(output: Path) -> dict[str, Any]:
    roots, futures = _manifests(output)
    rows = []
    for future in futures["rows"]:
        path = (
            output
            / "outcomes"
            / future["population_split"]
            / f"{future['future_id']}.json"
        )
        outcome = _load_outcome(path)
        rows.append(
            {
                key: deepcopy(outcome[key])
                for key in (
                    "population_split",
                    "context_id",
                    "context_index",
                    "cell_index",
                    "context_slot",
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
                    "simulated_steps",
                    "wall_seconds",
                    "semantic_hash",
                )
            }
        )
    rows.sort(
        key=lambda item: (
            item["population_split"],
            int(item["context_index"]),
            item["future_split"],
            int(item["future_index"]),
        )
    )
    return _hashed(
        {
            "schema_version": "skycausal.phase76b-action-outcomes.v1",
            "root_count": roots["root_count"],
            "root_future_outcome_count": len(rows),
            "action_evaluation_count": 4 * len(rows),
            "rows": rows,
        }
    )


def run_confirmation_analysis(
    output: Path = PHASE76B_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    selector = _load_json(output / "phase76b_frozen_selector.json")
    development_diagnostics = _load_json(
        output / "phase76b_development_diagnostics.json"
    )
    development_model = _load_json(output / "phase76b_model_results.json")
    development_baseline = _load_json(
        output / "phase76b_baseline_results.json"
    )
    development_oracle = _load_json(
        output / "phase76b_stable_headroom.json"
    )
    development, evaluation = load_population_outcomes(
        output,
        population_split="confirmation",
    )
    expected_q = build_expected_q_table(development)
    expected_q = add_delta_targets(
        expected_q,
        selector["context_best_mapping"],
    )
    roots = _confirmation_roots(output)
    expected_actions = {
        row["context_id"]: row["expected_action_id"]
        for row in expected_q["rows"]
    }
    global_action = selector["global_best_mapping"]["global"]
    policies = {
        "global_best": {
            context_id: global_action for context_id in roots
        },
        "context_best": {
            context_id: selector["context_best_mapping"][
                root["workload_family"]
            ]
            for context_id, root in roots.items()
        },
        "workload_topology_lookup": {
            context_id: selector["workload_topology_mapping"][
                f"{root['workload_family']}|{root['topology_family']}"
            ]
            for context_id, root in roots.items()
        },
        "frozen_selector": {
            context_id: predict_frozen_selector(selector, root)
            for context_id, root in roots.items()
        },
        "expected_q_oracle": expected_actions,
    }
    results = {
        policy_id: evaluate_policy_actions(
            label=f"confirmation:{policy_id}",
            expected_q=expected_q,
            evaluation=evaluation,
            policy_actions=actions,
            context_best_actions=selector["context_best_mapping"],
        )
        for policy_id, actions in policies.items()
    }
    selected = results["frozen_selector"]
    confirmation_checks = {
        "mean_gain_strictly_positive": (
            selected["relative_gain"]["mean"] > 0.0
        ),
        "completion_regression_zero": (
            selected["completion_regression_count"] == 0
        ),
        "headroom_capture_at_least_50pct": (
            selected["headroom_capture"] is not None
            and selected["headroom_capture"] >= 0.50
        ),
    }
    confirmation_passed = all(confirmation_checks.values())
    if not results["expected_q_oracle"]["relative_gain"]["mean"] > 0.0:
        route = "B4_STABLE_HEADROOM_DID_NOT_REPLICATE"
    elif confirmation_passed:
        route = (
            "B1_SIMPLE_LOOKUP_WINS"
            if selector["selected_policy_id"]
            == "workload_topology_lookup"
            else "B2_LEARNED_SELECTOR_WINS"
        )
    else:
        route = "B3_STABLE_ORACLE_MODEL_FAILS"
    development_positive = selector[
        "selected_development_result"
    ]["relative_gain"]["mean"] > 0.0
    generalization = (
        "NO-GO"
        if development_positive
        and selected["relative_gain"]["mean"] <= 0.0
        else ("PASS" if confirmation_passed else "WEAK")
    )
    practical = practical_tie_analysis(expected_q)
    practical["schema_version"] = (
        "skycausal.phase76b-confirmation-practical-ties.v1"
    )
    practical.pop("semantic_hash", None)
    practical = _hashed(practical)
    confirmation = _hashed(
        {
            "schema_version": (
                "skycausal.phase76b-confirmation-results.v1"
            ),
            "protocol_fingerprint": protocol_payload()[
                "protocol_fingerprint"
            ],
            "selector_semantic_hash": selector["semantic_hash"],
            "selected_policy_id": selector["selected_policy_id"],
            "root_count": 36,
            "k_dev": 8,
            "k_eval": 4,
            "model_retrained_after_freeze": False,
            "results": results,
            "confirmation_checks": confirmation_checks,
            "confirmation_passed": confirmation_passed,
            "generalization": generalization,
            "route": route,
            "phase8_preregistration_authorized": (
                development_diagnostics["stable_headroom_replicated"]
                and confirmation_passed
            ),
            "phase8_outcomes_authorized": False,
        }
    )

    development_selected = (
        development_baseline["evaluation_results"][
            selector["selected_policy_id"]
        ]
        if selector["selected_policy_id"]
        in development_baseline["evaluation_results"]
        else development_model["evaluation_results"][
            selector["selected_policy_id"]
        ]
    )
    stratified = _hashed(
        {
            "schema_version": (
                "skycausal.phase76b-stratified-analysis.v1"
            ),
            "development": _workload_summary(
                development_oracle,
                development_selected,
            ),
            "confirmation": _workload_summary(
                results["expected_q_oracle"],
                selected,
            ),
        }
    )
    action_outcomes = _consolidate_outcomes(output)
    atomic_json(
        output / "phase76b_confirmation_expected_q_table.json",
        expected_q,
    )
    atomic_json(
        output / "phase76b_confirmation_practical_ties.json",
        practical,
    )
    atomic_json(
        output / "phase76b_confirmation_results.json",
        confirmation,
    )
    atomic_json(
        output / "phase76b_stratified_analysis.json",
        stratified,
    )
    atomic_json(
        output / "phase76b_action_outcomes.json",
        action_outcomes,
    )
    return {
        "selected_policy_id": selector["selected_policy_id"],
        "confirmation_passed": confirmation_passed,
        "generalization": generalization,
        "route": route,
        "phase8_preregistration_authorized": confirmation[
            "phase8_preregistration_authorized"
        ],
        "phase8_outcomes_authorized": False,
    }
