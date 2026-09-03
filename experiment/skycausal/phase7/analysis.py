"""Paper-grade paired analysis for the frozen Phase 7 matrix."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from experiment.skycausal.phase7.integrity import (
    REPO_ROOT,
    atomic_json,
    audit_result_rows,
    semantic_value,
    sha256,
)
from experiment.skycausal.phase7.protocol import (
    PHASE7_BOOTSTRAP_SAMPLES,
    PHASE7_BOOTSTRAP_SEED,
    PHASE7_PROPOSED_POLICY_ID,
    phase7_episode_specs,
    phase7_policy_matrix,
)
from experiment.skycausal.solver_recipe import canonical_hash


MAIN_POLICY_IDS = (
    "never_current",
    "best_fixed",
    "context_best_fixed",
    "periodic30_uniform_b8",
    PHASE7_PROPOSED_POLICY_ID,
    "always_mcts_b8",
)
DEPTH_POLICY_IDS = (
    "best_fixed",
    "one_shot_mcts_b8",
    "periodic30_depth1_mcts_b8",
    "periodic30_uniform_b8",
    PHASE7_PROPOSED_POLICY_ID,
    "always_mcts_b8",
)
BACKEND_POLICY_IDS = (
    "periodic30_random_b8",
    "periodic30_uniform_b8",
    PHASE7_PROPOSED_POLICY_ID,
)
FREQUENCY_POLICY_IDS = (
    "never_current",
    "periodic40_mcts_b8",
    PHASE7_PROPOSED_POLICY_ID,
    "periodic20_mcts_b8",
    "periodic10_mcts_b8",
    "always_mcts_b8",
)
NO_FAILURE_POLICY_IDS = (
    "best_fixed",
    "never_current",
    PHASE7_PROPOSED_POLICY_ID,
    "always_mcts_b8",
)
CONTINUITY_POLICY_IDS = (
    PHASE7_PROPOSED_POLICY_ID,
    "periodic30_stateless_mcts_b8",
)
FORMAL_CAUSAL_DIR = (
    REPO_ROOT
    / "experiment/skycausal/results/"
    "phase5d_factorial_causal_formal_20260814"
)
CAUSAL_SCOPE_DISCLAIMER = (
    "Effects are conditional on the frozen simulator state and the "
    "specified exogenous-future distribution; no unconditional "
    "real-factory causal identification is claimed."
)


def _quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=float), q))


def _summary(values: Sequence[float]) -> dict[str, Any]:
    numbers = [float(value) for value in values]
    if not numbers:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "p90": None,
            "worst": None,
        }
    return {
        "count": len(numbers),
        "mean": mean(numbers),
        "median": median(numbers),
        "std": pstdev(numbers),
        "p90": _quantile(numbers, 0.90),
        "worst": max(numbers),
    }


def _rows_by_policy(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    result: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        result.setdefault(row["policy"]["policy_id"], []).append(row)
    return {
        key: sorted(values, key=lambda item: item["episode_id"])
        for key, values in sorted(result.items())
    }


def aggregate_policy(
    rows: Sequence[Mapping[str, Any]],
    policy_id: str,
    *,
    best_fixed_by_episode: Mapping[str, float],
) -> dict[str, Any]:
    selected = [
        row
        for row in rows
        if row["policy"]["policy_id"] == policy_id
    ]
    terminal_makespans = [
        float(row["terminal_makespan"])
        for row in selected
        if row["terminal_status"] == "TERMINAL"
        and row["terminal_makespan"] is not None
    ]
    closed_loop_costs = [
        float(row["evaluation_makespan"]) for row in selected
    ]
    latencies = [
        float(value)
        for row in selected
        for value in row["decision_latencies_ms"]
    ]
    normalized = [
        float(row["evaluation_makespan"])
        / float(best_fixed_by_episode[row["episode_id"]])
        for row in selected
    ]
    terminal_count = len(terminal_makespans)
    result = {
        "policy_id": policy_id,
        "episode_count": len(selected),
        "completion_count": terminal_count,
        "completion_rate": (
            terminal_count / len(selected) if selected else None
        ),
        "terminal_status_counts": dict(sorted(Counter(
            str(row["terminal_status"]) for row in selected
        ).items())),
        "terminal_makespan": _summary(terminal_makespans),
        "closed_loop_cost": _summary(closed_loop_costs),
        "normalized_closed_loop_cost_vs_best_fixed": _summary(
            normalized
        ),
        "mean_search_calls": mean(
            float(row["optimization_search_count"]) for row in selected
        ),
        "mean_rollouts": mean(
            float(row["rollout_count"]) for row in selected
        ),
        "mean_transitions": mean(
            float(row["transition_count"]) for row in selected
        ),
        "mean_simulated_steps": mean(
            float(row["simulated_steps"]) for row in selected
        ),
        "mean_switches": mean(
            float(row["switch_count"]) for row in selected
        ),
        "mean_restarts": mean(
            float(row["restart_count"]) for row in selected
        ),
        "mean_fallbacks": mean(
            float(row["fallback_count"]) for row in selected
        ),
        "decision_latency_ms": {
            "count": len(latencies),
            "p50": _quantile(latencies, 0.50),
            "p90": _quantile(latencies, 0.90),
            "p95": _quantile(latencies, 0.95),
            "max": max(latencies) if latencies else None,
        },
        "terminal_failure_count": sum(
            row["terminal_status"] != "TERMINAL" for row in selected
        ),
    }
    result["aggregate_hash"] = canonical_hash(semantic_value(result))
    return result


def paired_comparison(
    rows: Sequence[Mapping[str, Any]],
    method_id: str,
    baseline_id: str,
    *,
    bootstrap_samples: int = PHASE7_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = PHASE7_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    by_policy = _rows_by_policy(rows)
    method = {
        row["episode_id"]: row for row in by_policy.get(method_id, ())
    }
    baseline = {
        row["episode_id"]: row for row in by_policy.get(baseline_id, ())
    }
    if not method or set(method) != set(baseline):
        raise ValueError(
            f"unpaired Phase 7 comparison: {method_id}/{baseline_id}"
        )
    episode_ids = sorted(method)
    differences = np.asarray(
        [
            float(method[episode_id]["evaluation_makespan"])
            - float(baseline[episode_id]["evaluation_makespan"])
            for episode_id in episode_ids
        ],
        dtype=float,
    )
    relative_gains = np.asarray(
        [
            (
                float(baseline[episode_id]["evaluation_makespan"])
                - float(method[episode_id]["evaluation_makespan"])
            )
            / float(baseline[episode_id]["evaluation_makespan"])
            for episode_id in episode_ids
        ],
        dtype=float,
    )
    pair_seed = (
        int(
            canonical_hash(
                {
                    "bootstrap_seed": int(bootstrap_seed),
                    "method": method_id,
                    "baseline": baseline_id,
                    "episode_ids": episode_ids,
                }
            )[:16],
            16,
        )
        % (2**63 - 1)
    )
    rng = np.random.default_rng(pair_seed)
    indices = rng.integers(
        0,
        len(differences),
        size=(int(bootstrap_samples), len(differences)),
    )
    bootstrap_means = differences[indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    tolerance = 1e-9
    result = {
        "method_id": method_id,
        "baseline_id": baseline_id,
        "unit": "paired_episode",
        "episode_count": len(episode_ids),
        "metric": "penalized_closed_loop_cost",
        "method_completion_count": sum(
            method[episode_id]["terminal_status"] == "TERMINAL"
            for episode_id in episode_ids
        ),
        "baseline_completion_count": sum(
            baseline[episode_id]["terminal_status"] == "TERMINAL"
            for episode_id in episode_ids
        ),
        "both_terminal_count": sum(
            method[episode_id]["terminal_status"] == "TERMINAL"
            and baseline[episode_id]["terminal_status"] == "TERMINAL"
            for episode_id in episode_ids
        ),
        "difference_convention": "method_minus_baseline_lower_is_better",
        "mean_difference": float(differences.mean()),
        "median_difference": float(np.median(differences)),
        "std_difference": float(differences.std()),
        "bootstrap_95_ci": [float(low), float(high)],
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_seed": pair_seed,
        "better_count": int(np.sum(differences < -tolerance)),
        "tie_count": int(np.sum(np.abs(differences) <= tolerance)),
        "worse_count": int(np.sum(differences > tolerance)),
        "p90_difference": float(np.quantile(differences, 0.90)),
        "worst_case_difference": float(differences.max()),
        "mean_relative_gain": float(relative_gains.mean()),
        "significant_better": bool(high < 0.0),
        "episode_differences": {
            episode_id: float(value)
            for episode_id, value in zip(episode_ids, differences)
        },
    }
    result["comparison_hash"] = canonical_hash(result)
    return result


def empirical_pareto(
    aggregates: Mapping[str, Mapping[str, Any]],
    policy_ids: Sequence[str],
) -> dict[str, Any]:
    points = {
        policy_id: {
            "mean_closed_loop_cost": aggregates[policy_id][
                "closed_loop_cost"
            ]["mean"],
            "completion_rate": aggregates[policy_id]["completion_rate"],
            "mean_simulated_steps": aggregates[policy_id][
                "mean_simulated_steps"
            ],
        }
        for policy_id in policy_ids
    }
    efficient = []
    dominated_by = {}
    for policy_id, point in points.items():
        dominators = []
        for other_id, other in points.items():
            if other_id == policy_id:
                continue
            weak = (
                other["mean_closed_loop_cost"]
                <= point["mean_closed_loop_cost"]
                and other["mean_simulated_steps"]
                <= point["mean_simulated_steps"]
            )
            strict = (
                other["mean_closed_loop_cost"]
                < point["mean_closed_loop_cost"]
                or other["mean_simulated_steps"]
                < point["mean_simulated_steps"]
            )
            if weak and strict:
                dominators.append(other_id)
        if dominators:
            dominated_by[policy_id] = sorted(dominators)
        else:
            efficient.append(policy_id)
    return {
        "points": points,
        "pareto_efficient": sorted(efficient),
        "dominated_by": dominated_by,
    }


def _causal_json(name: str) -> dict[str, Any]:
    return json.loads(
        (FORMAL_CAUSAL_DIR / name).read_text(encoding="utf-8")
    )


def mechanism_summary() -> dict[str, Any]:
    state_aware = _causal_json("state_aware_advantage.json")
    continuity = _causal_json("continuity_effects.json")
    interaction = _causal_json("interaction_utility.json")
    paired = _causal_json("paired_effects.json")
    formal = _causal_json("formal_analysis.json")
    probe = _causal_json("probe_gate.json")

    def effect_range(effect_name: str):
        values = [
            float(row["mean_effect"])
            for row in paired["records"]
            if row["effect_name"] == effect_name
        ]
        if len(values) != 24:
            raise ValueError(
                f"formal mechanism effect lacks 24 states: {effect_name}"
            )
        return [min(values), max(values)]

    assigner_range = effect_range(
        "main:assigner:nearest_to_urgency"
    )
    mapf_range = effect_range(
        "main:mapf:reservation_astar_to_liveness_guard"
    )
    interaction_range = effect_range(
        "interaction:assigner=urgency*mapf=liveness_guard"
    )
    result = {
        "schema_version": "skycausal.phase7-mechanism-summary.v1",
        "source": "phase5d_formal_causal_generalization",
        "causal_scope_disclaimer": CAUSAL_SCOPE_DISCLAIMER,
        "formal_scientific_verdict": formal["gates"][
            "scientific_verdict"
        ],
        "causal_uct_authorized": formal["gates"][
            "causal_uct_authorized"
        ],
        "state_aware_oracle": {
            "global_best_recipe": state_aware["global_best_recipe"],
            "mean_advantage": state_aware["mean_advantage"],
            "state_bootstrap_95_ci": [
                state_aware["bootstrap_low"],
                state_aware["bootstrap_high"],
            ],
            "hierarchical_bootstrap_95_ci": [
                state_aware["hierarchical_bootstrap"]["low"],
                state_aware["hierarchical_bootstrap"]["high"],
            ],
            "distinct_winners": state_aware["best_recipe_diversity"],
            "global_best_share": state_aware["global_best_share"],
            "winner_entropy": state_aware["winner_entropy"],
            "best_recipe_counts": state_aware["best_recipe_counts"],
        },
        "assigner_nearest_to_urgency_range": assigner_range,
        "assigner_sign_reversal": (
            assigner_range[0] < 0 < assigner_range[1]
        ),
        "mapf_reservation_to_liveness_range": mapf_range,
        "reservation_astar_better_state_count": sum(
            value < 0 for value in (
                float(row["mean_effect"])
                for row in paired["records"]
                if row["effect_name"]
                == "main:mapf:reservation_astar_to_liveness_guard"
            )
        ),
        "mapf_effect_magnitude_range": [
            min(abs(value) for value in mapf_range),
            max(abs(value) for value in mapf_range),
        ],
        "urgency_liveness_interaction_range": interaction_range,
        "interaction_utility": {
            "main_only_best_recovery": interaction[
                "additive_best_recovery"
            ],
            "main_plus_interaction_best_recovery": interaction[
                "interaction_best_recovery"
            ],
            "state_win_count": interaction["state_win_count"],
            "state_win_fraction": interaction["state_win_fraction"],
        },
        "runtime_continuity": {
            "mean_absolute_continuity_effect": continuity[
                "mean_absolute_continuity_effect"
            ],
            "mean_absolute_component_effect": continuity[
                "mean_absolute_component_effect"
            ],
            "continuity_to_component_ratio": (
                continuity["mean_absolute_continuity_effect"]
                / continuity["mean_absolute_component_effect"]
            ),
            "non_negligible_fraction": continuity[
                "non_negligible_fraction"
            ],
        },
        "online_probe": {
            "status": probe["status"],
            "minimum_usable_probe": probe["minimum_usable_probe"],
        },
        "source_sha256": {
            name: sha256(FORMAL_CAUSAL_DIR / name)
            for name in (
                "formal_analysis.json",
                "state_aware_advantage.json",
                "paired_effects.json",
                "interaction_utility.json",
                "continuity_effects.json",
                "probe_gate.json",
            )
        },
    }
    result["mechanism_hash"] = canonical_hash(result)
    return result


def _decision_log(
    output: Path,
    episode_id: str,
    policy_id: str,
) -> list[dict[str, Any]]:
    path = (
        output
        / "episodes"
        / episode_id
        / policy_id
        / "decision_log.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def _explanation_case(
    output: Path,
    *,
    case_name: str,
    episode_id: str,
    actual_id: str,
    alternative_id: str,
    row_by_pair: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    actual = row_by_pair[(episode_id, actual_id)]
    alternative = row_by_pair[(episode_id, alternative_id)]
    actual_log = _decision_log(output, episode_id, actual_id)
    alternative_log = _decision_log(output, episode_id, alternative_id)
    by_step_actual = {
        row["physical_step"]: row for row in actual_log
    }
    by_step_alternative = {
        row["physical_step"]: row for row in alternative_log
    }
    divergence = None
    for step in sorted(set(by_step_actual) | set(by_step_alternative)):
        left = by_step_actual.get(step)
        right = by_step_alternative.get(step)
        left_action = (
            left["selected_first_action"]["action_id"] if left else "KEEP"
        )
        right_action = (
            right["selected_first_action"]["action_id"] if right else "KEEP"
        )
        if left_action != right_action:
            divergence = {
                "physical_step": step,
                "actual_action": left_action,
                "alternative_action": right_action,
                "state_features": left.get("features", {}) if left else {},
            }
            break
    state_features = (
        divergence["state_features"] if divergence else {}
    )
    return {
        "case_name": case_name,
        "episode_id": episode_id,
        "current_state": {
            "workload_family": actual["workload_family"],
            "workload_scale": actual["workload_scale"],
            "topology_family": actual["topology_family"],
            "tape_family": actual["tape_family"],
        },
        "actual_action": actual_id,
        "best_counterfactual_alternative": alternative_id,
        "actual_terminal_status": actual["terminal_status"],
        "alternative_terminal_status": alternative["terminal_status"],
        "actual_terminal_makespan": actual["terminal_makespan"],
        "alternative_terminal_makespan": alternative[
            "terminal_makespan"
        ],
        "actual_closed_loop_cost": actual["evaluation_makespan"],
        "alternative_closed_loop_cost": alternative[
            "evaluation_makespan"
        ],
        "closed_loop_cost_difference": (
            float(actual["evaluation_makespan"])
            - float(alternative["evaluation_makespan"])
        ),
        "first_divergence": divergence,
        "production_metrics": deepcopy(
            state_features.get("production") or {}
        ),
        "transport_metrics": deepcopy(
            state_features.get("transport") or {}
        ),
        "traffic_metrics": deepcopy(
            state_features.get("traffic") or {}
        ),
        "solver_metrics": {
            "state_features": deepcopy(
                state_features.get("solver") or {}
            ),
            "actual_search_calls": actual[
                "optimization_search_count"
            ],
            "actual_switches": actual["switch_count"],
            "actual_restarts": actual["restart_count"],
            "actual_fallbacks": actual["fallback_count"],
            "alternative_search_calls": alternative[
                "optimization_search_count"
            ],
        },
        "causal_scope_disclaimer": CAUSAL_SCOPE_DISCLAIMER,
    }


def explanation_cases(
    output: Path,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    row_by_pair = {
        (row["episode_id"], row["policy"]["policy_id"]): row
        for row in rows
    }

    def diffs(left: str, right: str):
        return sorted(
            (
                (
                    float(row_by_pair[(episode_id, left)][
                        "evaluation_makespan"
                    ])
                    - float(row_by_pair[(episode_id, right)][
                        "evaluation_makespan"
                    ]),
                    episode_id,
                )
                for episode_id in sorted(
                    {
                        episode_id
                        for episode_id, policy_id in row_by_pair
                        if policy_id == left
                    }
                )
            ),
            key=lambda item: (item[0], item[1]),
        )

    proposed_vs_never = diffs(
        PHASE7_PROPOSED_POLICY_ID,
        "never_current",
    )
    proposed_vs_best = diffs(
        PHASE7_PROPOSED_POLICY_ID,
        "best_fixed",
    )
    warm_vs_stateless = diffs(
        PHASE7_PROPOSED_POLICY_ID,
        "periodic30_stateless_mcts_b8",
    )
    candidates = [
        (
            "largest_gain_vs_never",
            proposed_vs_never[0][1],
            PHASE7_PROPOSED_POLICY_ID,
            "never_current",
        ),
        (
            "largest_gain_vs_best_fixed",
            proposed_vs_best[0][1],
            PHASE7_PROPOSED_POLICY_ID,
            "best_fixed",
        ),
        (
            "worst_case_vs_best_fixed",
            proposed_vs_best[-1][1],
            PHASE7_PROPOSED_POLICY_ID,
            "best_fixed",
        ),
        (
            "closest_to_tie_vs_best_fixed",
            min(proposed_vs_best, key=lambda item: abs(item[0]))[1],
            PHASE7_PROPOSED_POLICY_ID,
            "best_fixed",
        ),
        (
            "continuity_dominated_decision",
            warm_vs_stateless[0][1],
            PHASE7_PROPOSED_POLICY_ID,
            "periodic30_stateless_mcts_b8",
        ),
    ]
    no_failure_switches = [
        item
        for item in proposed_vs_never
        if (
            row_by_pair[
                (item[1], PHASE7_PROPOSED_POLICY_ID)
            ]["failure_class"]
            == "no_failure"
            and row_by_pair[
                (item[1], PHASE7_PROPOSED_POLICY_ID)
            ]["switch_count"]
            > 0
        )
    ]
    if no_failure_switches:
        candidates.append(
            (
                "no_failure_dynamic_switch",
                no_failure_switches[0][1],
                PHASE7_PROPOSED_POLICY_ID,
                "never_current",
            )
        )
    seen = set()
    cases = []
    for case_name, episode_id, actual_id, alternative_id in candidates:
        key = (episode_id, actual_id, alternative_id)
        if key in seen:
            continue
        seen.add(key)
        cases.append(
            _explanation_case(
                output,
                case_name=case_name,
                episode_id=episode_id,
                actual_id=actual_id,
                alternative_id=alternative_id,
                row_by_pair=row_by_pair,
            )
        )
    result = {
        "schema_version": "skycausal.phase7-explanation-cases.v1",
        "case_count": len(cases),
        "cases": cases,
        "causal_scope_disclaimer": CAUSAL_SCOPE_DISCLAIMER,
    }
    result["semantic_hash"] = canonical_hash(semantic_value(result))
    return result


def _study(
    rows: Sequence[Mapping[str, Any]],
    policy_ids: Sequence[str],
    *,
    best_fixed_by_episode: Mapping[str, float],
) -> dict[str, Any]:
    return {
        policy_id: aggregate_policy(
            rows,
            policy_id,
            best_fixed_by_episode=best_fixed_by_episode,
        )
        for policy_id in policy_ids
    }


def _filter(
    rows: Sequence[Mapping[str, Any]],
    predicate: Callable[[Mapping[str, Any]], bool],
) -> list[Mapping[str, Any]]:
    return [row for row in rows if predicate(row)]


def analyze(output: Path) -> dict[str, Any]:
    output = Path(output).resolve()
    protocol = json.loads(
        (output / "phase7_protocol.json").read_text(encoding="utf-8")
    )
    records = json.loads(
        (output / "phase7_closed_loop_records.json").read_text(
            encoding="utf-8"
        )
    )
    if (
        records["experiment_fingerprint"]
        != protocol["experiment_fingerprint"]
    ):
        raise ValueError("Phase 7 records/protocol fingerprint mismatch")
    rows = records["rows"]
    episode_ids = [item.episode_id for item in phase7_episode_specs()]
    policy_ids = [item.policy_id for item in phase7_policy_matrix()]
    integrity = audit_result_rows(
        rows,
        expected_episode_ids=episode_ids,
        expected_policy_ids=policy_ids,
    )
    if not integrity["passed"]:
        raise ValueError("Phase 7 analysis requires the complete matrix")
    best_fixed_by_episode = {
        row["episode_id"]: float(row["evaluation_makespan"])
        for row in rows
        if row["policy"]["policy_id"] == "best_fixed"
    }
    aggregates = _study(
        rows,
        policy_ids,
        best_fixed_by_episode=best_fixed_by_episode,
    )
    main = {key: aggregates[key] for key in MAIN_POLICY_IDS}
    depth = {key: aggregates[key] for key in DEPTH_POLICY_IDS}
    depth2_compute = depth[PHASE7_PROPOSED_POLICY_ID][
        "mean_simulated_steps"
    ]
    for value in depth.values():
        value["relative_compute_vs_depth2_mcts"] = (
            value["mean_simulated_steps"] / depth2_compute
            if depth2_compute
            else 0.0
        )
    backend = {key: aggregates[key] for key in BACKEND_POLICY_IDS}
    frequency = {
        "aggregate": {
            key: aggregates[key] for key in FREQUENCY_POLICY_IDS
        },
        "pareto": empirical_pareto(aggregates, FREQUENCY_POLICY_IDS),
    }
    no_failure_rows = _filter(
        rows,
        lambda row: row["failure_class"] == "no_failure",
    )
    no_failure = {
        "episode_count": len(
            {row["episode_id"] for row in no_failure_rows}
        ),
        "aggregate": _study(
            no_failure_rows,
            NO_FAILURE_POLICY_IDS,
            best_fixed_by_episode=best_fixed_by_episode,
        ),
    }
    continuity = {
        "aggregate": {
            key: aggregates[key] for key in CONTINUITY_POLICY_IDS
        }
    }
    scaling = {}
    for scale in ("small", "medium", "large"):
        subset = _filter(
            rows,
            lambda row, scale=scale: row["workload_scale"] == scale,
        )
        scaling[scale] = {
            "episode_count": len(
                {row["episode_id"] for row in subset}
            ),
            "aggregate": _study(
                subset,
                (
                    "never_current",
                    "best_fixed",
                    PHASE7_PROPOSED_POLICY_ID,
                ),
                best_fixed_by_episode=best_fixed_by_episode,
            ),
            "proposed_vs_best_fixed": paired_comparison(
                subset,
                PHASE7_PROPOSED_POLICY_ID,
                "best_fixed",
            ),
        }
    latency = {
        "all_policies": {
            key: value["decision_latency_ms"]
            for key, value in aggregates.items()
        },
        "proposed_by_scale": {
            scale: scaling[scale]["aggregate"][
                PHASE7_PROPOSED_POLICY_ID
            ]["decision_latency_ms"]
            for scale in scaling
        },
        "production_ready_claim_authorized": False,
    }

    primary_pairs = (
        (PHASE7_PROPOSED_POLICY_ID, "never_current"),
        (PHASE7_PROPOSED_POLICY_ID, "best_fixed"),
        (PHASE7_PROPOSED_POLICY_ID, "context_best_fixed"),
        (PHASE7_PROPOSED_POLICY_ID, "periodic30_depth1_mcts_b8"),
        (PHASE7_PROPOSED_POLICY_ID, "periodic30_uniform_b8"),
        (PHASE7_PROPOSED_POLICY_ID, "periodic30_random_b8"),
        (PHASE7_PROPOSED_POLICY_ID, "always_mcts_b8"),
        (
            PHASE7_PROPOSED_POLICY_ID,
            "periodic30_stateless_mcts_b8",
        ),
        ("one_shot_mcts_b8", "best_fixed"),
        (PHASE7_PROPOSED_POLICY_ID, "one_shot_mcts_b8"),
    )
    paired = {
        f"{method}__vs__{baseline}": paired_comparison(
            rows,
            method,
            baseline,
        )
        for method, baseline in primary_pairs
    }
    no_failure_pair = paired_comparison(
        no_failure_rows,
        PHASE7_PROPOSED_POLICY_ID,
        "never_current",
    )
    paired["no_failure_proposed__vs__never_current"] = no_failure_pair
    vs_never = paired[
        f"{PHASE7_PROPOSED_POLICY_ID}__vs__never_current"
    ]
    vs_best = paired[
        f"{PHASE7_PROPOSED_POLICY_ID}__vs__best_fixed"
    ]
    vs_context = paired[
        f"{PHASE7_PROPOSED_POLICY_ID}__vs__context_best_fixed"
    ]
    vs_depth1 = paired[
        f"{PHASE7_PROPOSED_POLICY_ID}"
        "__vs__periodic30_depth1_mcts_b8"
    ]
    vs_uniform = paired[
        f"{PHASE7_PROPOSED_POLICY_ID}"
        "__vs__periodic30_uniform_b8"
    ]
    vs_always = paired[
        f"{PHASE7_PROPOSED_POLICY_ID}__vs__always_mcts_b8"
    ]
    continuity_pair = paired[
        f"{PHASE7_PROPOSED_POLICY_ID}"
        "__vs__periodic30_stateless_mcts_b8"
    ]
    proposed_pareto = (
        PHASE7_PROPOSED_POLICY_ID
        in frequency["pareto"]["pareto_efficient"]
    )
    always_compute_ratio = (
        aggregates["always_mcts_b8"]["mean_simulated_steps"]
        / aggregates[PHASE7_PROPOSED_POLICY_ID]["mean_simulated_steps"]
    )
    dynamic_verdict = (
        "GO"
        if vs_never["significant_better"]
        and vs_best["significant_better"]
        else "NO-GO"
    )
    depth_verdict = (
        "GO"
        if vs_depth1["significant_better"]
        else (
            "WEAK"
            if vs_depth1["mean_difference"] < 0
            else "NO-GO"
        )
    )
    efficiency_conditions = (
        proposed_pareto
        and vs_never["mean_difference"] < 0
        and aggregates[PHASE7_PROPOSED_POLICY_ID][
            "mean_simulated_steps"
        ]
        < aggregates["always_mcts_b8"]["mean_simulated_steps"]
    )
    efficiency_verdict = (
        "GO"
        if efficiency_conditions
        else (
            "WEAK"
            if proposed_pareto or vs_never["mean_difference"] < 0
            else "NO-GO"
        )
    )
    five_gates = {
        "gate1_ours_vs_best_fixed": vs_best["significant_better"],
        "gate2_depth2_vs_depth1": (
            vs_depth1["mean_difference"] < 0
        ),
        "gate3_empirical_pareto": proposed_pareto,
        "gate4_no_failure_gain": no_failure_pair[
            "significant_better"
        ],
        "gate5_runtime_continuity": continuity_pair[
            "significant_better"
        ],
    }
    paper_ready = (
        "YES"
        if all(five_gates.values())
        else (
            "WITH_CAVEATS"
            if vs_never["significant_better"]
            else "NO"
        )
    )
    verdicts = {
        "DYNAMIC_ORCHESTRATION_VALUE": dynamic_verdict,
        "SEQUENTIAL_DEPTH2_VALUE": depth_verdict,
        "BUDGETED_SEARCH_EFFICIENCY": efficiency_verdict,
        "PAPER_READY": paper_ready,
        "gates": five_gates,
    }
    mechanism = mechanism_summary()
    explanations = explanation_cases(output, rows)
    largest_scale_gain = min(
        scaling.items(),
        key=lambda item: item[1]["proposed_vs_best_fixed"][
            "mean_difference"
        ],
    )[0]
    weakest_scale_gain = max(
        scaling.items(),
        key=lambda item: item[1]["proposed_vs_best_fixed"][
            "mean_difference"
        ],
    )[0]
    answers = {
        "1_proposed_vs_never": vs_never,
        "2_proposed_vs_best_fixed": vs_best,
        "3_proposed_vs_context_best": vs_context,
        "4_no_failure_positive_gain": no_failure_pair,
        "5_one_shot_vs_receding": paired[
            f"{PHASE7_PROPOSED_POLICY_ID}__vs__one_shot_mcts_b8"
        ],
        "6_depth2_incremental_value": vs_depth1,
        "7_depth2_compute_worth": {
            "verdict": depth_verdict,
            "depth2_mean_simulated_steps": aggregates[
                PHASE7_PROPOSED_POLICY_ID
            ]["mean_simulated_steps"],
            "depth1_mean_simulated_steps": aggregates[
                "periodic30_depth1_mcts_b8"
            ]["mean_simulated_steps"],
        },
        "8_mcts_vs_uniform": vs_uniform,
        "9_period30_pareto": proposed_pareto,
        "10_always_tradeoff": {
            "period30_minus_always_closed_loop_cost": vs_always[
                "mean_difference"
            ],
            "always_compute_ratio": always_compute_ratio,
        },
        "11_largest_gain_scale": largest_scale_gain,
        "12_weakest_gain_scale": weakest_scale_gain,
        "13_runtime_continuity_error": continuity_pair,
        "14_p95_latency_by_scale": latency["proposed_by_scale"],
        "15_evidence_supports_main_claim": paper_ready,
    }
    tables = {
        "table1_main_closed_loop": [
            {
                "method": policy_id,
                "terminal_makespan": main[policy_id][
                    "terminal_makespan"
                ],
                "closed_loop_cost": main[policy_id][
                    "closed_loop_cost"
                ],
                "completion_rate": main[policy_id][
                    "completion_rate"
                ],
                "closed_loop_cost_gain_vs_best_fixed": (
                    -paired_comparison(
                        rows,
                        policy_id,
                        "best_fixed",
                    )["mean_difference"]
                    if policy_id != "best_fixed"
                    else 0.0
                ),
                "search_calls": main[policy_id]["mean_search_calls"],
                "simulated_steps": main[policy_id][
                    "mean_simulated_steps"
                ],
                "switches": main[policy_id]["mean_switches"],
                "p95_latency_ms": main[policy_id][
                    "decision_latency_ms"
                ]["p95"],
            }
            for policy_id in MAIN_POLICY_IDS
        ],
        "table2_sequential_search_ablation": [
            {
                "method": policy_id,
                "terminal_makespan": depth[policy_id][
                    "terminal_makespan"
                ],
                "closed_loop_cost": depth[policy_id][
                    "closed_loop_cost"
                ],
                "completion_rate": depth[policy_id][
                    "completion_rate"
                ],
                "compute": depth[policy_id]["mean_simulated_steps"],
                "relative_compute": depth[policy_id][
                    "relative_compute_vs_depth2_mcts"
                ],
            }
            for policy_id in DEPTH_POLICY_IDS
        ],
        "table3_state_conditional_analysis": mechanism,
    }
    analysis = {
        "schema_version": "skycausal.phase7-paper-analysis.v2",
        "experiment_fingerprint": protocol["experiment_fingerprint"],
        "statistical_unit": "paired_episode",
        "aggregate": "arithmetic_mean",
        "primary_comparison_metric": "penalized_closed_loop_cost",
        "terminal_reporting": (
            "completion_rate_and_terminal_only_makespan"
        ),
        "integrity": integrity,
        "verdicts": verdicts,
        "answers_to_15_questions": answers,
        "records_semantic_hash": records["semantic_hash"],
    }
    analysis["analysis_hash"] = canonical_hash(
        semantic_value(analysis)
    )
    outputs = {
        "main_results.json": {
            "aggregate": main,
            "paired": {
                key: value
                for key, value in paired.items()
                if any(
                    policy_id in key for policy_id in MAIN_POLICY_IDS
                )
            },
        },
        "fixed_baselines.json": {
            "best_fixed": aggregates["best_fixed"],
            "context_best_fixed": aggregates["context_best_fixed"],
            "never_current": aggregates["never_current"],
        },
        "depth_ablation.json": {"aggregate": depth},
        "backend_ablation.json": {"aggregate": backend},
        "frequency_frontier.json": frequency,
        "no_failure_analysis.json": {
            **no_failure,
            "proposed_vs_never": no_failure_pair,
        },
        "continuity_ablation.json": {
            **continuity,
            "runtime_aware_vs_stateless": continuity_pair,
        },
        "scaling_analysis.json": scaling,
        "latency_profile.json": latency,
        "mechanism_summary.json": mechanism,
        "explanation_cases.json": explanations,
        "paired_statistics.json": paired,
        "paper_tables.json": tables,
        "phase7_analysis.json": analysis,
    }
    for name, payload in outputs.items():
        wrapped = {
            "experiment_fingerprint": protocol[
                "experiment_fingerprint"
            ],
            **deepcopy(payload),
        }
        wrapped["semantic_hash"] = canonical_hash(
            semantic_value(wrapped)
        )
        atomic_json(output / name, wrapped)
    return analysis
