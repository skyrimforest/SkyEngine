"""Artifact-only preliminary diagnosis for Phase 7.5."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Mapping, Sequence

from experiment.skycausal.phase7.integrity import atomic_json
from experiment.skycausal.solver_recipe import canonical_hash


SCHEMA_VERSION = "skycausal.phase75-preliminary-diagnosis.v1"
DEPTH1_POLICY_ID = "periodic30_depth1_mcts_b8"
CONTEXT_POLICY_ID = "context_best_fixed"
PORTFOLIO_EXCLUSIONS = {
    "periodic30_random_b8",
    "periodic30_stateless_mcts_b8",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _nearest_rank(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise ValueError("cannot summarize an empty sequence")
    ordered = sorted(float(value) for value in values)
    index = min(
        len(ordered) - 1,
        max(0, math.ceil(float(fraction) * len(ordered)) - 1),
    )
    return ordered[index]


def _terminal_costs(tree: Mapping[str, Any]) -> dict[str, float]:
    costs = {}
    for node in tree["nodes"]:
        action_id = node.get("incoming_action_id")
        evaluations = node.get("terminal_evaluations") or ()
        if action_id is None or not evaluations:
            continue
        if len(evaluations) != 1:
            raise ValueError(
                f"Depth-1 node {node['node_id']} has "
                f"{len(evaluations)} terminal evaluations"
            )
        costs[str(action_id)] = float(
            evaluations[0]["terminal_cost"]
        )
    return costs


def _opportunity_diagnosis(root: Path) -> dict[str, Any]:
    calls = sorted(
        root.glob(
            "episodes/*/"
            f"{DEPTH1_POLICY_ID}/search_calls/*.json"
        )
    )
    if not calls:
        raise FileNotFoundError("no frozen Depth-1 search calls found")

    rows = []
    category_counts = Counter()
    selected_regrets = []
    episode_deltas: dict[str, list[float]] = defaultdict(list)
    action_evaluations = 0
    runtime_ms = 0.0

    for path in calls:
        payload = _load_json(path)
        result = payload["result"]
        diagnostics = result["diagnostics"]
        if not diagnostics["exact_converged"]:
            raise ValueError(f"Depth-1 call did not converge: {path}")
        costs = _terminal_costs(payload["tree"])
        if len(costs) != 4 or "KEEP" not in costs:
            raise ValueError(
                f"expected KEEP plus three SWITCH actions: {path}"
            )

        best = min(costs.values())
        keep = costs["KEEP"]
        delta = keep - best
        relative_delta = delta / keep if keep else 0.0
        winners = tuple(
            sorted(
                action_id
                for action_id, cost in costs.items()
                if cost == best
            )
        )
        if winners == ("KEEP",):
            category = "keep_unique"
        elif "KEEP" in winners:
            category = "tie_includes_keep"
        else:
            category = "switch_opportunity"
        category_counts[category] += 1

        selected = str(result["selected_action"]["action_id"])
        selected_regret = costs[selected] - best
        selected_regrets.append(selected_regret)
        episode_id = path.parents[2].name
        episode_deltas[episode_id].append(delta)
        action_evaluations += len(costs)
        runtime_ms += float(result["runtime_ms"])
        rows.append(
            {
                "episode_id": episode_id,
                "physical_step": int(payload["step"]),
                "root_state_hash": payload["root_state_hash"],
                "keep_cost": keep,
                "best_cost": best,
                "delta": delta,
                "relative_delta": relative_delta,
                "winner_action_ids": list(winners),
                "selected_action_id": selected,
                "selected_regret": selected_regret,
            }
        )

    deltas = [row["delta"] for row in rows]
    relative = [row["relative_delta"] for row in rows]
    positive = sorted(
        (value for value in deltas if value > 0.0),
        reverse=True,
    )
    positive_total = sum(positive)

    def threshold_count(
        values: Iterable[float],
        threshold: float,
    ) -> dict[str, Any]:
        materialized = tuple(values)
        count = sum(value >= threshold for value in materialized)
        return {
            "threshold": threshold,
            "count": count,
            "rate": count / len(materialized),
        }

    concentration = {}
    for fraction in (0.10, 0.20, 0.25, 0.50):
        count = max(1, math.ceil(len(positive) * fraction))
        concentration[str(fraction)] = {
            "positive_state_count": count,
            "gain_share": (
                sum(positive[:count]) / positive_total
                if positive_total
                else 0.0
            ),
        }
    all_state_concentration = {}
    ordered_all = sorted(deltas, reverse=True)
    for fraction in (0.10, 0.20, 0.30, 0.50):
        count = max(1, math.ceil(len(ordered_all) * fraction))
        all_state_concentration[str(fraction)] = {
            "state_count": count,
            "gain_share": (
                sum(ordered_all[:count]) / positive_total
                if positive_total
                else 0.0
            ),
        }

    return {
        "anchor_policy_id": DEPTH1_POLICY_ID,
        "state_distribution": "policy_induced_search_roots",
        "clairvoyance": "same_realized_tape_suffix",
        "search_call_count": len(rows),
        "episode_count": len(episode_deltas),
        "action_evaluation_count": action_evaluations,
        "exact_converged_count": len(rows),
        "accumulated_search_runtime_hours": runtime_ms / 3_600_000.0,
        "delta_summary": {
            "mean": mean(deltas),
            "median": median(deltas),
            "p75": _nearest_rank(deltas, 0.75),
            "p90": _nearest_rank(deltas, 0.90),
            "p95": _nearest_rank(deltas, 0.95),
            "max": max(deltas),
            "positive_total": positive_total,
        },
        "absolute_thresholds": [
            threshold_count(deltas, threshold)
            for threshold in (1.0, 3.0, 5.0, 10.0)
        ],
        "relative_thresholds": [
            threshold_count(relative, threshold)
            for threshold in (0.01, 0.03, 0.05, 0.10)
        ],
        "action_structure": dict(sorted(category_counts.items())),
        "selected_search_regret": {
            "mean": mean(selected_regrets),
            "max": max(selected_regrets),
            "nonzero_count": sum(
                value > 0.0 for value in selected_regrets
            ),
        },
        "episodes_with_positive_delta": sum(
            any(value > 0.0 for value in values)
            for values in episode_deltas.values()
        ),
        "opportunity_concentration": {
            "among_positive_states": concentration,
            "among_all_states": all_state_concentration,
        },
        "rows": rows,
        "top_opportunities": sorted(
            rows,
            key=lambda row: (
                row["delta"],
                row["episode_id"],
                row["physical_step"],
            ),
            reverse=True,
        )[:20],
        "row_digest": canonical_hash(rows),
    }


def _existing_control_accounting(
    root: Path,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    records = {
        (str(row["episode_id"]), str(row["policy"]["policy_id"])): row
        for row in rows
    }
    policy_ids = (
        "one_shot_mcts_b8",
        "periodic30_depth1_mcts_b8",
        "periodic30_mcts_b8",
    )
    output = {}
    for policy_id in policy_ids:
        episode_rows = []
        for path in sorted(
            root.glob(f"episodes/*/{policy_id}/decision_log.json")
        ):
            episode_id = path.parents[1].name
            decision_rows = _load_json(path)["rows"]
            switch_steps = []
            recipe_sequence = []
            reversal_count = 0
            for row in decision_rows:
                action = row["selected_first_action"]
                if action["action_type"] != "SWITCH":
                    continue
                target = action["target_recipe"]["recipe_id"]
                if (
                    len(recipe_sequence) >= 2
                    and target == recipe_sequence[-2]
                ):
                    reversal_count += 1
                recipe_sequence.append(target)
                switch_steps.append(int(row["physical_step"]))
            record = records[(episode_id, policy_id)]
            final_step = int(record["final_step"])
            dwell_times = [
                right - left
                for left, right in zip(
                    switch_steps,
                    [*switch_steps[1:], final_step],
                )
            ]
            episode_rows.append(
                {
                    "episode_id": episode_id,
                    "first_intervention_step": (
                        switch_steps[0] if switch_steps else None
                    ),
                    "search_count": int(
                        record["optimization_search_count"]
                    ),
                    "switch_count": int(record["switch_count"]),
                    "switch_steps": switch_steps,
                    "recipe_sequence": recipe_sequence,
                    "dwell_times_after_switch": dwell_times,
                    "action_reversal_count": reversal_count,
                    "terminal_status": record["terminal_status"],
                    "evaluation_makespan": float(
                        record["evaluation_makespan"]
                    ),
                }
            )
        dwell = [
            value
            for row in episode_rows
            for value in row["dwell_times_after_switch"]
        ]
        first_steps = [
            row["first_intervention_step"]
            for row in episode_rows
            if row["first_intervention_step"] is not None
        ]
        output[policy_id] = {
            "episode_count": len(episode_rows),
            "episodes_with_switch": len(first_steps),
            "mean_first_intervention_step": (
                mean(first_steps) if first_steps else None
            ),
            "mean_search_count": mean(
                row["search_count"] for row in episode_rows
            ),
            "mean_switch_count": mean(
                row["switch_count"] for row in episode_rows
            ),
            "mean_dwell_after_switch": (
                mean(dwell) if dwell else None
            ),
            "total_action_reversals": sum(
                row["action_reversal_count"] for row in episode_rows
            ),
            "episode_rows": episode_rows,
            "row_digest": canonical_hash(episode_rows),
        }
    return output


def _records(root: Path) -> list[dict[str, Any]]:
    path = root / "phase7_closed_loop_records.json"
    payload = _load_json(path)
    rows = payload["rows"] if isinstance(payload, dict) else payload
    return [dict(row) for row in rows]


def _policy_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["policy"]["policy_id"])].append(row)
    result = {}
    for policy_id, policy_rows in sorted(grouped.items()):
        result[policy_id] = {
            "episode_count": len(policy_rows),
            "mean_closed_loop_cost": mean(
                float(row["evaluation_makespan"])
                for row in policy_rows
            ),
            "completion_rate": (
                sum(
                    row["terminal_status"] == "TERMINAL"
                    for row in policy_rows
                )
                / len(policy_rows)
            ),
            "mean_switch_count": mean(
                float(row["switch_count"]) for row in policy_rows
            ),
            "mean_simulated_steps": mean(
                float(row["simulated_steps"]) for row in policy_rows
            ),
        }
    return result


def _portfolio_bound(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_episode: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_episode[str(row["episode_id"])].append(row)

    best_costs = []
    context_costs = []
    gains = []
    relative_gains = []
    winner_counts = Counter()
    episode_rows = []
    candidate_policy_ids = sorted(
        {
            str(row["policy"]["policy_id"])
            for row in rows
            if str(row["policy"]["policy_id"])
            not in PORTFOLIO_EXCLUSIONS
        }
    )

    for episode_id, episode in sorted(by_episode.items()):
        candidates = [
            row
            for row in episode
            if str(row["policy"]["policy_id"])
            in candidate_policy_ids
        ]
        best = min(
            float(row["evaluation_makespan"])
            for row in candidates
        )
        context = next(
            float(row["evaluation_makespan"])
            for row in episode
            if row["policy"]["policy_id"] == CONTEXT_POLICY_ID
        )
        winners = sorted(
            str(row["policy"]["policy_id"])
            for row in candidates
            if float(row["evaluation_makespan"]) == best
        )
        winner_counts.update(winners)
        gain = context - best
        best_costs.append(best)
        context_costs.append(context)
        gains.append(gain)
        relative_gains.append(gain / context if context else 0.0)
        episode_rows.append(
            {
                "episode_id": episode_id,
                "context_best_cost": context,
                "hindsight_best_cost": best,
                "gain": gain,
                "relative_gain": relative_gains[-1],
                "winner_policy_ids": winners,
            }
        )

    return {
        "kind": "clairvoyant_hindsight_policy_portfolio",
        "candidate_policy_ids": candidate_policy_ids,
        "excluded_policy_ids": sorted(PORTFOLIO_EXCLUSIONS),
        "episode_count": len(episode_rows),
        "mean_hindsight_best_cost": mean(best_costs),
        "mean_context_best_cost": mean(context_costs),
        "mean_gain": mean(gains),
        "median_gain": median(gains),
        "mean_relative_gain": mean(relative_gains),
        "positive_gain_count": sum(gain > 0.0 for gain in gains),
        "winner_counts_with_ties": dict(sorted(winner_counts.items())),
        "episode_rows": episode_rows,
        "row_digest": canonical_hash(episode_rows),
    }


def analyze(root: Path) -> dict[str, Any]:
    run_report_path = root / "phase7_run_report.json"
    analysis_path = root / "phase7_analysis.json"
    records_path = root / "phase7_closed_loop_records.json"
    run_report = _load_json(run_report_path)
    phase7_analysis = _load_json(analysis_path)
    rows = _records(root)

    opportunity = _opportunity_diagnosis(root)
    policy_summary = _policy_summary(rows)
    hindsight = _portfolio_bound(rows)
    switch_accounting = _existing_control_accounting(root, rows)
    below_three = 1.0 - next(
        item["rate"]
        for item in opportunity["relative_thresholds"]
        if item["threshold"] == 0.03
    )
    top_thirty_share = opportunity["opportunity_concentration"][
        "among_all_states"
    ]["0.3"]["gain_share"]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "source_phase": "phase7_disclosed_mechanism_data",
        "source_result_directory": str(root),
        "experiment_fingerprint": run_report[
            "experiment_fingerprint"
        ],
        "source_records_semantic_hash": run_report[
            "records_semantic_hash"
        ],
        "source_analysis_hash": phase7_analysis["analysis_hash"],
        "source_file_sha256": {
            "phase7_run_report.json": _sha256(run_report_path),
            "phase7_analysis.json": _sha256(analysis_path),
            "phase7_closed_loop_records.json": _sha256(records_path),
        },
        "opportunity": opportunity,
        "opportunity_concentration": opportunity[
            "opportunity_concentration"
        ],
        "search_regret": opportunity["selected_search_regret"],
        "policy_summary": policy_summary,
        "hindsight_portfolio": hindsight,
        "hindsight_policy_portfolio": hindsight,
        "switch_accounting": switch_accounting,
        "preliminary_route": {
            "sparse_opportunity_signal": (
                below_three >= 0.70 and top_thirty_share >= 0.70
            ),
            "relative_delta_below_3pct_rate": below_three,
            "top_30pct_all_state_gain_share": top_thirty_share,
            "route_a": "unresolved",
            "route_b": "unsupported_for_depth1",
            "route_c": "plausible_not_confirmed",
            "route_d": "plausible_not_confirmed",
        },
        "interpretation_boundary": {
            "formal_inference": False,
            "new_simulation": False,
            "state_anchor": (
                "existing Depth-1 policy-induced search roots"
            ),
            "oracle_kind": "state-local fixed-continuation",
            "allowed_use": (
                "mechanism discovery and pilot design only"
            ),
            "phase8_test_evidence": False,
        },
    }
    payload["semantic_hash"] = canonical_hash(payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "experiment/skycausal/results/"
            "phase7_paper_grade_v2_20260815"
        ),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.input.resolve()
    output = (
        args.output.resolve()
        if args.output is not None
        else root / "phase75_preliminary_diagnosis.json"
    )
    payload = analyze(root)
    atomic_json(output, payload)
    print(
        json.dumps(
            {
                "output": str(output),
                "semantic_hash": payload["semantic_hash"],
                "search_call_count": payload["opportunity"][
                    "search_call_count"
                ],
                "positive_delta_count": next(
                    item["count"]
                    for item in payload["opportunity"][
                        "absolute_thresholds"
                    ]
                    if item["threshold"] == 1.0
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
