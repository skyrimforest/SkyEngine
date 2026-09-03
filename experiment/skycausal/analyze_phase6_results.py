"""Independent integrity and gate analysis for Phase 6."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import pickle
import random
from statistics import mean, median, pstdev
from typing import Any

from experiment.skycausal.budgeted_search.search_tree_artifact import (
    SearchTreeArtifact,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_recipe import canonical_hash


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = (
    REPO_ROOT
    / "experiment/skycausal/results/phase6_end_to_end_20260814"
)
EXPECTED_EPISODES = 24
EXPECTED_POLICIES = 14
EXPECTED_ROWS = EXPECTED_EPISODES * EXPECTED_POLICIES


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _semantic(value):
    if isinstance(value, dict):
        return {
            key: _semantic(item)
            for key, item in value.items()
            if (
                key not in {"runtime_ms", "wall_clock_ms"}
                and not str(key).endswith("_runtime_ms")
                and not str(key).endswith("_latency_ms")
                and key != "decision_latencies_ms"
            )
        }
    if isinstance(value, list):
        return [_semantic(item) for item in value]
    return value


def _restore_state_artifact(path):
    artifact = pickle.loads(path.read_bytes())
    diagnostic = {
        "runtime_raw_artifact_hash_roundtrip": True,
        "environment_raw_artifact_hash_roundtrip": True,
    }
    relaxed = dict(artifact)
    while True:
        try:
            return SearchNodeState.from_artifact(relaxed), diagnostic
        except ValueError as exc:
            if (
                str(exc) == "runtime snapshot artifact hash mismatch"
                and "runtime_artifact_hash" in relaxed
            ):
                expected = relaxed.pop("runtime_artifact_hash")
                observed = hashlib.sha256(
                    pickle.dumps(
                        relaxed["runtime_snapshot"],
                        protocol=4,
                    )
                ).hexdigest()
                diagnostic.update(
                    {
                        "runtime_raw_artifact_hash_roundtrip": False,
                        "expected_runtime_raw_artifact_hash": expected,
                        "observed_runtime_raw_artifact_hash": observed,
                    }
                )
                continue
            if (
                str(exc) == "environment snapshot artifact hash mismatch"
                and "env_artifact_hash" in relaxed
            ):
                expected = relaxed.pop("env_artifact_hash")
                observed = hashlib.sha256(
                    pickle.dumps(
                        relaxed["env_snapshot"],
                        protocol=4,
                    )
                ).hexdigest()
                diagnostic.update(
                    {
                        "environment_raw_artifact_hash_roundtrip": False,
                        "expected_environment_raw_artifact_hash": expected,
                        "observed_environment_raw_artifact_hash": observed,
                    }
                )
                continue
            raise


def _atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _bootstrap(values, seed=42, samples=5000):
    values = [float(item) for item in values]
    if len(values) == 1:
        return [values[0], values[0]]
    rng = random.Random(int(seed))
    estimates = sorted(
        mean(rng.choice(values) for _ in values)
        for _ in range(samples)
    )
    return [
        estimates[int(0.025 * (samples - 1))],
        estimates[int(0.975 * (samples - 1))],
    ]


def _summary(rows):
    values = [float(row["evaluation_makespan"]) for row in rows]
    latencies = [
        float(value)
        for row in rows
        for value in row["decision_latencies_ms"]
    ]
    return {
        "episode_count": len(rows),
        "terminal_count": sum(
            row["terminal_makespan"] is not None for row in rows
        ),
        "failure_count": sum(
            row["terminal_makespan"] is None for row in rows
        ),
        "mean_makespan": mean(values),
        "median_makespan": median(values),
        "std_makespan": pstdev(values) if len(values) > 1 else 0.0,
        "bootstrap_95_ci_mean": _bootstrap(values),
        "mean_search_calls": mean(
            float(row["optimization_search_count"]) for row in rows
        ),
        "mean_rollouts": mean(float(row["rollout_count"]) for row in rows),
        "mean_transitions": mean(
            float(row["transition_count"]) for row in rows
        ),
        "mean_simulated_steps": mean(
            float(row["simulated_steps"]) for row in rows
        ),
        "mean_solver_calls": mean(
            float(row["solver_calls"]) for row in rows
        ),
        "mean_switches": mean(float(row["switch_count"]) for row in rows),
        "p95_latency_ms": (
            sorted(latencies)[
                int(math.ceil(0.95 * len(latencies))) - 1
            ]
            if latencies
            else None
        ),
    }


def _aggregate(rows):
    result = {}
    for policy in sorted({row["policy"]["policy_id"] for row in rows}):
        policy_rows = [
            row for row in rows if row["policy"]["policy_id"] == policy
        ]
        result[policy] = {
            "all": _summary(policy_rows),
            "no_failure": _summary(
                [
                    row
                    for row in policy_rows
                    if row["failure_class"] == "no_failure"
                ]
            ),
            "failure_recovery": _summary(
                [
                    row
                    for row in policy_rows
                    if row["failure_class"] == "failure_recovery"
                ]
            ),
        }
    return result


def _paired(rows, left, right):
    by_policy = defaultdict(dict)
    for row in rows:
        by_policy[row["policy"]["policy_id"]][row["episode_id"]] = row
    _require(
        set(by_policy[left]) == set(by_policy[right]),
        f"unpaired policies: {left}, {right}",
    )
    differences = [
        float(by_policy[left][episode]["evaluation_makespan"])
        - float(by_policy[right][episode]["evaluation_makespan"])
        for episode in sorted(by_policy[left])
    ]
    return {
        "left": left,
        "right": right,
        "n": len(differences),
        "mean_difference": mean(differences),
        "median_difference": median(differences),
        "std_difference": (
            pstdev(differences) if len(differences) > 1 else 0.0
        ),
        "bootstrap_95_ci_mean": _bootstrap(
            differences,
            seed=42 + len(left) + len(right),
        ),
        "left_better": sum(value < 0 for value in differences),
        "tie": sum(value == 0 for value in differences),
        "left_worse": sum(value > 0 for value in differences),
        "differences": differences,
    }


def _pareto(aggregate):
    points = {
        policy: (
            groups["all"]["mean_makespan"],
            groups["all"]["mean_simulated_steps"],
        )
        for policy, groups in aggregate.items()
    }
    dominated = {}
    efficient = []
    for policy, (makespan, compute) in points.items():
        dominators = [
            other
            for other, (other_makespan, other_compute) in points.items()
            if other != policy
            and other_makespan <= makespan
            and other_compute <= compute
            and (
                other_makespan < makespan
                or other_compute < compute
            )
        ]
        if dominators:
            dominated[policy] = sorted(dominators)
        else:
            efficient.append(policy)
    return {
        "points": {
            policy: {
                "mean_makespan": point[0],
                "mean_simulated_steps": point[1],
            }
            for policy, point in sorted(points.items())
        },
        "efficient": sorted(efficient),
        "dominated": dominated,
    }


def _validate_search_call(path, *, budget):
    payload = _load(path)
    tree = SearchTreeArtifact.from_dict(payload["tree"])
    result = payload["result"]
    _require(
        tree.digest == result["search_tree_digest"],
        f"tree/result digest mismatch: {path}",
    )
    _require(
        len(tree.evaluated_path_ids) == int(result["rollout_count"]),
        f"tree rollout mismatch: {path}",
    )
    _require(
        result["selected_path_id"] in tree.evaluated_path_ids,
        f"selected unevaluated path: {path}",
    )
    if budget is not None:
        _require(
            int(result["rollout_count"]) <= int(budget),
            f"rollout budget exceeded: {path}",
        )
    _require(
        result["diagnostics"]["live_transition_backend"] is True,
        f"non-live backend: {path}",
    )
    _require(
        result["diagnostics"]["frozen_outcomes_used"] is False,
        f"frozen outcome used online: {path}",
    )
    _require(
        result["diagnostics"]["root_unchanged"] is True,
        f"search mutated root: {path}",
    )
    terminals = [
        row
        for node in tree.nodes
        for row in node.terminal_evaluations
    ]
    minimum = min(float(row["terminal_cost"]) for row in terminals)
    first_by_path = {}
    for node in tree.nodes:
        if node.depth != 2:
            continue
        parent = next(
            item for item in tree.nodes if item.node_id == node.parent_id
        )
        for terminal in node.terminal_evaluations:
            first_by_path[str(terminal["path_id"])] = (
                parent.incoming_action_id,
                float(terminal["terminal_cost"]),
            )
    optimal_first = sorted(
        {
            first
            for first, cost in first_by_path.values()
            if math.isclose(cost, minimum, abs_tol=1e-9)
        }
    )
    if result["diagnostics"]["exact_converged"]:
        _require(
            math.isclose(
                float(result["selected_terminal_cost"]),
                minimum,
                abs_tol=1e-9,
            ),
            f"full expansion did not select global winner: {path}",
        )
    return {
        "root_state_hash": str(payload["root_state_hash"]),
        "selected_action_id": str(
            result["selected_action"]["action_id"]
        ),
        "selected_terminal_cost": float(
            result["selected_terminal_cost"]
        ),
        "minimum_cost": minimum,
        "optimal_first_action_ids": optimal_first,
        "exact_converged": bool(
            result["diagnostics"]["exact_converged"]
        ),
        "tree_digest": tree.digest,
    }


def _validate_episode(path, protocol_fingerprint):
    payload = _load(path)
    _require(
        payload["experiment_fingerprint"] == protocol_fingerprint,
        f"episode fingerprint mismatch: {path}",
    )
    run_dir = path.parent
    for name, expected in payload["artifacts"].items():
        _require(
            _sha256(run_dir / name) == expected,
            f"episode artifact SHA mismatch: {run_dir / name}",
        )
    decision_payload = _load(run_dir / "decision_log.json")
    trajectory_payload = _load(run_dir / "trajectory_metrics.json")
    decisions = decision_payload["rows"]
    result = payload["result"]
    _require(
        len(decisions)
        == len(list((run_dir / "decision_roots").glob("*.pkl"))),
        f"decision snapshot count mismatch: {path}",
    )
    safety_count = 0
    search_count = 0
    snapshot_diagnostics = []
    for row in decisions:
        snapshot_path = run_dir / row["root_snapshot_path"]
        _require(
            _sha256(snapshot_path) == row["root_snapshot_sha256"],
            f"decision snapshot SHA mismatch: {snapshot_path}",
        )
        state, snapshot_diagnostic = _restore_state_artifact(
            snapshot_path
        )
        snapshot_diagnostics.append(
            {
                "kind": "decision_root",
                "path": str(snapshot_path),
                **snapshot_diagnostic,
            }
        )
        _require(
            state.search_state_hash == row["state_hash"],
            f"decision snapshot state mismatch: {snapshot_path}",
        )
        safety = bool(row["safety_decision"]["intervene"])
        invoked = bool(
            (row["optimization_invocation_decision"] or {}).get("invoke")
        )
        _require(
            not (safety and invoked),
            f"safety and optimization both executed: {path}",
        )
        safety_count += safety
        search_count += invoked
        commit = row["commit_result"]
        _require(
            commit["committed_action_id"]
            == row["selected_first_action"]["action_id"],
            f"commit differs from selected first action: {path}",
        )
        if row["search_selected_path"] is not None:
            _require(
                row["search_selected_path"].split(" -> ")[0]
                == commit["committed_action_id"],
                f"controller committed beyond first action: {path}",
            )
    _require(
        safety_count == int(result["safety_intervention_count"]),
        f"safety accounting mismatch: {path}",
    )
    _require(
        search_count == int(result["optimization_search_count"]),
        f"search-call accounting mismatch: {path}",
    )

    search_details = []
    for reference in payload["search_calls"]:
        call_path = run_dir / reference["path"]
        _require(
            _sha256(call_path) == reference["sha256"],
            f"search call SHA mismatch: {call_path}",
        )
        call = _load(call_path)
        snapshot_path = run_dir / call["root_snapshot_path"]
        _require(
            _sha256(snapshot_path) == call["root_snapshot_sha256"],
            f"search root SHA mismatch: {snapshot_path}",
        )
        state, snapshot_diagnostic = _restore_state_artifact(
            snapshot_path
        )
        snapshot_diagnostics.append(
            {
                "kind": "search_root",
                "path": str(snapshot_path),
                **snapshot_diagnostic,
            }
        )
        _require(
            state.search_state_hash == call["root_state_hash"],
            f"search root state mismatch: {snapshot_path}",
        )
        detail = _validate_search_call(
            call_path,
            budget=result["policy"]["rollout_budget"],
        )
        detail["step"] = int(call["step"])
        search_details.append(detail)
    _require(
        len(search_details) == int(result["optimization_search_count"]),
        f"search artifact count mismatch: {path}",
    )

    deterministic = {
        key: value
        for key, value in result.items()
        if key
        not in {
            "result_digest",
            "monitor_runtime_ms",
            "trigger_runtime_ms",
            "search_runtime_ms",
            "execution_solver_runtime_ms",
            "execution_runtime_ms",
            "decision_latencies_ms",
        }
    }
    controller_decisions = [
        {
            key: value
            for key, value in row.items()
            if key
            not in {
                "root_snapshot_path",
                "root_snapshot_sha256",
            }
        }
        for row in decisions
    ]
    deterministic["decision_log"] = _semantic(controller_decisions)
    deterministic["trajectory"] = trajectory_payload["rows"]
    _require(
        canonical_hash(deterministic) == result["result_digest"],
        f"episode result digest mismatch: {path}",
    )
    _require(result["root_unchanged"], f"episode root mutated: {path}")
    return result, decisions, search_details, snapshot_diagnostics


def _shadow_audit(all_details, decision_rows):
    exhaustive = {}
    for details in all_details.values():
        for detail in details:
            if detail["exact_converged"]:
                exhaustive.setdefault(
                    detail["root_state_hash"],
                    detail,
                )
    misses = wasted = opportunities = covered = 0
    rows = []
    for key, decisions in decision_rows.items():
        episode, policy = key
        if policy != "rule_trigger_mcts_b8":
            continue
        searched_by_step = {
            detail["step"]: detail
            for detail in all_details[key]
        }
        for decision in decisions:
            root_hash = decision["state_hash"]
            oracle = exhaustive.get(root_hash)
            if oracle is None:
                continue
            covered += 1
            invoked = bool(
                (
                    decision["optimization_invocation_decision"]
                    or {}
                ).get("invoke")
            )
            keep_costs = []
            # Exact tree details only retain optimum; reload is unnecessary
            # for invocation diagnostics that classify non-KEEP optima.
            optimal_keep = "KEEP" in oracle["optimal_first_action_ids"]
            opportunity = not optimal_keep
            opportunities += opportunity
            misses += opportunity and not invoked
            wasted += invoked and not opportunity
            rows.append(
                {
                    "episode_id": episode,
                    "step": decision["physical_step"],
                    "root_state_hash": root_hash,
                    "invoked": invoked,
                    "optimal_first_action_ids": oracle[
                        "optimal_first_action_ids"
                    ],
                    "missed_opportunity": opportunity and not invoked,
                    "wasted_search": invoked and not opportunity,
                }
            )
    return {
        "covered_decision_states": covered,
        "opportunity_states": opportunities,
        "missed_searches": misses,
        "wasted_searches": wasted,
        "rows": rows,
    }


def _gates(rows, aggregate):
    study_a = {}
    retained = []
    for budget in (4, 8, 16):
        mcts_id = f"periodic20_mcts_b{budget}"
        uniform_id = f"periodic20_uniform_b{budget}"
        paired = _paired(rows, mcts_id, uniform_id)
        mcts = aggregate[mcts_id]["all"]
        uniform = aggregate[uniform_id]["all"]
        ratio = mcts["mean_rollouts"] / uniform["mean_rollouts"]
        compute_matched = 0.9 <= ratio <= 1.1
        keep = (
            budget in {8, 16}
            and paired["mean_difference"] <= 0
            and compute_matched
            and mcts["failure_count"] == 0
        )
        if keep:
            retained.append(budget)
        study_a[str(budget)] = {
            "paired": paired,
            "rollout_ratio_mcts_over_uniform": ratio,
            "compute_approximately_matched": compute_matched,
            "retain": keep,
        }

    pareto = _pareto(aggregate)
    trigger = aggregate["rule_trigger_mcts_b8"]["all"]
    periodic_ids = [
        "periodic10_mcts_b8",
        "periodic20_mcts_b8",
        "periodic30_mcts_b8",
        "periodic40_mcts_b8",
    ]
    trigger_dominated = [
        policy
        for policy in periodic_ids
        if aggregate[policy]["all"]["mean_makespan"]
        <= trigger["mean_makespan"]
        and aggregate[policy]["all"]["mean_simulated_steps"]
        <= trigger["mean_simulated_steps"]
        and (
            aggregate[policy]["all"]["mean_makespan"]
            < trigger["mean_makespan"]
            or aggregate[policy]["all"]["mean_simulated_steps"]
            < trigger["mean_simulated_steps"]
        )
    ]
    never = aggregate["never"]["all"]
    always = aggregate["always_mcts_b16"]["all"]
    practical = [
        "periodic10_mcts_b8",
        "periodic20_mcts_b8",
        "periodic30_mcts_b8",
        "periodic40_mcts_b8",
        "rule_trigger_mcts_b8",
        "rule_trigger_mcts_b16",
    ]
    qualifying = [
        policy
        for policy in practical
        if aggregate[policy]["all"]["mean_makespan"]
        < never["mean_makespan"]
        and aggregate[policy]["all"]["mean_simulated_steps"]
        < always["mean_simulated_steps"]
        and aggregate[policy]["all"]["failure_count"] == 0
        and policy in pareto["efficient"]
    ]
    return {
        "study_a": study_a,
        "gate1_mcts": {
            "verdict": "RETAIN" if retained else "DO_NOT_RETAIN",
            "retained_budgets": retained,
            "transfer_interpretation": (
                "makespan_tie_with_matched_or_lower_compute"
                if retained
                else "no_closed_loop_transfer"
            ),
        },
        "gate2_rule_trigger": {
            "verdict": (
                "RETAIN" if not trigger_dominated else "BASELINE_ONLY"
            ),
            "dominated_by": trigger_dominated,
        },
        "gate3_end_to_end": {
            "verdict": "GO" if qualifying else "NO-GO",
            "qualifying_practical_policies": qualifying,
        },
        "pareto": pareto,
    }


def _decision_congestion(decision):
    features = decision["features"]
    return sum(
        float(value)
        for value in (
            features["transport"]["agv_wait_ratio"],
            features["production"]["machine_starvation_ratio"],
            features["traffic"]["edge_hhi"],
        )
    )


def _case_studies(results, rows, details, decisions):
    by_key = {
        (row["episode_id"], row["policy"]["policy_id"]): row
        for row in rows
    }
    practical = (
        "periodic10_mcts_b8",
        "periodic20_mcts_b8",
        "periodic30_mcts_b8",
        "periodic40_mcts_b8",
        "rule_trigger_mcts_b8",
    )
    congestion_candidates = []
    for (episode_id, policy_id), row in by_key.items():
        if (
            policy_id not in practical
            or row["failure_class"] != "no_failure"
            or int(row["optimization_search_count"]) == 0
            or int(row["switch_count"]) == 0
        ):
            continue
        never = by_key[(episode_id, "never")]
        gain = (
            float(never["evaluation_makespan"])
            - float(row["evaluation_makespan"])
        )
        if gain <= 0:
            continue
        decision_rows = decisions[(episode_id, policy_id)]
        congestion_candidates.append(
            (
                gain,
                max(
                    (_decision_congestion(item) for item in decision_rows),
                    default=0.0,
                ),
                episode_id,
                policy_id,
            )
        )
    congestion_candidates.sort(reverse=True)
    non_failure = None
    if congestion_candidates:
        gain, congestion, episode_id, policy_id = (
            congestion_candidates[0]
        )
        policy_row = by_key[(episode_id, policy_id)]
        decision_rows = decisions[(episode_id, policy_id)]
        non_failure = {
            "episode_id": episode_id,
            "policy_id": policy_id,
            "never_evaluation_makespan": by_key[
                (episode_id, "never")
            ]["evaluation_makespan"],
            "policy_evaluation_makespan": policy_row[
                "evaluation_makespan"
            ],
            "makespan_gain_over_never": gain,
            "maximum_congestion_index": congestion,
            "search_steps": [
                item["physical_step"]
                for item in decision_rows
                if bool(
                    (
                        item["optimization_invocation_decision"]
                        or {}
                    ).get("invoke")
                )
            ],
            "switch_steps": [
                item["physical_step"]
                for item in decision_rows
                if item["selected_first_action"]["action_type"] == "SWITCH"
            ],
            "failure_free": True,
        }

    exhaustive = {}
    for call_rows in details.values():
        for call in call_rows:
            if call["exact_converged"]:
                exhaustive.setdefault(call["root_state_hash"], call)
    allocation_candidates = []
    episode_ids = sorted({row["episode_id"] for row in rows})
    for episode_id in episode_ids:
        mcts_calls = {
            item["root_state_hash"]: item
            for item in details[(episode_id, "periodic20_mcts_b8")]
        }
        uniform_calls = {
            item["root_state_hash"]: item
            for item in details[(episode_id, "periodic20_uniform_b8")]
        }
        for root_hash in sorted(set(mcts_calls) & set(uniform_calls)):
            oracle = exhaustive.get(root_hash)
            if oracle is None:
                continue
            mcts = mcts_calls[root_hash]
            uniform = uniform_calls[root_hash]
            mcts_action = mcts["selected_action_id"]
            uniform_action = uniform["selected_action_id"]
            if mcts_action == uniform_action:
                continue
            mcts_recovers = (
                mcts_action in oracle["optimal_first_action_ids"]
            )
            uniform_recovers = (
                uniform_action in oracle["optimal_first_action_ids"]
            )
            allocation_candidates.append(
                (
                    mcts_recovers and not uniform_recovers,
                    mcts_recovers,
                    episode_id,
                    root_hash,
                    mcts,
                    uniform,
                    oracle,
                )
            )
    allocation_candidates.sort(
        key=lambda item: (
            not item[0],
            not item[1],
            item[2],
            item[3],
        )
    )
    allocation = None
    if allocation_candidates:
        (
            strict,
            mcts_recovers,
            episode_id,
            root_hash,
            mcts,
            uniform,
            oracle,
        ) = allocation_candidates[0]
        allocation = {
            "episode_id": episode_id,
            "root_state_hash": root_hash,
            "mcts_selected_first_action_id": mcts[
                "selected_action_id"
            ],
            "uniform_selected_first_action_id": uniform[
                "selected_action_id"
            ],
            "oracle_optimal_first_action_ids": oracle[
                "optimal_first_action_ids"
            ],
            "mcts_first_action_recovered": mcts_recovers,
            "uniform_first_action_recovered": (
                uniform["selected_action_id"]
                in oracle["optimal_first_action_ids"]
            ),
            "strict_mcts_over_uniform_example": strict,
            "mcts_tree_digest": mcts["tree_digest"],
            "uniform_tree_digest": uniform["tree_digest"],
            "oracle_tree_digest": oracle["tree_digest"],
        }

    trigger_miss = None
    matched_misses = []
    for (episode_id, policy_id), decision_rows in decisions.items():
        if policy_id != "rule_trigger_mcts_b8":
            continue
        for decision in decision_rows:
            invoked = bool(
                (
                    decision["optimization_invocation_decision"]
                    or {}
                ).get("invoke")
            )
            oracle = exhaustive.get(decision["state_hash"])
            if (
                invoked
                or oracle is None
                or "KEEP" in oracle["optimal_first_action_ids"]
            ):
                continue
            matched_misses.append(
                (
                    by_key[(episode_id, policy_id)]["failure_class"]
                    != "no_failure",
                    episode_id,
                    int(decision["physical_step"]),
                    {
                        "episode_id": episode_id,
                        "physical_step": int(
                            decision["physical_step"]
                        ),
                        "root_state_hash": decision["state_hash"],
                        "source": "matched_exhaustive_state",
                        "oracle_optimal_first_action_ids": oracle[
                            "optimal_first_action_ids"
                        ],
                        "oracle_tree_digest": oracle["tree_digest"],
                        "failure_class": by_key[
                            (episode_id, policy_id)
                        ]["failure_class"],
                    },
                )
            )
    if matched_misses:
        matched_misses.sort(
            key=lambda item: (item[0], item[1], item[2])
        )
        trigger_miss = matched_misses[0][3]

    shadow_path = results / "phase6_shadow_oracle.json"
    if shadow_path.exists():
        shadow = _load(shadow_path)
        positive = [
            row
            for row in shadow["rows"]
            if row["missed_search_opportunity"]
        ]
        positive.sort(
            key=lambda row: (
                -float(row["posthoc_oracle_gain_over_keep"]),
                row["episode_id"],
                int(row["physical_step"]),
            )
        )
        if positive:
            trigger_miss = {
                **positive[0],
                "source": "representative_posthoc_exact",
            }
    return {
        "non_failure_congestion": non_failure,
        "mcts_vs_uniform_same_state": allocation,
        "rule_trigger_miss": trigger_miss,
    }


def _figures(results, aggregate, rows, decisions, case_studies):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = results / "figures"
    figure_dir.mkdir(exist_ok=True)
    selected = [
        "never",
        "periodic20_uniform_b8",
        "periodic20_mcts_b8",
        "rule_trigger_mcts_b8",
        "always_mcts_b16",
        "periodic30_mcts_b8",
    ]

    def save(name):
        path = figure_dir / name
        plt.tight_layout()
        plt.savefig(path, dpi=180)
        plt.close()

    plt.figure(figsize=(8, 5))
    for policy in selected:
        point = aggregate[policy]["all"]
        plt.scatter(
            point["mean_simulated_steps"],
            point["mean_makespan"],
            label=policy,
        )
    plt.xlabel("Counterfactual simulated physical steps")
    plt.ylabel("Mean terminal makespan")
    plt.legend(fontsize=7)
    save("makespan_vs_compute.png")

    plt.figure(figsize=(8, 5))
    for policy in selected:
        point = aggregate[policy]["all"]
        plt.scatter(
            point["mean_search_calls"],
            point["mean_makespan"],
            label=policy,
        )
    plt.xlabel("Mean optimization search calls")
    plt.ylabel("Mean terminal makespan")
    plt.legend(fontsize=7)
    save("search_calls_vs_makespan.png")

    plt.figure(figsize=(8, 5))
    for policy in (
        "periodic20_uniform_b4",
        "periodic20_mcts_b4",
        "periodic20_uniform_b8",
        "periodic20_mcts_b8",
        "periodic20_uniform_b16",
        "periodic20_mcts_b16",
    ):
        point = aggregate[policy]["all"]
        plt.scatter(
            point["mean_rollouts"],
            point["mean_makespan"],
            label=policy,
        )
    plt.xlabel("Mean rollouts per episode")
    plt.ylabel("Mean terminal makespan")
    plt.legend(fontsize=7)
    save("rollouts_vs_makespan.png")

    case = case_studies["non_failure_congestion"]
    if case is None:
        return
    case_episode = case["episode_id"]
    case_policy = case["policy_id"]
    compared = tuple(
        dict.fromkeys(
            ("never", case_policy, "rule_trigger_mcts_b8")
        )
    )
    figure, axes = plt.subplots(
        5,
        1,
        figsize=(11, 13),
        sharex=True,
    )
    colors = {
        policy: f"C{index}"
        for index, policy in enumerate(compared)
    }
    for policy in compared:
        row = next(
            item
            for item in rows
            if item["episode_id"] == case_episode
            and item["policy"]["policy_id"] == policy
        )
        trajectory = row["_trajectory"]
        axes[0].plot(
            [item["step"] for item in trajectory],
            [item["remaining_work"] for item in trajectory],
            color=colors[policy],
            label=policy,
        )
        policy_decisions = decisions[(case_episode, policy)]
        if not policy_decisions:
            continue
        steps = [item["physical_step"] for item in policy_decisions]
        axes[1].plot(
            steps,
            [
                item["features"]["transport"]["agv_wait_ratio"]
                for item in policy_decisions
            ],
            marker="o",
            color=colors[policy],
            label=policy,
        )
        axes[2].plot(
            steps,
            [
                item["features"]["production"][
                    "machine_starvation_ratio"
                ]
                for item in policy_decisions
            ],
            marker="o",
            color=colors[policy],
            label=policy,
        )
        axes[3].plot(
            steps,
            [
                item["features"]["traffic"]["edge_hhi"]
                for item in policy_decisions
            ],
            marker="o",
            color=colors[policy],
            label=policy,
        )
        for decision in policy_decisions:
            invoked = bool(
                (
                    decision["optimization_invocation_decision"]
                    or {}
                ).get("invoke")
            )
            switched = (
                decision["selected_first_action"]["action_type"]
                == "SWITCH"
            )
            if invoked:
                axes[0].axvline(
                    decision["physical_step"],
                    color=colors[policy],
                    alpha=0.18,
                    linewidth=0.8,
                    linestyle=":",
                )
            if switched:
                axes[0].axvline(
                    decision["physical_step"],
                    color=colors[policy],
                    alpha=0.5,
                    linewidth=1.2,
                    linestyle="--",
                )

    recipe_ids = sorted(
        {
            item["active_recipe"]
            for policy in compared
            for item in decisions[(case_episode, policy)]
        }
    )
    recipe_index = {
        recipe_id: index for index, recipe_id in enumerate(recipe_ids)
    }
    for policy in compared:
        policy_decisions = decisions[(case_episode, policy)]
        axes[4].step(
            [item["physical_step"] for item in policy_decisions],
            [recipe_index[item["active_recipe"]] for item in policy_decisions],
            where="post",
            color=colors[policy],
            label=policy,
        )
    axes[0].set_ylabel("Remaining work")
    axes[1].set_ylabel("AGV wait ratio")
    axes[2].set_ylabel("Machine starvation")
    axes[3].set_ylabel("Edge HHI")
    axes[4].set_ylabel("Active recipe")
    axes[4].set_yticks(range(len(recipe_ids)), recipe_ids, fontsize=7)
    axes[4].set_xlabel("Physical step")
    axes[0].legend(fontsize=7)
    axes[0].set_title(
        f"{case_episode}: dotted=search, dashed=switch"
    )
    save("closed_loop_trajectory.png")


def analyze(results=DEFAULT_RESULTS):
    results = results.resolve()
    protocol = _load(results / "phase6_protocol.json")
    signature = dict(protocol)
    fingerprint = signature.pop("experiment_fingerprint")
    _require(
        canonical_hash(signature) == fingerprint,
        "protocol fingerprint mismatch",
    )
    for relative, expected in protocol["source_hashes"].items():
        _require(
            _sha256(REPO_ROOT / relative) == expected,
            f"stale source hash: {relative}",
        )
    episode_paths = sorted(
        (results / "episodes").glob("*/*/episode.json")
    )
    main_policy_ids = {
        item["policy_id"] for item in protocol["policies"]
    }
    episode_paths = [
        path
        for path in episode_paths
        if path.parent.name in main_policy_ids
    ]
    _require(
        len(episode_paths) == EXPECTED_ROWS,
        f"expected {EXPECTED_ROWS} main episodes, got {len(episode_paths)}",
    )
    rows = []
    details = {}
    decisions = {}
    identities = defaultdict(set)
    tree_count = 0
    exact_calls = exact_recovered = 0
    snapshot_diagnostics = []
    for path in episode_paths:
        (
            row,
            decision_rows,
            search_details,
            run_snapshot_diagnostics,
        ) = _validate_episode(
            path,
            fingerprint,
        )
        snapshot_diagnostics.extend(run_snapshot_diagnostics)
        trajectory = _load(path.parent / "trajectory_metrics.json")["rows"]
        row["_trajectory"] = trajectory
        row["_decisions"] = decision_rows
        rows.append(row)
        key = (row["episode_id"], row["policy"]["policy_id"])
        details[key] = search_details
        decisions[key] = decision_rows
        identities[row["episode_id"]].add(row["initial_state_hash"])
        tree_count += len(search_details)
        for detail in search_details:
            if detail["exact_converged"]:
                exact_calls += 1
                exact_recovered += (
                    detail["selected_action_id"]
                    in detail["optimal_first_action_ids"]
                )
    _require(
        all(len(values) == 1 for values in identities.values()),
        "competing policies do not share initial state identity",
    )
    aggregate = _aggregate(rows)
    gates = _gates(rows, aggregate)
    shadow = _shadow_audit(details, decisions)
    case_studies = _case_studies(
        results,
        rows,
        details,
        decisions,
    )
    _figures(
        results,
        aggregate,
        rows,
        decisions,
        case_studies,
    )
    clean_rows = [
        {
            key: value
            for key, value in row.items()
            if key not in {"_trajectory", "_decisions"}
        }
        for row in rows
    ]
    analysis = {
        "schema_version": "skycausal.phase6-analysis.v1",
        "experiment_fingerprint": fingerprint,
        "records_semantic_hash": canonical_hash(_semantic(clean_rows)),
        "integrity": {
            "episode_count": len(identities),
            "policy_count": len(main_policy_ids),
            "row_count": len(rows),
            "search_tree_count": tree_count,
            "all_source_hashes_current": True,
            "all_episode_digests_valid": True,
            "all_snapshot_semantic_roundtrips_valid": True,
            "all_tree_roundtrips_valid": True,
            "all_live_backends": True,
            "all_roots_unchanged": True,
            "all_budgets_respected": True,
            "all_first_action_only_commits": True,
            "all_initial_states_paired": True,
            "full_expansion_call_count": exact_calls,
            "full_expansion_first_action_recovery": (
                exact_recovered / exact_calls if exact_calls else None
            ),
            "runtime_raw_artifact_hash_roundtrip_mismatch_count": sum(
                not item["runtime_raw_artifact_hash_roundtrip"]
                for item in snapshot_diagnostics
            ),
            "runtime_raw_artifact_hash_roundtrip_mismatch_paths": [
                item["path"]
                for item in snapshot_diagnostics
                if not item["runtime_raw_artifact_hash_roundtrip"]
            ],
            "environment_raw_artifact_hash_roundtrip_mismatch_count": sum(
                not item["environment_raw_artifact_hash_roundtrip"]
                for item in snapshot_diagnostics
            ),
            "environment_raw_artifact_hash_roundtrip_mismatch_paths": [
                item["path"]
                for item in snapshot_diagnostics
                if not item[
                    "environment_raw_artifact_hash_roundtrip"
                ]
            ],
        },
        "aggregate": aggregate,
        "paired": {
            f"mcts_minus_uniform_b{budget}": _paired(
                rows,
                f"periodic20_mcts_b{budget}",
                f"periodic20_uniform_b{budget}",
            )
            for budget in (4, 8, 16)
        },
        "periodic_frontier": {
            policy: aggregate[policy]["all"]
            for policy in (
                "periodic10_mcts_b8",
                "periodic20_mcts_b8",
                "periodic30_mcts_b8",
                "periodic40_mcts_b8",
            )
        },
        "gates": gates,
        "shadow_audit_from_matched_exhaustive_states": shadow,
        "case_studies": case_studies,
    }
    for name in (
        "phase6_oracle_subset.json",
        "phase6_shadow_oracle.json",
        "phase6_posthoc_explanation.json",
        "phase6_replay_report.json",
        "phase6_regression_report.json",
    ):
        path = results / name
        if not path.exists():
            continue
        payload = _load(path)
        _require(
            payload["experiment_fingerprint"] == fingerprint,
            f"supplemental artifact fingerprint mismatch: {path}",
        )
        analysis[name.removesuffix(".json")] = payload
    _atomic_json(results / "phase6_analysis.json", analysis)
    return analysis


def parse_args():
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
                "integrity": result["integrity"],
                "gates": result["gates"],
            },
            indent=2,
            sort_keys=True,
        )
    )
