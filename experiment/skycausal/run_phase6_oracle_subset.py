"""Run the Phase 6 closed-loop and matched-root Exact oracle audits."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import pickle
from statistics import mean
from typing import Any

from experiment.skycausal.budgeted_search.search_tree_artifact import (
    SearchTreeArtifact,
)
from experiment.skycausal.phase6.benchmark.protocol import (
    DECISION_INTERVAL_STEPS,
    MONITOR_WINDOW_STEPS,
    SEARCH_HORIZON_STEPS,
    formal_episodes,
    materialize_episode,
    optimization_recipes,
    oracle_policy,
    oracle_subset_ids,
)
from experiment.skycausal.phase6.controller.online_controller import (
    OnlineOrchestrationController,
)
from experiment.skycausal.phase6.runners.run_phase6_formal import (
    _episode_online_recipe,
    _initial_recipe,
    _service_health,
    _write_run,
)
from experiment.skycausal.sequential.dynamic_fjsp import (
    phase4_online_fjsp_gate,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = (
    REPO_ROOT
    / "experiment/skycausal/results/phase6_end_to_end_20260814"
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _restore_state_artifact(path: Path):
    artifact = pickle.loads(path.read_bytes())
    relaxed = dict(artifact)
    while True:
        try:
            return SearchNodeState.from_artifact(relaxed)
        except ValueError as exc:
            key = {
                "runtime snapshot artifact hash mismatch": (
                    "runtime_artifact_hash"
                ),
                "environment snapshot artifact hash mismatch": (
                    "env_artifact_hash"
                ),
            }.get(str(exc))
            if key is None or key not in relaxed:
                raise
            relaxed.pop(key)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _controller(env, catalog, recipes, online_recipe, terminal_max_steps):
    return OnlineOrchestrationController(
        env_template=env,
        catalog=catalog,
        optimization_recipes=recipes,
        safety_recipes=(*recipes, online_recipe),
        external_gates={"fjsp.online_fjsp": phase4_online_fjsp_gate()},
        monitor_window_steps=MONITOR_WINDOW_STEPS,
        decision_interval_steps=DECISION_INTERVAL_STEPS,
        search_horizon_steps=SEARCH_HORIZON_STEPS,
        terminal_max_steps=terminal_max_steps,
    )


def _first_action_costs(tree_payload):
    tree = SearchTreeArtifact.from_dict(tree_payload)
    nodes = {node.node_id: node for node in tree.nodes}
    costs: dict[str, list[float]] = {}
    for node in tree.nodes:
        if node.depth != 2:
            continue
        first_action = nodes[node.parent_id].incoming_action_id
        for terminal in node.terminal_evaluations:
            costs.setdefault(str(first_action), []).append(
                float(terminal["terminal_cost"])
            )
    best_by_first = {
        action_id: min(values)
        for action_id, values in costs.items()
    }
    global_minimum = min(best_by_first.values())
    optimal = sorted(
        action_id
        for action_id, cost in best_by_first.items()
        if abs(cost - global_minimum) <= 1e-9
    )
    return tree, best_by_first, global_minimum, optimal


def _validate_protocol(results: Path):
    protocol = _load(results / "phase6_protocol.json")
    signature = dict(protocol)
    fingerprint = str(signature.pop("experiment_fingerprint"))
    if canonical_hash(signature) != fingerprint:
        raise ValueError("protocol fingerprint mismatch")
    for relative, expected in protocol["source_hashes"].items():
        if _sha256(REPO_ROOT / relative) != expected:
            raise ValueError(f"stale source hash: {relative}")
    return protocol, fingerprint


def run(args):
    results = args.results.resolve()
    protocol, fingerprint = _validate_protocol(results)
    service_health = _service_health(args.service_url)
    catalog = SolverCatalog.from_runtime_factories()
    recipes = optimization_recipes()
    local_recipe = next(
        recipe
        for recipe in recipes
        if recipe.recipe_id == "recipe.greedy_nearest_liveness"
    )
    specs = {
        spec.episode_id: spec
        for spec in formal_episodes(REPO_ROOT)
    }
    identities = {
        row["episode_id"]: row
        for row in protocol["episode_identities"]
    }
    selected_ids = tuple(args.episode_ids or oracle_subset_ids())
    unknown = set(selected_ids) - set(specs)
    if unknown:
        raise ValueError(f"unknown oracle episodes: {sorted(unknown)}")

    policy = oracle_policy()
    closed_loop_rows = []
    first_action_rows = []
    for episode_id in selected_ids:
        spec = specs[episode_id]
        online_recipe = _episode_online_recipe(
            spec,
            service_url=args.service_url,
        )
        initial_recipe = _initial_recipe(
            spec,
            local_recipe=local_recipe,
            online_recipe=online_recipe,
        )
        env, tape, root, identity = materialize_episode(
            spec,
            catalog=catalog,
            active_recipe=initial_recipe,
        )
        if identity != identities[episode_id]:
            raise ValueError(f"episode identity drift: {episode_id}")
        controller = _controller(
            env,
            catalog,
            recipes,
            online_recipe,
            spec.workload.terminal_max_steps,
        )

        exact_episode_path = (
            results
            / "episodes"
            / episode_id
            / policy.policy_id
            / "episode.json"
        )
        if exact_episode_path.exists():
            exact_episode = _load(exact_episode_path)
            if exact_episode["experiment_fingerprint"] != fingerprint:
                raise ValueError(
                    f"stale Exact closed-loop artifact: {exact_episode_path}"
                )
        else:
            with redirect_stdout(io.StringIO()):
                episode_run = controller.run(
                    episode_id=episode_id,
                    state_category=spec.state_category,
                    failure_class=spec.tape_profile.failure_class,
                    root_state=root,
                    exogenous_tape=tape,
                    policy=policy,
                    max_execution_steps=spec.workload.terminal_max_steps,
                )
            errors = [
                row["search_error"]
                for row in episode_run.result.decision_log
                if row.get("search_error")
            ]
            if errors:
                raise RuntimeError(
                    f"Exact closed loop failed for {episode_id}: {errors[0]}"
                )
            _write_run(
                results,
                fingerprint=fingerprint,
                episode_identity=identity,
                run=episode_run,
            )
            exact_episode = _load(exact_episode_path)

        mcts_dir = (
            results
            / "episodes"
            / episode_id
            / "always_mcts_b16"
        )
        mcts_episode = _load(mcts_dir / "episode.json")
        if mcts_episode["experiment_fingerprint"] != fingerprint:
            raise ValueError(f"stale MCTS reference: {mcts_dir}")
        exact_result = exact_episode["result"]
        mcts_result = mcts_episode["result"]
        closed_loop_rows.append(
            {
                "episode_id": episode_id,
                "failure_class": spec.tape_profile.failure_class,
                "exact_terminal_status": exact_result["terminal_status"],
                "exact_evaluation_makespan": exact_result[
                    "evaluation_makespan"
                ],
                "mcts_b16_terminal_status": mcts_result["terminal_status"],
                "mcts_b16_evaluation_makespan": mcts_result[
                    "evaluation_makespan"
                ],
                "exact_minus_mcts_b16_makespan": (
                    float(exact_result["evaluation_makespan"])
                    - float(mcts_result["evaluation_makespan"])
                ),
                "exact_simulated_steps": exact_result["simulated_steps"],
                "mcts_b16_simulated_steps": mcts_result[
                    "simulated_steps"
                ],
                "exact_search_calls": exact_result[
                    "optimization_search_count"
                ],
                "mcts_b16_search_calls": mcts_result[
                    "optimization_search_count"
                ],
            }
        )

        for index, reference in enumerate(mcts_episode["search_calls"]):
            call_path = mcts_dir / reference["path"]
            if _sha256(call_path) != reference["sha256"]:
                raise ValueError(f"MCTS search call SHA mismatch: {call_path}")
            call = _load(call_path)
            root_path = mcts_dir / call["root_snapshot_path"]
            if _sha256(root_path) != call["root_snapshot_sha256"]:
                raise ValueError(f"MCTS root SHA mismatch: {root_path}")
            oracle_path = (
                results
                / "oracle_audit"
                / episode_id
                / "mcts_b16_roots"
                / f"{index:04d}.json"
            )
            if oracle_path.exists():
                oracle_call = _load(oracle_path)
                if (
                    oracle_call["experiment_fingerprint"] != fingerprint
                    or oracle_call["source_search_sha256"]
                    != reference["sha256"]
                ):
                    raise ValueError(
                        f"stale matched-root oracle: {oracle_path}"
                    )
            else:
                state = _restore_state_artifact(root_path)
                with redirect_stdout(io.StringIO()):
                    outcome = controller._run_search(
                        policy,
                        state,
                        tape,
                        episode_id=episode_id,
                        step=int(call["step"]),
                        invocation_index=index + 1,
                    )
                oracle_call = {
                    "schema_version": (
                        "skycausal.phase6-matched-root-oracle.v1"
                    ),
                    "experiment_fingerprint": fingerprint,
                    "episode_id": episode_id,
                    "step": int(call["step"]),
                    "root_state_hash": call["root_state_hash"],
                    "source_search_path": str(
                        call_path.relative_to(results)
                    ),
                    "source_search_sha256": reference["sha256"],
                    "source_root_sha256": call["root_snapshot_sha256"],
                    "result": outcome.result.to_dict(),
                    "tree": outcome.tree.to_dict(),
                    "telemetry": outcome.telemetry,
                }
                _atomic_json(oracle_path, oracle_call)

            tree, costs, minimum, optimal = _first_action_costs(
                oracle_call["tree"]
            )
            if not oracle_call["result"]["diagnostics"]["exact_converged"]:
                raise ValueError(f"oracle did not converge: {oracle_path}")
            if tree.digest != oracle_call["result"]["search_tree_digest"]:
                raise ValueError(f"oracle tree digest mismatch: {oracle_path}")
            selected = str(
                call["result"]["selected_action"]["action_id"]
            )
            first_action_rows.append(
                {
                    "episode_id": episode_id,
                    "step": int(call["step"]),
                    "root_state_hash": call["root_state_hash"],
                    "mcts_selected_first_action_id": selected,
                    "exact_optimal_first_action_ids": optimal,
                    "first_action_recovered": selected in optimal,
                    "exact_global_minimum_cost": minimum,
                    "mcts_first_action_exact_best_cost": costs[selected],
                    "first_action_regret": costs[selected] - minimum,
                    "mcts_search_tree_digest": call["tree"]["tree_digest"],
                    "exact_search_tree_digest": tree.digest,
                    "oracle_artifact": str(
                        oracle_path.relative_to(results)
                    ),
                }
            )
        print(
            f"[phase6-oracle] {episode_id}: "
            f"exact={exact_result['evaluation_makespan']} "
            f"mcts_b16={mcts_result['evaluation_makespan']} "
            f"matched_roots={len(mcts_episode['search_calls'])}",
            flush=True,
        )

    differences = [
        float(row["exact_minus_mcts_b16_makespan"])
        for row in closed_loop_rows
    ]
    regrets = [
        float(row["first_action_regret"])
        for row in first_action_rows
    ]
    report = {
        "schema_version": "skycausal.phase6-oracle-subset.v1",
        "experiment_fingerprint": fingerprint,
        "service_health": service_health,
        "episode_ids": list(selected_ids),
        "closed_loop": {
            "rows": closed_loop_rows,
            "mean_exact_minus_mcts_b16_makespan": mean(differences),
            "exact_better_count": sum(value < 0 for value in differences),
            "tie_count": sum(value == 0 for value in differences),
            "exact_worse_count": sum(value > 0 for value in differences),
        },
        "matched_root_first_action_audit": {
            "rows": first_action_rows,
            "root_count": len(first_action_rows),
            "recovered_count": sum(
                row["first_action_recovered"]
                for row in first_action_rows
            ),
            "recovery_rate": (
                mean(
                    float(row["first_action_recovered"])
                    for row in first_action_rows
                )
                if first_action_rows
                else None
            ),
            "mean_first_action_regret": (
                mean(regrets) if regrets else None
            ),
            "positive_regret_count": sum(value > 0 for value in regrets),
        },
    }
    report["semantic_hash"] = canonical_hash(
        {
            key: value
            for key, value in report.items()
            if key not in {"service_health", "semantic_hash"}
        }
    )
    _atomic_json(results / "phase6_oracle_subset.json", report)
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--service-url",
        default="http://127.0.0.1:18120",
    )
    parser.add_argument("--episode-id", dest="episode_ids", action="append")
    return parser.parse_args()


if __name__ == "__main__":
    value = run(parse_args())
    print(
        json.dumps(
            {
                "experiment_fingerprint": value[
                    "experiment_fingerprint"
                ],
                "closed_loop": value["closed_loop"],
                "matched_root_first_action_audit": value[
                    "matched_root_first_action_audit"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
