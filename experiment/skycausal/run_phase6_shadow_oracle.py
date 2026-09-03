"""Run post-hoc Exact diagnostics on RuleTrigger no-search states."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from statistics import mean
from typing import Any

from experiment.skycausal.phase6.benchmark.protocol import (
    formal_episodes,
    materialize_episode,
    optimization_recipes,
    oracle_policy,
)
from experiment.skycausal.phase6.runners.run_phase6_formal import (
    _episode_online_recipe,
    _initial_recipe,
    _service_health,
)
from experiment.skycausal.run_phase6_oracle_subset import (
    DEFAULT_RESULTS,
    REPO_ROOT,
    _atomic_json,
    _controller,
    _first_action_costs,
    _load,
    _restore_state_artifact,
    _sha256,
    _validate_protocol,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash


POLICY_ID = "rule_trigger_mcts_b8"


def _trigger_score(row):
    decision = row["optimization_invocation_decision"] or {}
    trigger = decision.get("trigger") or {}
    return float(trigger.get("score", 0.0))


def _is_no_search_state(row):
    if row["safety_decision"]["intervene"]:
        return False
    decision = row["optimization_invocation_decision"] or {}
    return not bool(decision.get("invoke"))


def _source_hashes(run_dir, row):
    paths = {
        "episode": run_dir / "episode.json",
        "decision_log": run_dir / "decision_log.json",
        "root_snapshot": run_dir / row["root_snapshot_path"],
    }
    return {
        name: {
            "path": str(path),
            "sha256": _sha256(path),
        }
        for name, path in paths.items()
    }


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
    identities = {
        row["episode_id"]: row
        for row in protocol["episode_identities"]
    }
    all_specs = formal_episodes(REPO_ROOT)
    selected = set(args.episode_ids or ())
    if selected:
        unknown = selected - {spec.episode_id for spec in all_specs}
        if unknown:
            raise ValueError(f"unknown shadow episodes: {sorted(unknown)}")
        specs = tuple(
            spec for spec in all_specs if spec.episode_id in selected
        )
    else:
        specs = all_specs

    exact_policy = oracle_policy()
    rows = []
    for spec in specs:
        episode_id = spec.episode_id
        run_dir = (
            results / "episodes" / episode_id / POLICY_ID
        )
        episode_payload = _load(run_dir / "episode.json")
        if episode_payload["experiment_fingerprint"] != fingerprint:
            raise ValueError(f"stale RuleTrigger episode: {run_dir}")
        decision_payload = _load(run_dir / "decision_log.json")
        candidates = [
            row
            for row in decision_payload["rows"]
            if _is_no_search_state(row)
        ]
        candidates.sort(
            key=lambda row: (
                -_trigger_score(row),
                int(row["physical_step"]),
                str(row["state_hash"]),
            )
        )
        candidates = candidates[: args.max_per_episode]
        if not candidates:
            continue

        online_recipe = _episode_online_recipe(
            spec,
            service_url=args.service_url,
        )
        initial_recipe = _initial_recipe(
            spec,
            local_recipe=local_recipe,
            online_recipe=online_recipe,
        )
        env, tape, _root, identity = materialize_episode(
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

        for index, decision in enumerate(candidates):
            before = _source_hashes(run_dir, decision)
            root_path = Path(before["root_snapshot"]["path"])
            state = _restore_state_artifact(root_path)
            if state.search_state_hash != decision["state_hash"]:
                raise ValueError(
                    f"shadow root state mismatch: {root_path}"
                )
            shadow_path = (
                results
                / "shadow_oracle"
                / episode_id
                / f"step_{int(decision['physical_step']):04d}.json"
            )
            if shadow_path.exists():
                shadow = _load(shadow_path)
                if (
                    shadow["experiment_fingerprint"] != fingerprint
                    or shadow["source_hashes"] != before
                ):
                    raise ValueError(
                        f"stale shadow oracle artifact: {shadow_path}"
                    )
            else:
                with redirect_stdout(io.StringIO()):
                    outcome = controller._run_search(
                        exact_policy,
                        state,
                        tape,
                        episode_id=episode_id,
                        step=int(decision["physical_step"]),
                        invocation_index=index + 1,
                    )
                shadow = {
                    "schema_version": (
                        "skycausal.phase6-shadow-oracle-call.v1"
                    ),
                    "experiment_fingerprint": fingerprint,
                    "episode_id": episode_id,
                    "failure_class": spec.tape_profile.failure_class,
                    "policy_id": POLICY_ID,
                    "physical_step": int(decision["physical_step"]),
                    "root_state_hash": decision["state_hash"],
                    "trigger_score": _trigger_score(decision),
                    "trigger_reasons": (
                        (
                            decision[
                                "optimization_invocation_decision"
                            ]
                            or {}
                        ).get("trigger")
                        or {}
                    ).get("reasons", []),
                    "source_hashes": before,
                    "result": outcome.result.to_dict(),
                    "tree": outcome.tree.to_dict(),
                    "telemetry": outcome.telemetry,
                }
                _atomic_json(shadow_path, shadow)

            tree, costs, minimum, optimal = _first_action_costs(
                shadow["tree"]
            )
            if tree.digest != shadow["result"]["search_tree_digest"]:
                raise ValueError(
                    f"shadow tree digest mismatch: {shadow_path}"
                )
            if not shadow["result"]["diagnostics"]["exact_converged"]:
                raise ValueError(
                    f"shadow oracle did not converge: {shadow_path}"
                )
            after = _source_hashes(run_dir, decision)
            if before != after:
                raise RuntimeError(
                    f"shadow audit changed online artifacts: {run_dir}"
                )
            keep_cost = float(costs["KEEP"])
            oracle_gain = keep_cost - float(minimum)
            rows.append(
                {
                    "episode_id": episode_id,
                    "failure_class": spec.tape_profile.failure_class,
                    "physical_step": int(decision["physical_step"]),
                    "root_state_hash": decision["state_hash"],
                    "trigger_score": _trigger_score(decision),
                    "exact_optimal_first_action_ids": optimal,
                    "keep_terminal_cost": keep_cost,
                    "exact_minimum_terminal_cost": minimum,
                    "posthoc_oracle_gain_over_keep": oracle_gain,
                    "missed_search_opportunity": oracle_gain > 1e-9,
                    "posthoc_rollout_count": shadow["result"][
                        "rollout_count"
                    ],
                    "posthoc_transition_count": shadow["result"][
                        "transition_count"
                    ],
                    "posthoc_simulated_steps": shadow["result"][
                        "simulated_steps"
                    ],
                    "online_artifacts_unchanged": before == after,
                    "shadow_artifact": str(
                        shadow_path.relative_to(results)
                    ),
                }
            )
        print(
            f"[phase6-shadow] {episode_id}: "
            f"audited={len(candidates)}",
            flush=True,
        )

    gains = [
        float(row["posthoc_oracle_gain_over_keep"])
        for row in rows
    ]
    report = {
        "schema_version": "skycausal.phase6-shadow-oracle.v1",
        "experiment_fingerprint": fingerprint,
        "service_health": service_health,
        "selection": {
            "policy_id": POLICY_ID,
            "state_kind": "no_search_non_safety",
            "ordering": "trigger_score_desc_then_step",
            "max_per_episode": args.max_per_episode,
            "posthoc_only": True,
        },
        "audited_episode_count": len(
            {row["episode_id"] for row in rows}
        ),
        "audited_state_count": len(rows),
        "missed_search_count": sum(
            row["missed_search_opportunity"] for row in rows
        ),
        "zero_gain_count": sum(abs(value) <= 1e-9 for value in gains),
        "mean_posthoc_oracle_gain_over_keep": (
            mean(gains) if gains else None
        ),
        "online_artifacts_unchanged": all(
            row["online_artifacts_unchanged"] for row in rows
        ),
        "posthoc_compute": {
            "rollout_count": sum(
                row["posthoc_rollout_count"] for row in rows
            ),
            "transition_count": sum(
                row["posthoc_transition_count"] for row in rows
            ),
            "simulated_steps": sum(
                row["posthoc_simulated_steps"] for row in rows
            ),
            "included_in_online_compute": False,
        },
        "rows": rows,
    }
    report["semantic_hash"] = canonical_hash(
        {
            key: value
            for key, value in report.items()
            if key not in {"service_health", "semantic_hash"}
        }
    )
    _atomic_json(results / "phase6_shadow_oracle.json", report)
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--service-url",
        default="http://127.0.0.1:18120",
    )
    parser.add_argument("--episode-id", dest="episode_ids", action="append")
    parser.add_argument("--max-per-episode", type=int, default=1)
    args = parser.parse_args()
    if args.max_per_episode <= 0:
        parser.error("--max-per-episode must be positive")
    return args


if __name__ == "__main__":
    value = run(parse_args())
    print(
        json.dumps(
            {
                key: value[key]
                for key in (
                    "experiment_fingerprint",
                    "audited_episode_count",
                    "audited_state_count",
                    "missed_search_count",
                    "zero_gain_count",
                    "mean_posthoc_oracle_gain_over_keep",
                    "online_artifacts_unchanged",
                    "posthoc_compute",
                )
            },
            indent=2,
            sort_keys=True,
        )
    )
