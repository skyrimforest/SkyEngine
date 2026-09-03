"""Run the frozen Phase 7 paper-grade closed-loop matrix."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import pickle
from typing import Any

from experiment.skycausal.phase7.controller import (
    Phase7OnlineOrchestrationController,
)
from experiment.skycausal.phase7.integrity import (
    atomic_json,
    audit_result_rows,
    freeze_protocol,
    semantic_value,
    sha256,
)
from experiment.skycausal.phase7.protocol import (
    PHASE7_DECISION_INTERVAL_STEPS,
    PHASE7_MONITOR_WINDOW_STEPS,
    PHASE7_SEARCH_HORIZON_STEPS,
    PHASE7_TERMINAL_MAX_STEPS,
    development_baseline_selection,
    initial_recipe_id,
    materialize_episode,
    optimization_recipes,
    phase7_episode_specs,
    phase7_policy_matrix,
    replay_episode_ids,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase7_paper_grade_20260815"
)


def _atomic_pickle(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = pickle.dumps(value, protocol=4)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return hashlib.sha256(payload).hexdigest()


def _episode_semantic_payload(
    payload: dict[str, Any],
) -> dict[str, Any]:
    semantic = {
        key: deepcopy(value)
        for key, value in payload.items()
        if key not in {"episode_semantic_hash", "artifacts"}
    }
    semantic["artifact_names"] = sorted(payload.get("artifacts") or {})
    for row in semantic.get("search_calls") or ():
        row.pop("sha256", None)
    return semantic_value(semantic)


def _load_episode(
    path: Path,
    *,
    fingerprint: str,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("experiment_fingerprint") != fingerprint:
        raise ValueError(f"stale Phase 7 episode artifact: {path}")
    expected = payload.get("episode_semantic_hash")
    if canonical_hash(_episode_semantic_payload(payload)) != expected:
        raise ValueError(f"Phase 7 episode hash mismatch: {path}")
    return payload


def _write_episode(
    output: Path,
    *,
    fingerprint: str,
    episode_identity: dict[str, Any],
    run,
) -> dict[str, Any]:
    result = run.result
    run_dir = (
        output
        / "episodes"
        / result.episode_id
        / result.policy.policy_id
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    decision_log = deepcopy(list(result.decision_log))
    if len(decision_log) != len(run.decision_snapshots):
        raise RuntimeError("decision snapshot/log count mismatch")
    for index, (row, snapshot) in enumerate(
        zip(decision_log, run.decision_snapshots)
    ):
        path = run_dir / "decision_roots" / f"{index:04d}.pkl"
        digest = _atomic_pickle(path, snapshot)
        row["root_snapshot_path"] = str(path.relative_to(run_dir))
        row["root_snapshot_sha256"] = digest

    search_rows = []
    for index, raw in enumerate(run.search_calls):
        row = deepcopy(dict(raw))
        snapshot = row.pop("root_snapshot")
        snapshot_path = (
            run_dir / "search_calls" / f"{index:04d}_root.pkl"
        )
        snapshot_sha = _atomic_pickle(snapshot_path, snapshot)
        row["root_snapshot_path"] = str(
            snapshot_path.relative_to(run_dir)
        )
        row["root_snapshot_sha256"] = snapshot_sha
        call_path = run_dir / "search_calls" / f"{index:04d}.json"
        atomic_json(call_path, row)
        search_rows.append(
            {
                "step": row["step"],
                "path": str(call_path.relative_to(run_dir)),
                "sha256": sha256(call_path),
                "tree_digest": row["tree"]["tree_digest"],
                "result_digest": row["result"]["result_digest"],
            }
        )

    full = result.to_dict()
    trajectory = full.pop("trajectory")
    full.pop("decision_log")
    atomic_json(
        run_dir / "decision_log.json",
        {
            "experiment_fingerprint": fingerprint,
            "rows": decision_log,
        },
    )
    atomic_json(
        run_dir / "trajectory_metrics.json",
        {
            "experiment_fingerprint": fingerprint,
            "rows": trajectory,
        },
    )
    switch_log = [
        row
        for row in decision_log
        if row["selected_first_action"]["action_type"]
        in {"SWITCH", "RESTART"}
    ]
    atomic_json(
        run_dir / "switch_log.json",
        {
            "experiment_fingerprint": fingerprint,
            "rows": switch_log,
        },
    )
    compute_keys = (
        "optimization_search_count",
        "safety_intervention_count",
        "rollout_count",
        "transition_count",
        "simulated_steps",
        "solver_calls",
        "visited_nodes",
        "expanded_nodes",
        "switch_count",
        "restart_count",
        "fallback_count",
        "monitor_runtime_ms",
        "trigger_runtime_ms",
        "search_runtime_ms",
        "execution_solver_runtime_ms",
        "execution_runtime_ms",
        "decision_latencies_ms",
    )
    atomic_json(
        run_dir / "compute_accounting.json",
        {
            "experiment_fingerprint": fingerprint,
            **{key: full[key] for key in compute_keys},
        },
    )
    payload = {
        "schema_version": "skycausal.phase7-episode-run.v1",
        "experiment_fingerprint": fingerprint,
        "episode_identity": episode_identity,
        "result": full,
        "search_calls": search_rows,
        "artifacts": {
            name: sha256(run_dir / name)
            for name in (
                "decision_log.json",
                "trajectory_metrics.json",
                "switch_log.json",
                "compute_accounting.json",
            )
        },
    }
    payload["episode_semantic_hash"] = canonical_hash(
        _episode_semantic_payload(payload)
    )
    atomic_json(run_dir / "episode.json", payload)
    return payload


def _record(payload: dict[str, Any]) -> dict[str, Any]:
    identity = payload["episode_identity"]
    return {
        "episode_index": identity["episode_index"],
        "workload_id": identity["workload_id"],
        "workload_family": identity["workload_family"],
        "workload_scale": identity["workload_scale"],
        "topology_family": identity["topology_family"],
        "tape_family": identity["tape_profile"]["tape_family"],
        "episode_identity_hash": identity["episode_identity_hash"],
        **deepcopy(payload["result"]),
    }


def _run_pair(task: tuple[str, str, str, str]) -> dict[str, Any]:
    output_raw, fingerprint, episode_id, policy_id = task
    output = Path(output_raw)
    episode_path = (
        output
        / "episodes"
        / episode_id
        / policy_id
        / "episode.json"
    )
    existing = _load_episode(
        episode_path,
        fingerprint=fingerprint,
    )
    if existing is not None:
        return _record(existing)

    spec = next(
        item
        for item in phase7_episode_specs()
        if item.episode_id == episode_id
    )
    policy = next(
        item
        for item in phase7_policy_matrix()
        if item.policy_id == policy_id
    )
    catalog = SolverCatalog.from_runtime_factories()
    recipes = optimization_recipes()
    recipe_by_id = {recipe.recipe_id: recipe for recipe in recipes}
    baseline = development_baseline_selection()
    active_recipe = recipe_by_id[
        initial_recipe_id(policy, spec, baseline)
    ]
    env, tape, root, identity = materialize_episode(
        spec,
        catalog=catalog,
        active_recipe=active_recipe,
    )
    controller = Phase7OnlineOrchestrationController(
        env_template=env,
        catalog=catalog,
        optimization_recipes=recipes,
        safety_recipes=recipes,
        monitor_window_steps=PHASE7_MONITOR_WINDOW_STEPS,
        decision_interval_steps=PHASE7_DECISION_INTERVAL_STEPS,
        search_horizon_steps=PHASE7_SEARCH_HORIZON_STEPS,
        terminal_max_steps=PHASE7_TERMINAL_MAX_STEPS,
    )
    with redirect_stdout(io.StringIO()):
        episode_run = controller.run(
            episode_id=spec.episode_id,
            state_category=spec.state_category,
            failure_class=spec.tape_profile.failure_class,
            root_state=root,
            exogenous_tape=tape,
            policy=policy,
            max_execution_steps=PHASE7_TERMINAL_MAX_STEPS,
        )
    errors = [
        row["search_error"]
        for row in episode_run.result.decision_log
        if row.get("search_error")
    ]
    if errors:
        raise RuntimeError(
            f"formal search failed for {episode_id}/{policy_id}: "
            f"{errors[0]}"
        )
    payload = _write_episode(
        output,
        fingerprint=fingerprint,
        episode_identity=identity,
        run=episode_run,
    )
    return _record(payload)


def _select(values, wanted, *, attribute: str):
    if not wanted:
        return tuple(values)
    by_id = {getattr(value, attribute): value for value in values}
    missing = set(wanted) - set(by_id)
    if missing:
        raise ValueError(f"unknown selections: {sorted(missing)!r}")
    return tuple(by_id[item] for item in wanted)


def _tasks(
    *,
    output: Path,
    fingerprint: str,
    episodes,
    policies,
    reverse_order: bool,
) -> list[tuple[str, str, str, str]]:
    pairs = [
        (str(output), fingerprint, episode.episode_id, policy.policy_id)
        for episode in episodes
        for policy in policies
    ]
    pairs.sort(key=lambda item: (item[2], item[3]))
    if reverse_order:
        pairs.reverse()
    return pairs


def run(args) -> dict[str, Any]:
    if args.expected_hash_seed is not None:
        actual = os.environ.get("PYTHONHASHSEED")
        if actual != str(args.expected_hash_seed):
            raise RuntimeError(
                "PYTHONHASHSEED mismatch: "
                f"expected {args.expected_hash_seed}, got {actual!r}"
            )
    output = args.output.resolve()
    catalog = SolverCatalog.from_runtime_factories()
    protocol = freeze_protocol(output, catalog=catalog)
    fingerprint = protocol["experiment_fingerprint"]
    if args.freeze_only:
        return {
            "experiment_fingerprint": fingerprint,
            "frozen": True,
            "output": str(output),
        }

    all_episodes = phase7_episode_specs()
    all_policies = phase7_policy_matrix()
    episodes = _select(
        all_episodes,
        args.episode_ids,
        attribute="episode_id",
    )
    if args.replay_subset:
        replay_ids = set(replay_episode_ids())
        episodes = tuple(
            item for item in episodes if item.episode_id in replay_ids
        )
    if args.episode_limit is not None:
        episodes = episodes[: int(args.episode_limit)]
    policies = _select(
        all_policies,
        args.policy_ids,
        attribute="policy_id",
    )
    tasks = _tasks(
        output=output,
        fingerprint=fingerprint,
        episodes=episodes,
        policies=policies,
        reverse_order=args.reverse_order,
    )
    rows = []
    if int(args.workers) == 1:
        for index, task in enumerate(tasks, start=1):
            row = _run_pair(task)
            rows.append(row)
            print(
                "[phase7] "
                f"{index}/{len(tasks)} "
                f"{row['episode_id']}/{row['policy']['policy_id']}: "
                f"makespan={row['terminal_makespan']} "
                f"sim_steps={row['simulated_steps']}",
                flush=True,
            )
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=int(args.workers),
            mp_context=context,
        ) as executor:
            task_iterator = iter(tasks)
            future_to_task = {}
            for _ in range(min(int(args.workers), len(tasks))):
                task = next(task_iterator)
                future_to_task[executor.submit(_run_pair, task)] = task
            completed = 0
            while future_to_task:
                done, _pending = wait(
                    future_to_task,
                    return_when=FIRST_COMPLETED,
                )
                for future in done:
                    future_to_task.pop(future)
                    row = future.result()
                    rows.append(row)
                    completed += 1
                    print(
                        "[phase7] "
                        f"{completed}/{len(tasks)} "
                        f"{row['episode_id']}/"
                        f"{row['policy']['policy_id']}: "
                        f"status={row['terminal_status']} "
                        f"makespan={row['terminal_makespan']} "
                        f"cost={row['evaluation_makespan']} "
                        f"sim_steps={row['simulated_steps']}",
                        flush=True,
                    )
                    try:
                        task = next(task_iterator)
                    except StopIteration:
                        continue
                    future_to_task[
                        executor.submit(_run_pair, task)
                    ] = task
    rows.sort(
        key=lambda row: (
            row["episode_index"],
            row["policy"]["policy_id"],
        )
    )
    episode_ids = [item.episode_id for item in episodes]
    policy_ids = [item.policy_id for item in policies]
    integrity = audit_result_rows(
        rows,
        expected_episode_ids=episode_ids,
        expected_policy_ids=policy_ids,
    )
    if not integrity["passed"]:
        raise RuntimeError(f"Phase 7 result integrity failed: {integrity}")
    complete_canonical = (
        set(episode_ids)
        == {item.episode_id for item in all_episodes}
        and set(policy_ids)
        == {item.policy_id for item in all_policies}
    )
    complete_replay = (
        set(episode_ids) == set(replay_episode_ids())
        and set(policy_ids)
        == {item.policy_id for item in all_policies}
    )
    records = {
        "schema_version": "skycausal.phase7-closed-loop-records.v1",
        "experiment_fingerprint": fingerprint,
        "run_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "rows": rows,
        "semantic_hash": canonical_hash(semantic_value(rows)),
    }
    result_manifest = {
        "schema_version": "skycausal.phase7-result-manifest.v1",
        "experiment_fingerprint": fingerprint,
        "rows": [
            {
                "episode_id": row["episode_id"],
                "policy_id": row["policy"]["policy_id"],
                "result_digest": row["result_digest"],
                "episode_semantic_hash": _load_episode(
                    output
                    / "episodes"
                    / row["episode_id"]
                    / row["policy"]["policy_id"]
                    / "episode.json",
                    fingerprint=fingerprint,
                )["episode_semantic_hash"],
            }
            for row in rows
        ],
    }
    result_manifest["manifest_hash"] = canonical_hash(result_manifest)
    report = {
        "schema_version": "skycausal.phase7-run-report.v1",
        "experiment_fingerprint": fingerprint,
        "run_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "episode_count": len(episodes),
        "policy_count": len(policies),
        "completed_rows": len(rows),
        "terminal_rows": integrity["terminal_count"],
        "nonterminal_rows": integrity["nonterminal_count"],
        "completion_rate": integrity["completion_rate"],
        "complete_canonical": complete_canonical,
        "complete_replay": complete_replay,
        "reverse_order": bool(args.reverse_order),
        "workers": int(args.workers),
        "integrity": integrity,
        "records_semantic_hash": records["semantic_hash"],
        "result_manifest_hash": result_manifest["manifest_hash"],
    }
    atomic_json(output / "phase7_closed_loop_records.json", records)
    atomic_json(output / "phase7_result_manifest.json", result_manifest)
    atomic_json(output / "phase7_run_report.json", report)
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--episode-id",
        dest="episode_ids",
        action="append",
    )
    parser.add_argument(
        "--policy-id",
        dest="policy_ids",
        action="append",
    )
    parser.add_argument("--episode-limit", type=int)
    parser.add_argument("--replay-subset", action="store_true")
    parser.add_argument("--reverse-order", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--expected-hash-seed", type=int)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.episode_limit is not None and args.episode_limit <= 0:
        parser.error("--episode-limit must be positive")
    return args


if __name__ == "__main__":
    value = run(parse_args())
    print(json.dumps(value, indent=2, sort_keys=True))
