"""Run the paired Phase 6 end-to-end closed-loop benchmark."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
from statistics import mean
from typing import Any
from urllib.request import urlopen

from experiment.skycausal.phase6.benchmark.protocol import (
    DECISION_INTERVAL_STEPS,
    MONITOR_WINDOW_STEPS,
    SEARCH_HORIZON_STEPS,
    formal_episodes,
    materialize_episode,
    optimization_recipes,
    oracle_policy,
    oracle_subset_ids,
    policy_matrix,
    protocol_signature,
)
from experiment.skycausal.phase6.controller.online_controller import (
    OnlineOrchestrationController,
)
from experiment.skycausal.phase6.evaluation.end_to_end_metrics import (
    aggregate,
    paired_difference,
    pareto_frontier,
)
from experiment.skycausal.sequential.dynamic_fjsp import (
    PHASE4_CP_SAT_IMAGE_DIGEST,
    phase4_online_fjsp_gate,
    phase4_online_fjsp_recipe,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
    SolverRecipe,
    canonical_hash,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase6_end_to_end_20260814"
)
PHASE6_SPEC = Path(
    "/Users/bytedance/Library/Application Support/Trae CN/User/"
    "workspaceStorage/a93fe614dc86096e2612229416159715/long-text/"
    "6a7c66ee3fa336cdaec011dd/msse5qph-cq5j/# Phase 6....txt"
)
IMPLEMENTATION_FILES = (
    "experiment/skycausal/phase6/search/live_budgeted_backend.py",
    "experiment/skycausal/phase6/controller/invocation_policy.py",
    "experiment/skycausal/phase6/controller/safety_controller.py",
    "experiment/skycausal/phase6/controller/online_controller.py",
    "experiment/skycausal/phase6/benchmark/protocol.py",
    "experiment/skycausal/phase6/evaluation/end_to_end_metrics.py",
    "experiment/skycausal/phase6/runners/run_phase6_formal.py",
    "experiment/skycausal/budgeted_search/budget.py",
    "experiment/skycausal/budgeted_search/result.py",
    "experiment/skycausal/budgeted_search/search_tree_artifact.py",
    "experiment/skycausal/sequential/transition.py",
    "experiment/skycausal/sequential/search_state.py",
    "experiment/skycausal/sequential/sequential_admission.py",
    "experiment/skycausal/monitoring/state_monitor.py",
    "experiment/skycausal/monitoring/feature_extractor.py",
    "experiment/skycausal/monitoring/search_opportunity.py",
    "experiment/skycausal/monitoring/trigger_policy.py",
    "test/skycausal/test_phase6_online.py",
)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_pickle(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = pickle.dumps(value, protocol=4)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return hashlib.sha256(payload).hexdigest()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _source_hashes() -> dict[str, str]:
    return {
        relative: _sha256(REPO_ROOT / relative)
        for relative in IMPLEMENTATION_FILES
    }


def _service_health(service_url: str) -> dict[str, Any]:
    with urlopen(f"{service_url.rstrip('/')}/health", timeout=10) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if str(payload.get("status", "")).lower() not in {"ok", "healthy"}:
        raise RuntimeError(f"FJSP service is not healthy: {payload!r}")
    return payload


def _selected(values, wanted):
    if not wanted:
        return tuple(values)
    wanted = set(wanted)
    result = tuple(
        item
        for item in values
        if (
            getattr(item, "episode_id", None) in wanted
            or getattr(item, "policy_id", None) in wanted
        )
    )
    present = {
        getattr(item, "episode_id", None)
        or getattr(item, "policy_id", None)
        for item in result
    }
    missing = wanted - present
    if missing:
        raise ValueError(f"unknown selected values: {sorted(missing)!r}")
    return result


def _protocol(
    *,
    service_url: str,
    episode_identities: list[dict[str, Any]],
) -> dict[str, Any]:
    signature = {
        **protocol_signature(REPO_ROOT),
        "phase6_spec_sha256": _sha256(PHASE6_SPEC),
        "episode_identities": episode_identities,
        "optimization_recipes": [
            {
                "recipe_id": recipe.recipe_id,
                "recipe_hash": recipe.recipe_hash,
            }
            for recipe in optimization_recipes()
        ],
        "initial_active_recipe_rule": {
            "machine_failure_episode": "recipe.online_nearest_resastar",
            "otherwise": "recipe.greedy_nearest_liveness",
        },
        "safety_external_recipe": phase4_online_fjsp_recipe(
            service_url=service_url
        ).to_dict(),
        "safety_external_image_digest": PHASE4_CP_SAT_IMAGE_DIGEST,
        "source_hashes": _source_hashes(),
    }
    signature["experiment_fingerprint"] = canonical_hash(signature)
    return signature


def _write_run(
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
        _atomic_json(call_path, row)
        search_rows.append(
            {
                "step": row["step"],
                "path": str(call_path.relative_to(run_dir)),
                "sha256": _sha256(call_path),
                "tree_digest": row["tree"]["tree_digest"],
                "result_digest": row["result"]["result_digest"],
            }
        )

    full = result.to_dict()
    trajectory = full.pop("trajectory")
    full.pop("decision_log")
    _atomic_json(
        run_dir / "decision_log.json",
        {
            "experiment_fingerprint": fingerprint,
            "rows": decision_log,
        },
    )
    _atomic_json(
        run_dir / "trajectory_metrics.json",
        {
            "experiment_fingerprint": fingerprint,
            "rows": trajectory,
        },
    )
    switch_log = [
        row
        for row in decision_log
        if str(
            row["selected_first_action"]["action_type"]
        ) == "SWITCH"
    ]
    _atomic_json(
        run_dir / "switch_log.json",
        {
            "experiment_fingerprint": fingerprint,
            "rows": switch_log,
        },
    )
    compute = {
        key: full[key]
        for key in (
            "optimization_search_count",
            "safety_intervention_count",
            "rollout_count",
            "transition_count",
            "simulated_steps",
            "solver_calls",
            "visited_nodes",
            "expanded_nodes",
            "switch_count",
            "fallback_count",
            "monitor_runtime_ms",
            "trigger_runtime_ms",
            "search_runtime_ms",
            "execution_solver_runtime_ms",
            "execution_runtime_ms",
            "decision_latencies_ms",
        )
    }
    _atomic_json(
        run_dir / "compute_accounting.json",
        {
            "experiment_fingerprint": fingerprint,
            **compute,
        },
    )
    episode_payload = {
        "schema_version": "skycausal.phase6-episode.v1",
        "experiment_fingerprint": fingerprint,
        "episode_identity": episode_identity,
        "result": full,
        "search_calls": search_rows,
        "artifacts": {
            name: _sha256(run_dir / name)
            for name in (
                "decision_log.json",
                "trajectory_metrics.json",
                "switch_log.json",
                "compute_accounting.json",
            )
        },
    }
    _atomic_json(run_dir / "episode.json", episode_payload)
    return {
        "episode_id": result.episode_id,
        "policy_id": result.policy.policy_id,
        "path": str((run_dir / "episode.json").relative_to(output)),
        "sha256": _sha256(run_dir / "episode.json"),
        "result_digest": result.digest,
    }


def _load_existing(
    path: Path,
    *,
    fingerprint: str,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("experiment_fingerprint") != fingerprint:
        raise ValueError(f"stale Phase 6 artifact: {path}")
    return payload


def _result_row(payload: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(payload["result"])


def _gate_report(
    rows: list[dict[str, Any]],
    aggregates: dict[str, Any],
) -> dict[str, Any]:
    study_a = {}
    retained_budgets = []
    for budget in (4, 8, 16):
        left = f"periodic20_mcts_b{budget}"
        right = f"periodic20_uniform_b{budget}"
        paired = paired_difference(rows, left, right)
        mcts = aggregates[left]["all"]
        uniform = aggregates[right]["all"]
        compute_matched = (
            math.isclose(
                mcts["mean_rollouts"],
                uniform["mean_rollouts"],
                rel_tol=0.0,
                abs_tol=1e-9,
            )
        )
        retain = (
            budget in {8, 16}
            and paired["mean_makespan_difference"] <= 0
            and compute_matched
            and mcts["failure_count"] == 0
        )
        if retain:
            retained_budgets.append(budget)
        study_a[str(budget)] = {
            "paired": paired,
            "compute_matched_by_rollouts": compute_matched,
            "retain": retain,
        }

    periodic_ids = [
        "periodic10_mcts_b8",
        "periodic20_mcts_b8",
        "periodic30_mcts_b8",
        "periodic40_mcts_b8",
    ]
    trigger_id = "rule_trigger_mcts_b8"
    trigger_point = aggregates[trigger_id]["all"]
    periodic_points = {
        policy_id: aggregates[policy_id]["all"]
        for policy_id in periodic_ids
    }
    trigger_dominated_by = [
        policy_id
        for policy_id, point in periodic_points.items()
        if point["mean_evaluation_makespan"]
        <= trigger_point["mean_evaluation_makespan"]
        and point["mean_simulated_steps"]
        <= trigger_point["mean_simulated_steps"]
        and (
            point["mean_evaluation_makespan"]
            < trigger_point["mean_evaluation_makespan"]
            or point["mean_simulated_steps"]
            < trigger_point["mean_simulated_steps"]
        )
    ]
    gate2 = {
        "verdict": (
            "RETAIN" if not trigger_dominated_by else "BASELINE_ONLY"
        ),
        "trigger_dominated_by": trigger_dominated_by,
        "periodic_frontier": periodic_points,
    }

    pareto = pareto_frontier(aggregates)
    never = aggregates["never"]["all"]
    always = aggregates["always_mcts_b16"]["all"]
    practical = [
        "periodic20_mcts_b8",
        "periodic20_mcts_b16",
        "rule_trigger_mcts_b8",
        "rule_trigger_mcts_b16",
    ]
    qualifying = [
        policy_id
        for policy_id in practical
        if aggregates[policy_id]["all"]["mean_evaluation_makespan"]
        < never["mean_evaluation_makespan"]
        and aggregates[policy_id]["all"]["mean_simulated_steps"]
        < always["mean_simulated_steps"]
        and aggregates[policy_id]["all"]["failure_count"] == 0
        and policy_id in pareto["pareto_efficient"]
    ]
    gate3 = {
        "verdict": "GO" if qualifying else "NO-GO",
        "qualifying_practical_policies": qualifying,
    }
    return {
        "study_a": study_a,
        "gate1_mcts": {
            "verdict": "RETAIN" if retained_budgets else "DO_NOT_RETAIN",
            "retained_budgets": retained_budgets,
        },
        "gate2_rule_trigger": gate2,
        "gate3_end_to_end": gate3,
        "pareto": pareto,
    }


def _episode_online_recipe(spec, *, service_url: str) -> SolverRecipe:
    payload = phase4_online_fjsp_recipe(
        service_url=service_url
    ).to_dict()
    payload["fjsp_config"]["request_id_prefix"] = (
        "phase6-execution-"
        + canonical_hash(spec.identity())[:24]
    )
    return SolverRecipe.from_dict(payload)


def _initial_recipe(spec, *, local_recipe, online_recipe):
    has_machine_failure = any(
        event.get("type") == "machine_breakdown"
        for event in spec.tape_profile.exception_events
    )
    return online_recipe if has_machine_failure else local_recipe


def run(args) -> dict[str, Any]:
    service_health = _service_health(args.service_url)
    catalog = SolverCatalog.from_runtime_factories()
    candidate_recipes = optimization_recipes()
    active_recipe = next(
        recipe
        for recipe in candidate_recipes
        if recipe.recipe_id == "recipe.greedy_nearest_liveness"
    )
    all_episodes = formal_episodes(REPO_ROOT)
    episode_identities = []
    for spec in all_episodes:
        episode_online_recipe = _episode_online_recipe(
            spec,
            service_url=args.service_url,
        )
        initial_recipe = _initial_recipe(
            spec,
            local_recipe=active_recipe,
            online_recipe=episode_online_recipe,
        )
        _env, _tape, _root, identity = materialize_episode(
            spec,
            catalog=catalog,
            active_recipe=initial_recipe,
        )
        episode_identities.append(identity)
    protocol = _protocol(
        service_url=args.service_url,
        episode_identities=episode_identities,
    )
    fingerprint = protocol["experiment_fingerprint"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    existing_protocol = _load_existing(
        output / "phase6_protocol.json",
        fingerprint=fingerprint,
    )
    if existing_protocol is None:
        _atomic_json(output / "phase6_protocol.json", protocol)

    episodes = _selected(all_episodes, args.episode_ids)
    if args.episode_limit is not None:
        episodes = episodes[: int(args.episode_limit)]
    policies = _selected(policy_matrix(), args.policy_ids)
    identity_by_id = {
        item["episode_id"]: item for item in episode_identities
    }
    rows = []
    manifest = []
    for spec in episodes:
        for policy in policies:
            episode_path = (
                output
                / "episodes"
                / spec.episode_id
                / policy.policy_id
                / "episode.json"
            )
            payload = _load_existing(
                episode_path,
                fingerprint=fingerprint,
            )
            if payload is None:
                episode_online_recipe = _episode_online_recipe(
                    spec,
                    service_url=args.service_url,
                )
                initial_recipe = _initial_recipe(
                    spec,
                    local_recipe=active_recipe,
                    online_recipe=episode_online_recipe,
                )
                env, tape, root, identity = materialize_episode(
                    spec,
                    catalog=catalog,
                    active_recipe=initial_recipe,
                )
                controller = OnlineOrchestrationController(
                    env_template=env,
                    catalog=catalog,
                    optimization_recipes=candidate_recipes,
                    safety_recipes=(
                        *candidate_recipes,
                        episode_online_recipe,
                    ),
                    external_gates={
                        "fjsp.online_fjsp": phase4_online_fjsp_gate()
                    },
                    monitor_window_steps=MONITOR_WINDOW_STEPS,
                    decision_interval_steps=DECISION_INTERVAL_STEPS,
                    search_horizon_steps=SEARCH_HORIZON_STEPS,
                    terminal_max_steps=spec.workload.terminal_max_steps,
                )
                with redirect_stdout(io.StringIO()):
                    episode_run = controller.run(
                        episode_id=spec.episode_id,
                        state_category=spec.state_category,
                        failure_class=spec.tape_profile.failure_class,
                        root_state=root,
                        exogenous_tape=tape,
                        policy=policy,
                        max_execution_steps=(
                            spec.workload.terminal_max_steps
                        ),
                    )
                errors = [
                    row["search_error"]
                    for row in episode_run.result.decision_log
                    if row.get("search_error")
                ]
                if errors:
                    raise RuntimeError(
                        f"formal search failed for {spec.episode_id}/"
                        f"{policy.policy_id}: {errors[0]}"
                    )
                manifest.append(
                    _write_run(
                        output,
                        fingerprint=fingerprint,
                        episode_identity=identity,
                        run=episode_run,
                    )
                )
                payload = json.loads(
                    episode_path.read_text(encoding="utf-8")
                )
                print(
                    "[phase6] "
                    f"{spec.episode_id}/{policy.policy_id}: "
                    f"makespan={payload['result']['terminal_makespan']} "
                    f"searches={payload['result']['optimization_search_count']} "
                    f"sim_steps={payload['result']['simulated_steps']}",
                    flush=True,
                )
            rows.append(_result_row(payload))

    complete_main = (
        len(episodes) == len(all_episodes)
        and len(policies) == len(policy_matrix())
    )
    report = {
        "schema_version": "skycausal.phase6-report.v1",
        "experiment_fingerprint": fingerprint,
        "service_health": service_health,
        "completed_main_rows": len(rows),
        "expected_main_rows": len(all_episodes) * len(policy_matrix()),
        "complete_main": complete_main,
        "episode_count": len(episodes),
        "policy_count": len(policies),
        "result_semantic_hash": canonical_hash(_semantic(rows)),
    }
    if complete_main:
        aggregates = aggregate(rows)
        report["aggregate"] = aggregates
        report["gates"] = _gate_report(rows, aggregates)
        report["paired_never"] = {
            policy_id: paired_difference(rows, policy_id, "never")
            for policy_id in (
                "periodic20_mcts_b8",
                "periodic20_mcts_b16",
                "rule_trigger_mcts_b8",
                "rule_trigger_mcts_b16",
                "always_mcts_b16",
            )
        }
    _atomic_json(
        output / "phase6_main_records.json",
        {
            "experiment_fingerprint": fingerprint,
            "rows": rows,
            "semantic_hash": canonical_hash(_semantic(rows)),
        },
    )
    _atomic_json(output / "phase6_report.json", report)
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--service-url",
        default="http://127.0.0.1:18120",
    )
    parser.add_argument("--episode-id", dest="episode_ids", action="append")
    parser.add_argument("--policy-id", dest="policy_ids", action="append")
    parser.add_argument("--episode-limit", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    value = run(parse_args())
    print(json.dumps(value, indent=2, sort_keys=True))
