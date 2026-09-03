"""CLI: golden-trace collection (pre-registered 2026-08-26).

Runs the frozen Phase-7 closed loop with a uniform admitted-action sampler,
K traces per episode spec, and selects the per-spec golden trace by
realized terminal makespan. See
research/20260826_随机轨迹采集预注册_golden_trace.md for the frozen
protocol (round semantics, pool, selection rule, cost gates).

Outputs into --output:
    episodes/<episode_id>/trace-<k>/...   per-trace artifacts
    manifest.json                         round manifest + golden selection
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import pickle
from typing import Any

from experiment.skycausal.golden_trace.collector import (
    GoldenTraceController,
    SamplerMode,
    SwitchFallbackTransitionEngine,
)
from experiment.skycausal.golden_trace.pool import (
    golden_trace_external_gates,
    golden_trace_round1_recipes,
)
from experiment.skycausal.phase7.integrity import atomic_json, sha256
from experiment.skycausal.phase7.protocol import (
    PHASE7_DECISION_INTERVAL_STEPS,
    PHASE7_MONITOR_WINDOW_STEPS,
    PHASE7_SEARCH_HORIZON_STEPS,
    PHASE7_TERMINAL_MAX_STEPS,
    development_baseline_selection,
    initial_recipe_id,
    materialize_episode,
    phase7_episode_specs,
)
from experiment.skycausal.phase7.protocol import Phase7PolicyConfig
from experiment.skycausal.phase6.controller.invocation_policy import (
    InvocationKind,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/golden_trace_r1_20260826"
)
PROTOCOL_ID = "skycausal.golden-trace-protocol.v1"
TRACE_SCHEMA = "skycausal.golden-trace.v1"


def _atomic_pickle(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = pickle.dumps(value, protocol=4)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return hashlib.sha256(payload).hexdigest()


def _verify_fjsp_service(service_url: str) -> dict[str, Any]:
    import requests

    response = requests.get(
        f"{service_url.rstrip('/')}/health", timeout=5
    )
    response.raise_for_status()
    health = response.json()
    if health.get("status") != "ok":
        raise RuntimeError(f"FJSP service unhealthy: {health!r}")
    if int(health.get("active_request_count", 0)) != 0:
        raise RuntimeError("FJSP service must be quiescent")
    return {"service_url": service_url, "health": health}


def _collection_fingerprint(args, recipes) -> str:
    payload = {
        "protocol_id": PROTOCOL_ID,
        "collection_round": int(args.collection_round),
        "judgement_module_id": args.judgement_module_id,
        "sampler_mode": SamplerMode(args.sampler_mode).value,
        "keep_probability": float(args.keep_probability),
        "traces_per_episode": int(args.traces_per_episode),
        "recipe_hashes": [
            recipe.recipe_hash for recipe in recipes
        ],
        "seed_rule": "canonical_hash(namespace+step+invocation)",
        "phase7_constants": {
            "monitor_window": PHASE7_MONITOR_WINDOW_STEPS,
            "decision_interval": PHASE7_DECISION_INTERVAL_STEPS,
            "search_horizon": PHASE7_SEARCH_HORIZON_STEPS,
            "terminal_max_steps": PHASE7_TERMINAL_MAX_STEPS,
        },
    }
    return canonical_hash(payload)


def _enrich_decision_rows(run, fallback_engine) -> list[dict[str, Any]]:
    admitted_by_step = {}
    for row in run.search_calls:
        diagnostics = row["result"]["diagnostics"]
        admitted_by_step[row["step"]] = diagnostics.get(
            "admitted_action_ids"
        )
    fallback_by_step = {
        row["step"]: row for row in fallback_engine.fallbacks
    }
    rows = []
    for row in run.result.decision_log:
        enriched = deepcopy(dict(row))
        enriched["admitted_action_ids"] = admitted_by_step.get(
            row["physical_step"]
        )
        fallback = fallback_by_step.get(row["physical_step"])
        if fallback is not None:
            enriched["switch_fallback"] = fallback
            if not isinstance(enriched.get("commit_result"), str):
                enriched["commit_result"] = {
                    **enriched["commit_result"],
                    "executed_action": "KEEP",
                    "switch_fallback": True,
                }
        rows.append(enriched)
    return rows


def _write_trace(
    output: Path,
    *,
    fingerprint: str,
    args,
    trace_index: int,
    episode_identity: dict[str, Any],
    run,
    fallback_engine,
) -> dict[str, Any]:
    trace_id = (
        f"r{int(args.collection_round)}"
        f"-{episode_identity['episode_id']}-t{trace_index:02d}"
    )
    run_dir = (
        output
        / "episodes"
        / episode_identity["episode_id"]
        / f"trace-{trace_index:02d}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    decision_rows = _enrich_decision_rows(run, fallback_engine)
    decision_log = deepcopy(list(run.result.decision_log))
    if len(decision_log) != len(run.decision_snapshots):
        raise RuntimeError("decision snapshot/log count mismatch")
    for index, (row, snapshot) in enumerate(
        zip(decision_log, run.decision_snapshots)
    ):
        path = run_dir / "decision_roots" / f"{index:04d}.pkl"
        digest = _atomic_pickle(path, snapshot)
        row["root_snapshot_path"] = str(path.relative_to(run_dir))
        row["root_snapshot_sha256"] = digest

    root_paths_by_step = {
        row["physical_step"]: row["root_snapshot_path"]
        for row in decision_log
    }
    search_rows = []
    for index, raw in enumerate(run.search_calls):
        row = deepcopy(dict(raw))
        row.pop("root_snapshot")
        # the search root equals the decision root at the same step;
        # reference it instead of duplicating the pickle
        row["root_snapshot_path"] = root_paths_by_step[row["step"]]
        call_path = run_dir / "search_calls" / f"{index:04d}.json"
        atomic_json(call_path, row)
        search_rows.append(
            {
                "step": row["step"],
                "path": str(call_path.relative_to(run_dir)),
                "sha256": sha256(call_path),
            }
        )

    full = run.result.to_dict()
    trajectory = full.pop("trajectory")
    full.pop("decision_log")
    atomic_json(
        run_dir / "decision_log.json",
        {
            "schema_version": TRACE_SCHEMA,
            "collection_fingerprint": fingerprint,
            "rows": decision_rows,
        },
    )
    atomic_json(
        run_dir / "trajectory_metrics.json",
        {
            "schema_version": TRACE_SCHEMA,
            "collection_fingerprint": fingerprint,
            "rows": trajectory,
        },
    )
    switch_log = [
        row
        for row in decision_rows
        if row["selected_first_action"]["action_type"]
        in {"SWITCH", "RESTART"}
    ]
    atomic_json(
        run_dir / "switch_log.json",
        {
            "schema_version": TRACE_SCHEMA,
            "collection_fingerprint": fingerprint,
            "rows": switch_log,
        },
    )
    trace_payload = {
        "schema_version": TRACE_SCHEMA,
        "collection_fingerprint": fingerprint,
        "collection_round": int(args.collection_round),
        "judgement_module_id": args.judgement_module_id,
        "trace_id": trace_id,
        "trace_index": int(trace_index),
        "sampler_mode": SamplerMode(args.sampler_mode).value,
        "episode_identity": episode_identity,
        "result": full,
        "search_calls": search_rows,
    }
    atomic_json(run_dir / "trace.json", trace_payload)
    return trace_payload


def _load_trace(path: Path, *, fingerprint: str):
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("collection_fingerprint") != fingerprint:
        raise ValueError(f"stale golden-trace artifact: {path}")
    return payload


def _run_trace(args, fingerprint: str, episode_id: str, trace_index: int):
    output = Path(args.output)
    spec = next(
        item
        for item in phase7_episode_specs()
        if item.episode_id == episode_id
    )
    trace_path = (
        output
        / "episodes"
        / episode_id
        / f"trace-{trace_index:02d}"
        / "trace.json"
    )
    existing = _load_trace(trace_path, fingerprint=fingerprint)
    if existing is not None:
        return existing

    catalog = SolverCatalog.from_runtime_factories()
    recipes = golden_trace_round1_recipes(
        service_url=args.fjsp_service_url,
    )
    recipe_by_id = {recipe.recipe_id: recipe for recipe in recipes}
    baseline = development_baseline_selection()
    policy = Phase7PolicyConfig(
        f"golden_trace_r{int(args.collection_round)}",
        InvocationKind.ALWAYS,
        "random",
        1,
    )
    active_recipe = recipe_by_id[
        initial_recipe_id(policy, spec, baseline)
    ]
    env, tape, root, identity = materialize_episode(
        spec,
        catalog=catalog,
        active_recipe=active_recipe,
    )
    controller = GoldenTraceController(
        env_template=env,
        catalog=catalog,
        optimization_recipes=recipes,
        safety_recipes=recipes,
        external_gates=golden_trace_external_gates(),
        monitor_window_steps=PHASE7_MONITOR_WINDOW_STEPS,
        decision_interval_steps=PHASE7_DECISION_INTERVAL_STEPS,
        search_horizon_steps=PHASE7_SEARCH_HORIZON_STEPS,
        terminal_max_steps=PHASE7_TERMINAL_MAX_STEPS,
        sampler_mode=SamplerMode(args.sampler_mode),
        keep_probability=float(args.keep_probability),
        sampler_namespace={
            "protocol_id": PROTOCOL_ID,
            "collection_round": int(args.collection_round),
            "episode_id": spec.episode_id,
            "trace_index": int(trace_index),
        },
    )
    fallback_engine = SwitchFallbackTransitionEngine(
        controller.transition_engine
    )
    controller.transition_engine = fallback_engine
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
            f"sampler failed for {episode_id}/t{trace_index}: {errors[0]}"
        )
    return _write_trace(
        output,
        fingerprint=fingerprint,
        args=args,
        trace_index=trace_index,
        episode_identity=identity,
        run=episode_run,
        fallback_engine=fallback_engine,
    )


def _select_golden(traces: list[dict[str, Any]]):
    terminal = [
        trace
        for trace in traces
        if trace["result"]["terminal_status"] == "TERMINAL"
    ]
    if not terminal:
        return None, "no_terminal_trace"
    best = min(
        terminal,
        key=lambda trace: (
            trace["result"]["evaluation_makespan"],
            trace["result"]["switch_count"],
            trace["trace_index"],
        ),
    )
    return best, "min_evaluation_makespan"


def _select(args, fingerprint: str, specs) -> dict[str, Any]:
    output = Path(args.output)
    episodes = []
    for spec in specs:
        traces = []
        for index in range(int(args.traces_per_episode)):
            trace_path = (
                output
                / "episodes"
                / spec.episode_id
                / f"trace-{index:02d}"
                / "trace.json"
            )
            trace = _load_trace(trace_path, fingerprint=fingerprint)
            if trace is not None:
                traces.append(trace)
        golden, rule = _select_golden(traces)
        episodes.append(
            {
                "episode_id": spec.episode_id,
                "episode_index": spec.episode_index,
                "workload_family": spec.workload.family,
                "topology_family": spec.topology.family,
                "tape_family": spec.tape_profile.tape_family,
                "trace_count": len(traces),
                "traces": [
                    {
                        "trace_id": trace["trace_id"],
                        "trace_index": trace["trace_index"],
                        "terminal_status": (
                            trace["result"]["terminal_status"]
                        ),
                        "terminal_makespan": (
                            trace["result"]["terminal_makespan"]
                        ),
                        "evaluation_makespan": (
                            trace["result"]["evaluation_makespan"]
                        ),
                        "switch_count": (
                            trace["result"]["switch_count"]
                        ),
                        "decision_count": len(
                            json.loads(
                                (
                                    output
                                    / "episodes"
                                    / spec.episode_id
                                    / f"trace-{trace['trace_index']:02d}"
                                    / "decision_log.json"
                                ).read_text(encoding="utf-8")
                            )["rows"]
                        ),
                    }
                    for trace in traces
                ],
                "golden_trace_id": (
                    golden["trace_id"] if golden else None
                ),
                "golden_selection_rule": rule,
                "golden_evaluation_makespan": (
                    golden["result"]["evaluation_makespan"]
                    if golden
                    else None
                ),
            }
        )
    manifest = {
        "schema_version": "skycausal.golden-trace-manifest.v1",
        "collection_fingerprint": fingerprint,
        "collection_round": int(args.collection_round),
        "judgement_module_id": args.judgement_module_id,
        "sampler_mode": SamplerMode(args.sampler_mode).value,
        "traces_per_episode": int(args.traces_per_episode),
        "episodes": episodes,
    }
    manifest["manifest_hash"] = canonical_hash(manifest)
    atomic_json(output / "manifest.json", manifest)
    return manifest


def run(args) -> dict[str, Any]:
    if args.expected_hash_seed is not None:
        import os

        actual = os.environ.get("PYTHONHASHSEED")
        if actual != str(args.expected_hash_seed):
            raise RuntimeError(
                "PYTHONHASHSEED mismatch: "
                f"expected={args.expected_hash_seed}, got={actual!r}"
            )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    recipes = golden_trace_round1_recipes(
        service_url=args.fjsp_service_url,
    )
    fingerprint = _collection_fingerprint(args, recipes)

    specs = phase7_episode_specs()
    if args.episode_ids:
        wanted = set(args.episode_ids)
        specs = tuple(
            item for item in specs if item.episode_id in wanted
        )
    if args.episode_limit is not None:
        specs = specs[: int(args.episode_limit)]
    if args.select_only:
        manifest = _select(args, fingerprint, specs)
        print(
            json.dumps(
                {
                    "selected": len(manifest["episodes"]),
                    "golden": sum(
                        1
                        for row in manifest["episodes"]
                        if row["golden_trace_id"]
                    ),
                },
                indent=2,
            )
        )
        return manifest

    if args.verify_service:
        service = _verify_fjsp_service(args.fjsp_service_url)
        atomic_json(output / "fjsp_service_check.json", service)

    tasks = [
        (spec.episode_id, index)
        for spec in specs
        for index in range(int(args.traces_per_episode))
    ]
    total = len(tasks)
    completed = 0

    def _report(trace):
        nonlocal completed
        completed += 1
        print(
            "[golden-trace] "
            f"{completed}/{total} "
            f"{trace['episode_identity']['episode_id']}"
            f"/t{trace['trace_index']:02d}: "
            f"status={trace['result']['terminal_status']} "
            f"makespan={trace['result']['terminal_makespan']} "
            f"switches={trace['result']['switch_count']}",
            flush=True,
        )

    if int(args.workers) == 1:
        for episode_id, index in tasks:
            _report(_run_trace(args, fingerprint, episode_id, index))
    else:
        import multiprocessing
        from concurrent.futures import (
            FIRST_COMPLETED,
            ProcessPoolExecutor,
            wait,
        )

        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=int(args.workers),
            mp_context=context,
        ) as executor:
            pending = {}
            task_iter = iter(tasks)
            for _ in range(min(int(args.workers), len(tasks))):
                episode_id, index = next(task_iter)
                pending[
                    executor.submit(
                        _run_trace, args, fingerprint, episode_id, index
                    )
                ] = (episode_id, index)
            while pending:
                done, _pending = wait(
                    pending, return_when=FIRST_COMPLETED
                )
                for future in done:
                    pending.pop(future)
                    _report(future.result())
                    try:
                        episode_id, index = next(task_iter)
                    except StopIteration:
                        continue
                    pending[
                        executor.submit(
                            _run_trace,
                            args,
                            fingerprint,
                            episode_id,
                            index,
                        )
                    ] = (episode_id, index)
    manifest = _select(args, fingerprint, specs)
    print(
        json.dumps(
            {
                "collection_fingerprint": fingerprint,
                "episodes": len(manifest["episodes"]),
                "golden": sum(
                    1
                    for row in manifest["episodes"]
                    if row["golden_trace_id"]
                ),
                "manifest_hash": manifest["manifest_hash"],
            },
            indent=2,
        )
    )
    return manifest


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--collection-round", type=int, default=1)
    parser.add_argument("--judgement-module-id", default=None)
    parser.add_argument("--traces-per-episode", type=int, default=8)
    parser.add_argument("--episode-id", dest="episode_ids", action="append")
    parser.add_argument("--episode-limit", type=int)
    parser.add_argument(
        "--sampler-mode",
        default="uniform",
        choices=["uniform", "keep_only"],
    )
    parser.add_argument(
        "--keep-probability",
        type=float,
        default=0.5,
        help="per-decision KEEP probability; otherwise a uniform "
        "admitted SWITCH is sampled",
    )
    parser.add_argument(
        "--fjsp-service-url",
        default="http://localhost:18120",
    )
    parser.add_argument("--verify-service", action="store_true")
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel trace workers (spawn pool)",
    )
    parser.add_argument("--expected-hash-seed", type=int)
    args = parser.parse_args()
    if args.traces_per_episode <= 0:
        parser.error("--traces-per-episode must be positive")
    if args.collection_round <= 0:
        parser.error("--collection-round must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if not 0.0 < args.keep_probability < 1.0:
        parser.error("--keep-probability must be in (0, 1)")
    if args.collection_round > 1 and not args.judgement_module_id:
        parser.error(
            "rounds > 1 require --judgement-module-id"
        )
    return args


if __name__ == "__main__":
    run(parse_args())
