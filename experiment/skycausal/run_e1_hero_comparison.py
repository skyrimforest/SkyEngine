"""CLI: E1 closed-loop method comparison (paper tables T1/T2/T5/T7).

Runs the frozen Phase-7 closed loop for each method over the 72 episode
specs with strict pairing (same episode materialisation, same initial
recipe, same tapes). Methods:

  fixed_never        baseline 1: never switch (current recipe all along)
  oneshot_uniform    passing bar: one-shot uniform shallow search (b16)
  hero_v0            ours: RULE_TRIGGER_V1 + uniform evaluation kernel +
                     LCB(G) > tau switching with the M-C0 cost table
  static_map         baseline 2: per-workload best fixed recipe (from the
                     round-1 golden manifests; falls back to current)

Reference (not a baseline): golden trace round-1 values, read from the
collection manifest and reported alongside without entering paired
method comparisons.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import pickle
import hashlib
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
from experiment.skycausal.hero import (
    HeroV0Controller,
    HeroV0bController,
)
from experiment.skycausal.operator_contract import SwitchingCostTable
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
    REPO_ROOT / "experiment/skycausal/results/e1_hero_v0_20260827"
)
DEFAULT_COLLECTION = (
    REPO_ROOT
    / "experiment/skycausal/results/golden_trace_r1_20260826"
)
DEFAULT_CONTRACT = (
    REPO_ROOT
    / "experiment/skycausal/results/mc0_contract_20260827/contract.json"
)
E1_SCHEMA = "skycausal.e1-method-run.v1"
METHOD_IDS = (
    "fixed_never",
    "oneshot_uniform",
    "hero_v0",
    "hero_v0b",
    "static_map",
)


def _atomic_pickle(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = pickle.dumps(value, protocol=4)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return hashlib.sha256(payload).hexdigest()


def _tau_from_method(method: str) -> float | None:
    if method.startswith("hero_v0b_tau"):
        try:
            return float(method.split("tau", 1)[1])
        except ValueError:
            return None
    return None


def _policy_for(method: str) -> Phase7PolicyConfig:
    if method == "fixed_never":
        return Phase7PolicyConfig(
            "e1_fixed_never", InvocationKind.NEVER, None, None
        )
    if method == "oneshot_uniform":
        return Phase7PolicyConfig(
            "e1_oneshot_uniform",
            InvocationKind.ONCE,
            "uniform",
            16,
        )
    if method == "hero_v0":
        return Phase7PolicyConfig(
            "e1_hero_v0",
            InvocationKind.RULE_TRIGGER_V1,
            "uniform",
            16,
        )
    if method == "hero_v0b" or method.startswith("hero_v0b_tau"):
        return Phase7PolicyConfig(
            "e1_" + method,
            InvocationKind.ONCE,
            "uniform",
            16,
        )
    if method == "static_map":
        return Phase7PolicyConfig(
            "e1_static_map", InvocationKind.NEVER, None, None
        )
    raise ValueError(f"unknown method: {method}")


def _static_recipe_map(collection: Path) -> dict[str, str]:
    """Per-workload best fixed recipe from round-1 golden traces."""

    manifest = json.loads(
        (collection / "manifest.json").read_text(encoding="utf-8")
    )
    best: dict[str, dict[str, float]] = {}
    for episode in manifest["episodes"]:
        trace_dir = (
            collection
            / "episodes"
            / episode["episode_id"]
            / f"trace-{int(episode['golden_trace_id'].rsplit('-t', 1)[-1]):02d}"
        )
        rows = json.loads(
            (trace_dir / "decision_log.json").read_text(encoding="utf-8")
        )["rows"]
        recipe_counts: dict[str, int] = {}
        for row in rows:
            recipe_id = row.get("active_recipe")
            if recipe_id:
                recipe_counts[recipe_id] = (
                    recipe_counts.get(recipe_id, 0) + 1
                )
        if not recipe_counts:
            continue
        winner = max(recipe_counts, key=recipe_counts.get)
        family = episode["workload_family"]
        slot = best.setdefault(family, {})
        slot[winner] = slot.get(winner, 0.0) + float(
            episode["golden_evaluation_makespan"]
        )
    mapping = {}
    for family, scores in best.items():
        mapping[family] = min(scores, key=scores.get)
    return mapping


def _fingerprint(args, recipes, static_map) -> str:
    return canonical_hash(
        {
            "schema": E1_SCHEMA,
            "methods": args.methods,
            "recipe_hashes": [r.recipe_hash for r in recipes],
            "static_map": static_map,
            "terminal_max_steps": PHASE7_TERMINAL_MAX_STEPS,
            "budget": 16,
        }
    )


def _write_run(
    output: Path,
    *,
    fingerprint: str,
    method: str,
    episode_identity: dict[str, Any],
    run,
    fallback_engine,
) -> dict[str, Any]:
    run_dir = (
        output
        / "episodes"
        / episode_identity["episode_id"]
        / method
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    admitted_by_step = {
        row["step"]: row["result"]["diagnostics"].get(
            "admitted_action_ids"
        )
        for row in run.search_calls
    }
    fallback_by_step = {
        row["step"]: row for row in fallback_engine.fallbacks
    }
    decision_rows = []
    for index, row in enumerate(run.result.decision_log):
        enriched = deepcopy(dict(row))
        enriched["admitted_action_ids"] = admitted_by_step.get(
            row["physical_step"]
        )
        if row["physical_step"] in fallback_by_step:
            enriched["switch_fallback"] = fallback_by_step[
                row["physical_step"]
            ]
        snapshot_path = run_dir / "decision_roots" / f"{index:04d}.pkl"
        digest = _atomic_pickle(
            snapshot_path, run.decision_snapshots[index]
        )
        enriched["root_snapshot_path"] = str(
            snapshot_path.relative_to(run_dir)
        )
        enriched["root_snapshot_sha256"] = digest
        decision_rows.append(enriched)
    search_rows = []
    for index, raw in enumerate(run.search_calls):
        row = deepcopy(dict(raw))
        row.pop("root_snapshot", None)
        call_path = run_dir / "search_calls" / f"{index:04d}.json"
        atomic_json(call_path, row)
        search_rows.append(
            {
                "step": row["step"],
                "path": str(call_path.relative_to(run_dir)),
            }
        )
    full = run.result.to_dict()
    trajectory = full.pop("trajectory")
    full.pop("decision_log")
    atomic_json(
        run_dir / "decision_log.json",
        {
            "schema_version": E1_SCHEMA,
            "collection_fingerprint": fingerprint,
            "rows": decision_rows,
        },
    )
    atomic_json(
        run_dir / "trajectory_metrics.json",
        {
            "schema_version": E1_SCHEMA,
            "collection_fingerprint": fingerprint,
            "rows": trajectory,
        },
    )
    payload = {
        "schema_version": E1_SCHEMA,
        "collection_fingerprint": fingerprint,
        "method": method,
        "episode_identity": episode_identity,
        "result": full,
        "fallback_count": fallback_engine.fallback_count,
        "search_calls": search_rows,
    }
    atomic_json(run_dir / "run.json", payload)
    return payload


def _run_pair(args, fingerprint: str, static_map, episode_id: str, method: str):
    output = Path(args.output)
    run_path = (
        output / "episodes" / episode_id / method / "run.json"
    )
    if run_path.exists():
        payload = json.loads(run_path.read_text(encoding="utf-8"))
        if payload.get("collection_fingerprint") == fingerprint:
            return payload
        raise ValueError(f"stale E1 artifact: {run_path}")
    spec = next(
        item
        for item in phase7_episode_specs()
        if item.episode_id == episode_id
    )
    catalog = SolverCatalog.from_runtime_factories()
    recipes = golden_trace_round1_recipes(
        service_url=args.fjsp_service_url,
    )
    recipe_by_id = {recipe.recipe_id: recipe for recipe in recipes}
    policy = _policy_for(method)
    baseline = development_baseline_selection()
    initial_id = initial_recipe_id(policy, spec, baseline)
    if method == "static_map":
        initial_id = static_map.get(
            spec.workload.family, initial_id
        )
    active_recipe = recipe_by_id[initial_id]
    env, tape, root, identity = materialize_episode(
        spec, catalog=catalog, active_recipe=active_recipe
    )
    common = dict(
        env_template=env,
        catalog=catalog,
        optimization_recipes=recipes,
        safety_recipes=recipes,
        external_gates=golden_trace_external_gates(),
        monitor_window_steps=PHASE7_MONITOR_WINDOW_STEPS,
        decision_interval_steps=PHASE7_DECISION_INTERVAL_STEPS,
        search_horizon_steps=PHASE7_SEARCH_HORIZON_STEPS,
        terminal_max_steps=PHASE7_TERMINAL_MAX_STEPS,
        sampler_namespace={
            "protocol_id": E1_SCHEMA,
            "method": method,
            "episode_id": episode_id,
        },
    )
    if method in {"hero_v0", "hero_v0b"} or method.startswith(
        "hero_v0b_tau"
    ):
        contract = json.loads(
            Path(args.contract).read_text(encoding="utf-8")
        )
        cost_table = SwitchingCostTable(
            lambda_steps_per_ms=contract["switching_cost"][
                "lambda_steps_per_ms"
            ],
            disruption_steps=contract["switching_cost"][
                "disruption_steps"
            ],
            measured_switch_ms_by_recipe=contract["switching_cost"][
                "measured_switch_ms_by_recipe"
            ],
        )
        controller_class = (
            HeroV0bController
            if method == "hero_v0b" or method.startswith("hero_v0b_tau")
            else HeroV0Controller
        )
        tau_override = _tau_from_method(method)
        controller = controller_class(
            cost_table=cost_table,
            lcb_z=contract["decision_rule_defaults"]["lcb_z"],
            tau_steps=(
                tau_override
                if tau_override is not None
                else contract["decision_rule_defaults"]["tau_steps"]
            ),
            **common,
        )
    elif method == "oneshot_uniform":
        # the passing bar must run the REAL one-shot uniform search:
        # the frozen Phase-7 controller commits the searcher's own
        # best action instead of force-keeping
        from experiment.skycausal.phase7.controller import (
            Phase7OnlineOrchestrationController,
        )

        controller = Phase7OnlineOrchestrationController(
            env_template=common["env_template"],
            catalog=common["catalog"],
            optimization_recipes=common["optimization_recipes"],
            safety_recipes=common["safety_recipes"],
            external_gates=common["external_gates"],
            monitor_window_steps=common["monitor_window_steps"],
            decision_interval_steps=common["decision_interval_steps"],
            search_horizon_steps=common["search_horizon_steps"],
            terminal_max_steps=common["terminal_max_steps"],
        )
    else:
        controller = GoldenTraceController(
            sampler_mode=SamplerMode.KEEP_ONLY,
            **common,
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
    return _write_run(
        output,
        fingerprint=fingerprint,
        method=method,
        episode_identity=identity,
        run=episode_run,
        fallback_engine=fallback_engine,
    )


def _select(args, fingerprint: str, specs, static_map) -> dict[str, Any]:
    output = Path(args.output)
    golden = json.loads(
        (Path(args.collection) / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    golden_by_episode = {
        episode["episode_id"]: episode["golden_evaluation_makespan"]
        for episode in golden["episodes"]
    }
    rows = []
    for spec in specs:
        row = {
            "episode_id": spec.episode_id,
            "workload_family": spec.workload.family,
            "golden_reference": golden_by_episode.get(spec.episode_id),
            "methods": {},
        }
        for method in args.methods:
            run_path = (
                output / "episodes" / spec.episode_id / method / "run.json"
            )
            if not run_path.exists():
                continue
            payload = json.loads(run_path.read_text(encoding="utf-8"))
            result = payload["result"]
            row["methods"][method] = {
                "terminal_status": result["terminal_status"],
                "makespan": result["terminal_makespan"],
                "evaluation_makespan": result["evaluation_makespan"],
                "switch_count": result["switch_count"],
                "search_runtime_ms": result["search_runtime_ms"],
                "simulated_steps": result["simulated_steps"],
                "fallback_count": payload["fallback_count"],
            }
        rows.append(row)
    manifest = {
        "schema_version": "skycausal.e1-manifest.v1",
        "collection_fingerprint": fingerprint,
        "methods": list(args.methods),
        "static_map": static_map,
        "rows": rows,
    }
    manifest["manifest_hash"] = canonical_hash(manifest)
    atomic_json(output / "manifest.json", manifest)
    return manifest


def run(args) -> dict[str, Any]:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    recipes = golden_trace_round1_recipes(
        service_url=args.fjsp_service_url,
    )
    static_map = _static_recipe_map(Path(args.collection))
    fingerprint = _fingerprint(args, recipes, static_map)
    specs = phase7_episode_specs()
    if args.episode_ids:
        wanted = set(args.episode_ids)
        specs = tuple(
            item for item in specs if item.episode_id in wanted
        )
    if args.per_family:
        seen = set()
        picked = []
        for spec in specs:
            if spec.workload.family not in seen:
                picked.append(spec)
                seen.add(spec.workload.family)
        specs = tuple(picked)
    if args.episode_limit is not None:
        specs = specs[: int(args.episode_limit)]
    if args.select_only:
        manifest = _select(args, fingerprint, specs, static_map)
        print(json.dumps(_summary(manifest), indent=2))
        return manifest

    tasks = [
        (spec.episode_id, method)
        for spec in specs
        for method in args.methods
    ]
    completed = 0

    def _report(payload):
        nonlocal completed
        completed += 1
        result = payload["result"]
        print(
            "[e1] "
            f"{completed}/{len(tasks)} "
            f"{payload['episode_identity']['episode_id']}"
            f"/{payload['method']}: "
            f"status={result['terminal_status']} "
            f"makespan={result['terminal_makespan']} "
            f"switches={result['switch_count']} "
            f"search_ms={result['search_runtime_ms']:.0f}",
            flush=True,
        )

    if int(args.workers) == 1:
        for episode_id, method in tasks:
            _report(
                _run_pair(
                    args, fingerprint, static_map, episode_id, method
                )
            )
    else:
        import multiprocessing
        from concurrent.futures import (
            FIRST_COMPLETED,
            ProcessPoolExecutor,
            wait,
        )

        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=int(args.workers), mp_context=context
        ) as executor:
            pending = {}
            task_iter = iter(tasks)
            for _ in range(min(int(args.workers), len(tasks))):
                episode_id, method = next(task_iter)
                pending[
                    executor.submit(
                        _run_pair,
                        args,
                        fingerprint,
                        static_map,
                        episode_id,
                        method,
                    )
                ] = (episode_id, method)
            while pending:
                done, _pending = wait(
                    pending, return_when=FIRST_COMPLETED
                )
                for future in done:
                    pending.pop(future)
                    _report(future.result())
                    try:
                        episode_id, method = next(task_iter)
                    except StopIteration:
                        continue
                    pending[
                        executor.submit(
                            _run_pair,
                            args,
                            fingerprint,
                            static_map,
                            episode_id,
                            method,
                        )
                    ] = (episode_id, method)
    manifest = _select(args, fingerprint, specs, static_map)
    print(json.dumps(_summary(manifest), indent=2))
    return manifest


def _summary(manifest) -> dict[str, Any]:
    methods = manifest["methods"]
    summary: dict[str, Any] = {}
    for method in methods:
        values = [
            row["methods"][method]["evaluation_makespan"]
            for row in manifest["rows"]
            if method in row["methods"]
        ]
        if values:
            summary[method] = {
                "n": len(values),
                "mean_eval_makespan": round(
                    sum(values) / len(values), 1
                ),
            }
    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--collection", type=Path, default=DEFAULT_COLLECTION)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument(
        "--methods",
        default=",".join(METHOD_IDS),
        help="comma separated method ids",
    )
    parser.add_argument("--episode-id", dest="episode_ids", action="append")
    parser.add_argument("--per-family", action="store_true")
    parser.add_argument("--episode-limit", type=int)
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--fjsp-service-url", default="http://localhost:18120"
    )
    args = parser.parse_args()
    args.methods = [
        item for item in args.methods.split(",") if item
    ]
    unknown = set(args.methods) - set(METHOD_IDS)
    unknown = {
        item
        for item in unknown
        if not item.startswith("hero_v0b_tau")
    }
    if unknown:
        parser.error(f"unknown methods: {sorted(unknown)}")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
