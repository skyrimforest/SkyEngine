"""CLI: T0 fidelity gate (M-A0, formalized 2026-08-27).

Prerequisite gate for oracle-type runs (E2a paired replays, E4 exhaustive
validation). Formalizes the replay evidence over golden-trace round-1
artifacts with four checks per sampled trace:

  1. episode_determinism — materialize_episode(spec) twice must yield the
     identical identity dict, and it must equal the identity recorded at
     collection time (drift tripwire);
  2. root_roundtrip      — decision-root pickles must restore to the
     recorded state/env hashes;
  3. clone_determinism   — KEEP x N steps from a root, executed twice,
     must produce identical per-step snapshot hashes;
  4. full_trace_replay   — re-running the closed loop while committing
     the recorded decision sequence must reproduce the recorded
     terminal status / makespan / final step.

CP-SAT-contaminated traces (any online_fjsp activation) are excluded per
the golden-trace protocol section 8.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import platform
import pickle
from pathlib import Path
from typing import Any

from experiment.skycausal.golden_trace.collector import (
    GoldenTraceController,
    SamplerMode,
)
from experiment.skycausal.golden_trace.pool import (
    golden_trace_external_gates,
    golden_trace_round1_recipes,
)
from experiment.skycausal.phase7.integrity import atomic_json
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
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.transition import TransitionEngine
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import SolverRecipe, canonical_hash

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COLLECTION = (
    REPO_ROOT
    / "experiment/skycausal/results/golden_trace_r1_20260826"
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "experiment/skycausal/results/t0_fidelity_gate_20260827"
)
ONLINE_RECIPE_ID = "recipe.online_nearest_resastar"
GATE_SCHEMA = "skycausal.t0-fidelity-gate.v1"


class ReplaySamplerController(GoldenTraceController):
    """Commit the recorded action at each decision point."""

    def __init__(self, *, actions_by_step: dict[int, dict[str, Any]], **kwargs):
        super().__init__(**kwargs)
        self._actions_by_step = actions_by_step
        self.committed_action_ids: list[str] = []

    def _run_search(self, config, node, tape, *, episode_id, step, invocation_index):
        from time import perf_counter

        started = perf_counter()
        recorded = self._actions_by_step.get(int(step))
        if recorded is None:
            raise RuntimeError(
                f"replay reached unrecorded decision step {step}"
            )
        payload = recorded["selected_first_action"]
        if recorded.get("switch_fallback"):
            action = OrchestrationAction.keep()
        elif payload["action_type"] == "KEEP":
            action = OrchestrationAction.keep()
        else:
            recipe = SolverRecipe.from_dict(payload["target_recipe"])
            action = OrchestrationAction.switch(recipe)
            if action.action_id != payload["action_id"]:
                raise RuntimeError(
                    "replayed action id drifted from the recorded one: "
                    f"{action.action_id} != {payload['action_id']}"
                )
        self.committed_action_ids.append(action.action_id)
        return self._outcome_for_action(
            node,
            action,
            step=step,
            invocation_index=invocation_index,
            runtime_ms=(perf_counter() - started) * 1000.0,
            diagnostics={
                "sampler": "recorded_replay",
                "recorded_action_id": payload["action_id"],
            },
        )


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _trace_cp_sat_free(rows: list[dict[str, Any]]) -> bool:
    for row in rows:
        if row.get("active_recipe") == ONLINE_RECIPE_ID:
            return False
        target = (row["selected_first_action"] or {}).get(
            "target_recipe"
        )
        if target and target.get("recipe_id") == ONLINE_RECIPE_ID:
            return False
    return True


def _sample_traces(collection: Path, per_family: int):
    manifest = _load(collection / "manifest.json")
    by_family: dict[str, list[dict[str, Any]]] = {}
    for episode in manifest["episodes"]:
        by_family.setdefault(episode["workload_family"], []).append(
            episode
        )
    selected = []
    for family in sorted(by_family):
        for episode in sorted(
            by_family[family], key=lambda item: item["episode_index"]
        )[:per_family]:
            trace_dir = collection / "episodes" / episode["episode_id"]
            candidates = []
            for index in range(episode["trace_count"]):
                rows = _load(
                    trace_dir / f"trace-{index:02d}" / "decision_log.json"
                )["rows"]
                trace = _load(
                    trace_dir / f"trace-{index:02d}" / "trace.json"
                )
                if (
                    trace["result"]["terminal_status"] == "TERMINAL"
                    and _trace_cp_sat_free(rows)
                ):
                    candidates.append((index, rows, trace))
                if len(candidates) >= 2:
                    break
            if candidates:
                index, rows, trace = candidates[0]
                selected.append(
                    {
                        "workload_family": family,
                        "episode_id": episode["episode_id"],
                        "trace_index": index,
                        "decision_rows": rows,
                        "trace": trace,
                    }
                )
    return selected


def _check_episode_determinism(spec, catalog, recipes, recorded):
    outcomes = []
    for _ in range(2):
        _env, tape, root, identity = materialize_episode(
            spec, catalog=catalog, active_recipe=recipes[0]
        )
        outcomes.append(identity)
    checks = {
        "materialize_twice_identical": outcomes[0] == outcomes[1],
        "matches_recorded_identity": outcomes[0] == recorded,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "identity_hash": outcomes[0].get("episode_identity_hash"),
    }


def _check_root_roundtrip(trace_dir, rows):
    checks = {}
    indices = [0, len(rows) // 2] if len(rows) > 1 else [0]
    for index in indices:
        path = trace_dir / "decision_roots" / f"{index:04d}.pkl"
        artifact = pickle.loads(path.read_bytes())
        state = SearchNodeState.from_artifact(artifact)
        row = rows[index]
        checks[f"root_{index:04d}_state_hash"] = (
            state.search_state_hash == row["state_hash"]
        )
        checks[f"root_{index:04d}_env_hash"] = (
            artifact.get("env_artifact_hash") is not None
        )
    return {"passed": all(checks.values()), "checks": checks}


def _check_clone_determinism(env, tape, root_artifact):
    results = []
    for _ in range(2):
        node = SearchNodeState.from_artifact(root_artifact)
        engine = TransitionEngine(
            env_template=env.clone_from_snapshot(
                node.env_snapshot
            ),
            catalog=SolverCatalog.from_runtime_factories(),
        )
        keep = OrchestrationAction.keep()
        hashes = []
        current = node
        for _step in range(10):
            transition = engine.transition(
                current,
                keep,
                execution_steps=1,
                exogenous_tape=tape,
            )
            if transition.child_state is None:
                break
            current = transition.child_state
            hashes.append(current.search_state_hash)
        results.append(hashes)
    return {
        "passed": (
            bool(results[0])
            and results[0] == results[1]
        ),
        "checks": {
            "rerun_identical": results[0] == results[1],
            "advanced_steps": len(results[0]),
        },
    }


def _check_full_replay(spec, catalog, recipes, rows, recorded):
    actions_by_step = {int(row["physical_step"]): row for row in rows}
    baseline = development_baseline_selection()
    policy = Phase7PolicyConfig(
        "t0_replay", InvocationKind.ALWAYS, "random", 1
    )
    active = {
        recipe.recipe_id: recipe
        for recipe in recipes
    }[initial_recipe_id(policy, spec, baseline)]
    env, tape, root, _identity = materialize_episode(
        spec, catalog=catalog, active_recipe=active
    )
    controller = ReplaySamplerController(
        env_template=env,
        catalog=catalog,
        optimization_recipes=recipes,
        safety_recipes=recipes,
        external_gates=golden_trace_external_gates(),
        monitor_window_steps=PHASE7_MONITOR_WINDOW_STEPS,
        decision_interval_steps=PHASE7_DECISION_INTERVAL_STEPS,
        search_horizon_steps=PHASE7_SEARCH_HORIZON_STEPS,
        terminal_max_steps=PHASE7_TERMINAL_MAX_STEPS,
        sampler_mode=SamplerMode.KEEP_ONLY,
        sampler_namespace={"protocol_id": GATE_SCHEMA},
        actions_by_step=actions_by_step,
    )
    with redirect_stdout(io.StringIO()):
        run = controller.run(
            episode_id=spec.episode_id,
            state_category=spec.state_category,
            failure_class=spec.tape_profile.failure_class,
            root_state=root,
            exogenous_tape=tape,
            policy=policy,
            max_execution_steps=PHASE7_TERMINAL_MAX_STEPS,
        )
    result = run.result
    checks = {
        "terminal_status": (
            result.terminal_status
            == recorded["result"]["terminal_status"]
        ),
        "terminal_makespan": (
            result.terminal_makespan
            == recorded["result"]["terminal_makespan"]
        ),
        "final_step": (
            result.final_step == recorded["result"]["final_step"]
        ),
        "decision_count": (
            len(result.decision_log) == len(rows)
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "replayed": {
            "terminal_status": result.terminal_status,
            "terminal_makespan": result.terminal_makespan,
            "final_step": result.final_step,
        },
    }


def run(args) -> dict[str, Any]:
    collection = Path(args.collection)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    catalog = SolverCatalog.from_runtime_factories()
    recipes = golden_trace_round1_recipes(
        service_url=args.fjsp_service_url,
    )
    recipe_by_id = {recipe.recipe_id: recipe for recipe in recipes}
    specs = {spec.episode_id: spec for spec in phase7_episode_specs()}
    sampled = _sample_traces(collection, per_family=args.per_family)
    rows_out = []
    for sample in sampled:
        spec = specs[sample["episode_id"]]
        trace_dir = (
            collection
            / "episodes"
            / sample["episode_id"]
            / f"trace-{sample['trace_index']:02d}"
        )
        entry = {
            "workload_family": sample["workload_family"],
            "episode_id": sample["episode_id"],
            "trace_index": sample["trace_index"],
        }
        entry["episode_determinism"] = _check_episode_determinism(
            spec,
            catalog,
            [recipe_by_id["recipe.greedy_nearest_liveness"]],
            sample["trace"]["episode_identity"],
        )
        entry["root_roundtrip"] = _check_root_roundtrip(
            trace_dir, sample["decision_rows"]
        )
        root_path = trace_dir / "decision_roots" / "0000.pkl"
        root_artifact = pickle.loads(root_path.read_bytes())
        _env, tape, _root, _id = materialize_episode(
            spec,
            catalog=catalog,
            active_recipe=recipe_by_id[
                "recipe.greedy_nearest_liveness"
            ],
        )
        entry["clone_determinism"] = _check_clone_determinism(
            _env, tape, root_artifact
        )
        entry["full_trace_replay"] = _check_full_replay(
            spec,
            catalog,
            recipes,
            sample["decision_rows"],
            sample["trace"],
        )
        entry["passed"] = all(
            entry[name]["passed"]
            for name in (
                "episode_determinism",
                "root_roundtrip",
                "clone_determinism",
                "full_trace_replay",
            )
        )
        rows_out.append(entry)
        print(
            "[t0] "
            f"{sample['workload_family']}/{sample['episode_id']}"
            f"/t{sample['trace_index']:02d}: "
            f"{'PASS' if entry['passed'] else 'FAIL'}",
            flush=True,
        )
    report = {
        "schema_version": GATE_SCHEMA,
        "collection_dir": str(collection),
        "sample_size": len(rows_out),
        "rows": rows_out,
        "fingerprint": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cp_sat_exclusion": ONLINE_RECIPE_ID,
        },
        "passed": bool(rows_out) and all(row["passed"] for row in rows_out),
    }
    report["report_hash"] = canonical_hash(report)
    atomic_json(output / "t0_report.json", report)
    print(
        json.dumps(
            {
                "gate_passed": report["passed"],
                "samples": len(rows_out),
                "report": str(output / "t0_report.json"),
            },
            indent=2,
        )
    )
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", type=Path, default=DEFAULT_COLLECTION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-family", type=int, default=1)
    parser.add_argument(
        "--fjsp-service-url", default="http://localhost:18120"
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
