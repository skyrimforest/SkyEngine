"""CLI: E2a paired-clone counterfactual analysis (causal chapter).

Digital-twin counterfactuals with common random numbers: from sampled
round-1 decision roots, execute KEEP versus SWITCH-then-KEEP arms on
cloned branches under the SAME exogenous tape, to terminal, and record
the individual-level paired difference Delta = J(keep) - J(switch).

Honesty boundaries (per the three-layer causal design):
  - roots and targets are restricted to CP-SAT-free traces/recipes
    (wall-clock non-determinism would break pairing);
  - the estimand is tau_{pi+}: switch once at the root, then KEEP to
    terminal — recorded explicitly per pair;
  - non-TERMINAL arms are censored: excluded from the mean Delta and
    reported as a rate.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import json
import pickle
import random
from pathlib import Path
from typing import Any

from experiment.skycausal.golden_trace.pool import (
    golden_trace_round1_recipes,
)
from experiment.skycausal.operator_contract import SwitchingCostTable
from experiment.skycausal.phase7.integrity import atomic_json
from experiment.skycausal.phase7.protocol import (
    PHASE7_TERMINAL_MAX_STEPS,
    materialize_episode,
    phase7_episode_specs,
)
from experiment.skycausal.sequential.orchestration_action import (
    OrchestrationAction,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.sequential.transition import (
    TransitionEngine,
    TransitionStatus,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COLLECTION = (
    REPO_ROOT
    / "experiment/skycausal/results/golden_trace_r1_20260826"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/e2a_paired_counterfactual_20260827"
)
E2A_SCHEMA = "skycausal.e2a-paired-counterfactual.v1"
ONLINE_RECIPE_ID = "recipe.online_nearest_resastar"
DEFAULT_TARGETS = (
    "recipe.greedy_hungarian_resastar",
    "recipe.greedy_urgency_resastar",
    "recipe.greedy_load_balance_resastar",
)


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _trace_cp_sat_free(rows) -> bool:
    for row in rows:
        if row.get("active_recipe") == ONLINE_RECIPE_ID:
            return False
        target = (row["selected_first_action"] or {}).get(
            "target_recipe"
        )
        if target and target.get("recipe_id") == ONLINE_RECIPE_ID:
            return False
    return True


def _sample_roots(
    collection: Path,
    *,
    per_family: int,
    rng: random.Random,
):
    manifest = _load(collection / "manifest.json")
    by_family: dict[str, list[dict[str, Any]]] = {}
    for episode in manifest["episodes"]:
        by_family.setdefault(episode["workload_family"], []).append(
            episode
        )
    sampled = []
    for family in sorted(by_family):
        candidates = []
        for episode in sorted(
            by_family[family], key=lambda item: item["episode_index"]
        ):
            base = collection / "episodes" / episode["episode_id"]
            for index in range(episode["trace_count"]):
                trace_dir = base / f"trace-{index:02d}"
                rows = _load(trace_dir / "decision_log.json")["rows"]
                trace = _load(trace_dir / "trace.json")
                if (
                    trace["result"]["terminal_status"] == "TERMINAL"
                    and _trace_cp_sat_free(rows)
                ):
                    candidates.append((episode, index, rows))
        rng.shuffle(candidates)
        taken = 0
        for episode, index, rows in candidates:
            if taken >= per_family:
                break
            # stratify by decision-point phase: early / mid / late
            thirds = [rows[: len(rows) // 3 + 1], rows[len(rows) // 3 + 1 : 2 * len(rows) // 3 + 1], rows[2 * len(rows) // 3 + 1 :]]
            thirds = [t for t in thirds if t]
            decision = rng.choice(thirds[taken % len(thirds)])
            root_path = (
                collection
                / "episodes"
                / episode["episode_id"]
                / f"trace-{index:02d}"
                / "decision_roots"
                / f"{rows.index(decision):04d}.pkl"
            )
            sampled.append(
                {
                    "workload_family": family,
                    "episode_id": episode["episode_id"],
                    "trace_index": index,
                    "decision_row": decision,
                    "pair_row_index": rows.index(decision),
                    "rows_len": len(rows),
                    "root_path": root_path,
                }
            )
            taken += 1
    return sampled


def _rollout(
    engine: TransitionEngine,
    node: SearchNodeState,
    action: OrchestrationAction,
    tape,
) -> dict[str, Any]:
    result = engine.transition(
        node,
        action,
        execution_steps=PHASE7_TERMINAL_MAX_STEPS,
        exogenous_tape=tape,
    )
    return {
        "status": result.status.value,
        "makespan": (
            float(result.metrics["completed_makespan"])
            if result.status is TransitionStatus.TERMINAL
            and "completed_makespan" in result.metrics
            else None
        ),
        "final_step": result.child_state.physical_step
        if result.child_state is not None
        else node.physical_step,
    }


def run(args) -> dict[str, Any]:
    collection = Path(args.collection)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    catalog = SolverCatalog.from_runtime_factories()
    recipes = {
        recipe.recipe_id: recipe
        for recipe in golden_trace_round1_recipes()
    }
    targets = [tid for tid in args.targets.split(",") if tid]
    unknown = set(targets) - set(recipes)
    if unknown:
        raise SystemExit(f"unknown target recipes: {sorted(unknown)}")
    specs = {spec.episode_id: spec for spec in phase7_episode_specs()}
    rng = random.Random(args.seed)
    samples = _sample_roots(
        collection, per_family=args.per_family, rng=rng
    )
    cost_table = SwitchingCostTable()
    pairs = []
    completed = 0
    for index, sample in enumerate(samples):
        spec = specs[sample["episode_id"]]
        active_id = sample["decision_row"]["active_recipe"]
        if active_id not in recipes:
            continue
        env, tape, _root, _identity = materialize_episode(
            spec, catalog=catalog, active_recipe=recipes[active_id]
        )
        artifact = pickle.loads(
            sample["root_path"].read_bytes()
        )
        node = SearchNodeState.from_artifact(artifact)
        engine = TransitionEngine(env_template=env, catalog=catalog)
        with redirect_stdout(io.StringIO()):
            keep_arm = _rollout(
                engine, node, OrchestrationAction.keep(), tape
            )
            switch_arms = {}
            for target_id in targets:
                if target_id == active_id:
                    continue
                switch_arms[target_id] = _rollout(
                    engine,
                    node,
                    OrchestrationAction.switch(recipes[target_id]),
                    tape,
                )
        record = {
            "pair_row_index": sample["pair_row_index"],
            "rows_len": sample["rows_len"],
            "workload_family": sample["workload_family"],
            "episode_id": sample["episode_id"],
            "trace_index": sample["trace_index"],
            "physical_step": sample["decision_row"]["physical_step"],
            "active_recipe": active_id,
            "keep_arm": keep_arm,
            "switch_arms": switch_arms,
            "estimand": "tau_switch_then_keep",
        }
        record["deltas"] = {
            target_id: (
                keep_arm["makespan"] - arm["makespan"]
                if keep_arm["makespan"] is not None
                and arm["makespan"] is not None
                and arm["status"] == "TERMINAL"
                else None
            )
            for target_id, arm in switch_arms.items()
        }
        pairs.append(record)
        completed += 1
        pos = sum(
            1 for value in record["deltas"].values()
            if value is not None and value > 0
        )
        tot = sum(1 for v in record["deltas"].values() if v is not None)
        print(
            "[e2a] "
            f"{completed}/{len(samples)} "
            f"{sample['workload_family']}/"
            f"{sample['episode_id']}/step"
            f"{sample['decision_row']['physical_step']}: "
            f"switch-better {pos}/{tot}",
            flush=True,
        )
    all_deltas = [
        value
        for record in pairs
        for value in record["deltas"].values()
        if value is not None
    ]
    censored = sum(
        1
        for record in pairs
        for value in record["deltas"].values()
        if value is None
    )
    by_phase: dict[str, list[float]] = {"early": [], "mid": [], "late": []}
    for record in pairs:
        position = record["pair_row_index"] / max(
            record["rows_len"], 1
        )
        phase = "early" if position < 1 / 3 else (
            "mid" if position < 2 / 3 else "late"
        )
        for value in record["deltas"].values():
            if value is not None:
                by_phase[phase].append(value)
    phase_stats = {
        phase: {
            "n": len(values),
            "delta_mean": (
                round(sum(values) / len(values), 2) if values else None
            ),
            "share_switch_better": (
                round(
                    sum(1 for v in values if v > 0) / len(values), 3
                )
                if values
                else None
            ),
        }
        for phase, values in by_phase.items()
    }
    summary = {
        "schema_version": E2A_SCHEMA,
        "collection_dir": str(collection),
        "sampled_roots": len(samples),
        "pairs": len(pairs),
        "targets": targets,
        "delta_count": len(all_deltas),
        "censored_arms": censored,
        "delta_mean": (
            round(sum(all_deltas) / len(all_deltas), 2)
            if all_deltas
            else None
        ),
        "delta_median": (
            sorted(all_deltas)[len(all_deltas) // 2]
            if all_deltas
            else None
        ),
        "share_switch_better": (
            round(
                sum(1 for v in all_deltas if v > 0) / len(all_deltas), 3
            )
            if all_deltas
            else None
        ),
        "by_decision_phase": phase_stats,
        "estimand": "tau_switch_then_keep (single switch at root, "
        "KEEP to terminal, same tape)",
        "exclusions": "CP-SAT roots and targets (pairing discipline)",
    }
    report = {
        "summary": summary,
        "pairs": pairs,
    }
    report["report_hash"] = canonical_hash(report)
    atomic_json(output / "e2a_report.json", report)
    atomic_json(
        output / "e2a_summary.json",
        {**summary, "report": str(output / "e2a_report.json")},
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", type=Path, default=DEFAULT_COLLECTION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-family", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2901)
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
