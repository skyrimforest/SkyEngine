"""CLI: E4 consistency check — timed ranking vs exhaustive first-action truth.

For a sample of frozen decision roots: evaluate EVERY admitted in-process
first action on the same tape (switch-then-KEEP to terminal) as the
exhaustive ground truth, then run the hero's budget-16 timed uniform
evaluation at the same root and compare the two first-action rankings
(Spearman + top-1/top-3 agreement). CP-SAT excluded per pairing
discipline.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import json
import pickle
from pathlib import Path

import numpy as np

from experiment.skycausal.budgeted_search.budget import SearchBudget
from experiment.skycausal.counterfactual_evaluation import RolloutConfig
from experiment.skycausal.golden_trace.pool import (
    golden_trace_round1_recipes,
)
from experiment.skycausal.phase6.search.live_budgeted_backend import (
    LiveUniformSearch,
)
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
RESULTS = REPO_ROOT / "experiment/skycausal/results"
DEFAULT_OUTPUT = RESULTS / "e4_consistency_20260827"
SCHEMA = "skycausal.e4-consistency.v1"
ONLINE_RECIPE_ID = "recipe.online_nearest_resastar"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _spearman(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


def _sample_roots(collection: Path, count: int):
    e2a = _load(RESULTS / "e2a_full_20260827/e2a_report.json")
    picked = []
    for record in e2a["pairs"]:
        if len(picked) >= count:
            break
        log_dir = (
            collection
            / "episodes"
            / record["episode_id"]
            / f"trace-{record['trace_index']:02d}"
        )
        rows = _load(log_dir / "decision_log.json")["rows"]
        row = next(
            (
                row
                for row in rows
                if row["physical_step"] == record["physical_step"]
            ),
            None,
        )
        if row is None or row.get("active_recipe") == ONLINE_RECIPE_ID:
            continue
        index = rows.index(row)
        picked.append(
            {
                "workload_family": record["workload_family"],
                "episode_id": record["episode_id"],
                "trace_index": record["trace_index"],
                "row": row,
                "root_path": (
                    log_dir / "decision_roots" / f"{index:04d}.pkl"
                ),
            }
        )
    return picked


def run(args) -> dict:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    catalog = SolverCatalog.from_runtime_factories()
    recipes = {
        recipe.recipe_id: recipe
        for recipe in golden_trace_round1_recipes()
    }
    specs = {spec.episode_id: spec for spec in phase7_episode_specs()}
    samples = _sample_roots(
        RESULTS / "golden_trace_r1_20260826", args.roots
    )
    rows = []
    for sample in samples:
        spec = specs[sample["episode_id"]]
        active_id = sample["row"]["active_recipe"]
        env, tape, _root, _identity = materialize_episode(
            spec, catalog=catalog, active_recipe=recipes[active_id]
        )
        node = SearchNodeState.from_artifact(
            pickle.loads(sample["root_path"].read_bytes())
        )
        engine = TransitionEngine(env_template=env, catalog=catalog)

        # exhaustive first-action ground truth (in-process targets only)
        truth = {}
        with redirect_stdout(io.StringIO()):
            keep = engine.transition(
                node,
                OrchestrationAction.keep(),
                execution_steps=PHASE7_TERMINAL_MAX_STEPS,
                exogenous_tape=tape,
            )
            truth["KEEP"] = (
                float(keep.metrics["completed_makespan"])
                if keep.status is TransitionStatus.TERMINAL
                else None
            )
            for recipe_id, recipe in sorted(recipes.items()):
                if recipe_id in {active_id, ONLINE_RECIPE_ID}:
                    continue
                arm = engine.transition(
                    node,
                    OrchestrationAction.switch(recipe),
                    execution_steps=PHASE7_TERMINAL_MAX_STEPS,
                    exogenous_tape=tape,
                )
                truth[recipe_id] = (
                    float(arm.metrics["completed_makespan"])
                    if arm.status is TransitionStatus.TERMINAL
                    else None
                )

        # hero timed evaluation at the same root
        with redirect_stdout(io.StringIO()):
            searcher = LiveUniformSearch()
            outcome = searcher.search(
                node,
                transition_engine=engine,
                candidate_policy=(
                    __import__(
                        "experiment.skycausal.sequential."
                        "sequential_admission",
                        fromlist=["SequentialAdmissionPolicy"],
                    ).SequentialAdmissionPolicy(
                        catalog=catalog, env_template=env
                    )
                ),
                candidate_recipes=tuple(recipes.values()),
                exogenous_tape=tape,
                budget=SearchBudget(max_rollouts=args.budget),
                seed=2904,
                decision_interval_steps=50,
                terminal_max_steps=PHASE7_TERMINAL_MAX_STEPS,
            )
        timed = {}
        for path in outcome.evaluations:
            group = timed.setdefault(path.first_action_id, [])
            group.append(path.evaluation_cost)
        timed_mean = {
            key: float(np.mean(values))
            for key, values in timed.items()
        }

        # compare rankings over targets evaluated by BOTH views,
        # keyed by recipe id (KEEP included)
        def recipe_of(action_id: str):
            parts = action_id.split(":")
            return "KEEP" if parts[0].upper() == "KEEP" else parts[1]

        timed_by_recipe = {
            recipe_of(key): value for key, value in timed_mean.items()
        }
        common = sorted(
            key
            for key in truth
            if truth[key] is not None and key in timed_by_recipe
        )
        truth_rank = [truth[key] for key in common]
        timed_rank = [timed_by_recipe[key] for key in common]
        truth_order = sorted(common, key=lambda k: truth[k])
        timed_order = sorted(common, key=lambda k: timed_by_recipe[k])
        rows.append(
            {
                "workload_family": sample["workload_family"],
                "episode_id": sample["episode_id"],
                "physical_step": sample["row"]["physical_step"],
                "common_targets": len(common),
                "spearman": round(
                    _spearman(truth_rank, timed_rank), 3
                ),
                "top1_agree": truth_order[0] == timed_order[0],
                "top3_overlap": len(
                    set(truth_order[:3]) & set(timed_order[:3])
                ),
                "truth_best": truth_order[0],
                "timed_best": timed_order[0],
            }
        )
        print(
            f"[e4] {sample['episode_id']}/"
            f"step{sample['row']['physical_step']}: "
            f"rho={rows[-1]['spearman']} top1={rows[-1]['top1_agree']} "
            f"top3 overlap={rows[-1]['top3_overlap']}/{min(3, len(common))}",
            flush=True,
        )
    rhos = [row["spearman"] for row in rows]
    report = {
        "schema_version": SCHEMA,
        "roots": len(rows),
        "budget": args.budget,
        "mean_spearman": round(float(np.mean(rhos)), 3),
        "top1_agreement": round(
            float(np.mean([row["top1_agree"] for row in rows])), 3
        ),
        "mean_top3_overlap": round(
            float(
                np.mean(
                    [
                        row["top3_overlap"] / min(3, row["common_targets"])
                        for row in rows
                    ]
                )
            ),
            3,
        ),
        "rows": rows,
    }
    report["report_hash"] = canonical_hash(report)
    atomic_json(output / "e4_report.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "roots",
                    "mean_spearman",
                    "top1_agreement",
                    "mean_top3_overlap",
                )
            },
            indent=2,
        )
    )
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--roots", type=int, default=8)
    parser.add_argument("--budget", type=int, default=16)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
