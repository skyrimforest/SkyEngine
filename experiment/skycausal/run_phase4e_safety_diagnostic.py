#!/usr/bin/env python3
"""Run a focused active-machine-failure SafetyTrigger diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiment.skycausal.monitoring.search_opportunity import (
    SearchOpportunityDetector,
    TriggerThresholds,
)
from experiment.skycausal.monitoring.trigger_benchmark import (
    OnlineTriggerBenchmark,
    TriggerMethod,
)
from experiment.skycausal.monitoring.trigger_policy import TriggerPolicy
from experiment.skycausal.run_phase4e_search_trigger import (
    DEFAULT_CONFIG,
    DEFAULT_CONTEXT_ROOT,
    _load_context,
    _load_json,
    _manifest_rows,
    _root_state,
    _verify_service,
)
from experiment.skycausal.sequential.dynamic_fjsp import (
    phase4_candidate_allowlist,
    phase4_online_fjsp_gate,
)
from experiment.skycausal.solver_catalog import SolverCatalog


DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase4e_trigger_20260813"
    / "safety_machine_failure.json"
)


def _write(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def run(args):
    context_root = Path(args.context_root).resolve()
    manifest = _manifest_rows(context_root)
    context_id = "context-013-active_machine_failure"
    row = manifest[context_id]
    config = _load_json(Path(args.config))
    provenance = _verify_service(
        service_url=args.service_url,
        image=args.image,
    )
    env, tape = _load_context(
        context_root=context_root,
        manifest_row=row,
        tape_id="no_failure",
        config=config,
    )
    catalog = SolverCatalog.from_runtime_factories()
    recipes = phase4_candidate_allowlist(
        service_url=args.service_url
    ).recipes
    unsafe_active = next(
        recipe
        for recipe in recipes
        if recipe.recipe_id == "recipe.greedy_nearest_resastar"
    )
    root = _root_state(
        env=env,
        tape=tape,
        recipe=unsafe_active,
        catalog=catalog,
        namespace="phase4e-safety-active-machine",
    )
    policy = TriggerPolicy(
        detector=SearchOpportunityDetector(
            TriggerThresholds(
                opportunity_threshold=2.0,
                release_threshold=1.5,
            )
        ),
        cooldown_steps=20,
    )
    result = OnlineTriggerBenchmark(
        env_template=env,
        catalog=catalog,
        candidate_recipes=recipes,
        external_gates={
            "fjsp.online_fjsp": phase4_online_fjsp_gate(),
        },
        monitoring_window_steps=2,
        decision_interval_steps=2,
        periodic_steps=20,
        terminal_max_steps=180,
    ).run(
        method=TriggerMethod.STATE_TRIGGERED,
        context_id=context_id,
        tape_id="no_failure",
        state_category=row["state_category"],
        root_state=root,
        exogenous_tape=tape,
        trigger_policy=policy,
        collect_oracle_labels=False,
        max_execution_steps=180,
    )
    safety_decisions = [
        item
        for item in result.decision_trace
        if item["trigger"].get("trigger_kind") == "SAFETY"
    ]
    if not safety_decisions:
        raise RuntimeError("active machine failure did not trigger safety")
    first = safety_decisions[0]
    if not str(first["search_best_action"]).startswith(
        "SWITCH:recipe.online_nearest_resastar"
    ):
        raise RuntimeError("SafetyTrigger did not select dynamic FJSP")
    payload = {
        "schema_version": "skycausal.phase4e-safety-diagnostic.v1",
        "context_id": context_id,
        "root_snapshot_hash": row["snapshot_hash"],
        "state_category": row["state_category"],
        "active_recipe_before": unsafe_active.recipe_id,
        "safety_decision": first,
        "terminal_status": result.terminal_status,
        "terminal_makespan": result.terminal_makespan,
        "search_invocations": result.search_invocations,
        "switch_count": result.switch_count,
        "root_unchanged": result.root_unchanged,
        "provenance": provenance,
        "implementation_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
    }
    output = Path(args.output).resolve()
    _write(output, payload)
    return payload


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-root", default=str(DEFAULT_CONTEXT_ROOT))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--service-url", default="http://localhost:18120")
    parser.add_argument(
        "--image",
        default="skyengine-fjsp-best:two-stage-freeze-v0",
    )
    return parser.parse_args()


if __name__ == "__main__":
    result = run(parse_args())
    print(
        json.dumps(
            {
                "terminal_status": result["terminal_status"],
                "terminal_makespan": result["terminal_makespan"],
                "search_invocations": result["search_invocations"],
                "switch_count": result["switch_count"],
            },
            indent=2,
            sort_keys=True,
        )
    )
