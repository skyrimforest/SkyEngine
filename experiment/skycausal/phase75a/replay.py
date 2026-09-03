"""Seed-29 reverse-order root replay for Phase 7.5A."""

from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import pickle
from typing import Any, Mapping

from experiment.skycausal.phase7.integrity import (
    atomic_json,
    semantic_value,
)
from experiment.skycausal.phase7.protocol import (
    materialize_episode,
    optimization_recipes,
    phase7_episode_specs,
)
from experiment.skycausal.phase7.search import LiveDepth1Tree
from experiment.skycausal.phase75.controller import (
    Phase75OnlineOrchestrationController,
)
from experiment.skycausal.phase75a.protocol import (
    PHASE75A_DEFAULT_OUTPUT,
    PHASE75A_REPLAY_EPISODE_IDS,
    PHASE75A_REPLAY_HASH_SEED,
    PHASE75A_SEARCH_HORIZON_STEPS,
    PHASE75A_TERMINAL_MAX_STEPS,
)
from experiment.skycausal.phase75a.stage0 import build_root_inventory
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _semantic(
    *,
    episode_id: str,
    selected_action_id: str,
    selected_status: str,
    selected_cost: float,
    action_outcomes: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "selected_action_id": selected_action_id,
        "closed_loop_status": selected_status,
        "closed_loop_cost": float(selected_cost),
        "action_outcomes": action_outcomes,
    }


def _replay_case(
    canonical_row: Mapping[str, Any],
) -> dict[str, Any]:
    root_outcome = canonical_row["root_outcome"]
    root_path = Path(root_outcome["root_path"])
    if _sha256(root_path) != root_outcome["root_file_sha256"]:
        raise ValueError(f"replay root pickle SHA mismatch: {root_path}")
    root = SearchNodeState.from_artifact(
        pickle.loads(root_path.read_bytes())
    )
    if root.physical_step != 0:
        raise ValueError("replay root is not at physical step zero")
    if root.runtime_snapshot is None or root.active_recipe is None:
        raise ValueError("replay root lacks warm runtime state")

    episode_id = str(canonical_row["episode_id"])
    spec = next(
        item
        for item in phase7_episode_specs()
        if item.episode_id == episode_id
    )
    catalog = SolverCatalog.from_runtime_factories()
    recipes = optimization_recipes()
    recipe_by_id = {item.recipe_id: item for item in recipes}
    active_recipe = recipe_by_id[root.active_recipe.recipe_id]
    if active_recipe.recipe_hash != root.active_recipe.recipe_hash:
        raise ValueError("replay active recipe differs from root")
    env, tape, _initial, _identity = materialize_episode(
        spec,
        catalog=catalog,
        active_recipe=active_recipe,
    )
    if tape.digest != root.tape_hash:
        raise ValueError("replay Tape differs from canonical root")
    controller = Phase75OnlineOrchestrationController(
        env_template=env,
        catalog=catalog,
        optimization_recipes=recipes,
        safety_recipes=recipes,
        monitor_window_steps=10,
        decision_interval_steps=10,
        search_horizon_steps=PHASE75A_SEARCH_HORIZON_STEPS,
        terminal_max_steps=PHASE75A_TERMINAL_MAX_STEPS,
    )
    backend = LiveDepth1Tree(
        root_state=root,
        transition_engine=controller.transition_engine,
        candidate_policy=controller.admission_policy,
        candidate_recipes=recipes,
        exogenous_tape=tape,
        decision_interval_steps=PHASE75A_SEARCH_HORIZON_STEPS,
        terminal_max_steps=PHASE75A_TERMINAL_MAX_STEPS,
    )
    contract_action_ids = list(backend.action_ids())
    canonical_action_ids = [
        item["action_id"] for item in root_outcome["action_outcomes"]
    ]
    if contract_action_ids != canonical_action_ids:
        raise ValueError("replay candidate ordering contract drifted")
    execution_order = list(reversed(contract_action_ids))
    with redirect_stdout(io.StringIO()):
        paths = [backend.evaluate(action_id) for action_id in execution_order]
    if not backend.root_unchanged:
        raise RuntimeError("reverse replay mutated the root environment")
    action_outcomes = sorted(
        (
            {
                "action_id": item.path_id,
                "terminal_status": item.terminal_status,
                "evaluation_cost": float(item.evaluation_cost),
            }
            for item in paths
        ),
        key=lambda item: item["action_id"],
    )
    selected = min(
        paths,
        key=lambda item: (
            item.evaluation_cost,
            item.switch_count,
            item.path_id,
        ),
    )
    semantic = _semantic(
        episode_id=episode_id,
        selected_action_id=selected.path_id,
        selected_status=selected.terminal_status,
        selected_cost=selected.evaluation_cost,
        action_outcomes=action_outcomes,
    )
    replay_hash = canonical_hash(semantic_value(semantic))
    canonical_hash_value = root_outcome["semantic_hash"]
    action_table_match = action_outcomes == root_outcome[
        "action_outcomes"
    ]
    selected_match = (
        selected.path_id == root_outcome["selected_action_id"]
    )
    status_match = (
        selected.terminal_status == root_outcome["closed_loop_status"]
    )
    cost_match = math.isclose(
        float(selected.evaluation_cost),
        float(root_outcome["closed_loop_cost"]),
        rel_tol=0.0,
        abs_tol=1e-9,
    )
    semantic_match = replay_hash == canonical_hash_value
    return {
        "schema_version": "skycausal.phase75a-replay-case.v1",
        "episode_id": episode_id,
        "workload_family": canonical_row["workload_family"],
        "topology_family": canonical_row["topology_family"],
        "tape_family": canonical_row["tape_family"],
        "execution_order": execution_order,
        "candidate_ordering_contract": contract_action_ids,
        "selected_action_id": selected.path_id,
        "selected_terminal_status": selected.terminal_status,
        "selected_evaluation_cost": float(selected.evaluation_cost),
        "action_outcomes": action_outcomes,
        "canonical_semantic_hash": canonical_hash_value,
        "replay_semantic_hash": replay_hash,
        "selected_action_match": selected_match,
        "terminal_status_match": status_match,
        "evaluation_cost_match": cost_match,
        "action_outcome_table_match": action_table_match,
        "semantic_match": semantic_match,
        "physical_snapshot_hash": root.env_snapshot_hash,
        "runtime_snapshot_hash": root.runtime_snapshot.digest,
        "tape_hash": root.tape_hash,
        "tape_offset": root.tape_offset,
        "candidate_set_hash": canonical_hash(contract_action_ids),
        "root_unchanged": backend.root_unchanged,
        "simulated_steps": backend.simulated_steps,
        "passed": all(
            (
                selected_match,
                status_match,
                cost_match,
                action_table_match,
                semantic_match,
                backend.root_unchanged,
            )
        ),
    }


def run_replay(
    output: Path = PHASE75A_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    if os.environ.get("PYTHONHASHSEED") != str(
        PHASE75A_REPLAY_HASH_SEED
    ):
        raise RuntimeError("Phase 7.5A replay requires PYTHONHASHSEED=29")
    output = Path(output)
    inventory = build_root_inventory(output)
    by_episode = {
        item["episode_id"]: item for item in inventory["rows"]
    }
    destination = output / "replay_seed29"
    rows = []
    for episode_id in reversed(PHASE75A_REPLAY_EPISODE_IDS):
        path = destination / f"{episode_id}.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
        else:
            row = _replay_case(by_episode[episode_id])
            atomic_json(path, row)
        rows.append(row)
        print(
            "[phase75a replay] "
            f"{len(rows)}/6 {episode_id}: "
            f"match={row['semantic_match']}",
            flush=True,
        )
    report = {
        "schema_version": "skycausal.phase75a-replay-report.v1",
        "hash_seed": PHASE75A_REPLAY_HASH_SEED,
        "reverse_episode_order": True,
        "reverse_action_order": True,
        "expected_count": 6,
        "completed_count": len(rows),
        "semantic_match_count": sum(
            item["semantic_match"] for item in rows
        ),
        "selected_action_match_count": sum(
            item["selected_action_match"] for item in rows
        ),
        "action_outcome_table_match_count": sum(
            item["action_outcome_table_match"] for item in rows
        ),
        "passed": len(rows) == 6 and all(
            item["passed"] for item in rows
        ),
        "rows": rows,
    }
    report["semantic_hash"] = canonical_hash(semantic_value(report))
    atomic_json(output / "phase75a_replay_report.json", report)
    return report
