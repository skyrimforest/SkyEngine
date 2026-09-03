"""Compact resumable exact action enumeration for Phase 7.6B."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import pickle
from statistics import mean
from time import perf_counter
from typing import Any, Mapping

from experiment.skycausal.phase7.integrity import atomic_json, semantic_value
from experiment.skycausal.phase7.protocol import optimization_recipes
from experiment.skycausal.phase7.search import LiveDepth1Tree
from experiment.skycausal.phase75.controller import (
    Phase75OnlineOrchestrationController,
)
from experiment.skycausal.phase76b.contexts import root_for_tape
from experiment.skycausal.phase76b.protocol import (
    PHASE76B_CANONICAL_ACTION_EVALUATIONS,
    PHASE76B_CANONICAL_ROOT_FUTURES,
    PHASE76B_DEFAULT_OUTPUT,
    PHASE76B_HASH_SEED,
    PHASE76B_MAX_PROJECTED_ARTIFACT_BYTES,
    PHASE76B_MAX_WORKERS,
    PHASE76B_PROJECT_MAX_PROJECTED_WALL_SECONDS,
    PHASE76B_PROJECTION_SAFETY_FACTOR,
    PHASE76B_REPLAY_CASE_COUNT,
    PHASE76B_SEARCH_HORIZON_STEPS,
    PHASE76B_TERMINAL_MAX_STEPS,
    protocol_payload,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import canonical_hash
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


OUTCOME_SCHEMA_VERSION = "skycausal.phase76b-action-outcome.v1"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _artifact_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(
        item.stat().st_size for item in path.rglob("*") if item.is_file()
    )


def _validate_manifest(path: Path) -> dict[str, Any]:
    value = _load_json(path)
    observed = value["manifest_hash"]
    unhashed = {
        key: deepcopy(item)
        for key, item in value.items()
        if key != "manifest_hash"
    }
    if canonical_hash(unhashed) != observed:
        raise ValueError(f"manifest hash mismatch: {path}")
    return value


def _manifests(output: Path):
    roots = _validate_manifest(output / "phase76b_root_manifest.json")
    futures = _validate_manifest(output / "phase76b_future_manifest.json")
    expected = protocol_payload()["protocol_fingerprint"]
    if (
        roots["protocol_fingerprint"] != expected
        or futures["protocol_fingerprint"] != expected
    ):
        raise ValueError("Phase 7.6B manifest protocol drift")
    return roots, futures


def _outcome_path(
    output: Path,
    future_id: str,
    *,
    population_split: str,
    destination: Path | None = None,
) -> Path:
    base = destination or (output / "outcomes" / population_split)
    return base / f"{future_id}.json"


def _semantic_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    return semantic_value(
        {
            key: deepcopy(value)
            for key, value in payload.items()
            if key
            not in {
                "semantic_hash",
                "run_hash_seed",
                "execution_order",
                "wall_seconds",
                "solver_runtime_ms",
                "switch_runtime_ms",
            }
        }
    )


def _load_outcome(path: Path) -> dict[str, Any]:
    value = _load_json(path)
    if canonical_hash(_semantic_payload(value)) != value["semantic_hash"]:
        raise ValueError(f"outcome semantic hash mismatch: {path}")
    return value


def _confirmation_lock(output: Path) -> dict[str, Any]:
    path = output / "phase76b_frozen_selector.json"
    if not path.exists():
        raise RuntimeError(
            "confirmation outcomes are locked until selector freeze"
        )
    value = _load_json(path)
    observed = value.get("semantic_hash")
    unhashed = {
        key: deepcopy(item)
        for key, item in value.items()
        if key != "semantic_hash"
    }
    if canonical_hash(semantic_value(unhashed)) != observed:
        raise ValueError("frozen selector semantic hash mismatch")
    if not value.get("confirmation_outcomes_authorized"):
        raise RuntimeError("frozen selector does not open confirmation")
    if value["protocol_fingerprint"] != protocol_payload()[
        "protocol_fingerprint"
    ]:
        raise ValueError("frozen selector protocol drift")
    return value


def _evaluate(
    *,
    output: Path,
    root_row: Mapping[str, Any],
    future_row: Mapping[str, Any],
    reverse_actions: bool,
) -> dict[str, Any]:
    root_path = output / str(root_row["root_artifact_path"])
    if _sha256(root_path) != root_row["root_artifact_sha256"]:
        raise ValueError(f"root artifact SHA mismatch: {root_path}")
    artifact = pickle.loads(root_path.read_bytes())
    if artifact["features"]["feature_hash"] != root_row["feature_hash"]:
        raise ValueError("root observable feature hash mismatch")
    marker_root = SearchNodeState.from_artifact(artifact["root_state"])
    if marker_root.active_recipe is None or marker_root.runtime_snapshot is None:
        raise ValueError("root artifact lacks active recipe/runtime")
    active_recipe = marker_root.active_recipe
    if active_recipe.recipe_hash != root_row["active_recipe_hash"]:
        raise ValueError("active root recipe hash mismatch")
    if marker_root.runtime_snapshot.digest != root_row[
        "runtime_snapshot_hash"
    ]:
        raise ValueError("active root runtime hash mismatch")
    if marker_root.env_snapshot_hash != root_row[
        "physical_snapshot_hash"
    ]:
        raise ValueError("physical root snapshot hash mismatch")
    tape = ExogenousTape.from_dict(future_row["tape"])
    if tape.digest != future_row["tape_hash"]:
        raise ValueError("future Tape hash mismatch")

    env = create_env_from_config(
        deepcopy(artifact["config"]),
        mapf_algorithm="reservation_astar",
    )
    env.reset(seed=int(root_row["environment_seed"]))
    root = root_for_tape(
        env_snapshot=marker_root.env_snapshot,
        active_recipe=active_recipe,
        runtime_snapshot=marker_root.runtime_snapshot,
        tape_hash=tape.digest,
    )
    catalog = SolverCatalog.from_runtime_factories()
    recipes = optimization_recipes()
    controller = Phase75OnlineOrchestrationController(
        env_template=env,
        catalog=catalog,
        optimization_recipes=recipes,
        safety_recipes=recipes,
        monitor_window_steps=10,
        decision_interval_steps=10,
        search_horizon_steps=PHASE76B_SEARCH_HORIZON_STEPS,
        terminal_max_steps=PHASE76B_TERMINAL_MAX_STEPS,
    )
    backend = LiveDepth1Tree(
        root_state=root,
        transition_engine=controller.transition_engine,
        candidate_policy=controller.admission_policy,
        candidate_recipes=recipes,
        exogenous_tape=tape,
        decision_interval_steps=PHASE76B_SEARCH_HORIZON_STEPS,
        terminal_max_steps=PHASE76B_TERMINAL_MAX_STEPS,
    )
    action_contract = list(backend.action_ids())
    if len(action_contract) != 4:
        raise ValueError("Phase 7.6B root does not admit four actions")
    execution_order = (
        list(reversed(action_contract))
        if reverse_actions
        else list(action_contract)
    )
    started = perf_counter()
    with redirect_stdout(io.StringIO()):
        paths = [backend.evaluate(item) for item in execution_order]
    wall_seconds = perf_counter() - started
    if not backend.root_unchanged:
        raise RuntimeError("Phase 7.6B action branch mutated its root")
    if backend.available_action_ids():
        raise RuntimeError("Phase 7.6B action enumeration is incomplete")
    action_rows = sorted(
        (
            {
                "action_id": path.path_id,
                "action_type": path.first_action.action_type.value,
                "target_recipe_id": (
                    path.first_action.target_recipe.recipe_id
                    if path.first_action.target_recipe is not None
                    else active_recipe.recipe_id
                ),
                "raw_terminal_status": path.terminal_status,
                "terminal_status": (
                    "TERMINAL"
                    if path.terminal_status == "TERMINAL"
                    else "MAX_STEPS"
                ),
                "evaluation_cost": float(path.evaluation_cost),
                "switch_count": int(path.switch_count),
                "simulated_steps": int(path.simulated_steps),
                "first_child_state_hash": path.first_child_state_hash,
                "leaf_state_hash": path.leaf_state_hash,
            }
            for path in paths
        ),
        key=lambda item: item["action_id"],
    )
    selected = min(
        action_rows,
        key=lambda item: (
            item["evaluation_cost"],
            item["switch_count"],
            item["action_id"],
        ),
    )
    payload = {
        "schema_version": OUTCOME_SCHEMA_VERSION,
        "protocol_fingerprint": protocol_payload()[
            "protocol_fingerprint"
        ],
        "population_split": root_row["population_split"],
        "context_id": root_row["context_id"],
        "context_index": int(root_row["context_index"]),
        "cell_index": int(root_row["cell_index"]),
        "context_slot": int(root_row["context_slot"]),
        "workload_family": root_row["workload_family"],
        "topology_family": root_row["topology_family"],
        "future_id": future_row["future_id"],
        "future_split": future_row["split"],
        "future_index": int(future_row["future_index"]),
        "tape_family": future_row["tape_family"],
        "root_artifact_sha256": root_row["root_artifact_sha256"],
        "physical_snapshot_hash": root_row["physical_snapshot_hash"],
        "runtime_snapshot_hash": root_row["runtime_snapshot_hash"],
        "feature_schema_hash": root_row["feature_schema_hash"],
        "feature_hash": root_row["feature_hash"],
        "tape_hash": tape.digest,
        "tape_offset": 0,
        "candidate_action_ids": action_contract,
        "candidate_set_hash": canonical_hash(action_contract),
        "execution_order": execution_order,
        "action_outcomes": action_rows,
        "selected_action_id": selected["action_id"],
        "selected_recipe_id": selected["target_recipe_id"],
        "selected_terminal_status": selected["terminal_status"],
        "selected_evaluation_cost": selected["evaluation_cost"],
        "root_unchanged": backend.root_unchanged,
        "exact_converged": not backend.available_action_ids(),
        "transition_count": int(backend.transition_count),
        "simulated_steps": int(backend.simulated_steps),
        "solver_calls": int(backend.solver_calls),
        "fallback_count": int(backend.fallback_count),
        "wall_seconds": wall_seconds,
        "solver_runtime_ms": float(backend.solver_runtime_ms),
        "switch_runtime_ms": float(backend.switch_runtime_ms),
        "run_hash_seed": os.environ.get("PYTHONHASHSEED"),
    }
    payload["semantic_hash"] = canonical_hash(_semantic_payload(payload))
    return payload


def evaluate_future(
    output: Path,
    future_id: str,
    *,
    reverse_actions: bool = False,
    destination: Path | None = None,
) -> dict[str, Any]:
    output = Path(output)
    roots, futures = _manifests(output)
    future_by_id = {item["future_id"]: item for item in futures["rows"]}
    root_by_context = {item["context_id"]: item for item in roots["rows"]}
    future = future_by_id[future_id]
    root = root_by_context[future["context_id"]]
    population = str(root["population_split"])
    if population == "confirmation":
        _confirmation_lock(output)
    path = _outcome_path(
        output,
        future_id,
        population_split=population,
        destination=destination,
    )
    if path.exists():
        return _load_outcome(path)
    payload = _evaluate(
        output=output,
        root_row=root,
        future_row=future,
        reverse_actions=reverse_actions,
    )
    atomic_json(path, payload)
    return payload


def _worker(output: str, future_id: str) -> dict[str, Any]:
    payload = evaluate_future(Path(output), future_id)
    return {
        "future_id": future_id,
        "population_split": payload["population_split"],
        "wall_seconds": payload["wall_seconds"],
        "simulated_steps": payload["simulated_steps"],
    }


def _selected_futures(
    output: Path,
    *,
    population_split: str,
    future_split: str,
) -> list[dict[str, Any]]:
    _roots, futures = _manifests(output)
    rows = [
        item
        for item in futures["rows"]
        if item["population_split"] == population_split
        and item["split"] == future_split
    ]
    rows.sort(
        key=lambda item: (
            item["context_id"],
            int(item["future_index"]),
        )
    )
    return rows


def run_calibration(
    output: Path = PHASE76B_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    if os.environ.get("PYTHONHASHSEED") != str(PHASE76B_HASH_SEED):
        raise RuntimeError("Phase 7.6B canonical run requires PYTHONHASHSEED=11")
    output = Path(output)
    roots, futures = _manifests(output)
    selected_contexts = sorted(
        (
            item
            for item in roots["rows"]
            if item["population_split"] == "development"
            and int(item["context_slot"]) == 0
        ),
        key=lambda item: int(item["cell_index"]),
    )
    if len(selected_contexts) != 36:
        raise ValueError("Phase 7.6B calibration requires 36 cells")
    future_by_key = {
        (
            item["context_id"],
            item["split"],
            int(item["future_index"]),
        ): item
        for item in futures["rows"]
    }
    selected = [
        future_by_key[(item["context_id"], "development", 0)]
        for item in selected_contexts
    ]
    before = _artifact_bytes(output)
    rows = []
    for future in selected:
        path = _outcome_path(
            output,
            future["future_id"],
            population_split="development",
        )
        existed = path.exists()
        payload = evaluate_future(output, future["future_id"])
        rows.append(
            {
                "future_id": future["future_id"],
                "context_id": future["context_id"],
                "wall_seconds": float(payload["wall_seconds"]),
                "simulated_steps": int(payload["simulated_steps"]),
                "artifact_bytes": path.stat().st_size,
                "existing": existed,
            }
        )
        print(
            "[phase76b calibration] "
            f"{len(rows)}/36 {future['future_id']}: "
            f"wall={payload['wall_seconds']:.2f}s "
            f"steps={payload['simulated_steps']}",
            flush=True,
        )
    seconds_per_root_future = mean(
        item["wall_seconds"] for item in rows
    )
    bytes_per_outcome = mean(item["artifact_bytes"] for item in rows)
    root_artifact_bytes = mean(
        (output / item["root_artifact_path"]).stat().st_size
        for item in roots["rows"]
    )
    canonical_wall = (
        seconds_per_root_future
        * PHASE76B_CANONICAL_ROOT_FUTURES
        / PHASE76B_MAX_WORKERS
        * PHASE76B_PROJECTION_SAFETY_FACTOR
    )
    replay_wall = (
        seconds_per_root_future
        * PHASE76B_REPLAY_CASE_COUNT
        / PHASE76B_MAX_WORKERS
        * PHASE76B_PROJECTION_SAFETY_FACTOR
    )
    projected_bytes = (
        root_artifact_bytes * len(roots["rows"])
        + bytes_per_outcome
        * (PHASE76B_CANONICAL_ROOT_FUTURES + PHASE76B_REPLAY_CASE_COUNT)
    ) * PHASE76B_PROJECTION_SAFETY_FACTOR
    effective_wall_limit = protocol_payload()["compute_guardrail"][
        "effective_max_projected_wall_seconds"
    ]
    checks = {
        "calibration_case_count_36": len(rows) == 36,
        "projected_canonical_wall_within_effective_limit": (
            canonical_wall <= effective_wall_limit
        ),
        "projected_storage_within_limit": (
            projected_bytes <= PHASE76B_MAX_PROJECTED_ARTIFACT_BYTES
        ),
    }
    report = {
        "schema_version": "skycausal.phase76b-calibration.v1",
        "calibration_case_count": len(rows),
        "action_evaluation_count": 4 * len(rows),
        "seconds_per_root_future": seconds_per_root_future,
        "seconds_per_root_future_action": seconds_per_root_future / 4.0,
        "simulated_steps_per_root_future_action": mean(
            item["simulated_steps"] / 4.0 for item in rows
        ),
        "artifact_bytes_per_root": root_artifact_bytes,
        "artifact_bytes_per_root_future_outcome": bytes_per_outcome,
        "canonical_root_future_count": PHASE76B_CANONICAL_ROOT_FUTURES,
        "canonical_action_evaluation_count": (
            PHASE76B_CANONICAL_ACTION_EVALUATIONS
        ),
        "projected_canonical_wall_seconds": canonical_wall,
        "projected_replay_wall_seconds": replay_wall,
        "projected_total_wall_seconds": canonical_wall + replay_wall,
        "projected_artifact_bytes": projected_bytes,
        "max_workers": PHASE76B_MAX_WORKERS,
        "projection_safety_factor": PHASE76B_PROJECTION_SAFETY_FACTOR,
        "effective_wall_limit_seconds": effective_wall_limit,
        "new_artifact_bytes_observed": _artifact_bytes(output) - before,
        "checks": checks,
        "execution_authorized": all(checks.values()),
        "rows": rows,
    }
    report["semantic_hash"] = canonical_hash(
        semantic_value(
            {
                key: deepcopy(value)
                for key, value in report.items()
                if key
                not in {
                    "semantic_hash",
                    "seconds_per_root_future",
                    "seconds_per_root_future_action",
                    "new_artifact_bytes_observed",
                    "rows",
                }
            }
        )
    )
    atomic_json(output / "phase76b_calibration.json", report)
    return report


def run_batch(
    output: Path = PHASE76B_DEFAULT_OUTPUT,
    *,
    population_split: str,
    future_split: str,
    max_workers: int = PHASE76B_MAX_WORKERS,
) -> dict[str, Any]:
    if os.environ.get("PYTHONHASHSEED") != str(PHASE76B_HASH_SEED):
        raise RuntimeError("Phase 7.6B canonical run requires PYTHONHASHSEED=11")
    if population_split not in {"development", "confirmation"}:
        raise ValueError("invalid Phase 7.6B population split")
    if future_split not in {"development", "evaluation"}:
        raise ValueError("invalid Phase 7.6B future split")
    output = Path(output)
    calibration = _load_json(output / "phase76b_calibration.json")
    if not calibration["execution_authorized"]:
        raise RuntimeError("Phase 7.6B compute projection gate failed")
    if population_split == "confirmation":
        _confirmation_lock(output)
    workers = min(int(max_workers), PHASE76B_MAX_WORKERS)
    selected = _selected_futures(
        output,
        population_split=population_split,
        future_split=future_split,
    )
    pending = [
        item
        for item in selected
        if not _outcome_path(
            output,
            item["future_id"],
            population_split=population_split,
        ).exists()
    ]
    existing_count = len(selected) - len(pending)
    completed = 0
    started = perf_counter()
    iterator = iter(pending)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        in_flight = {}
        for _ in range(min(workers, len(pending))):
            item = next(iterator, None)
            if item is None:
                break
            task = executor.submit(
                _worker,
                str(output),
                item["future_id"],
            )
            in_flight[task] = item["future_id"]
        while in_flight:
            done, _not_done = wait(
                in_flight,
                return_when=FIRST_COMPLETED,
            )
            for task in done:
                future_id = in_flight.pop(task)
                result = task.result()
                completed += 1
                print(
                    f"[phase76b {population_split}/{future_split}] "
                    f"{existing_count + completed}/{len(selected)} "
                    f"{future_id}: wall={result['wall_seconds']:.2f}s "
                    f"steps={result['simulated_steps']}",
                    flush=True,
                )
                item = next(iterator, None)
                if item is not None:
                    next_task = executor.submit(
                        _worker,
                        str(output),
                        item["future_id"],
                    )
                    in_flight[next_task] = item["future_id"]
    for item in selected:
        _load_outcome(
            _outcome_path(
                output,
                item["future_id"],
                population_split=population_split,
            )
        )
    status = {
        "schema_version": "skycausal.phase76b-batch-status.v1",
        "population_split": population_split,
        "future_split": future_split,
        "expected_count": len(selected),
        "existing_count": existing_count,
        "new_count": completed,
        "completed_count": len(selected),
        "workers": workers,
        "stage_wall_seconds": perf_counter() - started,
        "complete": True,
    }
    atomic_json(
        output
        / f"phase76b_{population_split}_{future_split}_status.json",
        status,
    )
    return status
