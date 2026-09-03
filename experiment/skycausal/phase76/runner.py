"""Compact, resumable multi-future action enumeration for Phase 7.6."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import pickle
from statistics import mean
from time import perf_counter
from typing import Any, Mapping, Sequence

from experiment.skycausal.phase7.integrity import (
    atomic_json,
    semantic_value,
)
from experiment.skycausal.phase7.protocol import optimization_recipes
from experiment.skycausal.phase7.search import LiveDepth1Tree
from experiment.skycausal.phase75.controller import (
    Phase75OnlineOrchestrationController,
)
from experiment.skycausal.phase76.contexts import root_for_tape
from experiment.skycausal.phase76.protocol import (
    PHASE76_CALIBRATION_CONTEXT_INDICES,
    PHASE76_DEFAULT_OUTPUT,
    PHASE76_DEV_K_OPTIONS,
    PHASE76_HASH_SEED,
    PHASE76_HELD_FUTURES,
    PHASE76_MAX_PROJECTED_ARTIFACT_BYTES,
    PHASE76_MAX_PROJECTED_WALL_SECONDS,
    PHASE76_MAX_WORKERS,
    PHASE76_PROJECTION_SAFETY_FACTOR,
    PHASE76_SEARCH_HORIZON_STEPS,
    PHASE76_TERMINAL_MAX_STEPS,
    protocol_payload,
)
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import (
    canonical_hash,
)
from experiment.skycausal.sequential.search_state import SearchNodeState
from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)
from sky_executor.grid_factory.factory.snapshot import (
    ExogenousTape,
)


OUTCOME_SCHEMA_VERSION = "skycausal.phase76-action-outcome.v1"
FULL_DEVELOPMENT_CONTEXT_COUNT = 216


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _artifact_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(
        item.stat().st_size
        for item in path.rglob("*")
        if item.is_file()
    )


def _validate_manifest(
    path: Path,
    *,
    hash_key: str,
) -> dict[str, Any]:
    value = _load_json(path)
    observed = value[hash_key]
    unhashed = {
        key: deepcopy(item)
        for key, item in value.items()
        if key != hash_key
    }
    if canonical_hash(unhashed) != observed:
        raise ValueError(f"manifest hash mismatch: {path}")
    return value


def _manifests(output: Path):
    root = _validate_manifest(
        output / "phase76_root_manifest.json",
        hash_key="manifest_hash",
    )
    future = _validate_manifest(
        output / "phase76_future_manifest.json",
        hash_key="manifest_hash",
    )
    expected = protocol_payload()["protocol_fingerprint"]
    if (
        root["protocol_fingerprint"] != expected
        or future["protocol_fingerprint"] != expected
    ):
        raise ValueError("Phase 7.6 manifest protocol drift")
    return root, future


def _outcome_path(
    output: Path,
    future_id: str,
    *,
    destination: Path | None = None,
) -> Path:
    base = destination or (output / "outcomes")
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
    marker_root = SearchNodeState.from_artifact(
        artifact["root_state"]
    )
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
        search_horizon_steps=PHASE76_SEARCH_HORIZON_STEPS,
        terminal_max_steps=PHASE76_TERMINAL_MAX_STEPS,
    )
    backend = LiveDepth1Tree(
        root_state=root,
        transition_engine=controller.transition_engine,
        candidate_policy=controller.admission_policy,
        candidate_recipes=recipes,
        exogenous_tape=tape,
        decision_interval_steps=PHASE76_SEARCH_HORIZON_STEPS,
        terminal_max_steps=PHASE76_TERMINAL_MAX_STEPS,
    )
    action_contract = list(backend.action_ids())
    if len(action_contract) != 4:
        raise ValueError("Phase 7.6 root does not admit four actions")
    execution_order = (
        list(reversed(action_contract))
        if reverse_actions
        else list(action_contract)
    )
    started = perf_counter()
    with redirect_stdout(io.StringIO()):
        paths = [
            backend.evaluate(action_id) for action_id in execution_order
        ]
    wall_seconds = perf_counter() - started
    if not backend.root_unchanged:
        raise RuntimeError("Phase 7.6 action branch mutated its root")
    if backend.available_action_ids():
        raise RuntimeError("Phase 7.6 action enumeration is incomplete")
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
        "context_id": root_row["context_id"],
        "context_index": int(root_row["context_index"]),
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
    payload["semantic_hash"] = canonical_hash(
        _semantic_payload(payload)
    )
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
    future_by_id = {
        item["future_id"]: item for item in futures["rows"]
    }
    root_by_context = {
        item["context_id"]: item for item in roots["rows"]
    }
    future = future_by_id[future_id]
    path = _outcome_path(
        output,
        future_id,
        destination=destination,
    )
    if path.exists():
        return _load_outcome(path)
    payload = _evaluate(
        output=output,
        root_row=root_by_context[future["context_id"]],
        future_row=future,
        reverse_actions=reverse_actions,
    )
    atomic_json(path, payload)
    return payload


def _worker(output: str, future_id: str) -> dict[str, Any]:
    payload = evaluate_future(Path(output), future_id)
    return {
        "future_id": future_id,
        "wall_seconds": payload["wall_seconds"],
        "simulated_steps": payload["simulated_steps"],
        "path": str(_outcome_path(Path(output), future_id)),
    }


def _selected_future_ids(
    output: Path,
    *,
    split: str,
    development_k: int | None = None,
) -> list[str]:
    _roots, futures = _manifests(output)
    rows = [
        item
        for item in futures["rows"]
        if item["split"] == split
        and (
            split != "development"
            or int(item["future_index"]) < int(development_k)
        )
    ]
    rows.sort(
        key=lambda item: (
            item["context_id"],
            int(item["future_index"]),
        )
    )
    return [item["future_id"] for item in rows]


def run_calibration(
    output: Path = PHASE76_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    if os.environ.get("PYTHONHASHSEED") != str(PHASE76_HASH_SEED):
        raise RuntimeError("Phase 7.6 canonical run requires PYTHONHASHSEED=11")
    output = Path(output)
    roots, futures = _manifests(output)
    context_ids = {
        int(item["context_index"]): item["context_id"]
        for item in roots["rows"]
    }
    future_ids = {
        (item["context_id"], item["split"], int(item["future_index"])): item[
            "future_id"
        ]
        for item in futures["rows"]
    }
    selected = [
        future_ids[(context_ids[index], "development", 0)]
        for index in PHASE76_CALIBRATION_CONTEXT_INDICES
    ]
    before = _artifact_bytes(output)
    rows = []
    for future_id in selected:
        path = _outcome_path(output, future_id)
        existed = path.exists()
        payload = evaluate_future(output, future_id)
        rows.append(
            {
                "future_id": future_id,
                "wall_seconds": float(payload["wall_seconds"]),
                "simulated_steps": int(payload["simulated_steps"]),
                "artifact_bytes": path.stat().st_size,
                "existing": existed,
            }
        )
        print(
            "[phase76 calibration] "
            f"{len(rows)}/{len(selected)} {future_id}: "
            f"wall={payload['wall_seconds']:.2f}s "
            f"steps={payload['simulated_steps']}",
            flush=True,
        )
    seconds_per_root_future = mean(
        item["wall_seconds"] for item in rows
    )
    steps_per_action = mean(
        item["simulated_steps"] / 4.0 for item in rows
    )
    bytes_per_outcome = mean(item["artifact_bytes"] for item in rows)
    root_artifact_bytes = mean(
        (output / item["root_artifact_path"]).stat().st_size
        for item in roots["rows"]
    )
    projections = {}
    for k in PHASE76_DEV_K_OPTIONS:
        root_future_count = FULL_DEVELOPMENT_CONTEXT_COUNT * (
            k + PHASE76_HELD_FUTURES
        )
        projected_wall = (
            seconds_per_root_future
            * root_future_count
            / PHASE76_MAX_WORKERS
            * PHASE76_PROJECTION_SAFETY_FACTOR
        )
        projected_bytes = (
            root_artifact_bytes * FULL_DEVELOPMENT_CONTEXT_COUNT
            + bytes_per_outcome * root_future_count
        ) * PHASE76_PROJECTION_SAFETY_FACTOR
        projections[str(k)] = {
            "root_future_count": root_future_count,
            "projected_wall_seconds": projected_wall,
            "projected_artifact_bytes": projected_bytes,
            "wall_gate_passed": (
                projected_wall <= PHASE76_MAX_PROJECTED_WALL_SECONDS
            ),
            "artifact_gate_passed": (
                projected_bytes
                <= PHASE76_MAX_PROJECTED_ARTIFACT_BYTES
            ),
        }
    report = {
        "schema_version": "skycausal.phase76-calibration.v1",
        "calibration_case_count": len(rows),
        "action_evaluation_count": 4 * len(rows),
        "seconds_per_root_future": seconds_per_root_future,
        "seconds_per_root_future_action": (
            seconds_per_root_future / 4.0
        ),
        "simulated_steps_per_root_future_action": steps_per_action,
        "artifact_bytes_per_root": root_artifact_bytes,
        "artifact_bytes_per_root_future_outcome": bytes_per_outcome,
        "new_artifact_bytes_observed": _artifact_bytes(output) - before,
        "max_workers": PHASE76_MAX_WORKERS,
        "projection_safety_factor": PHASE76_PROJECTION_SAFETY_FACTOR,
        "full_development_projections": projections,
        "initial_pilot_authorized": all(
            (
                projections["4"]["wall_gate_passed"],
                projections["4"]["artifact_gate_passed"],
            )
        ),
        "rows": rows,
    }
    report["semantic_hash"] = canonical_hash(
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
    atomic_json(output / "phase76_calibration.json", report)
    return report


def run_batch(
    output: Path = PHASE76_DEFAULT_OUTPUT,
    *,
    split: str,
    development_k: int | None = None,
    max_workers: int = PHASE76_MAX_WORKERS,
) -> dict[str, Any]:
    if os.environ.get("PYTHONHASHSEED") != str(PHASE76_HASH_SEED):
        raise RuntimeError("Phase 7.6 canonical run requires PYTHONHASHSEED=11")
    output = Path(output)
    calibration = _load_json(output / "phase76_calibration.json")
    if not calibration["initial_pilot_authorized"]:
        raise RuntimeError("Phase 7.6 compute projection gate failed")
    if split not in {"development", "held"}:
        raise ValueError("split must be development or held")
    if split == "development" and development_k not in PHASE76_DEV_K_OPTIONS:
        raise ValueError("development_k must be one of 4, 6, 8")
    workers = min(int(max_workers), PHASE76_MAX_WORKERS)
    selected = _selected_future_ids(
        output,
        split=split,
        development_k=development_k,
    )
    pending = [
        future_id
        for future_id in selected
        if not _outcome_path(output, future_id).exists()
    ]
    existing_count = len(selected) - len(pending)
    completed = 0
    started = perf_counter()
    iterator = iter(pending)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        in_flight = {}
        for _ in range(min(workers, len(pending))):
            future_id = next(iterator, None)
            if future_id is None:
                break
            future = executor.submit(_worker, str(output), future_id)
            in_flight[future] = future_id
        while in_flight:
            done, _not_done = wait(
                in_flight,
                return_when=FIRST_COMPLETED,
            )
            for future in done:
                future_id = in_flight.pop(future)
                result = future.result()
                completed += 1
                print(
                    f"[phase76 {split}] "
                    f"{existing_count + completed}/{len(selected)} "
                    f"{future_id}: "
                    f"wall={result['wall_seconds']:.2f}s "
                    f"steps={result['simulated_steps']}",
                    flush=True,
                )
                next_id = next(iterator, None)
                if next_id is not None:
                    submitted = executor.submit(
                        _worker,
                        str(output),
                        next_id,
                    )
                    in_flight[submitted] = next_id
    for future_id in selected:
        _load_outcome(_outcome_path(output, future_id))
    status = {
        "schema_version": "skycausal.phase76-batch-status.v1",
        "split": split,
        "development_k": development_k,
        "expected_count": len(selected),
        "existing_count": existing_count,
        "new_count": completed,
        "completed_count": len(selected),
        "workers": workers,
        "stage_wall_seconds": perf_counter() - started,
        "complete": True,
    }
    name = (
        f"phase76_development_k{development_k}_status.json"
        if split == "development"
        else "phase76_held_status.json"
    )
    atomic_json(output / name, status)
    return status
