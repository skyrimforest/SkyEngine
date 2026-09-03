"""Zero-new-simulation inventory for Phase 7.5A."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import pickle
from typing import Any, Mapping

from experiment.skycausal.phase7.integrity import (
    atomic_json,
    semantic_value,
)
from experiment.skycausal.phase75a.protocol import (
    PHASE7_RESULT_ROOT,
    PHASE75A_DEFAULT_OUTPUT,
    PHASE75A_SOURCE_PHASE75_FINGERPRINT,
    PHASE75_RESULT_ROOT,
    protocol_payload,
)
from experiment.skycausal.run_phase7_paper_grade import _load_episode
from experiment.skycausal.sequential.search_state import SearchNodeState
from experiment.skycausal.solver_recipe import canonical_hash


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def freeze_protocol(output: Path) -> dict[str, Any]:
    output = Path(output)
    expected = protocol_payload()
    path = output / "phase75a_protocol.json"
    if path.exists():
        existing = _load_json(path)
        if existing != expected:
            committed = list(
                (output / "episodes").glob(
                    "*/phase75_root_once_exact_d1/episode.json"
                )
            )
            if committed:
                raise ValueError(
                    "Phase 7.5A protocol drifted after outcome commit"
                )
            atomic_json(path, expected)
    else:
        atomic_json(path, expected)
    return expected


def _tree_costs(call: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for node in call["tree"]["nodes"]:
        for item in node.get("terminal_evaluations") or ():
            rows.append(
                {
                    "action_id": str(item["path_id"]),
                    "terminal_status": str(item["terminal_status"]),
                    "evaluation_cost": float(item["terminal_cost"]),
                }
            )
    rows.sort(key=lambda item: item["action_id"])
    if len({item["action_id"] for item in rows}) != len(rows):
        raise ValueError("root action outcome table has duplicate actions")
    return rows


def root_outcome_from_episode(
    episode_path: Path,
    *,
    fingerprint: str,
    source: str,
) -> dict[str, Any]:
    payload = _load_episode(episode_path, fingerprint=fingerprint)
    if payload is None:
        raise FileNotFoundError(episode_path)
    root_calls = [
        item
        for item in payload["search_calls"]
        if int(item["step"]) == 0
    ]
    if len(root_calls) != 1:
        raise ValueError(f"expected one root call: {episode_path}")
    run_dir = episode_path.parent
    call_path = run_dir / root_calls[0]["path"]
    call = _load_json(call_path)
    result = call["result"]
    if not result["diagnostics"]["exact_converged"]:
        raise ValueError(f"root search is not exact: {call_path}")
    if not result["diagnostics"]["root_unchanged"]:
        raise ValueError(f"root search mutated state: {call_path}")
    action_rows = _tree_costs(call)
    if len(action_rows) != 4:
        raise ValueError(f"root candidate count is not four: {call_path}")
    selected_id = str(result["selected_path_id"])
    selected = next(
        item for item in action_rows if item["action_id"] == selected_id
    )
    best_cost = min(item["evaluation_cost"] for item in action_rows)
    if not math.isclose(
        selected["evaluation_cost"],
        best_cost,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError(f"exact root did not select minimum: {call_path}")
    closed_loop_cost = float(payload["result"]["evaluation_makespan"])
    if not math.isclose(
        closed_loop_cost,
        selected["evaluation_cost"],
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError(
            f"root rollout/closed-loop mismatch: {episode_path}"
        )
    root_path = run_dir / call["root_snapshot_path"]
    if _sha256(root_path) != call["root_snapshot_sha256"]:
        raise ValueError(f"root pickle SHA mismatch: {root_path}")
    root = SearchNodeState.from_artifact(
        pickle.loads(root_path.read_bytes())
    )
    if root.physical_step != 0:
        raise ValueError("Root-Once artifact is not at physical step zero")
    if root.runtime_snapshot is None:
        raise ValueError("Root-Once artifact lacks runtime state")
    keep = next(
        item for item in action_rows if item["action_id"] == "KEEP"
    )
    optimum = [
        item["action_id"]
        for item in action_rows
        if math.isclose(
            item["evaluation_cost"],
            best_cost,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
    ]
    delta = keep["evaluation_cost"] - best_cost
    semantic = {
        "episode_id": payload["result"]["episode_id"],
        "selected_action_id": selected_id,
        "closed_loop_status": payload["result"]["terminal_status"],
        "closed_loop_cost": closed_loop_cost,
        "action_outcomes": action_rows,
    }
    return {
        "source": source,
        "episode_path": str(episode_path),
        "episode_semantic_hash": payload["episode_semantic_hash"],
        "closed_loop_status": payload["result"]["terminal_status"],
        "closed_loop_cost": closed_loop_cost,
        "selected_action_id": selected_id,
        "root_action_count": len(action_rows),
        "root_exact_converged": True,
        "root_search_regret": selected["evaluation_cost"] - best_cost,
        "root_best_cost": best_cost,
        "root_keep_cost": keep["evaluation_cost"],
        "root_delta": delta,
        "root_relative_delta": (
            delta / keep["evaluation_cost"]
            if keep["evaluation_cost"] > 0
            else 0.0
        ),
        "root_action_margin": (
            sorted(item["evaluation_cost"] for item in action_rows)[1]
            - best_cost
        ),
        "root_optimal_action_ids": optimum,
        "root_tie_structure": (
            "KEEP_uniquely_optimal"
            if optimum == ["KEEP"]
            else (
                "KEEP_tied_optimal"
                if "KEEP" in optimum
                else "SWITCH_strictly_optimal"
            )
        ),
        "action_outcomes": action_rows,
        "root_path": str(root_path),
        "root_file_sha256": call["root_snapshot_sha256"],
        "physical_snapshot_hash": root.env_snapshot_hash,
        "runtime_snapshot_hash": root.runtime_snapshot.digest,
        "tape_hash": root.tape_hash,
        "tape_offset": root.tape_offset,
        "root_state_hash": root.search_state_hash,
        "semantic_hash": canonical_hash(semantic_value(semantic)),
    }


def _root_source(
    episode_id: str,
    *,
    output: Path,
) -> tuple[Path, str, str] | None:
    candidates = (
        (
            output
            / "episodes"
            / episode_id
            / "phase75_root_once_exact_d1"
            / "episode.json",
            protocol_payload()["protocol_fingerprint"],
            "phase75a_missing_only",
        ),
        (
            PHASE75_RESULT_ROOT
            / "episodes"
            / episode_id
            / "phase75_root_once_exact_d1"
            / "episode.json",
            PHASE75A_SOURCE_PHASE75_FINGERPRINT,
            "phase75_pilot",
        ),
    )
    return next(
        (
            (path, fingerprint, source)
            for path, fingerprint, source in candidates
            if path.exists()
        ),
        None,
    )


def build_root_inventory(output: Path) -> dict[str, Any]:
    output = Path(output)
    phase7_protocol = _load_json(PHASE7_RESULT_ROOT / "phase7_protocol.json")
    phase7_fingerprint = phase7_protocol["experiment_fingerprint"]
    episode_manifest = _load_json(
        PHASE7_RESULT_ROOT / "phase7_episode_manifest.json"
    )
    rows = []
    for metadata in episode_manifest["episodes"]:
        episode_id = metadata["episode_id"]
        context_path = (
            PHASE7_RESULT_ROOT
            / "episodes"
            / episode_id
            / "context_best_fixed"
            / "episode.json"
        )
        context = _load_episode(
            context_path,
            fingerprint=phase7_fingerprint,
        )
        if context is None:
            raise FileNotFoundError(context_path)
        context_result = context["result"]
        root_source = _root_source(episode_id, output=output)
        root_outcome = (
            root_outcome_from_episode(
                root_source[0],
                fingerprint=root_source[1],
                source=root_source[2],
            )
            if root_source is not None
            else None
        )
        rows.append(
            {
                "episode_index": int(metadata["episode_index"]),
                "episode_id": episode_id,
                "workload_family": metadata["workload_family"],
                "topology_family": metadata["topology_family"],
                "tape_family": metadata["tape_profile"]["tape_family"],
                "context_best_available": True,
                "root_once_available": root_outcome is not None,
                "paired_complete": root_outcome is not None,
                "context_best_status": context_result[
                    "terminal_status"
                ],
                "context_best_cost": float(
                    context_result["evaluation_makespan"]
                ),
                "context_best_episode_semantic_hash": context[
                    "episode_semantic_hash"
                ],
                "root_once_status": (
                    root_outcome["closed_loop_status"]
                    if root_outcome is not None
                    else None
                ),
                "root_once_cost": (
                    root_outcome["closed_loop_cost"]
                    if root_outcome is not None
                    else None
                ),
                "root_action_count": (
                    root_outcome["root_action_count"]
                    if root_outcome is not None
                    else None
                ),
                "root_exact_converged": (
                    root_outcome["root_exact_converged"]
                    if root_outcome is not None
                    else None
                ),
                "root_search_regret": (
                    root_outcome["root_search_regret"]
                    if root_outcome is not None
                    else None
                ),
                "physical_snapshot_hash": (
                    root_outcome["physical_snapshot_hash"]
                    if root_outcome is not None
                    else metadata["initial_physical_snapshot_hash"]
                ),
                "runtime_snapshot_hash": (
                    root_outcome["runtime_snapshot_hash"]
                    if root_outcome is not None
                    else metadata["canonical_initial_runtime_hash"]
                ),
                "tape_hash": metadata["tape_hash"],
                "tape_offset": 0,
                "root_outcome": root_outcome,
            }
        )
    payload = {
        "schema_version": "skycausal.phase75a-root-inventory.v1",
        "source_phase7_fingerprint": phase7_fingerprint,
        "episode_count": len(rows),
        "context_best_count": sum(
            item["context_best_available"] for item in rows
        ),
        "root_once_count": sum(
            item["root_once_available"] for item in rows
        ),
        "paired_complete_count": sum(
            item["paired_complete"] for item in rows
        ),
        "missing_root_episode_ids": [
            item["episode_id"]
            for item in rows
            if not item["root_once_available"]
        ],
        "rows": rows,
    }
    payload["semantic_hash"] = canonical_hash(semantic_value(payload))
    return payload


def run_stage0(
    output: Path = PHASE75A_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    protocol = freeze_protocol(output)
    inventory = build_root_inventory(output)
    atomic_json(output / "phase75a_root_inventory.json", inventory)
    atomic_json(
        output / "phase75a_existing_root_inventory.json",
        inventory,
    )
    report = {
        "schema_version": "skycausal.phase75a-stage0-report.v1",
        "simulator_calls": 0,
        "protocol_fingerprint": protocol["protocol_fingerprint"],
        "episode_count": inventory["episode_count"],
        "context_best_count": inventory["context_best_count"],
        "root_once_count": inventory["root_once_count"],
        "paired_complete_count": inventory["paired_complete_count"],
        "missing_root_count": len(
            inventory["missing_root_episode_ids"]
        ),
        "inventory_semantic_hash": inventory["semantic_hash"],
    }
    atomic_json(output / "phase75a_stage0_report.json", report)
    return report
