"""Seed-29 reverse-order replay for the Phase 7.6 pilot."""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from typing import Any, Mapping

from experiment.skycausal.phase7.integrity import atomic_json, semantic_value
from experiment.skycausal.phase76.protocol import (
    PHASE76_DEFAULT_OUTPUT,
    PHASE76_REPLAY_HASH_SEED,
    protocol_payload,
)
from experiment.skycausal.phase76.runner import (
    _load_outcome,
    _semantic_payload,
    evaluate_future,
)
from experiment.skycausal.solver_recipe import canonical_hash


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def replay_selection(
    action_outcomes: Mapping[str, Any],
    *,
    count: int = 12,
) -> list[dict[str, Any]]:
    rows = []
    for outcome in action_outcomes["rows"]:
        identity_hash = canonical_hash(
            {
                "context_id": outcome["context_id"],
                "future_id": outcome["future_id"],
                "tape_hash": outcome["tape_hash"],
            }
        )
        rows.append(
            {
                "identity_hash": identity_hash,
                "context_id": outcome["context_id"],
                "future_id": outcome["future_id"],
                "future_split": outcome["future_split"],
                "future_index": int(outcome["future_index"]),
                "tape_hash": outcome["tape_hash"],
                "canonical_semantic_hash": outcome["semantic_hash"],
            }
        )
    return sorted(
        rows,
        key=lambda item: (item["identity_hash"], item["future_id"]),
    )[:count]


def _compare(
    canonical: Mapping[str, Any],
    replay: Mapping[str, Any],
    selection: Mapping[str, Any],
) -> dict[str, Any]:
    action_table_match = (
        replay["action_outcomes"] == canonical["action_outcomes"]
    )
    selected_match = all(
        replay[key] == canonical[key]
        for key in (
            "selected_action_id",
            "selected_recipe_id",
            "selected_terminal_status",
            "selected_evaluation_cost",
        )
    )
    terminal_status_match = [
        item["terminal_status"] for item in replay["action_outcomes"]
    ] == [
        item["terminal_status"] for item in canonical["action_outcomes"]
    ]
    candidate_contract_match = (
        replay["candidate_action_ids"]
        == canonical["candidate_action_ids"]
    )
    semantic_hash_match = (
        replay["semantic_hash"] == canonical["semantic_hash"]
    )
    semantic_recomputed = canonical_hash(
        _semantic_payload(replay)
    ) == replay["semantic_hash"]
    checks = {
        "selected_outcome_match": selected_match,
        "action_cost_table_match": action_table_match,
        "terminal_status_match": terminal_status_match,
        "candidate_contract_match": candidate_contract_match,
        "semantic_hash_match": semantic_hash_match,
        "semantic_hash_recomputed": semantic_recomputed,
        "root_unchanged": bool(replay["root_unchanged"]),
        "exact_converged": bool(replay["exact_converged"]),
    }
    return {
        "schema_version": "skycausal.phase76-replay-case.v1",
        **deepcopy(dict(selection)),
        "execution_order": replay["execution_order"],
        "candidate_action_ids": replay["candidate_action_ids"],
        "replay_semantic_hash": replay["semantic_hash"],
        "checks": checks,
        "passed": all(checks.values()),
    }


def run_replay(
    output: Path = PHASE76_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    if os.environ.get("PYTHONHASHSEED") != str(
        PHASE76_REPLAY_HASH_SEED
    ):
        raise RuntimeError("Phase 7.6 replay requires PYTHONHASHSEED=29")
    output = Path(output)
    action_outcomes = _load_json(
        output / "phase76_action_outcomes.json"
    )
    selected = replay_selection(action_outcomes)
    if len(selected) != 12:
        raise ValueError("Phase 7.6 replay requires 12 cases")
    canonical_by_id = {
        str(item["future_id"]): item
        for item in action_outcomes["rows"]
    }
    destination = output / "replay_seed29"
    rows = []
    for selection in reversed(selected):
        future_id = str(selection["future_id"])
        canonical_path = output / "outcomes" / f"{future_id}.json"
        canonical = _load_outcome(canonical_path)
        replay = evaluate_future(
            output,
            future_id,
            reverse_actions=True,
            destination=destination,
        )
        if canonical_by_id[future_id]["semantic_hash"] != canonical[
            "semantic_hash"
        ]:
            raise ValueError("consolidated canonical outcome hash drift")
        row = _compare(canonical, replay, selection)
        rows.append(row)
        print(
            "[phase76 replay] "
            f"{len(rows)}/12 {future_id}: "
            f"match={row['checks']['semantic_hash_match']}",
            flush=True,
        )
    report = {
        "schema_version": "skycausal.phase76-replay-report.v1",
        "protocol_fingerprint": protocol_payload()[
            "protocol_fingerprint"
        ],
        "hash_seed": PHASE76_REPLAY_HASH_SEED,
        "selection_rule": (
            "12 lowest canonical identity hashes among evaluated cases"
        ),
        "selection_uses_outcomes": False,
        "reverse_task_order": True,
        "reverse_action_order": True,
        "expected_count": 12,
        "completed_count": len(rows),
        "semantic_match_count": sum(
            item["checks"]["semantic_hash_match"] for item in rows
        ),
        "action_table_match_count": sum(
            item["checks"]["action_cost_table_match"] for item in rows
        ),
        "terminal_status_match_count": sum(
            item["checks"]["terminal_status_match"] for item in rows
        ),
        "passed": len(rows) == 12 and all(
            item["passed"] for item in rows
        ),
        "rows": rows,
    }
    report["semantic_hash"] = canonical_hash(semantic_value(report))
    atomic_json(output / "phase76_replay_report.json", report)
    return report
