#!/usr/bin/env python3
"""Correctly select a failure-free Phase 4E case from frozen raw artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = (
    REPO_ROOT
    / "experiment/skycausal/results/phase4e_trigger_20260813"
)


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _write(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _top_edges(heatmap: dict[str, Any], limit: int = 10):
    return [
        {"edge": edge, "count": count}
        for edge, count in sorted(
            (heatmap.get("edge_count") or {}).items(),
            key=lambda item: (-int(item[1]), item[0]),
        )[:limit]
    ]


def analyze(results: Path) -> dict[str, Any]:
    raw_report_path = results / "phase4e_trigger_report.json"
    raw_report = _load(raw_report_path)
    context_rows = [
        row
        for row in raw_report["policy_rows"]
        if row["method"] == "state_triggered"
        and row["tape_id"] == "no_failure"
        and row["state_category"] in {
            "normal",
            "high_machine_utilization",
            "transport_congestion",
            "late_stage_workload",
        }
    ]
    candidates = []
    for row in context_rows:
        pair_path = (
            results
            / "policy_pairs"
            / (
                f"{row['context_id']}__{row['tape_id']}"
                "__state_triggered.json"
            )
        )
        pair = _load(pair_path)
        labels = {
            int(record["step"]): record
            for record in pair["label_records"]
        }
        for index, decision in enumerate(pair["run"]["decision_trace"]):
            label = labels.get(int(decision["step"]))
            if (
                decision["search_invoked"]
                and label is not None
                and float(label.get("oracle_gain") or 0.0) > 0
                and str(decision["search_best_action"]).startswith("SWITCH:")
            ):
                later = (
                    pair["run"]["decision_trace"][index + 1]
                    if index + 1 < len(pair["run"]["decision_trace"])
                    else None
                )
                candidates.append(
                    (
                        float(label["oracle_gain"]),
                        row,
                        decision,
                        later,
                        label,
                        pair_path,
                    )
                )
    if not candidates:
        raise RuntimeError("no failure-free triggered SWITCH case exists")
    gain, row, before, after, label, pair_path = max(
        candidates,
        key=lambda item: (item[0], -int(item[2]["step"])),
    )
    before_heatmap = before.get("heatmap") or {}
    after_heatmap = (after or {}).get("heatmap") or {}
    before_edges = set(before_heatmap.get("edge_count") or {})
    after_edges = set(after_heatmap.get("edge_count") or {})
    union = before_edges | after_edges
    before_features = before["features"]
    after_features = (after or {}).get("features")
    case = {
        "schema_version": "skycausal.phase4e-nonfailure-case.v1",
        "selection_correction": {
            "raw_selector_bug": (
                "raw selector treated tape_id=no_failure as proof that "
                "the root had no active disruption"
            ),
            "raw_selected_context": raw_report[
                "nonfailure_case_study"
            ]["context_id"],
            "supersedes_raw_case_study": True,
            "eligibility": (
                "no-failure Tape and state category without an active "
                "failure at the frozen root"
            ),
        },
        "context_id": row["context_id"],
        "state_category": row["state_category"],
        "tape_id": row["tape_id"],
        "failure_free": True,
        "trigger_step": before["step"],
        "trigger_decision": before["trigger"],
        "active_recipe_before": label["active_recipe_id"],
        "chosen_action": before["search_best_action"],
        "keep_terminal_outcome": label["keep_terminal_outcome"],
        "oracle_best_outcome": label["oracle_best_outcome"],
        "oracle_gain": gain,
        "terminal_makespan": row["terminal_makespan"],
        "search_invocations": row["search_invocations"],
        "before_features": before_features,
        "post_switch_step": after.get("step") if after else None,
        "after_features": after_features,
        "feature_change": {
            "pending_transfer_count": (
                after_features["transport"]["pending_transfer_count"]
                - before_features["transport"]["pending_transfer_count"]
                if after_features
                else None
            ),
            "transport_completion_rate": (
                after_features["transport"][
                    "recent_transport_completion_rate"
                ]
                - before_features["transport"][
                    "recent_transport_completion_rate"
                ]
                if after_features
                else None
            ),
            "transport_progress_drop": (
                after_features["progress"]["transport_progress_drop"]
                - before_features["progress"]["transport_progress_drop"]
                if after_features
                else None
            ),
            "replan_rate": (
                after_features["solver"]["replan_rate"]
                - before_features["solver"]["replan_rate"]
                if after_features
                else None
            ),
        },
        "traffic_comparison": {
            "directed_edges": True,
            "before_top_edges": _top_edges(before_heatmap),
            "after_top_edges": _top_edges(after_heatmap),
            "edge_set_jaccard": (
                len(before_edges & after_edges) / len(union)
                if union
                else 1.0
            ),
            "maximum_edge_share_before": before_features["traffic"][
                "maximum_edge_share"
            ],
            "maximum_edge_share_after": (
                after_features["traffic"]["maximum_edge_share"]
                if after_features
                else None
            ),
            "edge_hhi_before": before_features["traffic"]["edge_hhi"],
            "edge_hhi_after": (
                after_features["traffic"]["edge_hhi"]
                if after_features
                else None
            ),
            "solver_specific_route_preference_conclusion": (
                "not identified: executed edge sets differ after the "
                "switch, but physical state and time also differ; a paired "
                "same-state route trace experiment is required"
            ),
        },
        "before_heatmap": before_heatmap,
        "after_heatmap": after_heatmap,
        "source_artifacts": {
            "raw_report": str(raw_report_path.relative_to(REPO_ROOT)),
            "raw_report_sha256": _sha256(raw_report_path),
            "policy_pair": str(pair_path.relative_to(REPO_ROOT)),
            "policy_pair_sha256": _sha256(pair_path),
        },
    }
    _write(results / "case_study_nonfailure.json", case)
    _write(
        results / "node_heatmap_nonfailure_before.json",
        {
            "schema_version": "skycausal.node-heatmap.v1",
            "context_id": case["context_id"],
            "step": case["trigger_step"],
            "node_count": before_heatmap.get("node_count") or {},
            "occupancy_count": (
                before_heatmap.get("occupancy_count") or {}
            ),
        },
    )
    _write(
        results / "edge_heatmap_nonfailure_before.json",
        {
            "schema_version": "skycausal.edge-heatmap.v1",
            "context_id": case["context_id"],
            "step": case["trigger_step"],
            "directed": True,
            "edge_count": before_heatmap.get("edge_count") or {},
        },
    )
    _write(
        results / "edge_heatmap_nonfailure_after.json",
        {
            "schema_version": "skycausal.edge-heatmap.v1",
            "context_id": case["context_id"],
            "step": case["post_switch_step"],
            "directed": True,
            "edge_count": after_heatmap.get("edge_count") or {},
        },
    )
    analysis = {
        "schema_version": "skycausal.phase4e-trigger-analysis.v1",
        "raw_report_sha256": _sha256(raw_report_path),
        "dataset_hash": raw_report["dataset"]["dataset_hash"],
        "threshold_calibration": raw_report["threshold_calibration"],
        "policy_aggregate": raw_report["policy_aggregate"],
        "online_trigger_metrics": raw_report["online_trigger_metrics"],
        "method_pareto_frontier": raw_report["method_pareto_frontier"],
        "opportunity_gain_relationship": raw_report[
            "opportunity_gain_relationship"
        ],
        "all_roots_unchanged": raw_report["all_roots_unchanged"],
        "corrected_nonfailure_case_study": case,
    }
    _write(results / "phase4e_trigger_analysis.json", analysis)
    return analysis


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = analyze(Path(args.results).resolve())
    print(
        json.dumps(
            {
                "dataset_hash": result["dataset_hash"],
                "case_context": result[
                    "corrected_nonfailure_case_study"
                ]["context_id"],
                "case_gain": result[
                    "corrected_nonfailure_case_study"
                ]["oracle_gain"],
            },
            indent=2,
            sort_keys=True,
        )
    )
