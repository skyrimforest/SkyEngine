"""Independent semantic analysis over frozen Phase 5A artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase5a_trigger_20260814"
)
THRESHOLD = 0.4
DELTA = 2.0


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def run(root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    report = _load(root / "phase5a_report.json")
    scored = report["trigger_analysis"]["scored_records"]
    positives = [
        row
        for row in scored
        if (
            row["oracle_gain"] is not None
            and float(row["oracle_gain"]) >= DELTA
        )
    ]
    negatives = [row for row in scored if row not in positives]
    hard_positives = sorted(
        positives,
        key=lambda row: (
            bool(row["trigger"]),
            abs(float(row["score"]) - THRESHOLD),
            -float(row["oracle_gain"]),
            row["record_id"],
        ),
    )
    hard_negatives = sorted(
        (row for row in negatives if row["trigger"]),
        key=lambda row: (
            -float(row["score"]),
            -float(row["oracle_gain"] or 0.0),
            row["record_id"],
        ),
    )

    policy_rows = [
        _load(path)
        for path in sorted((root / "policy_pairs").glob("*.json"))
    ]
    by_key = {
        (row["pair_id"], row["method_label"]): row
        for row in policy_rows
    }
    trigger_periodic_pairs = []
    for pair_id in sorted(
        {
            row["pair_id"]
            for row in policy_rows
            if row["method_label"] == "state_triggered"
        }
    ):
        trigger = by_key[(pair_id, "state_triggered")]["run"]
        periodic = by_key[(pair_id, "periodic_20")]["run"]
        trigger_periodic_pairs.append(
            {
                "pair_id": pair_id,
                "trigger_calls": trigger["search_invocations"],
                "periodic_calls": periodic["search_invocations"],
                "trigger_makespan": trigger["terminal_makespan"],
                "periodic_makespan": periodic["terminal_makespan"],
                "trigger_minus_periodic_makespan": (
                    float(trigger["terminal_makespan"])
                    - float(periodic["terminal_makespan"])
                ),
            }
        )

    route_rows = [
        _load(path)
        for path in sorted((root / "route_pairs").glob("*.json"))
    ]
    route_summary = []
    for row in route_rows:
        result = row["result"]
        outcomes = result["terminal_outcomes"]
        winner = min(
            outcomes,
            key=lambda recipe_id: (
                float(outcomes[recipe_id]),
                recipe_id,
            ),
        )
        route_summary.append(
            {
                "pair_id": row["pair_id"],
                "edge_l1": result["heatmap_distances"]["edge_l1"],
                "edge_jensen_shannon": result[
                    "heatmap_distances"
                ]["edge_jensen_shannon"],
                "reservation_hhi": result["actual_checkpoint"][
                    "values"
                ].get("traffic.edge_hhi"),
                "liveness_hhi": result["alternative_checkpoint"][
                    "values"
                ].get("traffic.edge_hhi"),
                "terminal_outcomes": outcomes,
                "terminal_winner": winner,
            }
        )

    analysis = {
        "schema_version": "skycausal.phase5a-analysis.v1",
        "experiment_fingerprint": report["experiment_fingerprint"],
        "dataset_hash": report["dataset"]["dataset_hash"],
        "hard_positive_definition": (
            "oracle_gain>=2, ranked first by false-negative status, then "
            "distance to frozen threshold and gain"
        ),
        "hard_positive_count": len(positives),
        "false_negative_count": sum(not row["trigger"] for row in positives),
        "hard_positive_examples": hard_positives[:10],
        "hard_negative_definition": (
            "frozen detector triggers while oracle_gain<2"
        ),
        "hard_negative_count": len(hard_negatives),
        "hard_negative_examples": hard_negatives[:10],
        "compute_matched_comparison": {
            "trigger_method": "state_triggered",
            "periodic_method": "periodic_20",
            "pairs": trigger_periodic_pairs,
            "trigger_total_calls": sum(
                row["trigger_calls"] for row in trigger_periodic_pairs
            ),
            "periodic_total_calls": sum(
                row["periodic_calls"] for row in trigger_periodic_pairs
            ),
            "mean_trigger_minus_periodic_makespan": mean(
                row["trigger_minus_periodic_makespan"]
                for row in trigger_periodic_pairs
            ),
            "trigger_better_pairs": sum(
                row["trigger_minus_periodic_makespan"] < 0
                for row in trigger_periodic_pairs
            ),
            "tied_pairs": sum(
                row["trigger_minus_periodic_makespan"] == 0
                for row in trigger_periodic_pairs
            ),
            "periodic_better_pairs": sum(
                row["trigger_minus_periodic_makespan"] > 0
                for row in trigger_periodic_pairs
            ),
        },
        "route_pairs": route_summary,
        "conclusion": (
            "RuleTrigger-v1 is not established as superior to "
            "compute-matched Periodic-20 on six pilot pairs."
        ),
    }
    _write(root / "phase5a_analysis.json", analysis)
    return analysis


if __name__ == "__main__":
    run()
