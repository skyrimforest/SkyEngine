"""Compare complete Phase 6 matrices produced by independent processes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiment.skycausal.run_phase6_oracle_subset import (
    _atomic_json,
    _load,
)
from experiment.skycausal.solver_recipe import canonical_hash


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CANONICAL = (
    REPO_ROOT
    / "experiment/skycausal/results/phase6_end_to_end_20260814"
)


def _semantic(value):
    if isinstance(value, dict):
        return {
            key: _semantic(item)
            for key, item in value.items()
            if (
                key
                not in {
                    "runtime_ms",
                    "wall_clock_ms",
                    "monitor_runtime_ms",
                    "trigger_runtime_ms",
                    "search_runtime_ms",
                    "execution_solver_runtime_ms",
                    "execution_runtime_ms",
                    "decision_latencies_ms",
                }
                and not str(key).endswith("_runtime_ms")
                and not str(key).endswith("_latency_ms")
            )
        }
    if isinstance(value, list):
        return [_semantic(item) for item in value]
    return value


def _rows(results: Path):
    records = _load(results / "phase6_main_records.json")
    rows = records["rows"]
    by_key = {
        (row["episode_id"], row["policy"]["policy_id"]): row
        for row in rows
    }
    if len(rows) != 336 or len(by_key) != 336:
        raise ValueError(f"incomplete replay matrix: {results}")
    semantic_hash = canonical_hash(_semantic(rows))
    if semantic_hash != records["semantic_hash"]:
        raise ValueError(f"record semantic hash mismatch: {results}")
    return records, by_key


def verify(canonical: Path, replay_specs):
    canonical = canonical.resolve()
    canonical_protocol = _load(canonical / "phase6_protocol.json")
    fingerprint = canonical_protocol["experiment_fingerprint"]
    canonical_records, canonical_rows = _rows(canonical)
    runs = []
    for seed, path in replay_specs:
        path = path.resolve()
        protocol = _load(path / "phase6_protocol.json")
        if protocol["experiment_fingerprint"] != fingerprint:
            raise ValueError(
                f"replay fingerprint mismatch for PYTHONHASHSEED={seed}"
            )
        records, rows = _rows(path)
        if set(rows) != set(canonical_rows):
            raise ValueError(
                f"replay key mismatch for PYTHONHASHSEED={seed}"
            )
        mismatches = []
        for key in sorted(rows):
            expected = canonical_rows[key]
            observed = rows[key]
            if observed["result_digest"] != expected["result_digest"]:
                mismatches.append(
                    {
                        "episode_id": key[0],
                        "policy_id": key[1],
                        "expected_result_digest": expected[
                            "result_digest"
                        ],
                        "observed_result_digest": observed[
                            "result_digest"
                        ],
                    }
                )
        if mismatches:
            raise ValueError(
                f"semantic replay mismatches for PYTHONHASHSEED={seed}: "
                f"{len(mismatches)}"
            )
        runs.append(
            {
                "python_hash_seed": int(seed),
                "results_path": str(path),
                "row_count": len(rows),
                "records_semantic_hash": records["semantic_hash"],
                "all_result_digests_match": True,
                "mismatch_count": 0,
            }
        )
    report: dict[str, Any] = {
        "schema_version": "skycausal.phase6-replay-report.v1",
        "experiment_fingerprint": fingerprint,
        "canonical_results_path": str(canonical),
        "canonical_records_semantic_hash": canonical_records[
            "semantic_hash"
        ],
        "expected_row_count": 336,
        "runs": runs,
        "all_protocol_fingerprints_match": True,
        "all_record_semantic_hashes_match": all(
            row["records_semantic_hash"]
            == canonical_records["semantic_hash"]
            for row in runs
        ),
        "all_result_digests_match": all(
            row["all_result_digests_match"] for row in runs
        ),
    }
    report["semantic_hash"] = canonical_hash(
        {
            key: value
            for key, value in report.items()
            if key not in {"semantic_hash", "canonical_results_path"}
        }
    )
    _atomic_json(canonical / "phase6_replay_report.json", report)
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--canonical",
        type=Path,
        default=DEFAULT_CANONICAL,
    )
    parser.add_argument(
        "--replay",
        action="append",
        required=True,
        metavar="SEED=PATH",
    )
    args = parser.parse_args()
    specs = []
    for value in args.replay:
        seed, separator, path = value.partition("=")
        if not separator:
            parser.error("--replay must use SEED=PATH")
        specs.append((int(seed), Path(path)))
    args.replay_specs = specs
    return args


if __name__ == "__main__":
    args = parse_args()
    value = verify(args.canonical, args.replay_specs)
    print(json.dumps(value, indent=2, sort_keys=True))
