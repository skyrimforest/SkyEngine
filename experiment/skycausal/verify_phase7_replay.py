"""Verify the independent hash-seed/order Phase 7 replay."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

from experiment.skycausal.phase7.integrity import (
    atomic_json,
    semantic_value,
)
from experiment.skycausal.phase7.protocol import (
    phase7_policy_matrix,
    replay_episode_ids,
)
from experiment.skycausal.solver_recipe import canonical_hash


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(canonical_output: Path, replay_output: Path) -> dict:
    canonical_output = Path(canonical_output).resolve()
    replay_output = Path(replay_output).resolve()
    canonical_protocol = _load(
        canonical_output / "phase7_protocol.json"
    )
    replay_protocol = _load(replay_output / "phase7_protocol.json")
    if canonical_protocol != replay_protocol:
        raise ValueError("canonical/replay Phase 7 protocols differ")
    canonical_records = _load(
        canonical_output / "phase7_closed_loop_records.json"
    )
    replay_records = _load(
        replay_output / "phase7_closed_loop_records.json"
    )
    replay_ids = set(replay_episode_ids())
    policy_ids = {
        policy.policy_id for policy in phase7_policy_matrix()
    }
    expected = {
        (episode_id, policy_id)
        for episode_id in replay_ids
        for policy_id in policy_ids
    }

    def indexed(payload):
        return {
            (row["episode_id"], row["policy"]["policy_id"]): row
            for row in payload["rows"]
        }

    canonical = indexed(canonical_records)
    replay = indexed(replay_records)
    missing_canonical = sorted(expected - set(canonical))
    missing_replay = sorted(expected - set(replay))
    unexpected_replay = sorted(set(replay) - expected)
    mismatches = []
    episode_hash_mismatches = []
    for pair in sorted(expected & set(canonical) & set(replay)):
        left = semantic_value(deepcopy(canonical[pair]))
        right = semantic_value(deepcopy(replay[pair]))
        if left != right:
            mismatches.append(
                {
                    "episode_id": pair[0],
                    "policy_id": pair[1],
                    "canonical_hash": canonical_hash(left),
                    "replay_hash": canonical_hash(right),
                }
            )
        canonical_episode = _load(
            canonical_output
            / "episodes"
            / pair[0]
            / pair[1]
            / "episode.json"
        )
        replay_episode = _load(
            replay_output
            / "episodes"
            / pair[0]
            / pair[1]
            / "episode.json"
        )
        if (
            canonical_episode["episode_semantic_hash"]
            != replay_episode["episode_semantic_hash"]
        ):
            episode_hash_mismatches.append(
                {
                    "episode_id": pair[0],
                    "policy_id": pair[1],
                    "canonical_hash": canonical_episode[
                        "episode_semantic_hash"
                    ],
                    "replay_hash": replay_episode[
                        "episode_semantic_hash"
                    ],
                }
            )
    passed = not (
        missing_canonical
        or missing_replay
        or unexpected_replay
        or mismatches
        or episode_hash_mismatches
    )
    failed_pairs = {
        (row["episode_id"], row["policy_id"])
        for row in (*mismatches, *episode_hash_mismatches)
    }
    report = {
        "schema_version": "skycausal.phase7-replay-report.v1",
        "experiment_fingerprint": canonical_protocol[
            "experiment_fingerprint"
        ],
        "canonical_hash_seed": canonical_records["run_hash_seed"],
        "replay_hash_seed": replay_records["run_hash_seed"],
        "replay_episode_count": len(replay_ids),
        "policy_count": len(policy_ids),
        "expected_row_count": len(expected),
        "matched_row_count": len(expected) - len(failed_pairs),
        "reverse_order": _load(
            replay_output / "phase7_run_report.json"
        )["reverse_order"],
        "missing_canonical": [list(item) for item in missing_canonical],
        "missing_replay": [list(item) for item in missing_replay],
        "unexpected_replay": [list(item) for item in unexpected_replay],
        "semantic_mismatches": mismatches,
        "episode_semantic_hash_mismatches": (
            episode_hash_mismatches
        ),
        "passed": passed,
    }
    report["report_hash"] = canonical_hash(report)
    atomic_json(canonical_output / "replay_report.json", report)
    atomic_json(replay_output / "replay_report.json", report)
    if not passed:
        raise RuntimeError("Phase 7 deterministic replay failed")
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--canonical-output", type=Path, required=True)
    parser.add_argument("--replay-output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    value = verify(
        args.canonical_output,
        args.replay_output,
    )
    print(json.dumps(value, indent=2, sort_keys=True))
