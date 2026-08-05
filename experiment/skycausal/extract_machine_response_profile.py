#!/usr/bin/env python3
"""Flatten one machine-response experiment into paired profile rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


EXTRACT_SCHEMA_VERSION = "skycausal.machine-response-profile-rows.v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_rows(
    payload: dict,
    *,
    profile: str,
    response_action: str | None = None,
) -> list[dict]:
    if not isinstance(payload, dict):
        raise ValueError("machine response result must be an object")
    config = payload.get("config")
    cases = payload.get("cases")
    if not isinstance(config, dict) or not isinstance(cases, list):
        raise ValueError("machine response result is missing config/cases")
    episode_cap = int(config["max_steps"])
    rows = []
    for case in cases:
        for experiment in case.get("experiments", []):
            if (
                response_action is not None
                and experiment.get("response_action") != response_action
            ):
                continue
            if not experiment.get("eligible"):
                continue
            outcome = experiment.get("outcome")
            if not isinstance(outcome, dict):
                raise ValueError(
                    "eligible machine response is missing terminal outcome"
                )
            revisions = outcome.get("plan_revisions", [])
            solver_wall_time = sum(
                float(revision.get("solver_wall_time", 0.0))
                for revision in revisions
                if isinstance(revision, dict)
            )
            immediate_invariants = experiment.get(
                "immediate_invariants",
                {},
            )
            failed_invariants = sorted(
                name
                for name, passed in immediate_invariants.items()
                if passed is not True
            )
            rows.append(
                {
                    "extract_schema_version": EXTRACT_SCHEMA_VERSION,
                    "solver": profile,
                    "fjsp_instance": str(case["family"]),
                    "map": str(case["topology"]),
                    "seed": int(case["seed"]),
                    "severity": str(experiment["severity"]),
                    "response_action": str(
                        experiment["response_action"]
                    ),
                    "done": bool(outcome.get("done")),
                    "capped_makespan": float(
                        outcome.get("capped_makespan", episode_cap)
                    ),
                    "episode_cap": episode_cap,
                    "profile_compute_time_seconds": solver_wall_time,
                    "rollout_wall_time_seconds": float(
                        outcome.get("rollout_wall_time", 0.0)
                    ),
                    "physical_outcome_hash": outcome.get(
                        "physical_outcome_hash"
                    ),
                    "failed_immediate_invariants": failed_invariants,
                    "error": (
                        "failed_immediate_invariants"
                        if failed_invariants
                        else None
                    ),
                }
            )
    if not rows:
        raise ValueError("no eligible machine response rows found")
    return rows


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--response-action")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    rows = extract_rows(
        payload,
        profile=args.profile,
        response_action=args.response_action,
    )
    output = {
        "schema_version": EXTRACT_SCHEMA_VERSION,
        "input": {
            "path": str(args.input.resolve()),
            "sha256": _sha256_file(args.input),
        },
        "profile": args.profile,
        "row_count": len(rows),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "profile": args.profile,
                "row_count": len(rows),
            },
            sort_keys=True,
        )
    )
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
