"""CLI for the bounded Phase 7.6 multi-future pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment.skycausal.phase76.analysis import analyze_prefix
from experiment.skycausal.phase76.audit import generate_audit
from experiment.skycausal.phase76.protocol import PHASE76_DEFAULT_OUTPUT
from experiment.skycausal.phase76.replay import run_replay
from experiment.skycausal.phase76.runner import (
    run_batch,
    run_calibration,
)
from experiment.skycausal.phase76.stage0 import run_stage0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=(
            "stage0",
            "calibration",
            "development",
            "held",
            "analysis",
            "replay",
            "audit",
        ),
    )
    parser.add_argument("--output", type=Path, default=PHASE76_DEFAULT_OUTPUT)
    parser.add_argument("--development-k", type=int)
    parser.add_argument("--workers", type=int, default=6)
    return parser.parse_args()


def main() -> dict:
    args = parse_args()
    output = args.output.resolve()
    if args.stage == "stage0":
        return run_stage0(output)
    if args.stage == "calibration":
        return run_calibration(output)
    if args.stage == "development":
        if args.development_k is None:
            raise ValueError("development stage requires --development-k")
        return run_batch(
            output,
            split="development",
            development_k=args.development_k,
            max_workers=args.workers,
        )
    if args.stage == "held":
        return run_batch(
            output,
            split="held",
            max_workers=args.workers,
        )
    if args.stage == "analysis":
        if args.development_k is None:
            raise ValueError("analysis stage requires --development-k")
        return analyze_prefix(
            output,
            development_k=args.development_k,
        )
    if args.stage == "replay":
        return run_replay(output)
    return generate_audit(output)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
