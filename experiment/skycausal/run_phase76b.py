"""CLI for Phase 7.6B staged execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment.skycausal.phase76b.analysis import (
    run_development_diagnostics,
)
from experiment.skycausal.phase76b.confirmation import (
    run_confirmation_analysis,
)
from experiment.skycausal.phase76b.modeling import run_model_development
from experiment.skycausal.phase76b.protocol import PHASE76B_DEFAULT_OUTPUT
from experiment.skycausal.phase76b.replay import run_replay
from experiment.skycausal.phase76b.reporting import generate_audit
from experiment.skycausal.phase76b.runner import run_batch, run_calibration
from experiment.skycausal.phase76b.stage0 import run_stage0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=(
            "stage0",
            "calibration",
            "development-dev",
            "development-eval",
            "development-diagnostics",
            "models",
            "confirmation-dev",
            "confirmation-eval",
            "confirmation-analysis",
            "replay",
            "audit",
        ),
    )
    parser.add_argument("--output", type=Path, default=PHASE76B_DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    return parser.parse_args()


def main() -> dict:
    args = parse_args()
    output = args.output.resolve()
    if args.stage == "stage0":
        return run_stage0(output)
    if args.stage == "calibration":
        return run_calibration(output)
    if args.stage == "development-diagnostics":
        return run_development_diagnostics(output)
    if args.stage == "models":
        return run_model_development(output)
    if args.stage == "confirmation-analysis":
        return run_confirmation_analysis(output)
    if args.stage == "replay":
        return run_replay(output)
    if args.stage == "audit":
        return generate_audit(output)
    population, future = args.stage.split("-")
    return run_batch(
        output,
        population_split=population,
        future_split=(
            "development" if future == "dev" else "evaluation"
        ),
        max_workers=args.workers,
    )


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
