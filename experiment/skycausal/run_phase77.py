"""CLI for the artifact-only Phase 7.7 diagnosis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment.skycausal.phase77.analysis import run_analysis
from experiment.skycausal.phase77.protocol import PHASE77_DEFAULT_OUTPUT
from experiment.skycausal.phase77.reporting import generate_audit


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("analysis", "audit", "all"))
    parser.add_argument("--output", type=Path, default=PHASE77_DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> dict:
    args = parse_args()
    output = args.output.resolve()
    if args.stage == "analysis":
        return run_analysis(output)
    if args.stage == "audit":
        return generate_audit(output)
    analysis = run_analysis(output)
    audit = generate_audit(output)
    return {"analysis": analysis, "audit": audit}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
