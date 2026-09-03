"""CLI for Phase 7 paper-grade analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment.skycausal.phase7.analysis import analyze


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    value = analyze(parse_args().output)
    print(json.dumps(value, indent=2, sort_keys=True))
