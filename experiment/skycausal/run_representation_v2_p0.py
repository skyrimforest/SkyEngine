"""CLI for the artifact-only Representation V2 P0 audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment.skycausal.representation_v2.p0_inventory import run_p0
from experiment.skycausal.representation_v2.protocol import (
    REPRESENTATION_V2_P0_OUTPUT,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inventory frozen raw state and audit Phase 7.7 contradiction "
            "pairs without simulator transitions or model training."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPRESENTATION_V2_P0_OUTPUT,
    )
    return parser.parse_args()


def main() -> dict:
    args = parse_args()
    return run_p0(args.output.resolve())


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
