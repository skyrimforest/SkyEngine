"""CLI: freeze the M-C0 operator-combination contract (T1).

Runs the switch-cost probe on one spec per workload family, fills the
measured column of the switching-cost table and freezes contract.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment.skycausal.golden_trace.pool import (
    golden_trace_round1_recipes,
)
from experiment.skycausal.operator_contract import (
    SwitchingCostTable,
    freeze_contract,
    measure_switch_costs,
)
from experiment.skycausal.phase7.protocol import phase7_episode_specs
from experiment.skycausal.solver_catalog import SolverCatalog

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    REPO_ROOT / "experiment/skycausal/results/mc0_contract_20260827"
)


def run(args) -> dict:
    catalog = SolverCatalog.from_runtime_factories()
    recipes = golden_trace_round1_recipes(
        service_url=args.fjsp_service_url,
    )
    specs = {}
    for spec in phase7_episode_specs():
        specs.setdefault(spec.workload.family, spec)
    measured: dict[str, list[float]] = {}
    for family, spec in sorted(specs.items()):
        sample = measure_switch_costs(
            spec=spec,
            catalog=catalog,
            recipes=recipes,
            repeats=args.repeats,
        )
        print(f"[mc0] {family}: {len(sample)} recipes probed", flush=True)
        for recipe_id, value in sample.items():
            measured.setdefault(recipe_id, []).append(value)
    table = SwitchingCostTable(
        measured_switch_ms_by_recipe={
            recipe_id: round(sum(v) / len(v), 1)
            for recipe_id, v in sorted(measured.items())
        }
    )
    contract = freeze_contract(Path(args.output), cost_table=table)
    print(
        json.dumps(
            {
                "contract_hash": contract["contract_hash"],
                "v0_recipes": len(contract["v0_frozen_pool"]["recipe_ids"]),
                "v1_recipes": len(contract["v1_open_grammar"]["recipe_ids"]),
                "measured_switch_ms": table.measured_switch_ms_by_recipe,
                "output": str(Path(args.output) / "contract.json"),
            },
            indent=2,
        )
    )
    return contract


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--fjsp-service-url", default="http://localhost:18120"
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
