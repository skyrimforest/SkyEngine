#!/usr/bin/env python3
"""Run the frozen Phase 3 depth-1 counterfactual demonstration."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import date
import json
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sky_executor.grid_factory.factory.env_builder import (
    create_env_from_config,
)
from experiment.skycausal.candidate_admission import CandidateGenerator
from experiment.skycausal.counterfactual_evaluation import RolloutConfig
from experiment.skycausal.root_search import RootSearch
from experiment.skycausal.solver_catalog import SolverCatalog
from experiment.skycausal.solver_recipe import (
    ResearchCandidateAllowlist,
)
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
    Coordinator,
)
from sky_executor.grid_factory.factory.snapshot import ExogenousTape


DEMO_SCHEMA_VERSION = "skycausal.phase3-counterfactual-demo.v1"
DEFAULT_CONFIG = (
    REPO_ROOT
    / "experiment/skycausal/protocols/phase3_multi_factory_v0.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment/skycausal/results/phase3_counterfactual_20260813"
)


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _make_env(config: dict[str, Any]):
    env = create_env_from_config(
        deepcopy(config),
        mapf_algorithm="reservation_astar",
    )
    env.reset(seed=42)
    return env


def _shared_tape(env) -> ExogenousTape:
    processing_times = []
    for job in env.pogema_env.jobs:
        for operation in job.ops:
            options = operation.machine_options_with_time or [
                (machine_id, operation.proc_time)
                for machine_id in operation.machine_options
            ]
            for machine_id, value in options:
                processing_times.append(
                    {
                        "job_id": int(job.job_id),
                        "op_id": int(operation.op_id),
                        "machine_id": int(machine_id),
                        "value": float(value),
                    }
                )
    return ExogenousTape(
        exception_events=(
            {
                "step_offset": 8,
                "type": "machine_breakdown",
                "machine_id": 0,
                "duration_steps": 4,
            },
            {
                "step_offset": 14,
                "type": "agv_breakdown",
                "agv_id": 1,
                "duration_steps": 4,
            },
        ),
        processing_times=tuple(processing_times),
        strict_processing_times=True,
    )


def _advance_congested(env, steps: int = 8) -> None:
    coordinator = Coordinator(
        job_solver="greedy",
        assigner="nearest",
        route_solver="reservation_astar",
        job_solver_kwargs={"priority_rule": "SPT"},
        route_solver_kwargs={"seed": 42, "max_time": 128},
    )
    observation = env.observe()
    for _ in range(steps):
        actions = coordinator.decide(observation)
        observation, _rewards, terminations, _truncations, _info = (
            env.step(actions)
        )
        if terminations.get("job_done", False):
            break


def _scenario_envs(config: dict[str, Any]) -> dict[str, Any]:
    normal = _make_env(config)
    machine_failure = _make_env(config)
    machine_failure.exception_injector.inject_manual(
        machine_failure.pogema_env,
        machine_failure.env_timeline,
        {
            "type": "machine_breakdown",
            "machine_id": 0,
            "duration_steps": 6,
        },
    )
    agv_failure = _make_env(config)
    agv_failure.exception_injector.inject_manual(
        agv_failure.pogema_env,
        agv_failure.env_timeline,
        {
            "type": "agv_breakdown",
            "agv_id": 0,
            "duration_steps": 6,
        },
    )
    congested = _make_env(config)
    _advance_congested(congested)
    return {
        "normal": normal,
        "active_machine_failure": machine_failure,
        "active_agv_failure": agv_failure,
        "congested": congested,
    }


def _search(
    env,
    *,
    catalog,
    allowlist,
    tape,
    rollout_config,
    experiment_id,
):
    return RootSearch(catalog=catalog).search(
        env,
        candidate_generator=CandidateGenerator(allowlist),
        exogenous_tape=tape,
        rollout_config=rollout_config,
        experiment_id=experiment_id,
    )


def run_demo(
    *,
    config_path: Path = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], str]:
    config = _load_config(config_path)
    catalog = SolverCatalog.from_runtime_factories()
    allowlist = ResearchCandidateAllowlist.phase3_default()
    tape_source = _make_env(config)
    tape = _shared_tape(tape_source)

    terminal_env = _make_env(config)
    terminal = _search(
        terminal_env,
        catalog=catalog,
        allowlist=allowlist,
        tape=tape,
        rollout_config=RolloutConfig.terminal(
            max_steps=180,
            deadlock_patience_steps=40,
        ),
        experiment_id="phase3-terminal-normal",
    )

    truncated = {}
    for scenario, env in _scenario_envs(config).items():
        truncated[scenario] = _search(
            env,
            catalog=catalog,
            allowlist=allowlist,
            tape=tape,
            rollout_config=RolloutConfig.truncated(
                20,
                deadlock_patience_steps=20,
            ),
            experiment_id=f"phase3-truncated-{scenario}",
        )

    repeat_env = _make_env(config)
    repeat_first = _search(
        repeat_env,
        catalog=catalog,
        allowlist=allowlist,
        tape=tape,
        rollout_config=RolloutConfig.truncated(20),
        experiment_id="phase3-repeat-normal",
    )
    repeat_second = _search(
        repeat_env,
        catalog=catalog,
        allowlist=allowlist,
        tape=tape,
        rollout_config=RolloutConfig.truncated(20),
        experiment_id="phase3-repeat-normal",
    )
    repeat_identical = (
        repeat_first.deterministic_signature()
        == repeat_second.deterministic_signature()
    )

    payload = {
        "schema_version": DEMO_SCHEMA_VERSION,
        "date": date.today().isoformat(),
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "allowlist": allowlist.to_dict(),
        "allowlist_hash": allowlist.digest,
        "exogenous_tape": tape.to_dict(),
        "exogenous_tape_hash": tape.digest,
        "terminal": terminal.to_dict(),
        "truncated_scenarios": {
            scenario: result.to_dict()
            for scenario, result in truncated.items()
        },
        "deterministic_repetition": {
            "identical": repeat_identical,
            "first": repeat_first.deterministic_signature(),
            "second": repeat_second.deterministic_signature(),
        },
        "winner_by_scenario": {
            "terminal_normal": (
                terminal.winner.recipe.recipe_id
                if terminal.winner is not None
                else None
            ),
            **{
                scenario: (
                    result.winner.recipe.recipe_id
                    if result.winner is not None
                    else None
                )
                for scenario, result in truncated.items()
            },
        },
    }

    markdown = [
        "# Phase 3 Counterfactual Demo",
        "",
        f"- Allowlist hash: `{allowlist.digest}`",
        f"- ExogenousTape hash: `{tape.digest}`",
        f"- Deterministic repetition: `{repeat_identical}`",
        "",
        "## Terminal Normal",
        "",
        terminal.to_markdown_table(),
    ]
    for scenario, result in truncated.items():
        markdown.extend(
            [
                "",
                f"## Truncated {scenario}",
                "",
                result.to_markdown_table(),
            ]
        )
    return payload, "\n".join(markdown) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    args = parser.parse_args()
    payload, markdown = run_demo(config_path=args.config.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "phase3_counterfactual_demo.json"
    markdown_path = args.output_dir / "README.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    markdown_path.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
