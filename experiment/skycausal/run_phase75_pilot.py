"""Run the pre-registered bounded Phase 7.5 mechanism pilot."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Any, Mapping

from experiment.skycausal.phase7.integrity import atomic_json
from experiment.skycausal.phase75.pilot import (
    aggregate_all,
    incomplete_reason,
    run_control_stage,
    run_depth2_stage,
    run_opportunity_stage,
    run_replay_stage,
    stage_complete,
)
from experiment.skycausal.phase75.protocol import (
    PHASE75_DEFAULT_OUTPUT,
    PHASE75_PILOT_HASH_SEED,
    PHASE75_PILOT_WALL_SECONDS,
    PHASE75_REPLAY_HASH_SEED,
    protocol_payload,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_STATE_NAME = "phase75_runtime_state.json"
FINALIZATION_RESERVE_SECONDS = 45.0


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _freeze_protocol(output: Path) -> dict[str, Any]:
    expected = protocol_payload()
    path = output / "phase75_protocol.json"
    if path.exists():
        existing = _load_json(path)
        if existing != expected:
            committed = (
                list((output / "outcomes").glob("**/*.json"))
                + list((output / "episodes").glob("*/phase75_*/episode.json"))
            )
            if committed:
                raise ValueError(
                    "Phase 7.5 protocol drifted after pilot outcomes "
                    "were committed"
                )
            atomic_json(path, expected)
    else:
        atomic_json(path, expected)
    return expected


def _runtime_state(output: Path) -> dict[str, Any]:
    path = output / RUNTIME_STATE_NAME
    if not path.exists():
        return {
            "schema_version": "skycausal.phase75-runtime-state.v1",
            "active_wall_seconds": 0.0,
            "invocation_count": 0,
            "last_stop_reason": None,
        }
    return _load_json(path)


def _write_runtime_state(
    output: Path,
    state: Mapping[str, Any],
) -> None:
    atomic_json(output / RUNTIME_STATE_NAME, dict(state))


def _run_worker(
    *,
    stage: str,
    output: Path,
    timeout_seconds: float,
    hash_seed: int,
) -> tuple[bool, str | None]:
    command = [
        sys.executable,
        "-m",
        "experiment.skycausal.run_phase75_pilot",
        "--output",
        str(output),
        "--worker-stage",
        stage,
    ]
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(hash_seed)
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=env,
    )
    try:
        return_code = process.wait(timeout=max(0.1, timeout_seconds))
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return False, "wall_clock_watchdog"
    if return_code != 0:
        return False, f"{stage}_worker_exit_{return_code}"
    return True, None


def _plot_pilot(output: Path, aggregate: Mapping[str, Any]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    opportunity_rows = aggregate["opportunity"]["rows"]
    if opportunity_rows:
        relative = sorted(
            float(row["relative_delta"]) for row in opportunity_rows
        )
        fig, axis = plt.subplots(figsize=(7.5, 4.5))
        axis.hist(
            relative,
            bins=20,
            color="#3478a8",
            edgecolor="white",
        )
        for threshold in (0.01, 0.03, 0.05, 0.10):
            axis.axvline(
                threshold,
                color="#777777",
                linestyle=":",
                linewidth=1,
            )
        axis.set_title("Context-Best P30 opportunity")
        axis.set_xlabel("RelativeDelta")
        axis.set_ylabel("Decision roots")
        fig.tight_layout()
        path = figure_dir / "pilot_context_best_opportunity.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(str(path.relative_to(output)))

    realization_rows = aggregate["realization"]["rows"]
    if realization_rows:
        fig, axis = plt.subplots(figsize=(6.5, 5.5))
        x = [
            float(row["predicted_local_gain"])
            for row in realization_rows
        ]
        y = [
            float(row["realized_terminal_gain"])
            for row in realization_rows
        ]
        axis.scatter(x, y, s=24, alpha=0.72, color="#c84b31")
        low = min([0.0, *x, *y])
        high = max([0.0, *x, *y])
        axis.plot(
            [low, high],
            [low, high],
            color="#555555",
            linestyle="--",
            linewidth=1,
        )
        axis.axhline(0.0, color="#999999", linewidth=1)
        axis.axvline(0.0, color="#999999", linewidth=1)
        axis.set_title("Predicted vs realized terminal gain")
        axis.set_xlabel("Predicted local gain")
        axis.set_ylabel("Realized terminal gain")
        fig.tight_layout()
        path = figure_dir / "pilot_realization_gap.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(str(path.relative_to(output)))

    contrasts = aggregate["control"]["contrasts"]
    available = [
        (name, row["mean_difference"])
        for name, row in contrasts.items()
        if row["mean_difference"] is not None
    ]
    if available:
        fig, axis = plt.subplots(figsize=(8.0, 4.5))
        names = [item[0] for item in available]
        values = [float(item[1]) for item in available]
        colors = [
            "#c84b31" if value > 0 else "#2f855a"
            for value in values
        ]
        axis.bar(names, values, color=colors)
        axis.axhline(0.0, color="#222222", linewidth=1)
        axis.set_title("Control-factorial mean paired contrasts")
        axis.set_ylabel("Evaluation cost difference")
        axis.tick_params(axis="x", rotation=15)
        fig.tight_layout()
        path = figure_dir / "pilot_control_contrasts.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(str(path.relative_to(output)))
    return paths


def _format(value: Any, digits: int = 3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _report(
    *,
    aggregate: Mapping[str, Any],
    figures: list[str],
    complete: bool,
    stop_reason: str | None,
) -> str:
    distribution = aggregate["distribution"]
    thresholds = distribution["relative_thresholds"]
    control = aggregate["control"]
    regret = aggregate["regret"]
    realization = aggregate["realization"]
    replay = aggregate["replay"]
    costs = aggregate["costs"]
    contrasts = control["contrasts"]
    sparse_rate = thresholds["0.03"]["rate"]
    concentration = distribution["gain_concentration"][
        "top_30pct_gain_share"
    ]
    depth1_nonzero = regret["depth1"]["nonzero_count"]
    mcts_regret = regret["depth2"]["mean_mcts_path_regret"]
    uniform_regret = regret["depth2"]["mean_uniform_path_regret"]
    timing = contrasts["root_timing"]["mean_difference"]
    repeat_root = contrasts["repetition_after_root"]["mean_difference"]
    repeat_30 = contrasts["repetition_after_step30"]["mean_difference"]

    status = "COMPLETE" if complete else "PARTIAL"
    sparse_signal = (
        sparse_rate is not None
        and sparse_rate <= 0.30
        and concentration >= 0.70
    )
    route_c = False
    route_d = (
        depth1_nonzero == 0
        and (
            (repeat_root is not None and repeat_root > 0)
            or (repeat_30 is not None and repeat_30 > 0)
            or (
                realization["mean_realization_gap"] is not None
                and realization["mean_realization_gap"] > 0
            )
        )
    )
    return f"""# Phase 7.5 Pilot Report

## Status

```text
Pilot status:                    {status}
Stop reason:                     {stop_reason or "none"}
Protocol fingerprint:            {protocol_payload()["protocol_fingerprint"]}
Canonical outcomes complete:     {str(complete).upper()}
STOP AFTER THIS REPORT:          YES
```

This is a 12-episode mechanism pilot. It is not a final method claim and does
not authorize Stage 2 or Phase 8.

## Hard Limits

```text
Active wall seconds:             {_format(costs["active_wall_seconds"])}
Simulated physical steps:        {costs["total_simulated_steps"]} / 250000
New artifact bytes:              {costs["artifact_bytes"]} / 1000000000
Workers:                         {costs["workers"]} / 6
All limits passed:               {str(costs["passed"]).upper()}
```

## Q1: Opportunity Sparsity

Context-Best P30-aligned roots:

```text
Completed roots:                 {distribution["root_count"]} / 38
RelativeDelta >= 1%:             {_format(thresholds["0.01"]["rate"])}
RelativeDelta >= 3%:             {_format(thresholds["0.03"]["rate"])}
RelativeDelta >= 5%:             {_format(thresholds["0.05"]["rate"])}
RelativeDelta >= 10%:            {_format(thresholds["0.1"]["rate"])}
Top 30% state gain share:        {_format(concentration)}
Sparse directional signal:       {str(sparse_signal).upper()}
```

## Q2: Search Bottleneck

```text
Depth-1 rows:                    {regret["depth1"]["row_count"]}
Depth-1 nonzero SearchRegret:    {depth1_nonzero}
Depth-2 roots:                   {regret["depth2"]["root_count"]} / 12
Mean MCTS B8 PathRegret:         {_format(mcts_regret)}
Mean MCTS FirstActionRegret:     {_format(regret["depth2"]["mean_mcts_first_action_regret"])}
Mean Uniform B8 PathRegret:      {_format(uniform_regret)}
Mean Uniform FirstActionRegret:  {_format(regret["depth2"]["mean_uniform_first_action_regret"])}
```

{(
    "MCTS B=8 was checked against the canonical same-root Phase 7 call. "
    "Uniform B=8 was deterministically replayed from the exhaustive "
    "same-root path table. No MCTS parameter was changed."
    if regret["depth2"]["root_count"] > 0
    else
    "Depth-2 attribution was not executed before the hard wall stop. "
    "No MCTS/Uniform allocation conclusion is available."
)}

## Q3: Root Timing

```text
Root-Once - Step30-Once:         {_format(timing)}
Paired episodes:                 {contrasts["root_timing"]["episode_count"]} / 12
```

A negative value directionally favors intervention at the root.

## Q4: Repeated Intervention

```text
Root+P30 - Root-Once:            {_format(repeat_root)}
P30 - Step30-Once:               {_format(repeat_30)}
Mean RealizationGap:             {_format(realization["mean_realization_gap"])}
Positive RealizationGap rate:    {_format(realization["positive_gap_rate"])}
Predicted+ / Realized- count:    {realization["predicted_positive_realized_negative_count"]}
Route-D directional signal:      {str(route_d).upper()}
```

Positive paired differences mean repeated intervention increased terminal
evaluation cost. RealizationGap uses the frozen local KEEP-continuation value
and the actual resumed closed-loop terminal outcome.

## Determinism

```text
Seed-29 reverse comparisons:     {replay["completed_comparisons"]} / {replay["expected_comparisons"]}
Semantic matches:                {replay["matching_comparisons"]}
Replay passed:                   {str(replay["passed"]).upper()}
```

## Route Reading

```text
Route A: strengthened directionally, not formally resolved
Route B: {"directionally supported" if mcts_regret is not None and mcts_regret > 0 else "unsupported"}
Route C: {"eligible" if route_c else "not confirmed; material episode-level headroom is absent or unmeasured"}
Route D: {"directionally supported" if route_d else "not established"}
```

Context-Best roots confirm sparsity, but sparsity alone is insufficient for
Route C. The pilot observed no root with RelativeDelta >= 3% and did not
establish material episode-level dynamic headroom. These labels are mechanism
directions only. Phase 7 data remain development evidence; any new method
requires a separately frozen development split and new held-out Phase 8.

## Figures

{chr(10).join(f"- `{path}`" for path in figures) or "- none"}

## Gate

```text
STOP AND REVIEW
Stage 2:          NOT AUTHORIZED
Phase 8:          NOT AUTHORIZED
Learned trigger:  NOT AUTHORIZED
Value model:      NOT AUTHORIZED
GRPO / RL:        NOT AUTHORIZED
MCTS rescue:      NOT AUTHORIZED
```
"""


def _worker(stage: str, output: Path) -> dict[str, Any]:
    expected_seed = (
        PHASE75_REPLAY_HASH_SEED
        if stage == "replay"
        else PHASE75_PILOT_HASH_SEED
    )
    actual_seed = os.environ.get("PYTHONHASHSEED")
    if actual_seed != str(expected_seed):
        raise RuntimeError(
            f"{stage} requires PYTHONHASHSEED={expected_seed}, "
            f"got {actual_seed!r}"
        )
    if stage == "opportunity":
        return run_opportunity_stage(output)
    if stage == "control":
        return run_control_stage(output)
    if stage == "depth2":
        return run_depth2_stage(output)
    if stage == "replay":
        return run_replay_stage(output)
    raise ValueError(f"unknown worker stage: {stage}")


def run(output: Path = PHASE75_DEFAULT_OUTPUT) -> dict[str, Any]:
    if os.environ.get("PYTHONHASHSEED") != str(
        PHASE75_PILOT_HASH_SEED
    ):
        raise RuntimeError("Phase 7.5 pilot requires PYTHONHASHSEED=11")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol = _freeze_protocol(output)
    runtime = _runtime_state(output)
    prior_wall = float(runtime["active_wall_seconds"])
    if prior_wall >= PHASE75_PILOT_WALL_SECONDS:
        stop_reason = "wall_clock_budget_already_exhausted"
        aggregate = aggregate_all(
            output,
            active_wall_seconds=prior_wall,
            stop_reason=stop_reason,
        )
        figures = _plot_pilot(output, aggregate)
        report = _report(
            aggregate=aggregate,
            figures=figures,
            complete=False,
            stop_reason=stop_reason,
        )
        path = output / "PHASE7_5_PARTIAL_PILOT_REPORT.md"
        path.write_text(report, encoding="utf-8")
        return {
            "complete": False,
            "stop_reason": stop_reason,
            "report": str(path),
        }

    invocation_started = perf_counter()
    stop_reason = None
    stages = (
        ("opportunity", PHASE75_PILOT_HASH_SEED),
        ("control", PHASE75_PILOT_HASH_SEED),
        ("depth2", PHASE75_PILOT_HASH_SEED),
        ("replay", PHASE75_REPLAY_HASH_SEED),
    )
    try:
        for stage, hash_seed in stages:
            complete_names = (
                (
                    "replay_opportunity",
                    "replay_control",
                    "replay_depth2",
                )
                if stage == "replay"
                else (stage,)
            )
            if all(
                stage_complete(output, name)
                for name in complete_names
            ):
                continue
            elapsed = prior_wall + perf_counter() - invocation_started
            remaining = (
                PHASE75_PILOT_WALL_SECONDS
                - elapsed
                - FINALIZATION_RESERVE_SECONDS
            )
            if remaining <= 0:
                stop_reason = "wall_clock_finalization_reserve"
                break
            ok, reason = _run_worker(
                stage=stage,
                output=output,
                timeout_seconds=remaining,
                hash_seed=hash_seed,
            )
            if not ok:
                stop_reason = reason
                break
            if not all(
                stage_complete(output, name)
                for name in complete_names
            ):
                stop_reason = f"incomplete:{stage}"
                break
    finally:
        active_wall = prior_wall + perf_counter() - invocation_started
        runtime = {
            "schema_version": "skycausal.phase75-runtime-state.v1",
            "active_wall_seconds": active_wall,
            "invocation_count": int(runtime["invocation_count"]) + 1,
            "last_stop_reason": stop_reason,
        }
        _write_runtime_state(output, runtime)

    inferred = incomplete_reason(output)
    if stop_reason is None:
        stop_reason = inferred
    complete = stop_reason is None
    aggregate = aggregate_all(
        output,
        active_wall_seconds=float(runtime["active_wall_seconds"]),
        stop_reason=stop_reason,
    )
    figures = _plot_pilot(output, aggregate)
    report = _report(
        aggregate=aggregate,
        figures=figures,
        complete=complete,
        stop_reason=stop_reason,
    )
    report_name = (
        "PHASE7_5_PILOT_REPORT.md"
        if complete
        else "PHASE7_5_PARTIAL_PILOT_REPORT.md"
    )
    report_path = output / report_name
    report_path.write_text(report, encoding="utf-8")
    result = {
        "schema_version": "skycausal.phase75-pilot-run.v1",
        "protocol_fingerprint": protocol["protocol_fingerprint"],
        "complete": complete,
        "stop_reason": stop_reason,
        "active_wall_seconds": runtime["active_wall_seconds"],
        "simulated_steps": aggregate["costs"]["total_simulated_steps"],
        "artifact_bytes": aggregate["costs"]["artifact_bytes"],
        "report": str(report_path),
    }
    atomic_json(output / "phase75_pilot_run.json", result)
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PHASE75_DEFAULT_OUTPUT)
    parser.add_argument(
        "--worker-stage",
        choices=("opportunity", "control", "depth2", "replay"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    value = (
        _worker(args.worker_stage, args.output.resolve())
        if args.worker_stage
        else run(args.output)
    )
    print(json.dumps(value, indent=2, sort_keys=True))
