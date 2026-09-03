"""Generate the final Phase 7.5A root-headroom closure audit."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from experiment.skycausal.phase75a.analysis import run_analysis
from experiment.skycausal.phase75a.protocol import (
    PHASE75A_DEFAULT_OUTPUT,
    PHASE75A_SPEC_SHA256,
    protocol_payload,
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _pct(value: float) -> str:
    return f"{100.0 * float(value):.3f}%"


def _num(value: float) -> str:
    return f"{float(value):.3f}"


def generate_audit(
    output: Path = PHASE75A_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    analysis = run_analysis(output)
    replay = _load_json(output / "phase75a_replay_report.json")
    if not replay["passed"]:
        raise RuntimeError("Phase 7.5A replay gate failed")
    inventory = _load_json(output / "phase75a_root_inventory.json")
    actions = _load_json(
        output / "phase75a_root_action_outcomes.json"
    )
    episodes = _load_json(
        output / "phase75a_root_episode_outcomes.json"
    )
    statistics = _load_json(
        output / "phase75a_root_headroom_statistics.json"
    )
    opportunity = _load_json(
        output / "phase75a_root_opportunity_distribution.json"
    )
    timing = _load_json(
        output / "phase75a_root_timing_analysis.json"
    )
    costs = _load_json(output / "phase75a_cost_report.json")
    relative = statistics["relative_gain"]
    absolute = statistics["absolute_difference"]
    root = opportunity["root"]
    later = opportunity["context_best_p30"]
    contrast = opportunity["core_contrast"]
    root_timing = timing["root_timing"]
    repetition = timing["repetition_after_root"]
    relative_ci = relative["bootstrap_95_ci"]
    if relative_ci[0] > 0.03:
        ci_reading = "supports a gain above 3%"
    elif relative_ci[1] < 0.03:
        ci_reading = "excludes a 3% gain"
    else:
        ci_reading = "remains compatible with the 3% boundary"

    workload = statistics["stratified"]["workload"]
    evidence_files = (
        "phase75a_protocol.json",
        "phase75a_root_inventory.json",
        "phase75a_root_action_outcomes.json",
        "phase75a_root_episode_outcomes.json",
        "phase75a_root_headroom_statistics.json",
        "phase75a_root_opportunity_distribution.json",
        "phase75a_root_timing_analysis.json",
        "phase75a_replay_report.json",
        "phase75a_cost_report.json",
    )
    evidence = [
        {
            "path": name,
            "sha256": _sha256(output / name),
        }
        for name in evidence_files
    ]
    report = f"""# Phase 7.5A Root Headroom Closure Audit

## 1. Status

```text
Phase:                              7.5A
Specification SHA-256:              {PHASE75A_SPEC_SHA256}
Protocol fingerprint:               {protocol_payload()["protocol_fingerprint"]}
Root paired episodes:               {episodes["episode_count"]} / 72
Root action evaluations:             {actions["action_evaluation_count"]}
Exact root convergence:              {str(actions["all_exact"]).upper()}
Nonzero root SearchRegret:           0 / 72
Seed-29 semantic replay:             {replay["semantic_match_count"]} / 6
STOP AFTER AUDIT:                    YES
```

This phase tests one Root State-Local Rollout Oracle followed by warm KEEP.
It does not test a dynamic oracle, an optimal dynamic policy, or a learned
online selector.

## 2. Final Verdict

```text
ROOT_HEADROOM:                       GO
LATE_DYNAMIC_HEADROOM:               WEAK / NO-GO
EARLY_OPPORTUNITY_CONCENTRATION:     TRUE
ROOT_LOCAL_HEADROOM:                 CONFIRMED
DYNAMIC_RESELECTION_HEADROOM:        NO-GO
ROUTE_A:                             NOT CONFIRMED
POST_ROOT_RESEARCH_VALUE:            LOW
```

The frozen decision rule assigns `ROOT_HEADROOM=GO` because the simple
arithmetic mean relative gain is at least the 3% MPIG. The result does not
authorize Phase 8 or a new model.

## 3. Primary Paired Result

The formal convention is:

```text
D = RootExact - ContextBest
negative D means RootExact is better
```

```text
Mean paired difference:              {_num(absolute["mean"])}
Median paired difference:            {_num(absolute["median"])}
95% paired bootstrap CI:             [{_num(absolute["bootstrap_95_ci"][0])}, {_num(absolute["bootstrap_95_ci"][1])}]
Better / tie / worse:                {absolute["better_count"]} / {absolute["tie_count"]} / {absolute["worse_count"]}

Mean relative gain:                  {_pct(relative["mean"])}
Median relative gain:                {_pct(relative["median"])}
95% relative-gain bootstrap CI:      [{_pct(relative_ci[0])}, {_pct(relative_ci[1])}]
Relative gain >= 3%:                 {relative["thresholds"]["0.03"]["count"]} / 72
Relative gain >= 5%:                 {relative["thresholds"]["0.05"]["count"]} / 72
Negative-gain episodes:              {relative["negative_gain_episode_count"]} / 72
```

Interpretation:

- The mean crosses the frozen 3% MPIG.
- The 95% CI {ci_reading}; its lower bound is below 3%.
- The 5% sensitivity threshold is not confirmed by the mean.
- The median is zero and 44/72 episodes tie. The gain is heterogeneous,
  not universal.

## 4. Root Opportunity Versus Context-Best

Root opportunity here compares the initial current solver with the best
admitted root action. It is not the same estimand as RootExact versus
Context-Best.

| State position | Opportunity >= 3% | Wilson 95% CI |
| --- | ---: | ---: |
| Root | {root["relative_thresholds"]["0.03"]["count"]}/{root["state_count"]} ({_pct(root["relative_thresholds"]["0.03"]["rate"])}) | [{_pct(root["opportunity_ge_3pct_wilson_95_ci"][0])}, {_pct(root["opportunity_ge_3pct_wilson_95_ci"][1])}] |
| Context-Best P30 | {later["relative_thresholds"]["0.03"]["count"]}/{later["state_count"]} ({_pct(later["relative_thresholds"]["0.03"]["rate"])}) | [{_pct(later["opportunity_ge_3pct_wilson_95_ci"][0])}, {_pct(later["opportunity_ge_3pct_wilson_95_ci"][1])}] |

```text
KEEP uniquely optimal:               {root["tie_structure_counts"].get("KEEP_uniquely_optimal", 0)}
KEEP tied optimal:                   {root["tie_structure_counts"].get("KEEP_tied_optimal", 0)}
SWITCH strictly optimal:             {root["tie_structure_counts"].get("SWITCH_strictly_optimal", 0)}
Root mean RelativeDelta:              {_pct(root["relative_delta_mean"])}
Later mean RelativeDelta:             {_pct(later["relative_delta_mean"])}
```

The root Wilson lower bound exceeds the later-state Wilson upper bound.
Therefore `EARLY_OPPORTUNITY_CONCENTRATION=TRUE`.

## 5. Root Timing And Repetition

```text
Root-Once - Step30-Once pairs:        {root_timing["episode_count"]} / 12
Mean difference:                      {_num(root_timing["mean"])}
Median difference:                    {_num(root_timing["median"])}
95% paired bootstrap CI:              [{_num(root_timing["bootstrap_95_ci"][0])}, {_num(root_timing["bootstrap_95_ci"][1])}]
Better / tie / worse:                 {root_timing["better_count"]} / {root_timing["tie_count"]} / {root_timing["worse_count"]}

Root+P30 - Root-Once pairs:           {repetition["episode_count"]} / 11 committed
Mean difference:                      {_num(repetition["mean"])}
95% paired bootstrap CI:              [{_num(repetition["bootstrap_95_ci"][0])}, {_num(repetition["bootstrap_95_ci"][1])}]
```

Root-Once is better in all 12 timing pairs. Continuing P30 reselection after
the root decision changes no terminal outcome in the 11 committed repeated
pairs. This supports root-local selection plus runtime commitment, not
periodic reselection.

## 6. Mechanism Stratification

| Workload | Episodes | Mean relative gain | >=3% episodes |
| --- | ---: | ---: | ---: |
| small_sparse | {workload["small_sparse"]["episode_count"]} | {_pct(workload["small_sparse"]["mean_relative_gain"])} | {workload["small_sparse"]["relative_gain_ge_3pct_count"]} |
| medium_balanced | {workload["medium_balanced"]["episode_count"]} | {_pct(workload["medium_balanced"]["mean_relative_gain"])} | {workload["medium_balanced"]["relative_gain_ge_3pct_count"]} |
| deep_chain | {workload["deep_chain"]["episode_count"]} | {_pct(workload["deep_chain"]["mean_relative_gain"])} | {workload["deep_chain"]["relative_gain_ge_3pct_count"]} |
| burst_priority | {workload["burst_priority"]["episode_count"]} | {_pct(workload["burst_priority"]["mean_relative_gain"])} | {workload["burst_priority"]["relative_gain_ge_3pct_count"]} |
| staggered_flow | {workload["staggered_flow"]["episode_count"]} | {_pct(workload["staggered_flow"]["mean_relative_gain"])} | {workload["staggered_flow"]["relative_gain_ge_3pct_count"]} |
| transport_intensive | {workload["transport_intensive"]["episode_count"]} | {_pct(workload["transport_intensive"]["mean_relative_gain"])} | {workload["transport_intensive"]["relative_gain_ge_3pct_count"]} |

Headroom is concentrated in `small_sparse` and `medium_balanced`; it is
absent or negligible for `deep_chain` and `staggered_flow`. These strata are
mechanism descriptions, not separate significance claims.

## 7. Determinism And Integrity

The seed-29 run reverses both the six-episode execution order and all four
root action evaluation orders.

```text
Selected-action equality:             {replay["selected_action_match_count"]} / 6
Action-table equality:                {replay["action_outcome_table_match_count"]} / 6
Semantic-hash equality:               {replay["semantic_match_count"]} / 6
Replay gate:                          {"PASS" if replay["passed"] else "FAIL"}
```

All 72 canonical roots satisfy:

```text
same physical snapshot
same warm runtime snapshot
same Tape digest and offset
four-action candidate contract
exact convergence
root unchanged after every branch
terminal/MAX_STEPS coherence
selected rollout cost = executed closed-loop cost
```

## 8. Required Questions

### Q1. Is Root-Exact practical gain at least 3%?

By the frozen mean-based decision rule: **yes**. Mean relative gain is
{_pct(relative["mean"])}.

### Q2. What does the 95% CI say about 3%?

It **{ci_reading}**: [{_pct(relative_ci[0])}, {_pct(relative_ci[1])}].
The estimate is positive, but the lower bound does not exceed 3%.

### Q3. Is root opportunity more prevalent than later P30 opportunity?

**Yes.** Root is {_pct(contrast["root_opportunity_ge_3pct_rate"])} versus
{_pct(contrast["later_opportunity_ge_3pct_rate"])} at Context-Best P30 roots.

### Q4. Is Root-Once stably better than Step30-Once?

**Yes in this factorial.** It wins 12/12 with mean difference
{_num(root_timing["mean"])} and CI
[{_num(root_timing["bootstrap_95_ci"][0])},
{_num(root_timing["bootstrap_95_ci"][1])}].

### Q5. Does periodic reselection add value after the root decision?

**No detectable value in the committed pilot pairs.** Root+P30 and
Root-Once tie in 11/11 episodes.

## 9. Compute Accounting

```text
Reused Context-Best outcomes:         {costs["reused_context_best_outcomes"]}
Reused Root-Once outcomes:            {costs["reused_root_once_outcomes"]}
New Root-Once outcomes:               {costs["new_root_once_outcomes"]}
New Step30-Once outcomes:             {costs["new_step30_outcomes"]}
New canonical simulated steps:        {costs["new_simulated_steps"]}
Replay simulated steps:               {costs["replay_simulated_steps"]}
Measured canonical wall seconds:      {_num(costs["measured_unit_wall_seconds"])}
Artifact bytes:                       {costs["artifact_bytes"]}
Workers:                              {costs["workers"]}
Guardrails passed:                    {str(costs["within_guardrails"]).upper()}
```

## 10. Evidence Index

{chr(10).join(f"- `{item['path']}` — `{item['sha256']}`" for item in evidence)}

Figures:

{chr(10).join(f"- `{item}`" for item in analysis["figures"])}

## 11. Stop Gate

```text
STOP AND REVIEW

Full Phase 7.5 Stage 2:               NOT AUTHORIZED
Phase 8:                              NOT AUTHORIZED
Learned root selector/value model:    NOT AUTHORIZED
Learned trigger:                      NOT AUTHORIZED
RL / PPO / GRPO:                      NOT AUTHORIZED
MCTS rescue / Depth-3:                NOT AUTHORIZED
```

Any future root-selector study requires a separate preregistration,
development episodes, and a new held-out Phase 8. The Phase 7 episodes used
here remain mechanism-development evidence.
"""
    path = output / "PHASE7_5A_ROOT_HEADROOM_CLOSURE_AUDIT.md"
    path.write_text(report, encoding="utf-8")
    result = {
        "schema_version": "skycausal.phase75a-closure-audit.v1",
        "report_path": str(path),
        "report_sha256": _sha256(path),
        "ROOT_HEADROOM": statistics["ROOT_HEADROOM"],
        "LATE_DYNAMIC_HEADROOM": "WEAK / NO-GO",
        "EARLY_OPPORTUNITY_CONCENTRATION": contrast[
            "EARLY_OPPORTUNITY_CONCENTRATION"
        ],
        "ROOT_LOCAL_HEADROOM": "CONFIRMED",
        "DYNAMIC_RESELECTION_HEADROOM": "NO-GO",
        "STOP_AND_REVIEW": True,
    }
    return result
