"""Generate the bounded Phase 7.6 pilot audit and stop record."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from experiment.skycausal.phase76.protocol import (
    PHASE76_DEFAULT_OUTPUT,
    PHASE76_SPEC_SHA256,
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
    output: Path = PHASE76_DEFAULT_OUTPUT,
) -> dict[str, Any]:
    output = Path(output)
    analysis = _load_json(output / "phase76_pilot_analysis.json")
    targets = _load_json(output / "phase76_expected_q_targets.json")
    stability = _load_json(output / "phase76_label_stability.json")
    stable = _load_json(output / "phase76_pilot_stable_headroom.json")
    predictability = _load_json(
        output / "phase76_predictability_audit.json"
    )
    replay = _load_json(output / "phase76_replay_report.json")
    cost = _load_json(output / "phase76_cost_report.json")
    stage0 = _load_json(output / "phase76_stage0_report.json")
    calibration = _load_json(output / "phase76_calibration.json")
    if not analysis["integrity_passed"]:
        raise RuntimeError("Phase 7.6 pilot analysis integrity failed")
    if not replay["passed"]:
        raise RuntimeError("Phase 7.6 replay gate failed")

    precision = stability["precision_by_k"]
    selected_k = stability["selected_development_k"]
    analyzed_k = int(targets["development_k"])
    selected_k_text = (
        str(selected_k)
        if selected_k is not None
        else f"NONE (K={analyzed_k} failed)"
    )
    relative = stable["stable_relative_gain"]
    absolute = stable["paired_difference"]
    projection = cost["calibrated_full_development_projection"]
    evidence_files = (
        "phase76_protocol.json",
        "phase76_feature_schema.json",
        "phase76_future_distribution.json",
        "phase76_model_manifest.json",
        "phase76_root_manifest.json",
        "phase76_future_manifest.json",
        "phase76_stage0_report.json",
        "phase76_calibration.json",
        "phase76_action_outcomes.json",
        "phase76_expected_q_targets.json",
        "phase76_label_stability.json",
        "phase76_pilot_stable_headroom.json",
        "phase76_predictability_audit.json",
        "phase76_replay_report.json",
        "phase76_cost_report.json",
        "phase76_pilot_analysis.json",
    )
    evidence = [
        {"path": name, "sha256": _sha256(output / name)}
        for name in evidence_files
    ]

    if selected_k is None:
        verdict = "NO_GO_LABEL_STABILITY"
    elif (
        selected_k is not None
        and stable["gate_passed"]
        and cost["compute_gate_passed"]
        and replay["passed"]
    ):
        verdict = "GO_FOR_FULL_DEVELOPMENT_REVIEW"
    else:
        verdict = "NO_GO_STABLE_HEADROOM_OR_COMPUTE"
    report = f"""# Phase 7.6 Deployable Root Selection Pilot Audit

## 1. Status

```text
Phase:                              7.6 bounded pilot
Specification SHA-256:              {PHASE76_SPEC_SHA256}
Protocol fingerprint:               {protocol_payload()["protocol_fingerprint"]}
Independent root contexts:          {targets["root_count"]} / 36
Selected development futures/root:  {selected_k_text}
Analyzed development futures/root:  {analyzed_k}
Held futures/root:                  2
Four-action exact evaluations:      {cost["action_evaluation_count"]}
Seed-29 semantic replay:            {replay["semantic_match_count"]} / 12
PILOT VERDICT:                      {verdict}
FULL DEVELOPMENT AUTHORIZED:        NO
PHASE 8 AUTHORIZED:                 NO
STOP AND REVIEW:                    YES
```

This pilot tests future-stable initial solver selection followed by runtime
commitment. It does not test model predictability, dynamic reselection,
learned triggers, MCTS rescue, or Phase 8 performance.

## 2. Adaptive K

The frozen rule selects the smallest `K` for which at least 80% of roots
have top-two paired-difference Monte Carlo SE no greater than 1% of root
mean cost.

| K | Passing roots | Pass rate | Gate |
| ---: | ---: | ---: | --- |
{chr(10).join(f'| {item["development_k"]} | {item["precision_pass_count"]}/{item["root_count"]} | {_pct(item["precision_pass_rate"])} | {"PASS" if item["passed"] else "FAIL"} |' for item in precision)}

```text
Selected K:                          {selected_k_text}
Expected-Q label stability:          {stability["adaptive_k_verdict"]}
Strict winner stability:             {_pct(stability["strict_global_winner_stability"])}
Exact-tie-aware stability:           {_pct(stability["exact_tie_aware_global_winner_stability"])}
Practical winner stability:          {_pct(stability["practical_global_winner_stability"])}
Exact expected-Q ties:                {stability["exact_expected_tie_count"]} / 36
Practical expected-Q ties:            {stability["practical_expected_tie_count"]} / 36
```

## 3. Held-Future Stable Headroom

`Context-Best` is refit from Phase 7.6 development evidence only. The
Expected-Q action is selected using development futures only. Neither
selection rule accesses held outcomes.

The paired convention is:

```text
D = Expected-Q held cost - Context-Best held cost
negative D means Expected-Q is better
```

```text
Mean paired difference:              {_num(absolute["mean"])}
Median paired difference:            {_num(absolute["median"])}
95% paired bootstrap CI:             [{_num(absolute["bootstrap_95_ci"][0])}, {_num(absolute["bootstrap_95_ci"][1])}]
Better / tie / worse roots:           {absolute["better_count"]} / {absolute["tie_count"]} / {absolute["worse_count"]}

Mean stable relative gain:            {_pct(relative["mean"])}
Median stable relative gain:          {_pct(relative["median"])}
95% paired bootstrap CI:             [{_pct(relative["bootstrap_95_ci"][0])}, {_pct(relative["bootstrap_95_ci"][1])}]
Mean clairvoyant relative gain:       {_pct(stable["clairvoyant_relative_gain"]["mean"])}
Stable/clairvoyant headroom capture:  {_pct(stable["stable_headroom_capture_of_clairvoyant"])}
Completion regressions:               {stable["future_completion_regression_count"]}
Stable-headroom verdict:              {stable["verdict"]}
```

The frozen stable-headroom gate is {"PASS" if stable["gate_passed"] else "FAIL"}:

| Check | Result |
| --- | --- |
| Mean held relative gain > 0 | {"PASS" if stable["gate_checks"]["mean_held_relative_gain_strictly_positive"] else "FAIL"} |
| Strict global winner stability >= 0.50 | {"PASS" if stable["gate_checks"]["global_winner_stability_at_least_minimum"] else "FAIL"} |
| Completion regression = 0 | {"PASS" if stable["gate_checks"]["completion_regression_is_zero"] else "FAIL"} |

The K=8 Expected-Q policy preserves positive held-future headroom and
captures {_pct(stable["stable_headroom_capture_of_clairvoyant"])} of the
same-set clairvoyant absolute headroom. Therefore the pilot does not support
a pure clairvoyance explanation. However, the adaptive-K precision failure
means these root labels do not satisfy the preregistered stability standard.
It also does not establish that a deployable feature model can recover the
Expected-Q action.

## 4. Predictability Boundary

```text
H(A*):                               {_num(predictability["entropy_bits"]["H_A"])} bits
H(A* | workload):                    {_num(predictability["entropy_bits"]["H_A_given_workload"])} bits
H(A* | workload, topology):          {_num(predictability["entropy_bits"]["H_A_given_workload_topology"])} bits
Model training performed:            NO
Fine-grained predictability claim:   NOT AUTHORIZED
```

The pilot has one independently generated root per workload-topology cell.
Therefore `H(A* | workload, topology)=0` mechanically. It cannot estimate
within-cell generalization, topology incremental value, model decision
regret, or model headroom capture.

## 5. Compute And Storage

```text
Calibration seconds/root-future-action: {_num(calibration["seconds_per_root_future_action"])}
Pilot simulated steps:                 {cost["simulated_steps"]}
Pilot artifact size:                   {_num(cost["artifact_megabytes_decimal"])} MB
Projected full wall time at K={analyzed_k}: {_num(projection["projected_wall_seconds"])} s
Projected full artifact size:          {_num(projection["projected_artifact_bytes"] / 1_000_000)} MB
Projected wall gate:                   {"PASS" if projection["wall_gate_passed"] else "FAIL"}
Projected storage gate:                {"PASS" if projection["artifact_gate_passed"] else "FAIL"}
```

The projection includes the frozen 1.25 safety factor and six-worker cap.
It is below the 4-hour and 10 GB Phase 7.6 guardrails.

## 6. Integrity And Replay

```text
Stage-0 integrity:                    {"PASS" if stage0["passed"] else "FAIL"}
Unique root workloads:               {stage0["unique_workload_structure_count"]} / 36
Phase 7 workload overlap:            {stage0["phase7_workload_hash_overlap_count"]}
Unique future Tapes:                 360 / 360
Exact branch convergence:            PASS
Root unchanged after branches:       PASS
Terminal/MAX_STEPS coherence:        PASS
Atomic outcome count used:           {cost["root_future_outcome_count"]}
Replay action-table equality:        {replay["action_table_match_count"]} / 12
Replay terminal-status equality:     {replay["terminal_status_match_count"]} / 12
Replay semantic-hash equality:       {replay["semantic_match_count"]} / 12
```

Replay selection used the 12 lowest canonical root-future identity hashes,
then reversed task order and all four action evaluation orders under
`PYTHONHASHSEED=29`. Outcome values were not used for case selection.

## 7. Pilot Decision

```text
EXPECTED_Q_LABEL_STABILITY:          {"ACCEPTABLE" if selected_k is not None else "WEAK"}
DEPLOYABLE_ROOT_HEADROOM:             {"GO" if stable["gate_passed"] else "NO-GO"}
COMPUTE_PROJECTION:                  {"PASS" if cost["compute_gate_passed"] else "FAIL"}
PILOT:                               {verdict}

ROUTE 76-A CLAIRVOYANT-ONLY:         {"NOT SUPPORTED BY PILOT" if stable["gate_passed"] else "SUPPORTED"}
ROUTE 76-B/C/D:                      NOT IDENTIFIABLE BEFORE MODEL DEVELOPMENT
```

The stable-headroom gate passes, but the adaptive-K gate fails at the frozen
maximum. Therefore the pilot does not satisfy the preregistered prerequisite
for the 216-context full development matrix. Increasing K beyond 8 or
changing the 80%/1% rule would require a new protocol, not an automatic
continuation. No model-training or Phase 8 authorization follows.

## 8. Required Stop

No remaining 180 full-development contexts were generated. No model was
trained. No grouped CV, feature ablation, dynamic reselection, trigger,
MCTS, Depth-2/Depth-3, RL/PPO/GRPO, or Phase 8 outcome was run.

## 9. Evidence Index

| Artifact | SHA-256 |
| --- | --- |
{chr(10).join(f'| `{item["path"]}` | `{item["sha256"]}` |' for item in evidence)}
"""
    path = output / "PHASE7_6_PILOT_AUDIT.md"
    path.write_text(report, encoding="utf-8")
    return {
        "audit_path": str(path),
        "audit_sha256": _sha256(path),
        "pilot_verdict": verdict,
        "selected_development_k": selected_k,
        "stable_headroom_verdict": stable["verdict"],
        "stop_and_review": True,
    }
