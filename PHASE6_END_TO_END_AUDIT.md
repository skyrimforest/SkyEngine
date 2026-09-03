# Phase 6 End-to-End Online Counterfactual Solver Orchestration Audit

## 1. Audit Status

Phase 6 is complete and frozen.

Final research verdict:

```text
Gate 1 - MCTS online value: RETAIN at B=8/16, but only weakly
Gate 2 - RuleTrigger-v1: BASELINE_ONLY
Gate 3 - End-to-end system: GO
Proposed practical policy: Periodic-30 + MCTS(B=8)
Production readiness: NOT CLAIMED
Paper-scale evaluation readiness: GO WITH CAVEATS
```

The strongest scientific qualification is:

> MCTS did not improve terminal makespan over Uniform at B=8 or B=16.
> It tied Uniform on all 24 paired episodes and used slightly fewer
> simulated steps. The frozen-tree allocation advantage therefore did not
> transfer as a closed-loop makespan advantage.

RuleTrigger-v1 is retained only as a negative-result baseline. It is strictly
dominated in aggregate by Periodic-30 + MCTS(B=8).

No Phase 7, Depth-3 production search, learned trigger, learned value, RL,
neural MCTS, asynchronous search, or production deployment was executed.

## 2. Frozen Identity

| Item | Value |
| --- | --- |
| Phase 6 specification SHA256 | `54db1ea64a2b5e36cdd7bb424b0965d38224996759506779a6d796ec6f23614d` |
| Final experiment fingerprint | `b9f7437f24070d4c4201376518689f308074f37b22eb13c5ae2738a3f5d53b48` |
| Canonical records semantic hash | `ebbe283cf4dbea35ab152519a3185f6602851d6f3278719196fc8610c94f2ab3` |
| Analysis SHA256 | `27d522900209b0ae19fe3828f68a95106195e2ee6013dc7640c5f4e59586814e` |
| Final Docker image | `skyengine-online:phase6-research` |
| Docker image digest | `sha256:188f2eea04ed1de60d31d5e46fa4078e2b1f3186395c8b2dcba98426fcf18bef` |
| Frozen FJSP image digest | `sha256:56e8c4c529bc33e110e27b5d84b4b03246375355223dac2863a7ff12433e75c4` |

The earlier `568f27b7...` result directory was archived as:

```text
phase6_end_to_end_20260814_pre_semantic_snapshot_roundtrip_fix
```

It is not final evidence. The final fingerprint changed after a full artifact
round-trip audit found that raw protocol-4 pickle hashes were sensitive to
object-graph aliasing in complex liveness runtime states.

The state contract was corrected to use recursive, type-aware,
alias-insensitive structural hashes. A real large-pilot liveness state after
20 physical transitions was added as a regression test. The entire 336-row
matrix was then rerun from empty outputs.

## 3. Implemented Closed Loop

The controller executes:

```text
Monitor
-> SafetyController
-> OptimizationInvocationPolicy
-> optional live Depth-2 search
-> commit selected first action only
-> execute one physical step
-> reobserve
```

The online search backend lazily materializes branches through the live
`TransitionEngine`. It does not read Phase 5C frozen path outcomes.

The implementation enforces:

- live branch execution;
- immutable root state;
- shared initial state and ExogenousTape across paired policies;
- Safety and Optimization accounting separation;
- first-action-only commit;
- terminal leaf evaluation;
- actual rollout, transition, simulated-step, solver-call, switch, fallback,
  and latency accounting;
- deterministic search seeds;
- post-commit reobservation.

## 4. Formal Protocol

The final benchmark contains:

```text
3 workload scales
x 8 Tape profiles
= 24 paired episodes
```

Composition:

```text
12 no-failure episodes
12 failure/recovery episodes
14 policies
336 main closed-loop runs
```

All 336 runs reached terminal state. No failure penalty was used in the final
aggregate.

Search configuration:

```text
Depth = 2
H* = 50
MCTS c = 4.0
MCTS root selection = mean value
terminal leaf evaluation
reward = -terminal cost
```

Optimization candidates:

```text
recipe.greedy_nearest_liveness
recipe.greedy_nearest_resastar
recipe.greedy_hungarian_resastar
recipe.greedy_urgency_resastar
```

The dynamic online CP-SAT recipe remains a Safety/execution recipe, not an
optimization candidate.

## 5. Integrity Results

| Check | Result |
| --- | ---: |
| Main episodes | 24 |
| Main policies | 14 |
| Main rows | 336 |
| Search trees | 1,427 |
| Decision/search root snapshots | 3,972 |
| Live backends only | PASS |
| Frozen online outcomes used | 0 |
| Root immutability | PASS |
| Budget enforcement | PASS |
| First-action-only commit | PASS |
| Shared initial-state identity | PASS |
| Episode artifact SHA verification | PASS |
| Tree digest/round-trip verification | PASS |
| Runtime raw-hash round-trip mismatches | 0 |
| Environment raw-hash round-trip mismatches | 0 |
| Full-expansion calls | 792 |
| Full-expansion global first-action recovery | 100% |

## 6. Main Results

All values are arithmetic means over 24 paired episodes. Online compute is
counterfactual compute only; post-hoc oracle and explanation compute is
excluded.

| Policy | Makespan | Search calls | Rollouts | Transitions | Sim steps | Switches | P95 latency ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Never | 86.417 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 126.6 |
| Periodic-20 Uniform B4 | 78.750 | 3.958 | 15.583 | 25.917 | 862.042 | 0.500 | 15,055.8 |
| Periodic-20 MCTS B4 | 80.542 | 4.042 | 16.167 | 27.833 | 932.750 | 1.083 | 14,483.3 |
| Periodic-20 Uniform B8 | 78.500 | 4.000 | 25.875 | 40.500 | 1,307.208 | 0.542 | 24,950.0 |
| Periodic-20 MCTS B8 | 78.500 | 4.083 | 26.542 | 40.667 | 1,258.000 | 0.708 | 21,731.7 |
| Periodic-20 Uniform B16 | 78.500 | 4.000 | 42.167 | 62.542 | 1,963.083 | 0.542 | 39,351.4 |
| Periodic-20 MCTS B16 | 78.500 | 4.000 | 42.167 | 62.000 | 1,923.375 | 0.625 | 39,907.1 |
| RuleTrigger MCTS B8 | 78.500 | 3.792 | 24.208 | 36.875 | 1,160.292 | 0.708 | 20,574.1 |
| RuleTrigger MCTS B16 | 78.458 | 3.875 | 40.417 | 59.875 | 1,925.583 | 0.667 | 40,501.0 |
| Always MCTS B8 | 76.625 | 7.958 | 51.417 | 77.167 | 2,367.917 | 1.250 | 25,843.6 |
| Always MCTS B16 | 76.583 | 7.542 | 76.167 | 112.292 | 3,552.625 | 0.667 | 47,520.6 |
| Periodic-10 MCTS B8 | 76.625 | 7.958 | 51.417 | 77.167 | 2,367.917 | 1.250 | 22,595.5 |
| Periodic-30 MCTS B8 | 78.375 | 2.542 | 15.375 | 23.000 | 713.542 | 0.583 | 18,962.0 |
| Periodic-40 MCTS B8 | 84.542 | 1.708 | 10.458 | 15.000 | 399.417 | 0.292 | 12,929.9 |

## 7. Study A: MCTS vs Uniform

Paired `MCTS - Uniform` makespan:

| Budget | Mean difference | Bootstrap 95% CI | Better / Tie / Worse | Verdict |
| --- | ---: | --- | --- | --- |
| B4 | +1.792 | [0.000, 4.417] | 0 / 21 / 3 | Reject |
| B8 | 0.000 | [0.000, 0.000] | 0 / 24 / 0 | Weak retain |
| B16 | 0.000 | [0.000, 0.000] | 0 / 24 / 0 | Weak retain |

At B8, MCTS used 1,258 simulated steps versus Uniform's 1,307. At B16,
MCTS used 1,923 versus 1,963. Therefore B8/B16 pass the frozen approximate
compute/tie rule, but there is no evidence that MCTS improves closed-loop
makespan.

No strict same-state case was found where MCTS recovered the Exact first
action and Uniform did not. The selected same-state case had different MCTS
and Uniform first actions, but both belonged to the Exact-optimal action set.

Best retained budget:

```text
B=8
```

It matches B16 makespan with materially lower online compute and latency.

## 8. Study B/C: When to Search

Periodic frontier:

| Period | Makespan | Sim steps | Search calls |
| --- | ---: | ---: | ---: |
| 10 | 76.625 | 2,367.917 | 7.958 |
| 20 | 78.500 | 1,258.000 | 4.083 |
| 30 | 78.375 | 713.542 | 2.542 |
| 40 | 84.542 | 399.417 | 1.708 |

RuleTrigger B8 versus Periodic-30 B8:

```text
Makespan: 78.500 vs 78.375
Sim steps: 1,160.292 vs 713.542
Paired mean difference: +0.125
Bootstrap 95% CI: [-0.958, 1.708]
```

RuleTrigger-v1 is strictly dominated in aggregate by Periodic-30. It is not
promoted.

Periodic-30 versus Never:

```text
Paired mean makespan reduction: 8.042
Bootstrap 95% CI: [3.958, 12.875]
Better / tie / worse: 13 / 11 / 0
```

Periodic-30 is the proposed practical research policy.

## 9. Always-Search Reference

Compared with Periodic-30 B8:

| Reference | Extra makespan gain | Extra sim steps | Compute ratio |
| --- | ---: | ---: | ---: |
| Always B8 | 1.750 | 1,654.375 | 3.32x |
| Always B16 | 1.792 | 2,839.083 | 4.98x |

Always search does improve mean makespan, but the marginal gain is small
relative to its added counterfactual compute. Periodic-30 remains on the
empirical Pareto frontier.

## 10. Exact Oracle Subset

Four representative episodes ran `Always + Exact Depth-2`.

```text
Exact better than MCTS B16: 0
Ties: 4
Exact worse: 0
Mean Exact - MCTS B16 makespan: 0.0
```

Matched-root first-action audit:

```text
Roots: 33
Recovered: 32
Recovery rate: 96.97%
Positive-regret roots: 1
Mean first-action regret: 0.182
Maximum observed missed-root regret: 6
```

Exact used 8,829 simulated steps versus MCTS B16's 6,835 in the combined
failure large-pilot episode, with no closed-loop makespan gain.

## 11. Shadow and Explanation Audits

Matched exhaustive-state coverage for RuleTrigger B8:

```text
Covered decisions: 127
Opportunity states: 19
Missed searches: 6
Wasted searches: 56
```

The separate pre-registered representative audit evaluated the highest-score
no-search state in every episode:

```text
Audited states: 24
Misses: 0
Zero-gain states: 24
Post-hoc compute: 309 rollouts, 477 transitions, 15,316 simulated steps
```

These scopes answer different questions. The 24-state sample does not erase
the six misses found by broader matched-state coverage.

Four post-hoc explanations were generated:

- beneficial SWITCH;
- RuleTrigger missed KEEP, terminal regret 35;
- correct zero-gain KEEP;
- congestion route decision, regret 4.

Explanation cost was reported separately:

```text
14 rollouts
1,086 simulated physical steps
30.85 seconds runtime telemetry
included in online control compute: false
```

All explanation cases used the same snapshot and Tape, and all roots remained
unchanged.

## 12. Non-Failure Optimization Value

No-failure aggregate:

```text
Never mean makespan: 91.417
Periodic-30 B8 mean makespan: 78.417
Paired reduction: 13.000
Bootstrap 95% CI: [5.750, 21.333]
Better / tie / worse: 8 / 4 / 0
```

The selected congestion case is:

```text
episode: phase6-large_pilot-nf_machine1_slow
Never makespan: 123
Periodic-30 MCTS B8 makespan: 78
gain: 45
search steps: 30, 60, 90, 120
switch steps: 60, 90
```

This demonstrates real optimization value without machine or AGV failure.

## 13. Determinism and Regression

Fresh full matrices:

```text
PYTHONHASHSEED=11: 336 rows
PYTHONHASHSEED=29: 336 rows
```

Both match the canonical matrix on:

- experiment fingerprint;
- records semantic hash;
- all 336 per-run result digests;
- terminal makespan;
- actions and switches;
- search calls;
- rollouts, transitions, and simulated steps.

Replay mismatch count:

```text
0 / 672 rows
```

Seed 29 encountered one pre-execution shared-temp-file race while parallel
workers created `phase6_protocol.json`. The winning protocol was valid; the
single missing episode was rerun after protocol creation. Final digest
mismatches remained zero. This is an orchestration caveat, not a policy retry.

Regression:

| Environment | Result |
| --- | --- |
| Host focused Phase 5C/6/state | 36 passed |
| Host full `test/skycausal` | 509 passed |
| Docker focused | 36 passed |
| Docker full `test/skycausal` | 509 passed |
| Docker closed-loop machine-failure smoke | PASS |

Repository-wide collection remains blocked outside the Phase 6 regression
scope:

```text
541 tests collected
5 collection errors
missing path: dataset/fjsp
```

The five affected legacy groups are env, feature, metric, reward, and simple
training tests. This blocker is recorded and not reported as a Phase 6 pass.

## 14. Required 15 Answers

1. **Does live search call TransitionEngine?** Yes. All 1,427 search artifacts
   declare live transition execution, frozen outcomes false, and immutable
   roots.
2. **What are terminal makespans?** The full policy table is in Section 6.
   Means range from 86.417 for Never to 76.583 for Always B16; all 336 runs
   terminated.
3. **What are optimization search counts?** The full policy table reports
   means from 0 for Never to 7.958 for Always B8/Periodic-10.
4. **What is total online compute?** Rollout, transition, simulated-step, and
   solver-call means are reported in Section 6 and the machine-readable
   analysis.
5. **Is MCTS better than Uniform in closed loop?** No makespan advantage was
   shown. B8/B16 tied all 24 episodes and used slightly fewer simulated steps;
   B4 was worse.
6. **Which budget is best?** B8. It matches B16 makespan with lower compute and
   latency.
7. **Does RuleTrigger beat compute-matched Periodic?** No.
8. **What is the Periodic frontier?** Periodic-10/30/40 are Pareto-efficient;
   Periodic-30 is the best practical knee.
9. **What does Always add?** About 1.75-1.79 makespan improvement over
   Periodic-30 at 3.32x-4.98x simulated-step compute.
10. **What is the Never-practical gap?** Periodic-30 improves mean makespan by
    8.042, paired bootstrap 95% CI [3.958, 12.875].
11. **What is the Exact gap?** Zero closed-loop makespan gap on four oracle
    episodes; matched-root FAR is 96.97%.
12. **What are RuleTrigger misses/wasted searches?** On 127 matched exhaustive
    states: 6 misses and 56 wasted searches. The separate 24-state
    representative no-search audit found no misses.
13. **Is the best practical policy Pareto-efficient?** Yes,
    Periodic-30 + MCTS(B8) is on the empirical frontier.
14. **Is there no-failure optimization gain?** Yes. Mean paired gain is 13.0;
    the selected large-pilot case improves 123 to 78.
15. **Ready for paper-scale evaluation?** Yes, with caveats: 24 episodes are
    still pilot scale, MCTS lacks a closed-loop makespan win over Uniform, and
    Periodic-30 P95 decision latency is about 19 seconds. This is not a
    production-readiness claim.

## 15. Primary Artifacts

```text
experiment/skycausal/results/phase6_end_to_end_20260814/
  phase6_protocol.json
  phase6_main_records.json
  phase6_report.json
  phase6_analysis.json
  phase6_oracle_subset.json
  phase6_shadow_oracle.json
  phase6_posthoc_explanation.json
  phase6_replay_report.json
  phase6_regression_report.json
  figures/
    makespan_vs_compute.png
    search_calls_vs_makespan.png
    rollouts_vs_makespan.png
    closed_loop_trajectory.png
```

## 16. Stop Boundary

Phase 6 is frozen.

```text
STOP before Phase 7.
STOP before Depth-3.
STOP before learned triggers or learned value functions.
STOP before RL, PPO, GRPO, or neural MCTS.
STOP before asynchronous/global budget allocation.
STOP before production deployment.
```
