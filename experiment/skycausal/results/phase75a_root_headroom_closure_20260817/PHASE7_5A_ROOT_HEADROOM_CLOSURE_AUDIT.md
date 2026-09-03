# Phase 7.5A Root Headroom Closure Audit

## 1. Status

```text
Phase:                              7.5A
Specification SHA-256:              eb3d98b45d93c9d11ee23b56a6f0ced55cb2a0ef56b9c13a3fc673130eb6aa3a
Protocol fingerprint:               2ec4f6da5ac8b5520461c0e68706baeb404c0789ab8cccb0ca805746bd683b0f
Root paired episodes:               72 / 72
Root action evaluations:             288
Exact root convergence:              TRUE
Nonzero root SearchRegret:           0 / 72
Seed-29 semantic replay:             6 / 6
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
Mean paired difference:              -3.819
Median paired difference:            0.000
95% paired bootstrap CI:             [-5.431, -2.389]
Better / tie / worse:                28 / 44 / 0

Mean relative gain:                  4.375%
Median relative gain:                0.000%
95% relative-gain bootstrap CI:      [2.651%, 6.277%]
Relative gain >= 3%:                 22 / 72
Relative gain >= 5%:                 20 / 72
Negative-gain episodes:              0 / 72
```

Interpretation:

- The mean crosses the frozen 3% MPIG.
- The 95% CI remains compatible with the 3% boundary; its lower bound is below 3%.
- The 5% sensitivity threshold is not confirmed by the mean.
- The median is zero and 44/72 episodes tie. The gain is heterogeneous,
  not universal.

## 4. Root Opportunity Versus Context-Best

Root opportunity here compares the initial current solver with the best
admitted root action. It is not the same estimand as RootExact versus
Context-Best.

| State position | Opportunity >= 3% | Wilson 95% CI |
| --- | ---: | ---: |
| Root | 69/72 (95.833%) | [88.451%, 98.573%] |
| Context-Best P30 | 0/38 (0.000%) | [0.000%, 9.181%] |

```text
KEEP uniquely optimal:               2
KEEP tied optimal:                   1
SWITCH strictly optimal:             69
Root mean RelativeDelta:              19.340%
Later mean RelativeDelta:             0.056%
```

The root Wilson lower bound exceeds the later-state Wilson upper bound.
Therefore `EARLY_OPPORTUNITY_CONCENTRATION=TRUE`.

## 5. Root Timing And Repetition

```text
Root-Once - Step30-Once pairs:        12 / 12
Mean difference:                      -28.250
Median difference:                    -24.500
95% paired bootstrap CI:              [-36.833, -20.250]
Better / tie / worse:                 12 / 0 / 0

Root+P30 - Root-Once pairs:           11 / 11 committed
Mean difference:                      0.000
95% paired bootstrap CI:              [0.000, 0.000]
```

Root-Once is better in all 12 timing pairs. Continuing P30 reselection after
the root decision changes no terminal outcome in the 11 committed repeated
pairs. This supports root-local selection plus runtime commitment, not
periodic reselection.

## 6. Mechanism Stratification

| Workload | Episodes | Mean relative gain | >=3% episodes |
| --- | ---: | ---: | ---: |
| small_sparse | 12 | 14.659% | 10 |
| medium_balanced | 12 | 7.482% | 8 |
| deep_chain | 12 | 0.000% | 0 |
| burst_priority | 12 | 2.147% | 2 |
| staggered_flow | 12 | 0.217% | 0 |
| transport_intensive | 12 | 1.744% | 2 |

Headroom is concentrated in `small_sparse` and `medium_balanced`; it is
absent or negligible for `deep_chain` and `staggered_flow`. These strata are
mechanism descriptions, not separate significance claims.

## 7. Determinism And Integrity

The seed-29 run reverses both the six-episode execution order and all four
root action evaluation orders.

```text
Selected-action equality:             6 / 6
Action-table equality:                6 / 6
Semantic-hash equality:               6 / 6
Replay gate:                          PASS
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
4.375%.

### Q2. What does the 95% CI say about 3%?

It **remains compatible with the 3% boundary**: [2.651%, 6.277%].
The estimate is positive, but the lower bound does not exceed 3%.

### Q3. Is root opportunity more prevalent than later P30 opportunity?

**Yes.** Root is 95.833% versus
0.000% at Context-Best P30 roots.

### Q4. Is Root-Once stably better than Step30-Once?

**Yes in this factorial.** It wins 12/12 with mean difference
-28.250 and CI
[-36.833,
-20.250].

### Q5. Does periodic reselection add value after the root decision?

**No detectable value in the committed pilot pairs.** Root+P30 and
Root-Once tie in 11/11 episodes.

## 9. Compute Accounting

```text
Reused Context-Best outcomes:         72
Reused Root-Once outcomes:            11
New Root-Once outcomes:               61
New Step30-Once outcomes:             1
New canonical simulated steps:        29983
Replay simulated steps:               2869
Measured canonical wall seconds:      773.444
Artifact bytes:                       107807985
Workers:                              1
Guardrails passed:                    TRUE
```

## 10. Evidence Index

- `phase75a_protocol.json` — `1c82f4f85df1393fbcdd3544a8f1e6fd573b2d9dd319abb8736a05fa19ef4753`
- `phase75a_root_inventory.json` — `e7a5332d2dcfa264d92d2eb944546c18c41f96c5fb1d657fcb03aba43ab13aa4`
- `phase75a_root_action_outcomes.json` — `7beba360cab0f5c80b20c0e05e288aaf3ab34a39f3cc3d6e794074a6b6ead5c4`
- `phase75a_root_episode_outcomes.json` — `1c6c0f085034883268c33d45d09e09d8cc4a3b90aaad472ce935a77c7438ae5b`
- `phase75a_root_headroom_statistics.json` — `426eaecedf79ffc8235c17ba734956889a2be39fcfe5a823bac503266dc1966d`
- `phase75a_root_opportunity_distribution.json` — `d52832f8f259dae79d9bfed5ff99c1e4d72349cf66f35fc3d1e01729eb0d1252`
- `phase75a_root_timing_analysis.json` — `e33748fc934a25b03c6056fe2d581fee8e656674d820324c02bba396a2917945`
- `phase75a_replay_report.json` — `8c44de2a452355b6a3c1d6280e0cb2393f1d422d65bfb05cd90c708a9d2d8e89`
- `phase75a_cost_report.json` — `0a3961c382ecb2625eef65de71df8a65b515d74adf2c7302d22bf54e1fd81075`

Figures:

- `figures/figure1_root_vs_late_opportunity.png`
- `figures/figure2_root_exact_vs_context_best.png`
- `figures/figure3_root_relative_gain.png`
- `figures/figure4_root_timing.png`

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
