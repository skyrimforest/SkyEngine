# Phase 7.5 Pilot Report

## Status

```text
Pilot status:                    PARTIAL
Stop reason:                     wall_clock_watchdog
Protocol fingerprint:            8b2400e0f1eba1a20ba4422f5e773e517d681c3fb27ede592786c21b8887f8f3
Canonical outcomes complete:     FALSE
STOP AFTER THIS REPORT:          YES
```

This is a 12-episode mechanism pilot. It is not a final method claim and does
not authorize Stage 2 or Phase 8.

## Hard Limits

```text
Active wall seconds:             1755.021
Simulated physical steps:        56443 / 250000
New artifact bytes:              105542765 / 1000000000
Workers:                         1 / 6
All limits passed:               TRUE
```

## Q1: Opportunity Sparsity

Context-Best P30-aligned roots:

```text
Completed roots:                 38 / 38
RelativeDelta >= 1%:             0.026
RelativeDelta >= 3%:             0.000
RelativeDelta >= 5%:             0.000
RelativeDelta >= 10%:            0.000
Top 30% state gain share:        1.000
Sparse directional signal:       TRUE
```

## Q2: Search Bottleneck

```text
Depth-1 rows:                    134
Depth-1 nonzero SearchRegret:    0
Depth-2 roots:                   0 / 12
Mean MCTS B8 PathRegret:         NA
Mean MCTS FirstActionRegret:     NA
Mean Uniform B8 PathRegret:      NA
Mean Uniform FirstActionRegret:  NA
```

Depth-2 attribution was not executed before the hard wall stop. No MCTS/Uniform allocation conclusion is available.

## Q3: Root Timing

```text
Root-Once - Step30-Once:         -25.909
Paired episodes:                 11 / 12
```

A negative value directionally favors intervention at the root.

## Q4: Repeated Intervention

```text
Root+P30 - Root-Once:            0.000
P30 - Step30-Once:               -5.600
Mean RealizationGap:             -1.188
Positive RealizationGap rate:    0.000
Predicted+ / Realized- count:    0
Route-D directional signal:      FALSE
```

Positive paired differences mean repeated intervention increased terminal
evaluation cost. RealizationGap uses the frozen local KEEP-continuation value
and the actual resumed closed-loop terminal outcome.

## Determinism

```text
Seed-29 reverse comparisons:     0 / 6
Semantic matches:                0
Replay passed:                   FALSE
```

## Route Reading

```text
Route A: strengthened directionally, not formally resolved
Route B: unsupported
Route C: not confirmed; material episode-level headroom is absent or unmeasured
Route D: not established
```

Context-Best roots confirm sparsity, but sparsity alone is insufficient for
Route C. The pilot observed no root with RelativeDelta >= 3% and did not
establish material episode-level dynamic headroom. These labels are mechanism
directions only. Phase 7 data remain development evidence; any new method
requires a separately frozen development split and new held-out Phase 8.

## Figures

- `figures/pilot_context_best_opportunity.png`
- `figures/pilot_realization_gap.png`
- `figures/pilot_control_contrasts.png`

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
