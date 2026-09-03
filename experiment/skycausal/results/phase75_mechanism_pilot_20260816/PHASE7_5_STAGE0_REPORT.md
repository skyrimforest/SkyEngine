# Phase 7.5 Stage 0 Report

## Status

```text
Simulator calls:                 0
New counterfactual outcomes:     0
Root manifest integrity:         PASS
Stage 0 semantic hash:           568376a1afedbe79d903683f09553d9033b86c2f3b7a65951c41019689fd232d
SPARSE_OPPORTUNITY_SIGNAL:       TRUE
```

## Root Inventory

```text
Context-Best trajectory roots:   682
Context-Best P30 roots:          229
P30 MCTS trajectory roots:       824
P30 MCTS search roots:           273
One-Shot trajectory roots:       770
Depth-1 exact search roots:      282
```

Every listed root passed file SHA, SearchNodeState artifact, runtime snapshot,
physical snapshot, Tape hash and physical-step validation.

## Opportunity

```text
Exact states:                    282
Action evaluations:              1128
Median Delta:                    0.000
P90 Delta:                       9.000
Maximum Delta:                   46.000
SWITCH strictly optimal:         40
Nonzero search regret:           0
RelativeDelta < 3%:              87.94%
Top 30% all-state gain share:    100.00%
```

The sparse signal is present on the existing Depth-1 policy-induced state
distribution. It is not yet a Context-Best-anchor conclusion.

## Hindsight Portfolio

```text
Context-Best mean cost:          108.264
Hindsight portfolio mean cost:   103.931
Mean gain:                       4.333
Median gain:                     0.000
Positive episodes:               28 / 72
```

This is a clairvoyant policy-portfolio bound, not a dynamic oracle.

## Existing Control Evidence

```text
One-Shot mean switches:          0.833
P30 Depth-1 mean switches:       0.556
P30 Depth-1 mean cost:           123.500
One-Shot mean cost:              110.667
```

Switch count does not support a simple churn explanation. Root timing and
repetition remain confounded in Phase 7 and require the pilot factorial.

## Preliminary Route

```text
Route A: unresolved
Route B: unsupported_for_depth1
Route C: plausible_not_confirmed
Route D: plausible_not_confirmed
```

## Figures

- `figures/stage0_figure_a_delta_distribution.png`
- `figures/stage0_figure_b_opportunity_concentration.png`
- `figures/stage0_figure_c_hindsight_gain.png`

## Gate

Stage 0 is complete. Only the frozen 12-episode pilot is authorized next.
Stage 2, Phase 8, learning, RL and MCTS rescue remain forbidden.
