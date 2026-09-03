# Phase 6.5 / Phase 5D Factorial Causal Audit

## 1. Audit Status

```text
Infrastructure implementation: COMPLETE
Factor-space feasibility: PASS
Development feasibility run: COMPLETE
K=10 development pilot: COMPLETE
Held-out K>=20 formal test: NOT EXECUTED
Development Gate 2 - state-aware value: PASS
Development Gate 3 - interaction utility: PASS
Development prior route: ONLINE_PROBE_PRIOR_CANDIDATE
Formal scientific verdict: OPEN
Causal-UCT implemented: NO
```

The development pilot found decision-relevant simulator-conditional
structure. It does not replace the required held-out formal test.

## 2. Frozen Causal Scope

The implemented estimand is simulator-conditional:

```text
same frozen physical state
+ same state-local ExogenousTape
+ uniform cold initialization for every factorial cell
+ H*=50 first-action execution
+ frozen KEEP-to-terminal continuation
-> terminal makespan
```

Positive paired effects mean that the treatment configuration lowers terminal
makespan. Wall-clock telemetry is excluded from semantic identity.

The separate continuity estimand is:

```text
Y(cold restart same recipe) - Y(warm KEEP)
```

It is not mixed into component effects.

## 3. Implemented Surface

The new `experiment/skycausal/causal_factorial/` package provides:

- frozen `3 x 2` component recipes, including two analysis-only cells;
- fail-closed factor-space admission;
- uniform-cold and warm-KEEP branch execution;
- canonical raw-outcome and effect datasets;
- exact same-Tape paired effects and bootstrap intervals;
- orthogonal Helmert factorial coding;
- lower-is-better pairwise synergy;
- held-out-Tape additive versus interaction reconstruction;
- State-Aware Oracle Advantage and best-recipe diversity;
- sign-reversal and state-stratum summaries;
- few-Tape effect/sign/best-configuration recovery;
- group-split global, stratum, and Ridge diagnostics;
- source-frozen protocol fingerprints and resumable artifacts.

No Phase 6 MCTS, trigger, candidate pool, or tree-policy code was modified.

## 4. Factor-Space Result

The currently valid causal-analysis space is:

```text
Greedy FJSP
x
{Nearest, Hungarian, Urgency}
x
{Reservation A*, Liveness Guard}
```

Dynamic online CP-SAT remains a Safety/execution recipe. It is not admitted as
a second FJSP optimization level. Active machine-failure states fail closed
because the fixed Greedy FJSP does not support that active dynamic condition.

See `FACTOR_SPACE_AUDIT.md` for the cell-level audit.

## 5. Development Pilot

Executed scale:

```text
12 Phase 6 development states
x 10 state-local Tapes
x 6 configurations
= 720 canonical terminal outcomes
```

Composition:

```text
8 no-failure states
4 post-recovery states
3 workload/map groups
6 state strata
```

The pilot Tape family uses deterministic operation-machine processing-time
perturbations in `[0.85, 1.15]`; Tape 0 is the unperturbed base. It contains
no new future exception events after the frozen root. This is appropriate for
the development gate but may make few-Tape recovery optimistic.

All 720 outcomes terminated. All 12 state audits passed construction,
admission, cold initialization, replay determinism, candidate-order
invariance, Tape identity, and root immutability.

## 6. State-Aware Value

The global best development recipe was:

```text
recipe.greedy_hungarian_resastar
```

State-wise winners used three configurations:

| Recipe | Best states |
| --- | ---: |
| Hungarian + Reservation | 8 |
| Urgency + Reservation | 3 |
| Urgency + Liveness | 1 |

State-Aware Oracle Advantage:

```text
Mean: 6.667 makespan
State-bootstrap 95% CI: [0.883, 12.900]
Positive-advantage states: 4 / 12
Maximum state advantage: 26.0
```

Pilot Gate 2 passes. The gain is concentrated rather than universal, which is
exactly the setting where state-dependent selection can matter.

## 7. Effects and Interaction

State heterogeneity is strong:

- Nearest-to-Urgency main effect ranges from `-66.5` to `+25.1`.
- Reservation-to-Liveness MAPF main effect is negative in 11 states and
  positive (`+1.333`) in one medium baseline state.
- Urgency x Liveness interaction ranges from `-26.1` antagonism to `+40.6`
  synergy and has state-level sign reversal.
- Hungarian x Liveness is zero in most states, but reaches `-11.5` in the
  small post-AGV-recovery state.

Leave-one-Tape-out reconstruction over 120 folds:

| Model | MAE | Ranking accuracy | Best-config recovery |
| --- | ---: | ---: | ---: |
| Main effects only | 3.495 | 92.17% | 65.00% |
| Main + interaction | 1.590 | 95.94% | 98.33% |

Interaction reduces MAE by `1.906` and materially improves action recovery.
Pilot Gate 3 passes.

## 8. Tape Efficiency

Against the full K=10 reference:

| Tapes | Effect correlation | Sign accuracy | Interaction sign | Best config |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.9948 | 98.61% | 100% | 100% |
| 4 | 0.9951 | 98.61% | 100% | 100% |
| 8 | 0.9992 | 99.31% | 100% | 100% |

The table above uses the frozen Tape-ID prefix. An all-subset supplement
enumerated all 45 K=2, 210 K=4, and 45 K=8 subsets:

| Tapes | Mean / min correlation | Mean / min sign | Mean / min best config |
| ---: | ---: | ---: | ---: |
| 2 | 0.9886 / 0.9444 | 97.85% / 93.75% | 99.26% / 91.67% |
| 4 | 0.9957 / 0.9880 | 98.54% / 96.53% | 99.92% / 91.67% |
| 8 | 0.9993 / 0.9971 | 99.55% / 98.61% | 100% / 100% |

This supports a small online probe budget in development without depending on
one favorable prefix. It still requires held-out confirmation because K=10 is
the pilot reference and the pilot Tape family is processing-time-only.

## 9. Prior Predictability

Leave-one-workload/map-group-out diagnostics used 3 groups and 12 examples per
effect target.

```text
Ridge targets beating global-mean MAE: 0 / 12
Ridge correlations: weak or negative
Offline prior verdict: NOT SUPPORTED
```

The small group count makes this diagnostic low-power, but it provides no
positive evidence for an offline state-feature prior. Combined with the
few-Tape result, the development route is:

```text
ONLINE_PROBE_PRIOR_CANDIDATE
```

This is a routing decision for the formal test, not permission to implement
Causal-UCT yet.

## 10. Runtime Continuity Supplement

Cold-minus-warm continuity effects vary sharply by state:

```text
small baseline: -5.0
medium baseline: +74.6
large machine1-slow: -13.7
large combined recovery: +50.1
```

Several state-wise intervals exclude zero in opposite directions. A component
prior without switching context would therefore be misspecified.

## 11. Identity and Determinism

Development pilot:

```text
Experiment fingerprint:
cfbecdd26c3aca2cd7eafda476a14f1624090c6d0c847f1290ad515eefb391aa

Dataset semantic hash:
1bf05b912572f01ba8b71c53c13d9c86b85f2247ab788d2b9cf8bbbff7691f21

Report hash:
9470929a03b372564ae96ce5b21150fad7bac76501bac1d5ac0bfb2a7630943f
```

The K=1 feasibility run and the fresh full K=10 pilot replay matched under
`PYTHONHASHSEED=11/29`. The protocol, all 720 canonical records (including
runtime and trajectory hashes), factor-space audits, continuity estimates,
base analysis artifacts, and report are byte-identical. The all-subset Tape
analysis and all four figures are also byte-identical; the subset analysis
hash is:

```text
b99f17ded2c1cfce3fc98c34b5c890d84cd64ea937ec7fb8cccd39d21cbd8788
```

## 12. Test Result

```text
Focused Phase 5D tests: 12 passed
Focused shared execution-chain regression: 47 passed
Full test/skycausal regression: 518 passed, 3 skipped
```

Covered contracts include:

- same root and same Tape;
- uniform cold initialization;
- inadmissible cells never execute;
- order and replay determinism;
- root immutability;
- paired Tape-ID enforcement;
- interaction sign;
- dataset round-trip;
- continuity effect;
- group-split prediction;
- pilot/formal scale gates.

## 13. Required 12 Answers

1. **Current component levels?** Greedy; Nearest/Hungarian/Urgency;
   Reservation A*/Liveness Guard.
2. **Complete Assigner x MAPF product?** Yes on an eligible state. Two cells
   are analysis-only, all 12 pilot state audits passed, and the Phase 6 pool
   is unchanged.
3. **Second formal FJSP level?** No. The FJSP factor remains gated.
4. **State-conditional mean effects?** Section 7 summarizes the principal
   ranges; all state/effect records with CIs are machine-readable.
5. **Cross-Tape stability?** Strong for many effects. K=2 recovers 98.61% of
   effect signs and all pilot best configurations relative to K=10.
6. **Effect sign reversal?** Yes for Urgency, MAPF, and Urgency x MAPF.
7. **Does best configuration vary by state?** Yes; three recipes win.
8. **State-aware oracle advantage?** `6.667`, bootstrap CI
   `[0.883, 12.900]` on development states.
9. **Pairwise interaction size/direction?** Urgency x Liveness ranges from
   `-26.1` to `+40.6`; Hungarian interaction is mostly zero.
10. **Does interaction improve reconstruction/ranking?** Yes; MAE falls from
    `3.495` to `1.590` and best recovery rises from 65.0% to 98.3%.
11. **How many Tapes recover stable structure?** Two are sufficient relative
    to the K=10 pilot reference on average; the worst K=2 subset recovers
    91.67% of state best configurations. Formal confirmation remains required.
12. **Offline Prior, Online Probe, or stop?** Offline is unsupported. The
    development routing decision is `ONLINE_PROBE_PRIOR_CANDIDATE`.

## 14. Remaining Gate

The next gate is a new held-out formal dataset:

```text
24+ formal_test states
x K>=20 state-local Tapes
x 6 configurations
>= 2880 terminal outcomes
```

Phase 6 states remain `development_only`. The formal runner intentionally
refuses to use them as formal test evidence. Formal evaluation requires a new
provider with new workload/map/Tape families and at least 50% no-failure
states. Formal Tapes must include held-out no-failure and failure/recovery
families rather than only the pilot processing perturbations. Only after that
run may the project promote:

```text
ONLINE_PROBE_PRIOR_GO
```

or stop the causal-search line.

## 15. Primary Artifacts

```text
experiment/skycausal/results/phase5d_factorial_causal_20260814/
  # K=1 cross-seed feasibility

experiment/skycausal/results/phase5d_factorial_causal_pilot_20260814/
  # 12 x 10 x 6 development pilot
  protocol.json
  factor_space_audit.json
  raw_outcomes.json
  paired_effects.json
  interactions.json
  heterogeneity.json
  continuity_effects.json
  tape_efficiency.json
  tape_subset_robustness.json
  prior_predictability.json
  analysis.json
  report.json
  figures/
    state_component_effect_heatmap.png
    global_vs_state_aware_best.png
    interaction_importance.png
    tape_effect_recovery.png

experiment/skycausal/results/phase5d_factorial_causal_pilot_hashseed29/
  # independent full replay; semantic and diagnostic artifacts match seed 11
```

## 16. Stop Boundary

```text
DO NOT implement Causal-UCT.
DO NOT modify MCTS tree policy.
DO NOT use Phase 6 development states as formal test.
DO NOT promote the K=10 pilot route without held-out formal confirmation.
DO NOT start Phase 7 or a learned policy/value model.
```
