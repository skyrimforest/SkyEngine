# Phase 5D-Formal Held-Out Causal Generalization Audit

## 1. Audit Status

```text
Formal implementation: COMPLETE
Held-out state integrity: PASS
Held-out Tape integrity: PASS
Factor-space audit: PASS
Cold factorial execution: 2880 / 2880 TERMINAL
Warm continuity execution: 240 / 240 TERMINAL
Root immutability: PASS
PYTHONHASHSEED=11 replay: PASS
PYTHONHASHSEED=29 reversed-order replay: PASS

Gate A - State-Aware Causal Structure: PASS
Gate B - Interaction Utility: FAIL
Gate C - Probe Feasibility: FAIL
Gate D - Operational Relevance: PASS

Scientific verdict: CAUSAL_SEARCH_PRIOR_NO_GO
Causal-UCT authorized: NO
```

This audit closes the held-out formal test. The earlier Phase 5D development
pilot remains development-only evidence and is not used in any formal
estimate, confidence interval, gate, or verdict.

## 2. Frozen Scientific Contract

The formal estimand is:

```text
same frozen physical state
+ same state-local ExogenousTape
+ uniform cold initialization for all six cells
+ execute the selected cell for H*=50
+ frozen KEEP-to-terminal continuation
-> terminal makespan
```

The factor space is frozen as:

```text
Greedy FJSP
x {Nearest, Hungarian, Urgency}
x {Reservation A*, Liveness Guard}
= 6 cells
```

Dynamic online CP-SAT is not treated as a second FJSP optimization level.
The FJSP factor therefore remains `GATED`. The Hungarian/Liveness and
Urgency/Liveness cells are analysis-only cells, but they execute under the
same cold causal protocol as the four operational cells.

Effects use orthogonal Helmert coding and the lower-is-better convention:

```text
effect = control terminal cost - treatment terminal cost
```

A positive effect means that the treatment reduces terminal makespan. The
statistical unit is the formal state. The practical State-Aware Oracle
Advantage threshold is `delta=2`.

The separate continuity estimand is:

```text
Y(cold restart with the active recipe) - Y(warm KEEP)
```

It is not mixed into the factorial component effects.

## 3. Held-Out Formal Construction

### 3.1 State Independence

`FormalCausalStateProvider` generated 24 states from the `phase5d_formal`
source phase. Formal integrity rejects Phase 6 source IDs, development
prefixes, pilot state hashes, pilot workload identities, and pilot map
identities.

Formal state composition:

| Dimension | Formal coverage |
| --- | --- |
| States | 24 |
| No-failure states | 20 / 24 (83.33%) |
| Post-recovery states | 4 / 24 |
| Workload families | 4, six states each |
| Topology families | 6, four states each |
| State strata | 12, two states each |

Formal workload families are:

| Family | Structural characteristic |
| --- | --- |
| `deep_chain` | 3 jobs, 12 operations, deeper precedence chains |
| `burst_priority` | 5 jobs, 15 operations, priority bursts |
| `staggered_flow` | 4 jobs, 12 operations, delayed arrivals |
| `transport_intensive` | 4 jobs, 20 operations, high transport demand |

Formal topology families are:

```text
wide_open
single_bottleneck
dual_corridor
asymmetric_placement
central_hub
long_haul
```

This differs from the pilot's three development workload/map groups:

```text
balanced-three-job
corridor-six-job
sparse-single-job
```

The formal set introduces new workload identities, new map identities, six
named topology families, 24 unique state hashes, and a balanced 4 x 6
workload/topology construction. All 18 formal independence checks pass.

### 3.2 Held-Out Tape Families

The formal generator is:

```text
phase5d-formal-mixed-future-v1
```

The forbidden pilot generator is:

```text
phase5d-processing-perturbation-v1
```

Each state has 20 state-local Tapes:

| Tape family | Per state | Total | Future disturbance |
| --- | ---: | ---: | --- |
| `processing_variation` | 8 | 192 | Processing factors in `[0.72, 1.28]` |
| `transport_obstacle` | 4 | 96 | Temporary transport obstacle |
| `future_agv_recovery` | 4 | 96 | Future AGV breakdown and recovery |
| `combined_transport_recovery` | 4 | 96 | AGV breakdown/recovery plus temporary obstacle |
| **Total** | **20** | **480** | |

All 480 state-local Tape hashes are unique, while the shared
`formal-tape-00` through `formal-tape-19` IDs provide exact within-state
pairing across the six cells. No concrete pilot Tape hash is reused.

## 4. Execution and Integrity

Accepted cold scale:

```text
24 formal states
x 20 state-local Tapes
x 6 factorial cells
= 2880 cold terminal outcomes
```

Accepted warm continuity scale:

```text
12 formal states
x 20 state-local Tapes
x 1 active-recipe warm KEEP branch
= 240 warm terminal outcomes
```

`formal_outcome_integrity.json` reports:

```text
record_count:             2880
state_count:                24
state_tape_pair_count:     480
configuration_count:         6
invalid_count:               0
root_mutation_count:         0
all_terminal:             true
six_cells_per_pair:       true
uniform_cold_only:        true
passed:                   true
```

There are 2880 distinct trajectory hashes and 24 root runtime hashes. Every
record reports `root_unchanged=true`.

The factor-space audit contains 24 state audits. Every state has the complete
3 x 2 Assigner/MAPF product, every cell is constructible and admitted, every
same-state cold initialization and Tape hash check passes, all terminal
rollouts succeed, and `all_states_complete=true`.

The runner commits outcomes at Tape granularity. Six cells are staged before
the dataset is updated. A failed branch is written separately and terminates
the run; a checkpoint containing only one to five cells for a Tape fails
closed on resume.

## 5. Gate A: State-Aware Causal Structure

The global best recipe is:

```text
recipe.greedy_urgency_resastar
```

State-wise winner counts are:

| Recipe | Winning states |
| --- | ---: |
| Nearest + Reservation A* | 9 |
| Hungarian + Reservation A* | 8 |
| Urgency + Reservation A* | 7 |

State-Aware Oracle Advantage:

```text
Mean advantage:                         2.2021
State-bootstrap 95% CI:                 [0.8394, 3.9209]
Hierarchical state/Tape bootstrap CI:   [0.7602, 4.0230]
Positive-advantage states:              9 / 24
Practically non-zero states:            6 / 24 (25.00%)
Maximum advantage:                      14.85
Winning-recipe diversity:               3
Normalized winner entropy:              0.9952
Global-best winner share:               29.17%
```

The mean is positive, the state-bootstrap lower bound is above zero, three
configurations win, and 25% of states exceed the practical threshold.

```text
Gate A: PASS
```

## 6. Main Effects and Interaction

State-level formal means use exact same-state/same-Tape pairs:

| Effect | Mean | State range | Positive / negative / zero |
| --- | ---: | ---: | ---: |
| Nearest -> Hungarian | -1.986 | `[-10.900, 0.300]` | 5 / 16 / 3 |
| Nearest -> Urgency | 0.667 | `[-17.575, 22.075]` | 10 / 9 / 5 |
| Reservation A* -> Liveness Guard | -25.026 | `[-59.967, -7.433]` | 0 / 24 / 0 |
| Hungarian x Liveness | -2.106 | `[-12.550, 3.900]` | 6 / 15 / 3 |
| Urgency x Liveness | -1.121 | `[-29.650, 32.400]` | 10 / 9 / 5 |

Both Assigner contrasts show state-level sign reversal. The MAPF main effect
does not reverse sign: Reservation A* is better than Liveness Guard in every
formal state. Its magnitude is nevertheless strongly state-dependent, from
`7.433` to `59.967` makespan units.

Both Assigner x MAPF interactions reproduce with state-level sign reversal.
Held-out-Tape reconstruction over 480 folds gives:

| Metric | Main only | Main + interaction | Change |
| --- | ---: | ---: | ---: |
| MAE | 7.5010 | 7.1075 | -0.3935 |
| Ranking accuracy | 78.31% | 81.53% | +3.22 pp |
| Best-config recovery | 74.17% | 78.13% | +3.96 pp |
| Top-2 recovery | 71.15% | 77.08% | +5.94 pp |

Interaction improves the aggregate MAE and best-config recovery, but produces
a state-level practical win in only `3/24 = 12.5%` of states. The frozen
formal gate requires state-level wins in at least 60% of states. The aggregate
improvement is therefore too concentrated to establish practical interaction
generalization.

```text
Gate B: FAIL
```

## 7. Gate C: Few-Tape and Cell-Count Probe

Subsets are not favorable prefixes:

```text
K=1,2: exhaustive subsets
K=4,8,12: deterministic random subsets, maximum 512
prefix_only: false
threshold basis: fifth percentile across subsets
```

Few-Tape fifth-percentile recovery:

| K | Best config | Effect sign | Interaction sign |
| ---: | ---: | ---: | ---: |
| 1 | 62.08% | 65.94% | 47.92% |
| 2 | 66.67% | 73.26% | 58.33% |
| 4 | 75.00% | 81.94% | 68.75% |
| 8 | 83.33% | 87.34% | 77.08% |
| 12 | 87.50% | 91.32% | 85.42% |

The thresholds are:

```text
best-config recovery:       >= 85%
effect-sign accuracy:       >= 90%
interaction-sign accuracy:  >= 85%
required probe size:        K <= 4
```

For K=2, mean best-config recovery is 83.44%, but the fifth percentile is
66.67% and the minimum is 58.33%. K=4 also fails all three fifth-percentile
thresholds. K=12 reaches the thresholds, but it is outside the allowed
low-cost probe range.

Best-config recovery by probe cell count:

| Probe cells | K=1 p05 | K=2 p05 | K=4 p05 |
| --- | ---: | ---: | ---: |
| 2 | 0.00% | 0.00% | 0.00% |
| 3 | 29.17% | 29.17% | 33.33% |
| 4 | 53.96% | 63.96% | 75.00% |
| 6 | 62.08% | 66.67% | 75.00% |

The full artifact also evaluates five-cell probes. No row meets the joint
best-config, effect-sign, and interaction-sign thresholds.

Representative K=4 deterministic costs:

| Probe | Branches | Mean simulated steps | Best p05 | Effect-sign p05 | Interaction-sign p05 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 cells x 4 Tapes | 16 | 2769.49 | 75.00% | 65.97% | 16.67% |
| 6 cells x 4 Tapes | 24 | 4312.10 | 75.00% | 80.90% | 68.75% |

```text
minimum_usable_probe: null
probe_status: ONLINE_PROBE_PRIOR_NO_GO
Gate C: FAIL
```

## 8. Tape-Family Effects

The held-out disturbance regime changes interaction direction and magnitude.
For Urgency x Liveness:

| Tape family | Mean interaction |
| --- | ---: |
| Combined transport/recovery | 0.104 |
| Future AGV recovery | 0.510 |
| Processing variation | -1.891 |
| Transport obstacle | -2.438 |

The MAPF main effect remains negative in all four Tape families:

| Tape family | Mean MAPF effect |
| --- | ---: |
| Combined transport/recovery | -26.691 |
| Future AGV recovery | -26.358 |
| Processing variation | -23.799 |
| Transport obstacle | -24.483 |

Thus the mixed future Tape family is decision-relevant. The processing-only
pilot family was not sufficient to characterize formal interaction behavior.

## 9. Gate D: Warm/Cold Continuity

Across 12 formal states:

```text
Signed mean cold-minus-warm effect:   41.600
Mean absolute continuity effect:      41.992
Mean absolute component effect:        8.364
Non-negligible states:                10 / 12 (83.33%)
State-mean range:                     [-1.800, 93.450]
State-level sign reversal:            true
```

Continuity is about five times larger than the mean absolute cold factorial
component effect. A future operational prior that predicts only cold
component value would omit the dominant switching-context term.

```text
Operational recommendation: MUST_MODEL_CONTINUITY
Gate D: PASS
```

## 10. Offline Prior Diagnostic

The held-out diagnostics use both:

```text
leave-one-workload-family-out
leave-one-topology-family-out
```

Ridge beats the global-mean MAE for only `2/12` targets under held-out
workload families and `1/12` targets under held-out topology families. Most
effects generalize worse than the global-mean baseline.

```text
Offline prior status: OFFLINE_PRIOR_CLOSED
```

## 11. Determinism and Identity

The complete accepted runs were:

```bash
PYTHONHASHSEED=11 \
.venv/bin/python \
-m experiment.skycausal.run_phase5d_formal_causal
```

```bash
PYTHONHASHSEED=29 \
.venv/bin/python \
-m experiment.skycausal.run_phase5d_formal_causal \
--output experiment/skycausal/results/phase5d_factorial_causal_formal_hashseed29 \
--reverse-order
```

The seed-29 run reverses state, Tape, and factor-cell order. All scientific
JSON artifacts are byte-identical after excluding only `run_summary.json`,
whose `reverse_order` field intentionally differs. The seed-11 directory also
contains the generated figures; figures are not part of semantic dataset
identity.

Shared semantic hashes:

```text
Formal protocol fingerprint:
4e91b38880cf8d27893239ca2c69da5dca9169b38fba0b9bcb9ec9e7ffe81195

Cold dataset semantic hash:
da421a3e8ec7f5eb6d5ba55be587bf1e2edf3a4b2614aa001eea3dec8afb0032

Warm dataset semantic hash:
efdeb814934efe2750b15b712441a79d6b055c17f21fabda85713ffd5a4bb5b9

State manifest hash:
49d63c938a017850488e4bb66a1e01b78e82699f76b998e4a205ad45766615d4

Tape manifest hash:
958ebb36e96acb6cb9a4fb3beebb3ea2679974505b41778d6c76697a27fb4361

Formal report hash:
565a89928ae613d616e52e3084e23bb31c046b0a7df812df2643cc1ca53ebc6e
```

File-level SHA-256:

| File | SHA-256 |
| --- | --- |
| `formal_protocol.json` | `74df161ee343217ae166e8bada99b1425fa87d519d49eca9884de9738ff41155` |
| `formal_state_manifest.json` | `63cb3d46b4c818d3036e60bb341da78dbe45ba575c46b855bd94aeb3410ce930` |
| `formal_tape_manifest.json` | `5278bc1841a2fa04cb901422264a4572fba7b6aa686cba1a459ae8d85fef663d` |
| `raw_outcomes.json` | `0e28255f4aea87873364d0b6f353a9b7e020052cec29c5780253dbcc8b7cec53` |
| `continuity_warm_outcomes.json` | `6f69ef1aeb0e5874b45dc9ae73a421f4a752a4f0d0c3a3b03a92fd3afaa25037` |
| `formal_report.json` | `8f18e159f4cb03323e1dee7c77308103fddf604dc8f93ff2286c505b924cd1a2` |

Run-summary hashes differ only because they attest the execution order:

```text
seed 11 normal order:
d74bcf55bdbc90fc5645a614c3a9268226bb369bd193b763c7e8bc8c889505db

seed 29 reversed order:
0be08c00b1544e2fdb584a87fca6763828a75650967eb08dd0b5253b7171ff91
```

## 12. Formal Figures

Six required figures were generated and visually checked for nonblank output,
clipping, and label overlap:

```text
figures/development_vs_formal_effect_heatmap.png
figures/global_vs_state_aware_best.png
figures/interaction_utility.png
figures/probe_budget_recovery.png
figures/state_aware_gain_distribution.png
figures/continuity_vs_component_effect.png
```

The continuity/component plot uses topology colors and a legend to avoid
overlapping repeated topology labels. This is a display-only change and does
not alter the formal protocol, datasets, analyses, hashes, or verdict.

## 13. Tests

```text
Focused Phase 5D-Formal tests: 16 passed in 14.89s
Full test/skycausal regression: 534 passed, 3 skipped in 149.03s
```

The focused suite covers:

- formal/development state exclusion;
- post-recovery materialization without an active failure;
- minimum state, Tape, and no-failure gates;
- frozen mixed-future Tape quotas and AGV target schedule;
- complete six-cell same-Tape pairing;
- factor and Tape order invariance;
- state-level oracle advantage;
- held-out-Tape interaction reconstruction;
- non-prefix probe subsets;
- cell-count x Tape-count branch and step costs;
- exact warm/cold pairing;
- incomplete-outcome fail-closed behavior;
- dataset round-trip;
- final gate routing.

## 14. Excluded Pre-Run Artifacts

Several pre-run attempts exposed protocol implementation defects. They are
quarantined and are not formal evidence:

```text
phase5d_factorial_causal_formal_20260814_invalid_cap280
phase5d_factorial_causal_formal_hashseed29_invalid_cap280
phase5d_factorial_causal_formal_20260814_invalid_agv0_tape15_cap420
phase5d_factorial_causal_formal_hashseed29_invalid_agv0_tape15_cap420
```

The first attempt showed that a terminal cap of 280 was too small. The
accepted provider freezes `FORMAL_TERMINAL_MAX_STEPS=420`.

The second attempt found a structural simulator freeze for one AGV-0 future
intervention. Raising the cap to 792 did not restore progress. The same
state/Tape intervention terminated for AGV 1 and AGV 2 in all six cells. The
formal AGV target schedule was therefore frozen as `(0, 1, 2, 1)`, included
in the Tape generator fingerprint, and tested explicitly before both accepted
full runs.

The diagnosis also exposed partial-Tape checkpoint risk. The accepted runner
uses six-cell staged atomic commit and rejects incomplete Tape checkpoints.
No recipe, factor level, estimand, post-outcome stratum label, or accepted
formal record was selected or removed in response to the scientific result.

## 15. Required 15 Answers

1. **Are formal states completely isolated from Phase 5D/6 development?**
   Yes. They use a separate provider and `phase5d_formal` source, and all
   pilot state, workload, map, source-ID, generator, and concrete Tape reuse
   checks pass.
2. **How does the formal workload/map distribution differ from the pilot?**
   The pilot had three development workload/map groups. Formal has four new
   workload families, six new topology families, 24 unique 4 x 6 structural
   combinations, 12 pre-outcome strata, and 20/24 no-failure states.
3. **Which new future disturbances are in the formal Tape families?**
   Temporary transport obstacles, future AGV breakdown/recovery, and combined
   AGV plus obstacle disturbances, in addition to wider processing variation.
4. **What is the global best recipe?**
   `recipe.greedy_urgency_resastar`.
5. **How many state-wise best recipes are there?**
   Three: Nearest/Reservation wins 9 states, Hungarian/Reservation 8, and
   Urgency/Reservation 7.
6. **What is the State-Aware Oracle Advantage and its CI?**
   Mean `2.2021`; state-bootstrap 95% CI `[0.8394, 3.9209]`; hierarchical
   state/Tape CI `[0.7602, 4.0230]`.
7. **Does the Assigner effect retain sign reversal?**
   Yes. Nearest-to-Urgency ranges from `-17.575` to `+22.075`; even
   Nearest-to-Hungarian ranges from `-10.900` to `+0.300`.
8. **Does the MAPF effect remain state-dependent?**
   Yes in magnitude, but not sign. Reservation-to-Liveness ranges from
   `-59.967` to `-7.433` and is negative in all 24 states.
9. **Does Assigner x MAPF interaction reproduce formally?**
   Yes. Hungarian x Liveness ranges from `-12.550` to `+3.900`; Urgency x
   Liveness ranges from `-29.650` to `+32.400`. Both reverse sign by state.
10. **Does interaction continue to improve best-config recovery?**
    Yes in aggregate, from `74.17%` to `78.13%`, but practical wins occur in
    only `3/24` states. This concentration causes Gate B to fail.
11. **What exactly is K=2 recovery?**
    Best-config recovery is `83.44%` mean, `66.67%` p05, and `58.33%`
    minimum. Effect-sign p05 is `73.26%`; interaction-sign p05 is `58.33%`.
12. **Does K=4 meet the usable-prior threshold?**
    No. Its p05 values are `75.00%` best-config, `81.94%` effect-sign, and
    `68.75%` interaction-sign, below `85%/90%/85%`.
13. **What is the minimum usable probe cell x Tape combination?**
    None. `minimum_usable_probe=null`.
14. **Must warm/cold continuity enter a future prior?**
    Yes. The recommendation is `MUST_MODEL_CONTINUITY`; 10/12 states are
    non-negligible and the mean absolute effect is `41.992`.
15. **What is the final verdict?**
    `CAUSAL_SEARCH_PRIOR_NO_GO`.

## 16. Definition of Done

```text
[x] >=24 genuinely held-out formal states
[x] new workload families
[x] new map/topology families
[x] >=50% no-failure states
[x] K>=20 state-local Tapes
[x] multiple Tape families
[x] >=2880 complete terminal outcomes
[x] all six Assigner x MAPF cells
[x] uniform cold factorial semantics
[x] H*=50 + KEEP-to-terminal estimand
[x] exact same-state/same-Tape pairing
[x] state-wise main effects
[x] interaction effects
[x] state-stratified effects
[x] Tape-family-stratified effects
[x] State-Aware Oracle Advantage
[x] global-best comparison
[x] best-recipe diversity
[x] additive vs interaction reconstruction
[x] best-config recovery
[x] interaction-sign reversal analysis
[x] K=1/2/4/8/12 probe analysis
[x] random/all-subset robustness
[x] cell-count x Tape-count probe analysis
[x] runtime continuity formal audit
[x] offline prior diagnostic
[x] root immutability
[x] factor order invariance
[x] Tape order invariance
[x] cross-process deterministic replay
[x] formal scientific verdict
```

## 17. Primary Artifacts

Accepted seed-11 evidence:

```text
experiment/skycausal/results/phase5d_factorial_causal_formal_20260814/
```

Independent seed-29 reversed-order replay:

```text
experiment/skycausal/results/phase5d_factorial_causal_formal_hashseed29/
```

Primary machine-readable records:

```text
formal_protocol.json
formal_state_manifest.json
formal_tape_manifest.json
factor_space_audit.json
formal_integrity.json
formal_outcome_integrity.json
raw_outcomes.json
continuity_warm_outcomes.json
paired_effects.json
state_aware_advantage.json
interaction_utility.json
tape_efficiency.json
probe_gate.json
probe_cell_ablation.json
tape_family_effects.json
continuity_effects.json
offline_predictability.json
formal_analysis.json
formal_report.json
run_summary.json
```

## 18. Final Verdict and Stop Boundary

State-aware causal structure is real and operational continuity is material.
However, interaction utility does not generalize broadly enough across
states, and no `K<=4` Tape probe or reduced cell/Tape combination reliably
recovers the formal causal structure.

```text
CAUSAL_SEARCH_PRIOR_NO_GO

causal_uct_authorized = false
```

This phase stops here:

```text
DO NOT implement Causal-UCT.
DO NOT modify the MCTS tree policy.
DO NOT start Phase 7.
DO NOT train a learned policy/value prior.
DO NOT learn a new trigger from this formal dataset.
```
