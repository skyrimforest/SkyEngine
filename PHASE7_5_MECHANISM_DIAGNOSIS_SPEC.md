# Phase 7.5 Mechanism Diagnosis Pre-Registration

## 1. Status and Stop Boundary

```text
Phase:                         7.5
Purpose:                       mechanism diagnosis
New main algorithm:            forbidden
Long experiment authorized:    no
Phase 8 authorized:            no
GRPO / RL authorized:          no
Depth-3 main method:           forbidden
Learned prior authorized:      no
Learned trigger authorized:    no
```

Phase 7.5 answers one question:

> Does dynamic solver orchestration have material headroom, and if so, at
> which layer is that value lost?

This phase may use the 72 disclosed Phase 7 episodes for mechanism discovery
and hypothesis generation. It must not reuse them as final evidence for a new
method. Any new selector, trigger, threshold, feature set, or policy chosen
after this analysis requires separate development data and a fully new
held-out Phase 8.

No long-running rollout may start from this specification alone. A pilot
report with measured throughput and projected wall-clock/storage cost must be
reviewed first.

## 2. Why This Phase Is Necessary

Phase 7 established:

```text
Frozen P30 + Depth-2 MCTS:        NO-GO
Depth-2 incremental value:        NO-GO
MCTS vs Uniform:                  MCTS worse
One-Shot vs repeated P30 search:  One-Shot better
Runtime continuity:               strongly material
```

Those results do not distinguish among:

1. Dynamic action opportunities are absent.
2. Opportunities exist, but the search allocation misses them.
3. Opportunities are sparse, so periodic search is the wrong abstraction.
4. Local counterfactual choices are correct, but repeated control fails to
   realize their predicted value.

Phase 7.5 decomposes these explanations without rescuing the failed method.

## 3. Required Terminology

Lower cost is better throughout.

### 3.1 State-local rollout oracle

For a frozen decision state `S`, admitted action `a`, future Tape `xi`, and
the frozen Phase 7 continuation:

```text
Q_keep(S, a; xi)
  = execute a with H*=50 semantics
  + warm KEEP to terminal
  -> terminal cost or the frozen MAX_STEPS penalty
```

The state-local oracle action is:

```text
a_local*(S; xi) = argmin_a Q_keep(S, a; xi)
```

The local opportunity is:

```text
Delta(S; xi)
  = Q_keep(S, KEEP; xi) - min_a Q_keep(S, a; xi)
```

Positive `Delta` means a solver change can improve the frozen
fixed-continuation counterfactual.

### 3.2 What this oracle is not

`a_local*` is not a true full-horizon dynamic oracle. It optimizes one
intervention under a fixed KEEP continuation. Greedily recomputing it later
can be dynamically inconsistent with the continuation used to score the
earlier action.

The term `Oracle Dynamic` is therefore prohibited unless the policy optimizes
the complete future intervention sequence. The approved terms are:

```text
state-local rollout oracle
limited-horizon sequence oracle
hindsight policy-portfolio oracle
```

### 3.3 Clairvoyant and deployable quantities

Using the realized Phase 7 Tape suffix inside `Q_keep` gives a
same-Tape clairvoyant upper-bound diagnostic. It is valid for asking whether
an opportunity existed, but not for claiming an online policy could identify
it.

An implementable selector must use only information available at `S`.
Any expected-Q or learned ranking analysis must choose actions from
development futures and evaluate on a held-out future suffix.

### 3.4 Regret and realization

For search action `a_search`:

```text
SearchRegret(S)
  = Q_keep(S, a_search) - Q_keep(S, a_local*)
```

For an action committed into a closed-loop policy `pi`:

```text
RealizationGap(S, a, pi)
  = J(closed loop after committing a and resuming pi)
  - Q_keep(S, a)
```

Positive SearchRegret is a search failure. Positive RealizationGap means the
closed-loop controller failed to realize the fixed-continuation prediction.

### 3.5 Episode-level headroom

The primary episode-level quantity is:

```text
Headroom = J(Context-Best Fixed) - J(candidate oracle policy)
```

It must be computed from an actually executed policy. Summing state-local
`Delta` values is not an episode-level oracle gain because opportunities
share a trajectory and are not additive.

## 4. Statistical Units and State Distributions

Decision states are clustered within episodes. Formal confidence intervals
must resample episodes, not individual decision states.

The following state distributions must remain separate:

1. **Primary opportunity anchor**: Context-Best Fixed trajectory states.
2. **Search attribution anchor**: frozen P30 MCTS trajectory states.
3. **Control attribution anchor**: dedicated timing/repetition policies.
4. **Secondary robustness anchor**: One-Shot trajectory states.

Post-treatment states reached by different policies must not be pooled as if
they were exchangeable.

Primary opportunity analysis uses P30-aligned Context-Best roots. Existing
artifacts contain:

```text
Context-Best decision roots:          682
Context-Best P30-aligned roots:        229
P30 MCTS decision roots:               824
P30 MCTS search roots:                 273
One-Shot decision roots:               770
```

All root artifacts include the physical snapshot, active recipe, warm runtime
snapshot, Tape hash and Tape offset. The Tape must be deterministically
re-materialized and its digest checked before evaluation.

## 5. Zero-New-Simulation Preliminary Evidence

The existing P30 Depth-1 policy already performed complete action enumeration
at every one of its search states:

```text
States:                         282
Admitted actions per state:       4
Exact convergence:          282 / 282
Total action evaluations:       1128
Accumulated search runtime:     0.88 worker-hours
```

Artifact-only `Delta` results on this policy-induced state distribution:

```text
Mean Delta:                     1.621
Median Delta:                   0
P75 Delta:                      0
P90 Delta:                      9
P95 Delta:                     12
Maximum Delta:                 46

Delta > 0:                 40 / 282 = 14.18%
Relative Delta >= 3%:      34 / 282 = 12.06%
Relative Delta >= 5%:      31 / 282 = 10.99%
Relative Delta >= 10%:     13 / 282 =  4.61%
```

Action structure:

```text
KEEP uniquely optimal:          197
KEEP tied for optimum:           45
SWITCH strictly optimal:         40
```

The exact Depth-1 search selected a minimum-cost action at all 282 states:

```text
Nonzero local search regret: 0 / 282
```

Yet its end-to-end mean cost was:

```text
P30 exact Depth-1:       123.500
One-Shot MCTS:           110.667
Context-Best Fixed:      108.264
```

This is preliminary evidence for sparse opportunity plus a control/timing
problem, not a search-allocation problem.

One further artifact-only upper bound selects the best already-executed
Phase 7 policy separately for each episode:

```text
Hindsight portfolio mean cost:     103.931
Context-Best mean cost:             108.264
Mean hindsight gain:                  4.333
Episodes with positive gain:         28 / 72
Median episode gain:                  0
```

This is a clairvoyant policy-portfolio bound, not a dynamic oracle. It shows
that remaining value is plausible but concentrated.

## 6. Attribution Funnel

### 6.1 Layer A: Opportunity

Question:

> At Context-Best states, how often does any admitted action beat warm KEEP
> by a practically meaningful amount?

For every selected root, evaluate all four admitted Depth-1 actions under the
same snapshot and same Tape.

Report:

```text
Delta distribution
relative Delta = Delta / Q_keep(S, KEEP)
episode-clustered confidence intervals
opportunity prevalence at 1%, 3%, 5%, and 10%
gain concentration by top state quantiles
winner recipe and tie structure
opportunity by workload, topology, Tape family and physical step
```

The primary practical opportunity threshold is:

```text
tau = 3% relative Delta
```

The `5%` result is a required sensitivity analysis.

### 6.2 Layer B: Evaluator validity

The frozen Phase 7 evaluator uses terminal continuation, not a learned or
truncated leaf value. For an evaluated path, its terminal outcome is exact
under the modeled fixed continuation and realized Tape suffix.

Therefore Phase 7.5 must not mislabel control mismatch as prediction error.
Evaluator analysis is split into:

1. deterministic replay of each evaluated `Q_keep`;
2. ranking stability under alternative future Tape suffixes;
3. fixed-continuation prediction versus closed-loop realization.

If alternative horizons are studied, they must alter an actual future
intervention time or use a pre-registered leaf proxy. Merely changing the
duration before warm KEEP does not create a distinct Depth-1 policy when the
same active solver continues.

Required metrics for multi-future evaluation:

```text
Spearman rank correlation
Kendall rank correlation
Top-1 accuracy
simple regret
predicted gain vs held-future realized gain
winner stability across future suffixes
```

Same-Tape clairvoyant rankings and held-future rankings must be reported
separately.

### 6.3 Layer C: Search allocation

Question:

> At the same P30 MCTS roots and under the same Depth-2 objective, did MCTS
> fail to allocate its eight path evaluations effectively?

On a strictly stratified root subset, exhaust all admitted Depth-2 paths.
With four root actions and at most four second actions, the maximum is about
16 paths per root.

Compare:

```text
MCTS selected path/action
Uniform selected path/action
best sampled path
exact limited-horizon sequence oracle
```

Report both path regret and first-action regret. MCTS must not be compared
against a Depth-1 oracle and called a search-regret estimate, because the
objectives differ.

After exhaustive path outcomes are materialized, allocation policies should
be replayed offline from the frozen path table whenever possible.

### 6.4 Layer D: Closed-loop control

One-Shot and P30 currently differ in two ways:

```text
One-Shot first decision: step 0
P30 first decision:      step 30

One-Shot later search:   none
P30 later search:        repeated
```

Their Phase 7 comparison does not isolate repetition.

The required control factorial is:

| Policy | Root decision | Step-30 decision | Later P30 decisions |
| --- | --- | --- | --- |
| Context-Best Fixed | no | no | no |
| Root-Once Exact Depth-1 | yes | no | no |
| Step30-Once Exact Depth-1 | no | yes | no |
| Root+P30 Exact Depth-1 | yes | yes | yes |
| P30 Exact Depth-1 | no | yes | yes |

Contrasts:

```text
Root timing:
  Root-Once - Step30-Once

Repetition after root:
  Root+P30 - Root-Once

Repetition after step 30:
  P30 - Step30-Once
```

Report:

```text
terminal cost
completion
switch timing
switch count
recipe dwell time
action reversals
predicted local gain
realized terminal gain
RealizationGap
```

The churn hypothesis is not currently established by switch count:

```text
One-Shot mean switches:        0.833
P30 Depth-1 mean switches:     0.556
```

Potential mechanisms include late intervention, reversal timing,
fixed-continuation inconsistency, runtime disruption, and state-distribution
shift. They must be tested rather than grouped under the word `churn`.

## 7. Cost-Controlled Execution Plan

### 7.1 Stage 0: artifact-only diagnosis

No simulator execution.

Deliver:

```text
preliminary opportunity distribution
hindsight policy-portfolio bound
existing policy timing/switch accounting
root inventory and integrity report
```

Status: sufficient data already exists.

### 7.2 Stage 1: 12-episode pilot

Use a pre-registered 12-episode subset:

```text
each workload family: 2
each topology family: 2
no_failure Tape family: 6
non-baseline Tape families: 6
all five Tape families represented
```

The exact subset is frozen before any new outcome is generated:

```text
phase7-small_sparse-wide_open-tape-0-no_failure
phase7-small_sparse-asymmetric_placement-tape-1-combined_transport_recovery
phase7-medium_balanced-single_bottleneck-tape-0-no_failure
phase7-medium_balanced-central_hub-tape-1-processing_variation
phase7-deep_chain-dual_corridor-tape-0-no_failure
phase7-deep_chain-long_haul-tape-1-transport_obstacle
phase7-burst_priority-asymmetric_placement-tape-0-no_failure
phase7-burst_priority-wide_open-tape-1-processing_variation
phase7-staggered_flow-central_hub-tape-0-no_failure
phase7-staggered_flow-single_bottleneck-tape-1-processing_variation
phase7-transport_intensive-long_haul-tape-0-no_failure
phase7-transport_intensive-dual_corridor-tape-1-future_agv_recovery
```

Composition:

```text
no_failure Tape family:                 6
processing_variation:                   3
transport_obstacle:                     1
future_agv_recovery:                    1
combined_transport_recovery:            1
machine/AGV failure_class=no_failure:  10
machine/AGV failure_class=recovery:     2
```

Pilot work:

1. exact Depth-1 enumeration at Context-Best P30 roots;
2. the five-policy control factorial;
3. exhaustive Depth-2 enumeration at no more than 12 selected roots.

Hard pilot limits:

```text
wall-clock:             30 minutes
simulated physical steps: 250,000
new artifacts:          1 GB
workers:                at most 6
```

Crossing any limit stops the run and produces a partial report.

### 7.3 Stage 2: full mechanism analysis

Stage 2 requires explicit approval after the pilot report.

Default scope:

```text
Context-Best opportunity roots:       229
Depth-1 actions per root:                4
Expected action paths:                 916
Estimated worker runtime from Phase 7: < 1 hour
```

Depth-2 exhaustive analysis remains stratified and root-limited. It does not
automatically expand to all decision roots.

Global hard limits:

```text
projected wall-clock > 2 hours: require approval
projected storage > 10 GB:       require approval
```

No stateless full-matrix rerun is allowed.

## 8. Episode-Level Decision Gates

The minimum practically important episode-level gain is frozen at:

```text
MPIG = 3% reduction in paired closed-loop cost
```

`5%` is a required sensitivity threshold.

### Route A: no actionable dynamic headroom

Choose Route A if both are true:

1. episode-level oracle-policy gain fails to reach 3%; and
2. the upper 95% confidence bound excludes a 3% gain.

Action:

```text
stop dynamic MCTS/RL work
retain Context-Best + runtime continuity
```

### Route B: material headroom, search failure

Choose Route B only if:

1. an actually executed oracle policy exceeds MPIG;
2. its RealizationGap is small;
3. exhaustive same-objective regret shows MCTS/Uniform miss the oracle.

Action:

```text
consider offline value/ranking supervision
do not start RL first
```

Any model must be trained on new development episodes and tested once on a
new Phase 8.

### Route C: sparse headroom

Choose Route C if:

1. episode-level headroom reaches MPIG;
2. at least 70% of decision states have relative `Delta < 3%`; and
3. at least 70% of total positive opportunity is concentrated in at most 30%
   of states.

Action:

```text
hypothesize an opportunity trigger
pair it with One-Shot or Depth-1 selection
preserve warm runtime continuity
```

The trigger is not trained or authorized in Phase 7.5.

### Route D: control realization failure

Choose Route D if:

1. local oracle SearchRegret is near zero;
2. fixed-continuation opportunity is material; and
3. repeated oracle intervention underperforms once-only controls or has a
   positive RealizationGap.

Action:

```text
study intervention timing, commitment and switching cost
do not deepen the search tree
```

Routes C and D may both hold.

## 9. Required Integrity Gates

Every new counterfactual evaluation must prove:

```text
same root physical snapshot
same warm runtime snapshot
same Tape digest and offset
same candidate admission contract
root snapshot hash unchanged after every branch
deterministic action ordering
no wall-clock field in semantic hashes
atomic outcome commit
terminal/MAX_STEPS outcome coherence
```

Replay requirements:

1. pilot results under `PYTHONHASHSEED=11`;
2. a small reversed-order `PYTHONHASHSEED=29` replay before Stage 2;
3. byte-independent semantic equality, excluding wall-clock telemetry.

## 10. Required Outputs

```text
phase75_protocol.json
phase75_root_manifest.json
phase75_preliminary_diagnosis.json
phase75_opportunity_outcomes.json
phase75_opportunity_distribution.json
phase75_search_regret.json
phase75_realization_gap.json
phase75_control_factorial.json
phase75_cost_report.json
phase75_replay_report.json
PHASE7_5_MECHANISM_DIAGNOSIS_AUDIT.md
```

Required figures:

```text
Delta distribution with mass at zero
relative-Delta survival curve
opportunity concentration curve
predicted vs realized gain
MCTS/Uniform/exact path regret
timing x repetition control factorial
```

## 11. Current Preliminary Route

The artifact-only evidence does not authorize a final route, but it currently
points toward:

```text
Route C: plausible
Route D: plausible
Route B: unsupported for Depth-1
Route A: not yet established
```

Reason:

```text
Only 14.18% of existing exact Depth-1 states have Delta > 0.
Exact Depth-1 local SearchRegret is zero.
Repeated exact Depth-1 still loses to One-Shot and Context-Best.
The hindsight portfolio has a 4.333 mean gain, but median gain is zero.
```

The next authorized action is Stage 0 artifact analysis and preparation of a
12-episode pilot report. It is not a full Phase 7.5 rollout.
