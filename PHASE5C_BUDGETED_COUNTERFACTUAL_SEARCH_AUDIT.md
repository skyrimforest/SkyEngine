# Phase 5C Budgeted Counterfactual Tree Search Audit

## 1. Executive Verdict

Phase 5C is complete and frozen at Depth 2.

```text
Gate 1, retain budgeted MCTS:              GO
Advantage budgets against both baselines: B=4, 8, 16
H50 as a terminal-leaf replacement:       NO-GO
Gate 2, eligibility for Depth 3+:          ELIGIBLE, NOT EXECUTED
Gate 3, eligibility for Phase 6:           ELIGIBLE, NOT EXECUTED
```

The supported conclusion is deliberately narrow:

> On the frozen Depth-2 benchmark, UCT-MCTS with the development-frozen
> configuration reduces arithmetic mean regret and increases first-action
> recovery relative to both Random and Uniform allocation at B=4, 8, and 16.

It is not valid to claim that MCTS wins at every budget or metric:

- At B=2, Uniform has substantially lower mean and worst-case regret.
- At B=16, MCTS only marginally improves mean regret over Random.
- At B=32, Random has higher first-action recovery than MCTS.
- At B=64, Random reaches zero regret while MCTS retains mean regret 0.0125.
- Uniform has the lowest worst-case regret at B=2, 4, 16, and 32.
- The result is a frozen Depth-2 allocation benchmark, not arbitrary-depth,
  production, or end-to-end online evidence.

No Depth-3 search, Phase 6 closed loop, learned value, neural policy, RL,
learned trigger, asynchronous search, or production deployment was
implemented.

## 2. Frozen Scope

The following semantics were reused without modification:

```text
SearchNodeState
KEEP / SWITCH / INITIALIZE
TransitionEngine
SequentialAdmissionPolicy
ExogenousTape
terminal makespan
root immutability
candidate legality and canonical ordering
Depth-2 topology
H*=50 decision interval
```

One Depth-2 path means:

```text
Decision 1
→ execute H*=50
→ Decision 2
→ execute H*=50
→ terminal KEEP continuation
```

The allocation benchmark does not rerun an external solver. A method chooses
which complete frozen path to evaluate; deterministic outcome and work counts
come from the frozen Exact artifact. This isolates allocation quality from
external solver latency, operating-system scheduling, and physical-future
drift.

A separate live integration test proves that the common search interface can
materialize a tree through:

```text
TransitionEngine
+ SequentialAdmissionPolicy
+ ExactDepth2Search
```

The algorithm layer does not duplicate transition semantics.

## 3. Benchmark and Split

Frozen Exact benchmark:

```text
experiment/skycausal/results/phase4_exact_depth2_20260813
```

Identity:

| Item | Count |
|---|---:|
| Context groups | 7 |
| Context/Tape roots | 14 |
| Complete Depth-2 paths | 974 |
| Original Exact transition calls | 1663 |
| Original Exact simulated physical steps | 66067 |

The split is by context, so the two Tapes from one context cannot cross the
development/test boundary.

Development:

```text
context-000-normal
context-007-transport_congestion
context-013-active_machine_failure
```

This is 3 context groups and 6 roots.

Formal test:

```text
context-004-high_machine_utilization
context-010-active_agv_failure
context-016-post_failure_recovery
context-018-late_stage_workload
```

This is 4 context groups and 8 roots.

## 4. Implemented Search Contract

Phase 5C added:

```text
experiment/skycausal/budgeted_search/
├── budget.py
├── evaluation.py
├── exact_adapter.py
├── mcts.py
├── mcts_node.py
├── random_search.py
├── result.py
├── rollout_policy.py
├── search_interface.py
├── search_tree_artifact.py
├── transition_backend.py
└── uniform_search.py
```

All methods expose the same logical interface and accounting:

```python
SearchBudget(
    max_rollouts=...,
    max_transition_calls=...,
    max_simulated_steps=...,
    wall_clock_ms=...,
)
```

Formal results use deterministic rollout budgets. Wall-clock is telemetry
only.

Methods:

- Exact evaluates every legal canonical path and fails closed if the supplied
  budget is insufficient.
- Random shuffles canonical paths with a local `random.Random(seed)`.
- Uniform allocates paths round-robin across canonical first actions.
- MCTS implements Selection, Expansion, Evaluation, and Backup only.

The MCTS reward is:

```text
cost = makespan
reward = -cost
```

No progressive widening, transposition table, learned prior/value, or
asynchronous search is present.

Tie-aware oracle sets are used:

```text
optimal_path_ids
optimal_first_action_ids
```

A selected action or path is recovered if it belongs to the corresponding
optimal set; no single deterministic winner is treated as the only valid
answer.

Failed paths receive:

```text
failure_cap = maximum valid terminal cost + 1000
```

They remain visible to selection and backup.

## 5. Formal Protocol

Formal budgets:

```text
B = 2, 4, 8, 16, 32, 64, 128
```

Seeds:

```text
Random: 20 seeds
MCTS:   20 seeds
Uniform: deterministic seed normalized to 0
Exact:   deterministic seed normalized to 0
```

MCTS configuration was selected on the 6 development roots only. The rule was:

```text
minimize arithmetic mean regret
→ maximize first-action recovery
→ prefer smaller exploration constant
→ canonical policy name
```

Frozen configuration:

```text
exploration_constant = 4.0
root_selection_policy = mean_value
```

No formal-test result was used to choose this configuration.

## 6. Formal Terminal Results

Each Random/MCTS cell contains 8 roots x 20 seeds = 160 observations. Uniform
contains one deterministic observation per root.

### 6.1 Mean Regret

| B | Random | Uniform | MCTS | Lowest |
|---:|---:|---:|---:|---|
| 2 | 23.8250 | **15.8750** | 22.6000 | Uniform |
| 4 | 18.3875 | 15.8750 | **13.0500** | MCTS |
| 8 | 11.1938 | 15.8750 | **9.5000** | MCTS |
| 16 | 5.6000 | 13.3750 | **5.5750** | MCTS |
| 32 | 2.2188 | 7.6250 | **1.7250** | MCTS |
| 64 | **0.0000** | 7.6250 | 0.0125 | Random |
| 128 | **0.0000** | **0.0000** | **0.0000** | tie |

### 6.2 Median and Worst-Case Regret

| B | Random median/max | Uniform median/max | MCTS median/max |
|---:|---:|---:|---:|
| 2 | 28 / 84 | **15.5 / 32** | 28 / 82 |
| 4 | 23 / 58 | 15.5 / **32** | **7 / 52** |
| 8 | 5 / 35 | 15.5 / **32** | **0 / 32** |
| 16 | **0 / 32** | 15.5 / **25** | **0 / 33** |
| 32 | **0 / 27** | 2.5 / **25** | **0 / 32** |
| 64 | **0 / 0** | 2.5 / 25 | **0 / 1** |
| 128 | **0 / 0** | **0 / 0** | **0 / 0** |

MCTS is not the worst-case winner. Uniform is safer at several small and
medium budgets even when its arithmetic mean is worse.

All formal failure counts are zero.

### 6.3 First-Action Recovery

| B | Random | Uniform | MCTS |
|---:|---:|---:|---:|
| 2 | 0.5000 | 0.5000 | **0.6375** |
| 4 | 0.5438 | 0.5000 | **0.7188** |
| 8 | 0.6938 | 0.5000 | **0.7688** |
| 16 | 0.8250 | 0.7500 | **0.8688** |
| 32 | **0.9250** | 0.8750 | 0.9000 |
| 64 | **1.0000** | 0.8750 | 0.9875 |
| 128 | **1.0000** | **1.0000** | **1.0000** |

### 6.4 Full-Path Recovery

| B | Random | Uniform | MCTS |
|---:|---:|---:|---:|
| 2 | 0.1438 | **0.2500** | 0.1813 |
| 4 | 0.2563 | 0.2500 | **0.4063** |
| 8 | 0.4688 | 0.2500 | **0.5375** |
| 16 | 0.7000 | 0.2500 | **0.7313** |
| 32 | 0.8813 | 0.5000 | **0.8875** |
| 64 | **1.0000** | 0.5000 | 0.9875 |
| 128 | **1.0000** | **1.0000** | **1.0000** |

## 7. Paired Comparisons

Negative values favor MCTS.

### 7.1 MCTS Minus Random Regret

| B | Mean difference | Paired bootstrap 95% CI | Better/tie/worse |
|---:|---:|---:|---:|
| 2 | -1.2250 | [-4.8938, 2.4250] | 59 / 47 / 54 |
| 4 | **-5.3375** | **[-8.2063, -2.5563]** | 57 / 68 / 35 |
| 8 | -1.6938 | [-3.9625, 0.4250] | 45 / 76 / 39 |
| 16 | -0.0250 | [-2.0875, 2.0500] | 33 / 97 / 30 |
| 32 | -0.4938 | [-1.8000, 0.7625] | 16 / 132 / 12 |
| 64 | 0.0125 | [0.0000, 0.0313] | 0 / 158 / 2 |
| 128 | 0.0000 | [0.0000, 0.0000] | 0 / 160 / 0 |

Only B=4 has a paired regret interval that excludes zero in favor of MCTS.
The Gate also requires first-action recovery and is an engineering gate, not a
claim of statistical superiority at every retained budget.

### 7.2 MCTS Minus Uniform Regret

| B | Mean difference | Paired bootstrap 95% CI | Better/tie/worse |
|---:|---:|---:|---:|
| 2 | **6.7250** | **[3.9313, 9.5625]** | 24 / 63 / 73 |
| 4 | **-2.8250** | **[-4.9938, -0.5063]** | 54 / 69 / 37 |
| 8 | **-6.3750** | **[-8.0563, -4.7563]** | 71 / 69 / 20 |
| 16 | **-7.8000** | **[-9.5250, -6.0938]** | 81 / 59 / 20 |
| 32 | **-5.9000** | **[-7.6813, -4.0813]** | 76 / 68 / 16 |
| 64 | **-7.6125** | **[-9.1563, -6.1313]** | 80 / 78 / 2 |
| 128 | 0.0000 | [0.0000, 0.0000] | 0 / 160 / 0 |

This is the stronger result: MCTS is worse than Uniform at B=2, but better
from B=4 through B=64.

## 8. Gate 1

The frozen criterion is:

```text
at least two consecutive doubling budgets where MCTS has:

mean regret lower than Random and Uniform
AND
first-action recovery higher than Random and Uniform
```

Budgets satisfying all four inequalities:

```text
B=4, B=8, B=16
```

Therefore:

```text
Gate 1 = GO
```

The GO means "retain the current MCTS as a useful budget allocator on this
benchmark." It does not mean "MCTS is optimal."

## 9. Exact Convergence

When the rollout budget covers every path:

```text
Exact, Random, Uniform, and MCTS
→ exact_converged = true
→ regret = 0
→ first-action recovery = 1
→ path recovery = 1
```

The independent analyzer verified 336 applicable full-budget convergence
records across terminal and sensitivity runs. At B=128, every formal method
has zero regret.

## 10. H50 Ablation

H50 uses only the first and second transition and scores an unfinished leaf
with the existing frozen truncated score. Regret remains measured against the
terminal Exact objective.

| B | Terminal regret | H50 regret | Terminal FAR | H50 FAR | Step saving |
|---:|---:|---:|---:|---:|---:|
| 4 | 13.0500 | 14.7500 | 0.7188 | 0.6500 | 18.36% |
| 8 | 9.5000 | 12.0625 | 0.7688 | 0.7063 | 18.99% |
| 16 | 5.5750 | 19.5563 | 0.8688 | 0.5938 | 17.87% |

Across the ablation:

```text
simulated-step saving:       18.27%
mean-regret increase:         6.0813
first-action recovery change: -0.1354
```

Verdict:

```text
H50 terminal-leaf replacement = NO-GO
```

The compute saving does not compensate for the objective mismatch.

## 11. Switch-Penalty Sensitivity

Objective:

```text
J_lambda = terminal makespan + lambda * N_switch
lambda = 0, 1, 2, 5
```

Across 14 roots and the 3 nonzero penalties, 10 of 42 optimal path-set
comparisons differ from lambda=0.

| Lambda | Roots whose optimal set contains SWITCH | Roots where every optimal path switches |
|---:|---:|---:|
| 0 | 12 | 9 |
| 1 | 9 | 9 |
| 2 | 9 | 9 |
| 5 | 9 | 8 |

Penalty changes tie/path identity, but small penalties do not generally
eliminate switching.

## 12. Compute Accounting

Within the formal frozen path-evaluation accounting, full Exact evaluation of
the 8 formal roots averages:

```text
211.375 transition calls/root
9098.875 simulated physical steps/root
```

MCTS savings relative to that full evaluation:

| B | Mean transitions | Transition saving | Mean simulated steps | Step saving |
|---:|---:|---:|---:|---:|
| 4 | 10.5250 | 95.02% | 442.5375 | 95.14% |
| 8 | 21.0500 | 90.04% | 896.1625 | 90.15% |
| 16 | 41.0875 | 80.56% | 1715.8938 | 81.14% |

These are deterministic simulated-work savings, not external CP-SAT latency
or end-to-end online wall-clock savings.

## 13. SWITCH Case Study

Root:

```text
context-004-high_machine_utilization
tape=combined_early
```

The complete Exact tree is:

```text
trees/fef8abb5dd91933d04ed31a83aa34762f6db82091e5d33c9bbebfa30b9f95f40.json
```

Its deterministic selected winner is:

```text
INITIALIZE:recipe.greedy_hungarian_resastar
→ SWITCH:recipe.greedy_urgency_resastar
```

The case is tie-aware. MCTS seed 0 selects another oracle-optimal path:

```text
INITIALIZE:recipe.greedy_nearest_resastar
→ SWITCH:recipe.greedy_urgency_resastar
```

| Budget | Regret | Tree digest |
|---:|---:|---|
| 4 | 0 | `0692481b91b5dc12ece58dac2692849d787cded5681beb7212d341b994226df9` |
| 8 | 0 | `acefb4ed6f76fb2e8e48e8a105c71b317af919ce1d6b66654c152d57900a89bd` |
| 16 | 0 | `0640e819d45a8b0c6ea894b5a8996d59a2bd7ddff2f3df5f1ed1502db4a56e1a` |

At B=16, 6 of 16 visits are allocated to
`INITIALIZE:recipe.greedy_nearest_resastar`; the next most visited first
action receives 3. The complete Exact row and all three MCTS rows are linked
directly from `switch_case_study.json`.

## 14. Independent Integrity Analysis

`experiment/skycausal/analyze_phase5c_results.py` independently:

- verifies protocol fingerprint and every bound source hash;
- verifies all frozen Exact artifact SHA256 values;
- reconstructs terminal oracle costs and tie-aware optimal sets;
- recomputes all regrets and recovery labels;
- checks every rollout budget;
- recomputes transition, simulated-step, and solver-call accounting;
- round-trips every tree and verifies its digest and filename;
- checks that every selected path was actually evaluated;
- reproduces development selection and Gate 1;
- computes paired bootstrap confidence intervals;
- independently evaluates H50 and switch sensitivity;
- rejects any Depth-3 or Phase 6 execution.

Verified:

```text
3904 records
3725 unique referenced tree artifacts
3725 valid tree round trips
0 negative regrets
0 budget violations
0 accounting mismatches
0 selected failure paths
```

## 15. Cross-Process Determinism

The complete experiment and independent analyzer were run under:

```text
PYTHONHASHSEED=0
PYTHONHASHSEED=11
PYTHONHASHSEED=29
```

All three produced:

```text
experiment fingerprint:
cf1e5722867289c8fa63798f0e61d4b8ceb96e73162c87d3f7cdb51903928b04

records semantic hash:
eee678c92248aa4af3d25a6a61fc4c12187e135932ba27789ba4203b427a425a

semantic report hash:
691fcd7692279ecded8abaa0b38ef6050ab0afb6245872716ba84955b4754abf

tree count:
3725

tree byte aggregate hash:
4f246498f44036b6b05f4c6b876286ab6ea3d89ca16a66adbf07fc938d049261
```

The tree filename sets and every tree JSON byte sequence are identical across
the three runs. Runtime telemetry is excluded from semantic identity.

## 16. Regression Evidence

Final Host evidence:

```text
Phase 5C focused:
13 passed

SkyCausal full suite:
488 passed, 3 skipped in 114.33s

Live dynamic FJSP against frozen CP-SAT image:
3 passed in 7.91s

Execution kernel and config:
30 passed in 5.99s

Host Phase 0 online smoke:
8/8 PASS
termination_reason=job_done
final_step=77
```

The three full-suite skips are the live dynamic FJSP tests when the service
URL is absent; those same three tests passed separately against:

```text
skyengine-fjsp-best@sha256:
56e8c4c529bc33e110e27b5d84b4b03246375355223dac2863a7ff12433e75c4
```

Final container evidence, without a Host source mount:

```text
snapshot + Phase 5C focused:
16 passed in 2.73s

Phase 0 online smoke:
8/8 PASS
termination_reason=job_done
final_step=77
```

Final image:

```text
skyengine-online:phase5c-research
sha256:50233a3e925cddd835f42854c6c562e972efbcdd05c6216777866aaf603efc54
linux/arm64
```

Host and image SHA256 values match for the formal runner, independent
analyzer, and focused test file.

## 17. Final Artifacts

Canonical directory:

```text
experiment/skycausal/results/phase5c_budgeted_search_20260814
```

| Artifact | SHA256 |
|---|---|
| `phase5c_protocol.json` | `f23836665e82f1d1b7d672df6aa34c4f34ff4d220054c1f46262eddeef49a3fa` |
| `phase5c_report.json` | `581169bde38376db5179f8a5d3d2f24741b416c679a7bdae31ab666d1f7fd4f9` |
| `budgeted_search_records.json` | `b38592b94a3975279ada3083bf929b7453ceb8c02bbcc5dbabec93ba3dc97418` |
| `switch_case_study.json` | `b7237f2fbf56ed3138ce43c20029b644ea8b09c6b9468be3b1c4677224afccdf` |
| `phase5c_analysis.json` | `18544681a6ed1cd9604dda84056f4bcc897cce7a0f84c5766ff71a577e6d72aa` |
| `budget_to_regret.png` | `91209f462f0b80db9b02025b09de72e92dfaae39c5daec9f721c1922869a0b5a` |
| `budget_to_first_action_recovery.png` | `b2171c5ca56cda91a602a36aea8e0976c76c182e368b1874ff6e4d877b9a7a00` |
| `simulated_steps_to_regret.png` | `93f4155d8888f42b452f887e54095208d2cad4f65c503280c001c69c6ea05003` |

The hash values above are checked again after this document is written in the
final audit pass.

## 18. Answers to the 20 Required Questions

1. **How many Exact roots and paths?**  
   14 roots and 974 complete paths overall; 6 development roots and 8 formal
   test roots.

2. **What budgets were used?**  
   B=2, 4, 8, 16, 32, 64, 128. Random and MCTS use 20 seeds; Uniform and Exact
   are deterministic.

3. **How was the exploration constant frozen?**  
   A development-only sweep over c={0.25, 0.5, 1, 2, 4} and
   `{visit_count, mean_value}` selected c=4 and `mean_value`.

4. **Who has the lowest mean regret?**  
   Uniform at B=2; MCTS at B=4, 8, 16, and 32; Random at B=64; all tie at
   B=128.

5. **Who has the lowest median regret?**  
   Uniform at B=2; MCTS at B=4 and 8; Random and MCTS tie at zero from B=16
   through B=64; all tie at B=128.

6. **Who has the lowest worst-case regret?**  
   Uniform at B=2 and 4; Uniform/MCTS tie at B=8; Uniform at B=16 and 32;
   Random at B=64; all tie at B=128.

7. **How is first-action recovery?**  
   MCTS is highest at B=2, 4, 8, and 16; Random is highest at B=32 and 64;
   all reach 1 at B=128.

8. **How is full-path recovery?**  
   MCTS is highest at B=4, 8, 16, and 32. Uniform is highest at B=2. Random
   reaches 1 at B=64 before MCTS. All reach 1 at B=128.

9. **Does MCTS truly beat Random?**  
   Locally, not universally. It meets the frozen mean-regret and
   first-action-recovery criterion at B=4, 8, and 16. Only the B=4 paired
   regret interval excludes zero. Random wins at B=64.

10. **Does MCTS truly beat Uniform?**  
    Yes from B=4 through B=64 on paired mean regret, with intervals excluding
    zero, but it is materially worse at B=2.

11. **Where does the joint advantage occur?**  
    The predeclared Gate range is B=4, 8, and 16.

12. **Is MCTS worse at very small budget?**  
    Yes. At B=2, MCTS mean regret is 22.6 versus Uniform 15.875, and its
    worst-case regret is 82 versus Uniform 32.

13. **Does MCTS converge to Exact?**  
    Yes. With a budget covering every path, MCTS has zero regret and complete
    action/path recovery; B=128 covers all formal roots.

14. **What is the Terminal versus H50 trade-off?**  
    H50 saves 18.27% simulated steps but increases mean regret by 6.0813 and
    lowers first-action recovery by 0.1354. H50 replacement is NO-GO.

15. **Does switch penalty alter the optimum?**  
    Yes. Ten of 42 nonzero-penalty root comparisons change the optimal path
    set.

16. **How much real compute is saved?**  
    Deterministic simulated work at B=4/8/16 is reduced by approximately
    95.1%/90.2%/81.1% relative to full frozen path evaluation. This is not a
    claim about external solver latency.

17. **What does the SWITCH case study show?**  
    It links the complete Exact tree and MCTS B=4/8/16 trees. MCTS recovers an
    oracle-optimal SWITCH path with zero regret at all three budgets and
    concentrates 6 of 16 visits on the selected first action at B=16.

18. **What risks remain?**  
    Small formal sample, Depth-2-only evidence, development selection on six
    roots, no external solver latency in the allocation benchmark, MCTS
    worst-case weaknesses, no paired Random superiority at B=8/16, and no
    end-to-end trigger/search/execution evidence.

19. **May the project enter Depth 3?**  
    Gate 2 eligibility is satisfied, but Depth 3 was not executed. Any next
    study requires separate approval and should begin with a small Exact
    Depth-3 subset.

20. **May the project enter Phase 6 End-to-End?**  
    Phase 5C is now frozen, so Gate 3 is eligible for a separately approved
    Phase 6. It is not authorized or executed by this audit.

## 19. Definition of Done

```text
[x] unified BudgetedSearch interface
[x] deterministic SearchBudget
[x] Exact adapter
[x] Random Search
[x] Uniform Search
[x] MCTS / UCT
[x] shared TransitionEngine only
[x] shared admission semantics
[x] terminal leaf evaluation
[x] explicit reward convention
[x] rollout budget enforcement
[x] multi-budget sweep
[x] multi-seed evaluation
[x] regret to Exact
[x] first-action recovery
[x] optimal tie handling
[x] path recovery
[x] simulated-step accounting
[x] transition accounting
[x] search-tree artifacts
[x] root immutability
[x] candidate-order invariance
[x] process/hash-seed replay
[x] Exact convergence test
[x] MCTS vs Random
[x] MCTS vs Uniform
[x] terminal vs H50 ablation
[x] switch-penalty sensitivity
[x] full Host/Docker regression
```

## 20. Stop Boundary

Phase 5C stops here.

```text
Depth 3:             not executed
Phase 6:             not executed
learned value:       not implemented
neural MCTS:         not implemented
RL:                  not implemented
learned trigger:     not implemented
async search:        not implemented
production rollout:  not implemented
```
