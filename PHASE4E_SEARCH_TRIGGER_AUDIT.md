# Phase 4E Online Search Opportunity Trigger Audit

审计日期：2026-08-13

基线：

```text
branch: trae/skycausal-research
HEAD: 7ee6c46ccfa5985c21e26e4f8b7cfabafe23d32b
workspace: Phase 2 through 4E research changes are uncommitted
implemented scope: Online State Diagnostics and Search Opportunity Trigger
search evaluator: terminal sequential Depth-1
MCTS / UCT added in Phase 4E: no
```

## 1. Gate Verdict

| Gate | Verdict | Evidence |
|---|---|---|
| Read-only online monitoring | PASS | root immutable in all 24 formal runs |
| Deterministic feature/trigger artifacts | PASS | two process/hash-seed/order replays matched |
| Safety and optimization trigger separation | PASS | active-machine-failure diagnostic plus non-failure optimization case |
| Oracle-labelled trigger dataset | PASS | 81 records, 23 positive and 58 negative at `delta=2` |
| Four paired policies | PASS | 4 held-out context/Tape pairs, 16 episodes |
| Compute versus makespan accounting | PASS | monitoring, labeling, search and execution costs separated |
| State-aware search saving | PASS on frozen benchmark | 42 to 23 calls, zero episode regret |
| General trigger discrimination | WEAK | held-out Spearman `0.211`; offline recall `0.588` |
| Superiority over periodic search | NOT ESTABLISHED | same calls, rollouts and makespan in this benchmark |

Phase 4E answers the frozen question positively on the tested online
trajectories: the system did not search continuously, retained all observed
makespan gain, and triggered in a genuine non-failure state. The interpretable
feature score is not yet a strong general oracle-gain predictor.

## 2. Scope

Implemented:

```text
OnlineStateMonitor and sliding MonitoringWindow
deterministic StateFeatureVector
executed node and directed-edge heatmaps
production, transport, traffic, solver and progress features
SafetyTrigger
rule-based SearchOpportunityDetector
cooldown and hysteresis
terminal Depth-1 opportunity oracle
SearchTriggerDataset
Never / Periodic / Always / State-Triggered runners
cost, classification, regret and Pareto analysis
non-failure congestion case study
```

Explicitly not implemented:

```text
MCTS / UCT / deeper search
RL or learned trigger/value policy
PPO / GRPO
neural anomaly detection
LLM planning
asynchronous background search
```

Existing Phase 4A through 4D KEEP, SWITCH, `SearchNodeState`,
`TransitionEngine`, `H*=50` and Exact Depth-2 conclusions were not changed.

## 3. Monitoring and Features

The monitor reads the live environment and active runtime without calling a
solver or advancing physical time. It preserves Python and NumPy process RNG.
The retained history is bounded to the current and previous windows.

Formal protocol:

```text
window W: 10 physical steps
decision interval: 10 steps
current versus previous windows: adjacent, sharing only the boundary sample
```

Production features:

```text
machine utilization mean/std
idle, starvation and blocked ratios
queue mean/max/CV
remaining operations and work
critical machine load
completed operations/jobs per step
```

Transport features:

```text
AGV utilization, idle and wait ratios
active and pending transfers
backlog growth
mean/p95 transfer latency
mean travel distance
recent transfer completion rate
```

Traffic features:

```text
maximum directed-edge share
edge HHI
path and normalized path entropy
edge peak/p95 load
hot-edge count
AGV local density
repeated wait streak
bottleneck occupancy
blocking/conflict counters
```

Solver features:

```text
reservation replans and rebuilds
fallback count/rate
NO_PATH count
plan revisions
planning failures
explicit availability mask
```

Raw decision latency remains cost telemetry. It is intentionally unavailable
and zero in the deterministic semantic feature vector because wall-clock
`perf_counter` values changed across otherwise identical processes. Monitor
and search runtime remain fully reported outside feature identity.

Progress features:

```text
operations/jobs/transfers completed per step
previous-window rates
operation/job/transport progress drop
```

## 4. Executed Traffic Heatmap

The heatmap uses actual AGV positions, not solver-planned paths.

For each AGV and adjacent observations:

```text
node count:
position occupied at an executed observation

directed edge count:
(position at t-1) -> (position at t)
```

Self-waits are represented by occupancy/wait features rather than fabricated
route edges. Edge keys preserve direction, for example:

```text
14,10->14,11
```

Artifacts:

```text
node_heatmap_nonfailure_before.json
edge_heatmap_nonfailure_before.json
edge_heatmap_nonfailure_after.json
```

Executed edge sets changed after the selected switch, but the trace is at a
later physical state. A solver-specific route preference is therefore not
identified; that claim requires a paired same-state route-trace experiment.

## 5. Trigger Semantics

Safety and optimization are independent:

```text
SafetyTrigger:
invalid KEEP, invalid runtime, unsupported active failure, hard safety event

SearchOpportunityDetector:
weighted congestion, transport delay, route concentration,
production imbalance, progress drop and solver instability
```

Safety is evaluated first and may bypass cooldown. Optimization uses a
transparent weighted score, a 20-step cooldown and a lower release threshold
for hysteresis. Route concentration is multiplied by an execution-impact
signal, so concentration alone does not trigger.

Triggered-reason frequency over the four held-out online episodes:

| Reason | Triggered decisions containing reason |
|---|---:|
| production imbalance | 23 |
| solver instability | 22 |
| transport delay | 22 |
| progress drop | 13 |
| congestion | 5 |

## 6. Formal Protocol and Provenance

```text
contexts: 4 frozen snapshots
Tapes per context: no_failure, single_agv_early
dataset trajectories: 8
held-out policy episodes: 16
candidate pool: 8 deterministic Phase 3 local recipes
oracle: terminal sequential Depth-1 KEEP versus admitted cold SWITCH
terminal limit: 180 steps
meaningful gain delta: 2
periodic interval: 20 steps
cooldown: 20 steps
threshold grid: 0.3, 0.4, 0.5, 0.6, 0.7, 0.8
```

Optimization fingerprint:

```text
0fd293d88cbd79b6ff5abffd058f02fad4a5acd80d7c3f80b71d95bf95788e5e
```

Dataset hash:

```text
24a3bb806fedb6d9e0394aafc46fde111fc0b558d8ccac79a8ad8cf1f0526417
```

External wall-clock CP-SAT was excluded fail-closed from optimization labels.
In exploratory runs it changed a step-40 winner after long same-process
request sequences. It is retained only in the isolated SafetyTrigger
diagnostic with frozen image provenance.

## 7. Threshold and Oracle Relationship

The selected threshold is:

```text
opportunity threshold: 0.4
release threshold: 0.24
```

No calibration threshold reached the target recall `0.8`. The documented
fallback selected the smallest missed continuous gain, then fewer calls.

Calibration:

```text
records: 33
positive: 6
recall: 0.500
precision: 0.176
avoided-search ratio: 0.485
retained positive oracle gain: 0.725
missed oracle gain: 25
```

Held-out fixed-trajectory labels:

```text
records: 48
positive: 17
recall: 0.588
precision: 0.417
avoided-search ratio: 0.500
retained positive oracle gain: 0.450
missed oracle gain: 122
Spearman(score, oracle gain): 0.211
```

The relationship is positive but weak. This result does not support a claim
that the current hand-written score accurately ranks opportunity magnitude.

Online State-Triggered trajectories differ after each selected switch. On
those actual trajectories:

```text
labelled decisions: 42
meaningful positive decisions: 4
triggered decisions: 23
recall: 1.000
precision: 0.174
avoided-search ratio: 0.452
missed oracle gain: 0
```

The online zero-miss result and the weaker open-loop held-out classification
result answer different questions and must not be conflated.

## 8. Four-Policy Results

Aggregate over the four held-out context/Tape pairs:

| Method | Mean makespan | Search calls | Rollouts | Search runtime | Regret to Always |
|---|---:|---:|---:|---:|---:|
| Never | 139.0 | 0 | 0 | 0.0 s | 12.5 |
| Periodic | 126.5 | 23 | 184 | 186.10 s | 0.0 |
| Always | 126.5 | 42 | 336 | 357.16 s | 0.0 |
| State-Triggered | 126.5 | 23 | 184 | 182.76 s | 0.0 |

Paired makespans:

| Context / Tape | Never | Periodic | Always | Triggered |
|---|---:|---:|---:|---:|
| transport congestion / no failure | 137 | 130 | 130 | 130 |
| transport congestion / early AGV failure | 141 | 115 | 115 | 115 |
| post-failure recovery / no failure | 137 | 130 | 130 | 130 |
| post-failure recovery / early AGV failure | 141 | 131 | 131 | 131 |

State-Triggered saved:

```text
19 of 42 search calls
45.2% mean paired avoided-search ratio
152 of 336 rollouts
12.5 makespan points versus Never on average
0 makespan points versus Always on every pair
```

Periodic and State-Triggered made the same number of calls and obtained the
same outcomes in this benchmark. Their runtime difference is wall-clock noise,
not evidence that one search invocation is intrinsically cheaper.

The measured method frontier contains Never and State-Triggered. Scientifically,
Periodic should be treated as tied with State-Triggered on calls, rollouts and
makespan.

## 9. Monitoring Cost

For State-Triggered across four episodes:

```text
monitor observation: 141.89 ms
feature extraction: 14.02 ms
trigger evaluation: 0.55 ms
combined monitoring/trigger: 156.46 ms
counterfactual search: 182,760.26 ms
```

Monitoring plus trigger cost was approximately `0.086%` of search runtime,
or `39.1 ms` per episode. The required relation
`Monitoring Cost << Counterfactual Search Cost` holds.

## 10. Non-Failure Case Study

Selected case:

```text
context: context-007-transport_congestion
Tape: no_failure
trigger step: 27
machine failure: none
AGV failure: none
active: recipe.greedy_hungarian_resastar
action: SWITCH recipe.greedy_urgency_resastar
KEEP terminal outcome: 137
best SWITCH outcome: 130
oracle gain: 7
actual terminal makespan: 130
```

Trigger:

```text
score: 0.513
production imbalance signal: 1.0
solver instability signal: 1.0
transport delay signal: 1.0
fallback rate: 1.0
replan rate: 0.4
p95 transfer latency: 23
machine starvation ratio: 0.727
machine queue CV: 3.162
```

At the next decision window, fallback and replan rates fell to zero and
operations completed at `0.2/step`. Pending transfers rose and transport
progress temporarily dropped, so the case does not support a claim that every
local transport metric immediately improves. It does show a non-failure
optimization trigger selecting a beneficial switch.

## 11. Safety Diagnostic

```text
context: context-013-active_machine_failure
initial active recipe: greedy_nearest_resastar
trigger step: 4
kind: SAFETY
reasons:
  active_machine_failure_not_supported
  hard_safety_event
  keep_not_admitted
selected action: SWITCH online_nearest_resastar
search calls: 1
switches: 1
terminal status: TERMINAL
terminal makespan: 137
root unchanged: true
```

Frozen service image:

```text
skyengine-fjsp-best:two-stage-freeze-v0
sha256:56e8c4c529bc33e110e27b5d84b4b03246375355223dac2863a7ff12433e75c4
```

## 12. Determinism and Failure Boundaries

Validated:

```text
dataset JSON round-trip: hash unchanged, 81 records
all 8 dataset and 16 policy artifacts: one experiment fingerprint
all formal roots unchanged
PYTHONHASHSEED=11 with reversed candidates:
  pair semantic hash aa97bf4c... MATCH
PYTHONHASHSEED=29 with forward candidates:
  pair semantic hash aa97bf4c... MATCH
cached strict resume: 24/24 pair artifacts accepted
```

Two nondeterministic boundaries were found and fixed before final evidence:

1. Dataset identity originally included wall-clock search runtime. Runtime is
   still reported, but only labels and deterministic work counts enter the
   semantic dataset hash.
2. Decision latency originally entered the semantic feature vector. Raw
   latency remains telemetry, but is explicitly unavailable in deterministic
   features and excluded from monitor identity.

No safety or admission check was relaxed.

## 13. Regression Evidence

Host:

```text
Phase 4E focused: 19 passed
SkyCausal full suite: 462 passed, 3 skipped in 73.01 s
live dynamic FJSP skipped above, run separately: 3 passed
execution kernel/config: 30 passed
PYTHONHASHSEED=11 focused: 7 passed
PYTHONHASHSEED=29 focused: 7 passed
Phase 0 online smoke: 8/8 PASS, final_step=77
```

Container, without host source mounts:

```text
snapshot plus Phase 4E focused: 22 passed
Phase 0 online smoke: 8/8 PASS, final_step=77
```

Final online image:

```text
tag: skyengine-online:phase4e-research
manifest/id: sha256:78ce6b3dbfb1ef9003d6b367f68d30fdafb2db4090a07340808235b58f103f67
architecture: linux/arm64
```

## 14. Remaining Risks

1. Only four held-out context/Tape pairs were used for policy comparison.
2. Opportunity score versus gain correlation is weak and open-loop recall is
   below the desired target.
3. State-Triggered did not outperform a simple periodic schedule in calls or
   makespan on this benchmark.
4. Online precision is low; more than four-fifths of invoked searches had no
   gain above `delta=2`.
5. Raw wall-clock solver latency cannot be part of deterministic state identity.
6. External CP-SAT optimization labels remain excluded until service-order and
   load invariance are demonstrated.
7. The before/after case trace cannot establish solver-specific route
   preference without same-state paired route execution.

## 15. Definition of Done

```text
[x] OnlineStateMonitor and MonitoringWindow
[x] deterministic StateFeatureVector
[x] all five feature families
[x] executed node and directed-edge heatmaps
[x] route concentration and congestion metrics
[x] SafetyTrigger and SearchOpportunityDetector
[x] cooldown and hysteresis
[x] oracle-labelled SearchTriggerDataset
[x] non-failure trigger samples
[x] four paired policies
[x] cost, recall, precision, ASR and regret accounting
[x] compute-versus-makespan Pareto analysis
[x] non-failure congestion case study
[x] deterministic process/order/hash-seed replay
[x] root immutability
[x] Phase 0 through 4D regressions
```

## 16. MCTS Readiness

Engineering prerequisites for an isolated offline budget-allocation study are
present: deterministic state, Tape, runtime continuation, exact oracles,
read-only diagnostics, an explicit budget interface and measured invocation
cost.

The scientific trigger is not strong enough to justify a broad claim that
state-aware rules dominate periodic scheduling, and it is not production-ready.
The next-stage verdict is therefore:

```text
CONDITIONAL GO:
offline Budgeted Counterfactual Search experiments may begin in a separate
phase, with this trigger and protocol frozen as baselines.

NO-GO:
production MCTS, learned policy, asynchronous search, or a claim of trigger
generalization.
```

Phase 4E stops here. No MCTS implementation was added.
