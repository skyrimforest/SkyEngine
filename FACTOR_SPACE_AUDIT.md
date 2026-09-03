# Phase 5D Factor-Space Feasibility Audit

## 1. Verdict

```text
Greedy x Assigner x MAPF construction: PASS
Greedy x 3 Assigner x 2 MAPF on an eligible development state: PASS
Full FJSP x Assigner x MAPF factorial: NOT AVAILABLE
Active machine-failure factorial execution: FAIL CLOSED
Phase 6 optimization candidate pool changed: NO
Preregistered 12-state development pilot: PASS
Ready for formal causal claim: NO
```

The admissible first design is:

```text
FJSP fixed at Greedy
x
Assigner in {Nearest, Hungarian, Urgency}
x
MAPF in {Reservation A*, Liveness Guard}
```

This is a `3 x 2` analysis design, not a three-factor design.

## 2. Component Levels

| Factor | Level | Status |
| --- | --- | --- |
| FJSP | Greedy | Admitted fixed level |
| FJSP | Dynamic online CP-SAT | Gated; Safety/execution only |
| Assigner | Nearest | Admitted |
| Assigner | Hungarian | Admitted |
| Assigner | Urgency | Admitted |
| MAPF | Reservation A* | Admitted |
| MAPF | Liveness Guard | Admitted by replay |

`mapf.liveness_guard` is conservatively marked non-deterministic in catalog
metadata. With the frozen `random_rate=0.0` configuration, its two independent
terminal replays produced identical trajectories under both candidate orders.
The artifact records both facts instead of rewriting catalog metadata.

## 3. Cartesian Product

| Assigner | Reservation A* | Liveness Guard |
| --- | --- | --- |
| Nearest | Phase 6 frozen recipe | Phase 6 frozen recipe |
| Hungarian | Phase 6 frozen recipe | Analysis-only recipe |
| Urgency | Phase 6 frozen recipe | Analysis-only recipe |

The two added identities are:

```text
recipe.analysis.greedy_hungarian_liveness
recipe.analysis.greedy_urgency_liveness
```

They compose existing component implementations and are not inserted into
`ResearchCandidateAllowlist.phase3_default()` or the Phase 6 optimization
pool.

## 4. Executed Audits

The K=1 feasibility state passed first:

```text
source:
  Phase 6 / phase6-small-nf_baseline / Never / step 20
split:
  development_only
initialization:
  uniform cold
continuation:
  H*=50, then KEEP-to-terminal
Tape count:
  K=1 feasibility only
```

| Configuration | Makespan | Replay | Order | Root |
| --- | ---: | --- | --- | --- |
| Nearest + Reservation | 78 | PASS | PASS | unchanged |
| Nearest + Liveness | 84 | PASS | PASS | unchanged |
| Hungarian + Reservation | 78 | PASS | PASS | unchanged |
| Hungarian + Liveness | 84 | PASS | PASS | unchanged |
| Urgency + Reservation | 78 | PASS | PASS | unchanged |
| Urgency + Liveness | 84 | PASS | PASS | unchanged |

All six branches used the same physical root and Tape. Both forward and
reverse execution orders yielded identical terminal makespans and trajectory
hashes.

The subsequent development pilot audited 12 states before outcome execution:

```text
12 / 12 state-level factor spaces complete
72 / 72 cells passed
failed cells: 0
active dynamic-failure roots admitted: 0
```

The four failure-family states were sampled after recovery. Their roots had
no active dynamic domain and passed the same gates as no-failure roots.

## 5. Failure Boundary

The fixed Greedy FJSP capability does not support an active machine dynamic
failure. Candidate admission therefore rejects all six cells in such a state.
The auditor now records the rejection and does not execute an inadmissible
branch.

Post-recovery states may enter the development pilot after state-level
admission. Active machine-failure states require a second equal-status FJSP
optimization level before they can belong to the factorial outcome dataset.

## 6. Frozen Identity

```text
experiment fingerprint:
  54807cd3c8b41dde1136d2f22dab5db73d3420aecff1c4dfe26c4de14cd4e861

dataset semantic hash:
  594c4cd11612304d924790c5cf7aebf485eb50c9e07a116309a48b15803f6599

PYTHONHASHSEED:
  11 and 29 matched exactly
```

Source hashes for the factorial package, runner, transition engine, recipe
runtime, search-state contract, and snapshot contract are included in the
experiment fingerprint.

## 7. Scope

This audit proves factor-space feasibility only. It does not establish state
heterogeneity, interaction utility, State-Aware Oracle Advantage, few-Tape
recovery, prior predictability, or any Causal-UCT result.
