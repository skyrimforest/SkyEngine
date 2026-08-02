# Gate 1: FJSP-MAPF Coupling Value Protocol

## Status

`B0_B1_SUPPORTED__B3_PENDING`

Gate 0 transport execution is now explicit: every fixed-schedule task uses a
declared source, executes empty pickup followed by loaded delivery, and records
both phases. B0 versus B1 supports the value of static transport-aware machine
selection. Gate 1 as a route-feedback claim has not passed because B3 repair,
critical-path attribution, and independent FJSP benchmark families remain
unimplemented.

## Falsifiable question

Does executed or predicted routing cost change machine assignment, operation
order, or AGV assignment, and does that change improve terminal production
makespan?

## Required semantic preconditions

1. [done] Every routing task executes `AGV -> source -> destination`.
2. [done] `pickup_time` and `finish_time` are recorded separately.
3. [done] Loaded travel delay uses `finish_time - pickup_time`.
4. [done] Empty pickup travel uses `pickup_time - assign_time`.
5. [pending] Machine starvation is linked to the operation and transfer that
   caused it.
6. [done] Unfinished episodes receive the preregistered cap.
7. [done] Machine, sequence, and AGV decisions have stable audit identifiers.

First-operation material sources are fixed depots sampled from the same largest
free connected component as AGVs and machines. Gate 1 must not be reported as
passed while item 5 or B3 remains missing.

## Minimal method matrix

| ID | Production decision | Route execution | Repair |
|---|---|---|---|
| B0 | zero transfer cost | reliable MAPF | none |
| B1 | static BFS transfer cost | reliable MAPF | none |
| B2 | static conflict-aware transfer cost | reliable MAPF | none |
| B3 | executed route feedback | reliable MAPF | unstarted operations only |
| O1 | high-budget route oracle | reliable MAPF | unstarted operations only |

The initial reliable MAPF set is:

- LG-LaCAM;
- EECBS with Space-Time A* low-level search (`SIPP=0`);
- MAPF-LNS2 with `EECBS` initialization, `PP` repair, and `SIPP=0`.

PBS and CBSH2-RTC remain negative controls until their no-solution states are
understood. They must not be silently replaced by EECBS in a pure-baseline
result.

## Decision audit schema

Every episode stores:

```json
{
  "schedule_version": 0,
  "decision_time": 0,
  "reason": "initial|route_feedback|oracle",
  "machine_assignments": {"job:op": 0},
  "operation_order": {"machine": ["job:op"]},
  "agv_assignments": {"task_id": 0},
  "predicted_transfer_cost": {},
  "observed_transfer_cost": {},
  "changed_machine_count": 0,
  "changed_sequence_pair_count": 0,
  "changed_agv_count": 0
}
```

`GreedyJobSolver.get_schedule_audit()` now stores machine assignments and
per-machine operation order. Each completed `RoutingTask` stores its AGV ID,
assignment origin, declared source, actual pickup location, pickup time, and
delivery time.

## First executable matrix

- FJSP scale 1: J10P5M6 on 10 maze and 8 random-obstacle maps.
- FJSP scale 2: J20P10M10 on 3 maze maps.
- AGVs: 4.
- Paired system seeds: 40, 41, 42.
- Episode cap: 1,000 for J10 and 3,000 for J20.
- Route solver: LG-LaCAM, 200 ms nominal query budget.
- Solver failures remain in the denominator.

The J10 formal matrix contains 54 paired units. Three episodes from an initial
four-service concurrent run ended in host-level HTTP connect timeouts. They
were rerun sequentially under the identical map, seed, solver, cap, and
transport condition. Original and replacement records are retained in
`correction_manifest.json`.

## Primary outcomes

- terminal capped makespan;
- episode completion;
- changed machine-assignment fraction;
- changed operation-order fraction;
- changed AGV-assignment fraction;
- machine starvation on the realized critical path;
- MAPF wall-clock and failure type.

## Current B0 versus B1 result

| Matrix | Pairs | Completion B0/B1 | B1 relative improvement | 95% CI | Wins |
|---|---:|---:|---:|---:|---:|
| J10, maze + random | 54 | 100% / 100% | 29.17% | [27.27%, 31.39%] | 54/54 |
| J20, maze scale check | 9 | 100% / 100% | 32.22% | [29.80%, 34.58%] | 9/9 |
| Combined multiscale | 63 | 100% / 100% | 29.61% | [27.89%, 31.51%] | 63/63 |

Across the combined matrix:

- 72.84% of operation machine assignments change;
- operation order changes in every paired case;
- 65.67% of AGV task assignments change;
- mean inter-machine tasks fall from 62.14 to 27.25;
- no invalid source pickup or timestamp-order violation is observed.

This is evidence for static coupling value only. The larger input is a scale
check from the same generator, not an independent FJSP benchmark family.

## Gate decision

Gate 1 passes only if:

1. B3 improves over the strongest fixed-schedule baseline;
2. paired bootstrap 95% CI for makespan improvement excludes zero;
3. median improvement is at least 5%, or completion improves significantly at
   comparable makespan;
4. at least 10% of paired cases change a production decision;
5. the direction is consistent across at least two FJSP families and two
   topology classes;
6. the mechanism is attributable to reduced starvation or critical-path
   transport delay.

If these conditions fail, the project narrows to budgeted MAPF querying and
factory routing rather than claiming joint FJSP-MAPF scheduling.

Current decision: conditions 2-4 have preliminary support for B1, and two
topology classes agree. Conditions 1, 5, and 6 remain open for B3, independent
benchmark families, and critical-path attribution. Therefore Gate 1 is
`NOT_PASSED`.
