# Gate 1: FJSP-MAPF Coupling Value Protocol

## Status

`IMPLEMENTATION_BLOCKED`

This protocol is executable only after the transport execution semantics in
Gate 0 are corrected. Current SkyEngine assigns an AGV and sends it directly
from its current cell to `task.destination`; `task.source` is not visited.
Consequently, a machine-to-machine transfer estimate can change the FJSP
schedule, but the simulator does not yet execute the corresponding pickup leg.
Such a run is useful for engineering diagnostics, not valid evidence for the
coupling claim.

## Falsifiable question

Does executed or predicted routing cost change machine assignment, operation
order, or AGV assignment, and does that change improve terminal production
makespan?

## Required semantic preconditions

1. Every routing task executes `AGV -> source -> destination`.
2. `pickup_time` and `finish_time` are recorded separately.
3. Loaded travel delay uses `finish_time - pickup_time`.
4. Empty pickup travel uses `pickup_time - assign_time`.
5. Machine starvation is linked to the operation and transfer that caused it.
6. Unfinished episodes receive the preregistered cap.
7. Machine, sequence, and AGV decisions have stable audit identifiers.

Gate 1 must not be reported as passed while any item above is missing.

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

Existing `GreedyJobSolver.get_schedule_audit()` provides the first machine
assignment snapshot. Sequence and AGV audit fields are still pending.

## First executable matrix

- FJSP: one small instance for smoke, then at least three families.
- Topology: open, bottleneck, maze.
- AGVs: 4 and 8.
- Paired seeds: at least 10 per condition.
- Episode cap: 500 for the small smoke matrix; preregister larger caps for
  larger instances.
- Solver failures remain in the denominator.

## Primary outcomes

- terminal capped makespan;
- episode completion;
- changed machine-assignment fraction;
- changed operation-order fraction;
- changed AGV-assignment fraction;
- machine starvation on the realized critical path;
- MAPF wall-clock and failure type.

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
