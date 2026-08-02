# R1A Routing Liveness Evidence

Implementation commit:
`b4ed45d10efb1512af2e3124fe809e60a7897b1c`

All four manifests report `dirty=false`. Each case uses Brandimarte `mk01`,
the frozen maze topology, high-severity R1 branches, and four AGVs.

Terminology note: new work uses `Recovery Level L0-L4`. The immutable R1/R1A
artifacts retain the legacy labels `U0-U3`, where `Ux` is equivalent to `Lx`.

| Solver | Seed | Clean done | Makespan | Clean fallback | Branches done | Errors |
|---|---:|---|---:|---:|---:|---:|
| fixed local A* | 0 | yes | 1102 | none | 10/12 | 0 |
| liveness_guard | 0 | yes | 752 | 12 guard activations | 12/12 | 0 |
| reservation_astar | 1 | yes | 578 | 2 PIBT activations | 12/12 | 0 |
| reservation_astar | 2 | yes | 480 | 1 PIBT activation | 12/12 | 0 |
| reservation_astar | 4 | yes | 573 | 2 PIBT activations | 12/12 | 0 |

The local-A* guard used 383 coordinated fallback steps in its clean run.
The two incomplete plain-local-A* branches were AGV-breakdown U2/U3; both
stopped at 90% job completion, meaning 9 of 10 jobs finished before the
episode limit. This is an execution-completion result, not FJSP accuracy.
Across the reservation disturbance branches, seeds 1/2/4 used 16/12/29 PIBT
activations respectively and all reached terminal completion.

Separate step-level clean-run audits verified:

- 55/55 routing tasks completed;
- 55/55 satisfy `assign_time <= pickup_time <= finish_time`;
- 55/55 satisfy `pickup_at == source`;
- zero vertex conflicts;
- zero edge swaps.

The manifests contain input/output SHA256 records. The evidence removes the
three previously observed reservation solver errors but does not change the
negative R1 U2/U3 policy result.
