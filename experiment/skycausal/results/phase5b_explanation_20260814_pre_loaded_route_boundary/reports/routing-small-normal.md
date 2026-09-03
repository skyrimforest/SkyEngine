# Counterfactual Explanation: routing

## Decision Context

- Context: `routing-small-normal`
- Snapshot: `f448f065f96f9f2176532cafe83e43b000b298dc9a11657ae189675c9eaee91e`
- Tape: `71a71fa2b1a2e663852f8064ffac7866aafd1970a537684ef39e240253096a1e`
- Explanation ID: `54be60003269a5549d37a978493f584c5062559d23f8370e8c3e0cb8225ea44e`

## Actual Action

```json
{
  "action_type": "routing_policy",
  "agent_id": 0,
  "policy": "active_recipe",
  "task_id": 0
}
```

## Counterfactual Outcomes

- Actual terminal outcome: `89.0`
- Best alternative: `route:agv-0:task-0:shortest:3a5add3c7dd1`
- Actual advantage: `34.0`
- Decision regret: `0.0`

| Alternative | Terminal outcome |
|---|---:|
| `route:agv-0:task-0:alternative-2:03683a5a3545` | 125.0 |
| `route:agv-0:task-0:alternative-3:9cc2b734585a` | 124.0 |
| `route:agv-0:task-0:shortest:3a5add3c7dd1` | 123.0 |

## First Divergence

- Relative step: `5`

## Mechanism Trace

| Metric | Actual | Counterfactual | Delta | Peak step | First change |
|---|---:|---:|---:|---:|---:|
| `transport.p95_transfer_latency` | 0 | 47 | 47 | 50 | 50 |
| `production.remaining_work` | 12 | 47 | 35 | 60 | 40 |
| `production.critical_machine_load` | 11 | 0 | -11 | 20 | 20 |
| `production.machine_queue_cv` | 4.58258 | 0 | -4.58258 | 20 | 20 |
| `progress.operation_progress_drop` | 1 | 0 | -1 | 50 | 50 |
| `progress.transport_progress_drop` | 1 | 0 | -1 | 30 | 30 |
| `solver.fallback_rate` | 0 | 1 | 1 | 30 | 20 |
| `traffic.edge_hhi` | 0 | 1 | 1 | 70 | 10 |
| `traffic.maximum_edge_share` | 0 | 1 | 1 | 70 | 10 |
| `production.machine_starvation_ratio` | 0 | 0.5 | 0.5 | 30 | 20 |
| `transport.agv_wait_ratio` | 0.5 | 0.05 | -0.45 | 70 | 40 |
| `production.completed_operations_per_step` | 0.1 | 0 | -0.1 | 40 | 40 |
| `transport.recent_transport_completion_rate` | 0 | 0.1 | 0.1 | 50 | 50 |
| `transport.transfer_backlog_growth` | 0 | 0.1 | 0.1 | 20 | 20 |
| `production.machine_blocked_ratio` | 0.0454545 | 0 | -0.0454545 | 20 | 20 |
| `solver.planning_failure_count` | 0 | 0 | 0 | 10 | None |
| `solver.replan_rate` | 0 | 0 | 0 | 10 | None |

## Evidence Provenance

- Same snapshot: `True`
- Same runtime context: `True`
- Same ExogenousTape: `True`
- Root unchanged: `True`
- Alternatives evaluated: `3`
- Simulated physical steps: `461`

This report describes a controlled paired simulator counterfactual. It does not identify observational mediation effects or a complete causal graph.
