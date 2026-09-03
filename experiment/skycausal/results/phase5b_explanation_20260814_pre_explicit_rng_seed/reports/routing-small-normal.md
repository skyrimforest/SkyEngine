# Counterfactual Explanation: routing

## Decision Context

- Context: `routing-small-normal`
- Snapshot: `c9efb86835b11ed6bbe314ed88f1b58ed1b6049b5237879b264aaaf9d379d0e2`
- Tape: `71a71fa2b1a2e663852f8064ffac7866aafd1970a537684ef39e240253096a1e`
- Explanation ID: `4d7c592d2d0baee970455344c52b6753be97507274cd6b6b400931209c135de6`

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
- Best alternative: `route:agv-0:task-0:alternative-2:246a52479c36`
- Actual advantage: `0.0`
- Decision regret: `0.0`

| Alternative | Terminal outcome |
|---|---:|
| `route:agv-0:task-0:alternative-2:246a52479c36` | 89.0 |
| `route:agv-0:task-0:alternative-3:184e94cfb60d` | 89.0 |
| `route:agv-0:task-0:shortest:a4fa22b630e4` | 89.0 |

## First Divergence

- Relative step: `2`

## Mechanism Trace

| Metric | Actual | Counterfactual | Delta | Peak step | First change |
|---|---:|---:|---:|---:|---:|
| `production.completed_operations_per_step` | 0 | 0 | 0 | 10 | None |
| `production.critical_machine_load` | 18 | 18 | 0 | 10 | None |
| `production.machine_blocked_ratio` | 0.0454545 | 0.0454545 | 0 | 10 | None |
| `production.machine_queue_cv` | 4.58258 | 4.58258 | 0 | 10 | None |
| `production.machine_starvation_ratio` | 0.363636 | 0.363636 | 0 | 10 | None |
| `production.remaining_work` | 47 | 47 | 0 | 10 | None |
| `progress.operation_progress_drop` | 0 | 0 | 0 | 10 | None |
| `progress.transport_progress_drop` | 0 | 0 | 0 | 10 | None |
| `solver.fallback_rate` | 0 | 0 | 0 | 10 | None |
| `solver.planning_failure_count` | 0 | 0 | 0 | 10 | None |
| `solver.replan_rate` | 0 | 0 | 0 | 10 | None |
| `traffic.edge_hhi` | 0.0769231 | 0.0769231 | 0 | 10 | None |
| `traffic.maximum_edge_share` | 0.0769231 | 0.0769231 | 0 | 10 | None |
| `transport.agv_wait_ratio` | 0 | 0 | 0 | 10 | None |
| `transport.p95_transfer_latency` | 11 | 11 | 0 | 10 | None |
| `transport.recent_transport_completion_rate` | 0.1 | 0.1 | 0 | 10 | None |
| `transport.transfer_backlog_growth` | -0.1 | -0.1 | 0 | 10 | None |

## Evidence Provenance

- Same snapshot: `True`
- Same runtime context: `True`
- Same ExogenousTape: `True`
- Root unchanged: `True`
- Alternatives evaluated: `3`
- Simulated physical steps: `344`

This report describes a controlled paired simulator counterfactual. It does not identify observational mediation effects or a complete causal graph.
