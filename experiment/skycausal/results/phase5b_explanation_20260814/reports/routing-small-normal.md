# Counterfactual Explanation: routing

## Decision Context

- Context: `routing-small-normal`
- Snapshot: `584b92d2cab10e304a1df289bb5712e1805a2c29a2f3debb0ad26b1be3019db3`
- Tape: `71a71fa2b1a2e663852f8064ffac7866aafd1970a537684ef39e240253096a1e`
- Explanation ID: `3d4760268eec47f953c50a8e36294c26141079e8c374ce3a8de76ec6253e5694`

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
