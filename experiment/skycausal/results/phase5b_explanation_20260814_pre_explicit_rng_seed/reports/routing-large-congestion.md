# Counterfactual Explanation: routing

## Decision Context

- Context: `routing-large-congestion`
- Snapshot: `9024976b7815073b7b7a528dc4dd216fdffd174aecb5e6ced00d6c7dd2e6567f`
- Tape: `e90d586ddf16cd5e6e32b95ae43719ab45371a6dcae97d5ee63f28791a87afad`
- Explanation ID: `b329c5193ff06f4eed02c23a81aaf5df67dcba70a896cbc71025defb572a36f8`

## Actual Action

```json
{
  "action_type": "routing_policy",
  "agent_id": 0,
  "policy": "active_recipe",
  "task_id": 2
}
```

## Counterfactual Outcomes

- Actual terminal outcome: `117.0`
- Best alternative: `route:agv-0:task-2:alternative-2:19f583289dd0`
- Actual advantage: `-19.0`
- Decision regret: `19.0`

| Alternative | Terminal outcome |
|---|---:|
| `route:agv-0:task-2:alternative-2:19f583289dd0` | 98.0 |
| `route:agv-0:task-2:alternative-3:7bf6d3f153f9` | 98.0 |
| `route:agv-0:task-2:shortest:2ffdb4c6517b` | 117.0 |

## First Divergence

- Relative step: `1`

## Mechanism Trace

| Metric | Actual | Counterfactual | Delta | Peak step | First change |
|---|---:|---:|---:|---:|---:|
| `transport.p95_transfer_latency` | 42 | 17 | -25 | 90 | 10 |
| `production.remaining_work` | 27 | 35 | 8 | 40 | 40 |
| `production.machine_queue_cv` | 0 | 4.58258 | 4.58258 | 20 | 20 |
| `production.critical_machine_load` | 2 | 4 | 2 | 10 | 10 |
| `progress.operation_progress_drop` | 1 | 0 | -1 | 90 | 50 |
| `progress.transport_progress_drop` | 0 | 1 | 1 | 80 | 50 |
| `solver.fallback_rate` | 0.4 | 0 | -0.4 | 60 | 60 |
| `transport.agv_wait_ratio` | 0.55 | 0.15 | -0.4 | 60 | 10 |
| `production.machine_starvation_ratio` | 0.5 | 0.772727 | 0.272727 | 40 | 10 |
| `production.completed_operations_per_step` | 0.3 | 0.1 | -0.2 | 40 | 40 |
| `traffic.maximum_edge_share` | 0.222222 | 0.0714286 | -0.150794 | 60 | 10 |
| `transport.recent_transport_completion_rate` | 0.2 | 0.1 | -0.1 | 50 | 40 |
| `transport.transfer_backlog_growth` | 0 | -0.1 | -0.1 | 60 | 40 |
| `traffic.edge_hhi` | 0.135802 | 0.0484694 | -0.0873331 | 60 | 10 |
| `production.machine_blocked_ratio` | 0 | 0.0454545 | 0.0454545 | 20 | 20 |
| `solver.planning_failure_count` | 0 | 0 | 0 | 10 | None |
| `solver.replan_rate` | 0 | 0 | 0 | 10 | None |

## Evidence Provenance

- Same snapshot: `True`
- Same runtime context: `True`
- Same ExogenousTape: `True`
- Root unchanged: `True`
- Alternatives evaluated: `3`
- Simulated physical steps: `418`

This report describes a controlled paired simulator counterfactual. It does not identify observational mediation effects or a complete causal graph.
