# Counterfactual Explanation: routing

## Decision Context

- Context: `routing-medium-balanced`
- Snapshot: `3c081d72dc88488277628c876a0be8c71b52fd51e0123c6fd2da96ce56b8653b`
- Tape: `6ab41a5c9e895e6ade54cd34e0f8ae6b659db8d570d3036167308892425904d6`
- Explanation ID: `f12802f57b9eed3db09e555892ff253c3858843eefb99e051d0a8048d01c1dc9`

## Actual Action

```json
{
  "action_type": "routing_policy",
  "agent_id": 0,
  "policy": "active_recipe",
  "task_id": 1
}
```

## Counterfactual Outcomes

- Actual terminal outcome: `64.0`
- Best alternative: `route:agv-0:task-1:shortest:5ae4bacec051`
- Actual advantage: `0.0`
- Decision regret: `0.0`

| Alternative | Terminal outcome |
|---|---:|
| `route:agv-0:task-1:alternative-2:b2deec60c7ba` | 65.0 |
| `route:agv-0:task-1:alternative-3:205ac5249b94` | 65.0 |
| `route:agv-0:task-1:shortest:5ae4bacec051` | 64.0 |

## First Divergence

- Relative step: `None`

## Mechanism Trace

| Metric | Actual | Counterfactual | Delta | Peak step | First change |
|---|---:|---:|---:|---:|---:|
| `production.completed_operations_per_step` | 0 | 0 | 0 | 10 | None |
| `production.critical_machine_load` | 2 | 2 | 0 | 10 | None |
| `production.machine_blocked_ratio` | 0.0454545 | 0.0454545 | 0 | 10 | None |
| `production.machine_queue_cv` | 4.58258 | 4.58258 | 0 | 10 | None |
| `production.machine_starvation_ratio` | 0.454545 | 0.454545 | 0 | 10 | None |
| `production.remaining_work` | 23 | 23 | 0 | 10 | None |
| `progress.operation_progress_drop` | 0 | 0 | 0 | 10 | None |
| `progress.transport_progress_drop` | 0 | 0 | 0 | 10 | None |
| `solver.fallback_rate` | 0 | 0 | 0 | 10 | None |
| `solver.planning_failure_count` | 0 | 0 | 0 | 10 | None |
| `solver.replan_rate` | 0 | 0 | 0 | 10 | None |
| `traffic.edge_hhi` | 0.0588235 | 0.0588235 | 0 | 10 | None |
| `traffic.maximum_edge_share` | 0.0588235 | 0.0588235 | 0 | 10 | None |
| `transport.agv_wait_ratio` | 0.1 | 0.1 | 0 | 10 | None |
| `transport.p95_transfer_latency` | 11 | 11 | 0 | 10 | None |
| `transport.recent_transport_completion_rate` | 0.1 | 0.1 | 0 | 10 | None |
| `transport.transfer_backlog_growth` | 0 | 0 | 0 | 10 | None |

## Evidence Provenance

- Same snapshot: `True`
- Same runtime context: `True`
- Same ExogenousTape: `True`
- Root unchanged: `True`
- Alternatives evaluated: `3`
- Simulated physical steps: `246`

This report describes a controlled paired simulator counterfactual. It does not identify observational mediation effects or a complete causal graph.
