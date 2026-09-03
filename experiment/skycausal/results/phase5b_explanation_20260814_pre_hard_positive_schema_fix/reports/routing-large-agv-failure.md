# Counterfactual Explanation: routing

## Decision Context

- Context: `routing-large-agv-failure`
- Snapshot: `6b6a2ede75c8508d161148d2a42aec483c04c8c7262659fee6ca78f62f67b4ea`
- Tape: `ed3109366ff1c8a20048aef380805154d3f0372d50eda05c1ce0b0bd5018f574`
- Explanation ID: `d5efa67c5746816d8d761dd67e3d29accfff284678bd83536073dcf3421f691e`

## Actual Action

```json
{
  "action_type": "routing_policy",
  "agent_id": 1,
  "policy": "active_recipe",
  "task_id": 3
}
```

## Counterfactual Outcomes

- Actual terminal outcome: `97.0`
- Best alternative: `route:agv-1:task-3:shortest:443dae63599d`
- Actual advantage: `0.0`
- Decision regret: `0.0`

| Alternative | Terminal outcome |
|---|---:|
| `route:agv-1:task-3:alternative-2:bead29c9beb3` | 100.0 |
| `route:agv-1:task-3:alternative-3:8b9c6a230b56` | 100.0 |
| `route:agv-1:task-3:shortest:443dae63599d` | 97.0 |

## First Divergence

- Relative step: `None`

## Mechanism Trace

| Metric | Actual | Counterfactual | Delta | Peak step | First change |
|---|---:|---:|---:|---:|---:|
| `production.completed_operations_per_step` | 0.2 | 0.2 | 0 | 10 | None |
| `production.critical_machine_load` | 0 | 0 | 0 | 10 | None |
| `production.machine_blocked_ratio` | 0.0909091 | 0.0909091 | 0 | 10 | None |
| `production.machine_queue_cv` | 3.16228 | 3.16228 | 0 | 10 | None |
| `production.machine_starvation_ratio` | 0.681818 | 0.681818 | 0 | 10 | None |
| `production.remaining_work` | 35 | 35 | 0 | 10 | None |
| `progress.operation_progress_drop` | 0 | 0 | 0 | 10 | None |
| `progress.transport_progress_drop` | 0 | 0 | 0 | 10 | None |
| `solver.fallback_rate` | 1 | 1 | 0 | 10 | None |
| `solver.planning_failure_count` | 0 | 0 | 0 | 10 | None |
| `solver.replan_rate` | 0 | 0 | 0 | 10 | None |
| `traffic.edge_hhi` | 0.03125 | 0.03125 | 0 | 10 | None |
| `traffic.maximum_edge_share` | 0.03125 | 0.03125 | 0 | 10 | None |
| `transport.agv_wait_ratio` | 0.15 | 0.15 | 0 | 10 | None |
| `transport.p95_transfer_latency` | 31 | 31 | 0 | 10 | None |
| `transport.recent_transport_completion_rate` | 0.1 | 0.1 | 0 | 10 | None |
| `transport.transfer_backlog_growth` | -0.2 | -0.2 | 0 | 10 | None |

## Evidence Provenance

- Same snapshot: `True`
- Same runtime context: `True`
- Same ExogenousTape: `True`
- Root unchanged: `True`
- Alternatives evaluated: `3`
- Simulated physical steps: `282`

This report describes a controlled paired simulator counterfactual. It does not identify observational mediation effects or a complete causal graph.
