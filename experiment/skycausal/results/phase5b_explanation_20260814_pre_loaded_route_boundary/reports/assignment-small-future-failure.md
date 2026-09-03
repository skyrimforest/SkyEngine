# Counterfactual Explanation: assignment

## Decision Context

- Context: `assignment-small-future-failure`
- Snapshot: `312b6bab056584fffb5a5b98c8e3cf5135c8e05109c633121b059ae8211904aa`
- Tape: `898e1e2e6a702747a4131cb22acd57e7dace088cad3ce8d2e1f8ad30d91cb0a1`
- Explanation ID: `7e727345559217a07d5adec75ce4b062fffe6852d874e82c63b4eb3575d8c4dd`

## Actual Action

```json
{
  "action_type": "assignment",
  "actual_agv_id": 0,
  "task_id": 0
}
```

## Counterfactual Outcomes

- Actual terminal outcome: `89.0`
- Best alternative: `assignment:task-0:agv-0->agv-1`
- Actual advantage: `32.0`
- Decision regret: `0.0`

| Alternative | Terminal outcome |
|---|---:|
| `assignment:task-0:agv-0->agv-1` | 121.0 |

## First Divergence

- Relative step: `1`

## Mechanism Trace

| Metric | Actual | Counterfactual | Delta | Peak step | First change |
|---|---:|---:|---:|---:|---:|
| `production.remaining_work` | 27 | 47 | 20 | 40 | 40 |
| `production.critical_machine_load` | 12 | 0 | -12 | 20 | 20 |
| `transport.p95_transfer_latency` | 11 | 0 | -11 | 20 | 20 |
| `production.machine_queue_cv` | 4.58258 | 0 | -4.58258 | 20 | 20 |
| `progress.operation_progress_drop` | 1 | 0 | -1 | 50 | 50 |
| `progress.transport_progress_drop` | 1 | 0 | -1 | 30 | 30 |
| `traffic.edge_hhi` | 1 | 0 | -1 | 50 | 10 |
| `traffic.maximum_edge_share` | 1 | 0 | -1 | 50 | 10 |
| `solver.fallback_rate` | 0 | 0.7 | 0.7 | 30 | 30 |
| `production.machine_starvation_ratio` | 0 | 0.5 | 0.5 | 30 | 20 |
| `transport.agv_wait_ratio` | 0 | 0.45 | 0.45 | 20 | 10 |
| `production.completed_operations_per_step` | 0.1 | 0 | -0.1 | 40 | 40 |
| `transport.recent_transport_completion_rate` | 0.1 | 0 | -0.1 | 20 | 20 |
| `transport.transfer_backlog_growth` | 0 | 0.1 | 0.1 | 20 | 20 |
| `production.machine_blocked_ratio` | 0.0454545 | 0 | -0.0454545 | 20 | 20 |
| `solver.planning_failure_count` | 0 | 0 | 0 | 10 | None |
| `solver.replan_rate` | 0 | 0 | 0 | 10 | None |

## Evidence Provenance

- Same snapshot: `True`
- Same runtime context: `True`
- Same ExogenousTape: `True`
- Root unchanged: `True`
- Alternatives evaluated: `1`
- Simulated physical steps: `212`

This report describes a controlled paired simulator counterfactual. It does not identify observational mediation effects or a complete causal graph.
