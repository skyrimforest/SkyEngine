# Counterfactual Explanation: assignment

## Decision Context

- Context: `assignment-small-normal`
- Snapshot: `e73cc779186bbb5b6371b4b3612dbbcc80ee498e0ca96ce76ce8079c0e0c3702`
- Tape: `71a71fa2b1a2e663852f8064ffac7866aafd1970a537684ef39e240253096a1e`
- Explanation ID: `663314f7cfd2bd9973cd15ea4c1131e0f26589342d6767e007e1ddb9f2cd0700`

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
