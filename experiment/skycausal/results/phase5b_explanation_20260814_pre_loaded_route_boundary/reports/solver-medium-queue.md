# Counterfactual Explanation: solver

## Decision Context

- Context: `solver-medium-queue`
- Snapshot: `284ac123e8ff5d690c6c48801b618455051f7374cf27884600f7bdf4baabec1f`
- Tape: `6ab41a5c9e895e6ade54cd34e0f8ae6b659db8d570d3036167308892425904d6`
- Explanation ID: `a69ab5e378c130f227d9fc01bedf9b3a5e94eb8b1c4294a4cccfb7c84aaa49c4`

## Actual Action

```json
{
  "action_id": "KEEP",
  "action_type": "KEEP",
  "schema_version": "skycausal.orchestration-action.v1",
  "target_recipe": null
}
```

## Counterfactual Outcomes

- Actual terminal outcome: `64.0`
- Best alternative: `SWITCH:recipe.greedy_urgency_resastar:3585cbc116f9`
- Actual advantage: `52.0`
- Decision regret: `0.0`

| Alternative | Terminal outcome |
|---|---:|
| `SWITCH:recipe.greedy_hungarian_resastar:bc0bfd76e3b7` | 142.0 |
| `SWITCH:recipe.greedy_nearest_resastar:e9615f99add9` | 142.0 |
| `SWITCH:recipe.greedy_urgency_resastar:3585cbc116f9` | 116.0 |

## First Divergence

- Relative step: `1`

## Mechanism Trace

| Metric | Actual | Counterfactual | Delta | Peak step | First change |
|---|---:|---:|---:|---:|---:|
| `production.remaining_work` | 7 | 11 | 4 | 30 | 30 |
| `production.critical_machine_load` | 2 | 5 | 3 | 40 | 40 |
| `transport.p95_transfer_latency` | 15 | 17 | 2 | 40 | 40 |
| `progress.operation_progress_drop` | 0 | 1 | 1 | 30 | 30 |
| `solver.replan_rate` | 0 | 0.7 | 0.7 | 10 | 10 |
| `production.machine_starvation_ratio` | 0.363636 | 0.863636 | 0.5 | 20 | 10 |
| `transport.transfer_backlog_growth` | -0.2 | 0.3 | 0.5 | 10 | 10 |
| `production.completed_operations_per_step` | 0.1 | 0 | -0.1 | 30 | 30 |
| `traffic.maximum_edge_share` | 0.0588235 | 0.117647 | 0.0588235 | 30 | 20 |
| `transport.agv_wait_ratio` | 0 | 0.05 | 0.05 | 40 | 40 |
| `traffic.edge_hhi` | 0.0588235 | 0.0679012 | 0.00907771 | 20 | 20 |
| `production.machine_blocked_ratio` | 0.0909091 | 0.0909091 | 0 | 10 | None |
| `production.machine_queue_cv` | 3.16228 | 3.16228 | 0 | 10 | None |
| `progress.transport_progress_drop` | 0 | 0 | 0 | 10 | None |
| `solver.fallback_rate` | 0 | 0 | 0 | 10 | None |
| `solver.planning_failure_count` | 0 | 0 | 0 | 10 | None |
| `transport.recent_transport_completion_rate` | 0.2 | 0.2 | 0 | 10 | None |

## Evidence Provenance

- Same snapshot: `True`
- Same runtime context: `True`
- Same ExogenousTape: `True`
- Root unchanged: `True`
- Alternatives evaluated: `3`
- Simulated physical steps: `392`

This report describes a controlled paired simulator counterfactual. It does not identify observational mediation effects or a complete causal graph.
