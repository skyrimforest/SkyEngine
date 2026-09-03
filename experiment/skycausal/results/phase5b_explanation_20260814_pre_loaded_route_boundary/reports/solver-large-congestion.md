# Counterfactual Explanation: solver

## Decision Context

- Context: `solver-large-congestion`
- Snapshot: `53ca207b35f59e49c6b897307484d47e447a74206b0c05d0e33d4b427d51df40`
- Tape: `e90d586ddf16cd5e6e32b95ae43719ab45371a6dcae97d5ee63f28791a87afad`
- Explanation ID: `052d375d4d9993dd0543df9ab99ca6f4c87e91442660419347de36b71eeacce8`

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

- Actual terminal outcome: `117.0`
- Best alternative: `SWITCH:recipe.greedy_hungarian_resastar:bc0bfd76e3b7`
- Actual advantage: `26.0`
- Decision regret: `0.0`

| Alternative | Terminal outcome |
|---|---:|
| `SWITCH:recipe.greedy_hungarian_resastar:bc0bfd76e3b7` | 143.0 |
| `SWITCH:recipe.greedy_nearest_resastar:e9615f99add9` | 143.0 |
| `SWITCH:recipe.greedy_urgency_resastar:3585cbc116f9` | 148.0 |

## First Divergence

- Relative step: `1`

## Mechanism Trace

| Metric | Actual | Counterfactual | Delta | Peak step | First change |
|---|---:|---:|---:|---:|---:|
| `transport.p95_transfer_latency` | 0 | 35 | 35 | 70 | 30 |
| `production.remaining_work` | 6 | 23 | 17 | 70 | 40 |
| `production.critical_machine_load` | 0 | 7 | 7 | 80 | 30 |
| `production.machine_queue_cv` | 0 | 4.58258 | 4.58258 | 50 | 30 |
| `progress.operation_progress_drop` | 0 | 1 | 1 | 40 | 40 |
| `progress.transport_progress_drop` | 1 | 0 | -1 | 90 | 30 |
| `solver.fallback_rate` | 0 | 1 | 1 | 40 | 30 |
| `solver.replan_rate` | 0 | 0.8 | 0.8 | 10 | 10 |
| `transport.transfer_backlog_growth` | 0.2 | 1 | 0.8 | 10 | 10 |
| `transport.agv_wait_ratio` | 0.725 | 0.15 | -0.575 | 40 | 20 |
| `production.machine_starvation_ratio` | 0.136364 | 0.590909 | 0.454545 | 60 | 30 |
| `production.completed_operations_per_step` | 0.3 | 0 | -0.3 | 40 | 40 |
| `traffic.edge_hhi` | 0.25 | 0.0371094 | -0.212891 | 40 | 20 |
| `transport.recent_transport_completion_rate` | 0 | 0.2 | 0.2 | 90 | 30 |
| `traffic.maximum_edge_share` | 0.25 | 0.0606061 | -0.189394 | 90 | 20 |
| `production.machine_blocked_ratio` | 0 | 0.136364 | 0.136364 | 90 | 30 |
| `solver.planning_failure_count` | 0 | 0 | 0 | 10 | None |

## Evidence Provenance

- Same snapshot: `True`
- Same runtime context: `True`
- Same ExogenousTape: `True`
- Root unchanged: `True`
- Alternatives evaluated: `3`
- Simulated physical steps: `479`

This report describes a controlled paired simulator counterfactual. It does not identify observational mediation effects or a complete causal graph.
