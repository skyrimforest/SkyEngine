# Counterfactual Explanation: solver

## Decision Context

- Context: `solver-large-agv-failure`
- Snapshot: `6b6a2ede75c8508d161148d2a42aec483c04c8c7262659fee6ca78f62f67b4ea`
- Tape: `ed3109366ff1c8a20048aef380805154d3f0372d50eda05c1ce0b0bd5018f574`
- Explanation ID: `a924127c18fb14ffeec1afe29a8ac7f111f14b5ceaf6eab575caf1997c3ddeef`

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

- Actual terminal outcome: `97.0`
- Best alternative: `SWITCH:recipe.greedy_urgency_resastar:3585cbc116f9`
- Actual advantage: `34.0`
- Decision regret: `0.0`

| Alternative | Terminal outcome |
|---|---:|
| `SWITCH:recipe.greedy_hungarian_resastar:bc0bfd76e3b7` | 142.0 |
| `SWITCH:recipe.greedy_nearest_resastar:e9615f99add9` | 142.0 |
| `SWITCH:recipe.greedy_urgency_resastar:3585cbc116f9` | 131.0 |

## First Divergence

- Relative step: `1`

## Mechanism Trace

| Metric | Actual | Counterfactual | Delta | Peak step | First change |
|---|---:|---:|---:|---:|---:|
| `production.remaining_work` | 6 | 25 | 19 | 60 | 30 |
| `transport.p95_transfer_latency` | 17 | 31 | 14 | 60 | 30 |
| `production.critical_machine_load` | 6 | 0 | -6 | 20 | 20 |
| `production.machine_queue_cv` | 4.58258 | 1.46385 | -3.11873 | 60 | 20 |
| `progress.operation_progress_drop` | 0 | 1 | 1 | 30 | 30 |
| `solver.fallback_rate` | 1 | 0 | -1 | 10 | 10 |
| `transport.transfer_backlog_growth` | -0.2 | 0.8 | 1 | 10 | 10 |
| `progress.transport_progress_drop` | 0.75 | 0 | -0.75 | 30 | 30 |
| `solver.replan_rate` | 0 | 0.7 | 0.7 | 30 | 10 |
| `production.machine_starvation_ratio` | 0.227273 | 0.772727 | 0.545455 | 50 | 20 |
| `transport.agv_wait_ratio` | 0.35 | 0.05 | -0.3 | 40 | 10 |
| `production.completed_operations_per_step` | 0.2 | 0 | -0.2 | 30 | 30 |
| `transport.recent_transport_completion_rate` | 0.4 | 0.2 | -0.2 | 20 | 20 |
| `production.machine_blocked_ratio` | 0.181818 | 0.0909091 | -0.0909091 | 20 | 20 |
| `traffic.maximum_edge_share` | 0.1 | 0.0540541 | -0.0459459 | 50 | 10 |
| `traffic.edge_hhi` | 0.0833333 | 0.0474799 | -0.0358534 | 40 | 10 |
| `solver.planning_failure_count` | 0 | 0 | 0 | 10 | None |

## Evidence Provenance

- Same snapshot: `True`
- Same runtime context: `True`
- Same ExogenousTape: `True`
- Root unchanged: `True`
- Alternatives evaluated: `3`
- Simulated physical steps: `400`

This report describes a controlled paired simulator counterfactual. It does not identify observational mediation effects or a complete causal graph.
