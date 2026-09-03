# Counterfactual Explanation: solver

## Decision Context

- Context: `solver-small-normal`
- Snapshot: `b1991fad148514dce3a006cf9d424a8e05a922c3507e487eed59e43d53f7785b`
- Tape: `71a71fa2b1a2e663852f8064ffac7866aafd1970a537684ef39e240253096a1e`
- Explanation ID: `8855f1e348819305894dcf902ce0bf2e19d9ae82fdebeeace33f8171b1a4e4da`

## Actual Action

```json
{
  "action_id": "SWITCH:recipe.greedy_hungarian_resastar:bc0bfd76e3b7",
  "action_type": "SWITCH",
  "schema_version": "skycausal.orchestration-action.v1",
  "target_recipe": {
    "assigner_config": {},
    "assigner_solver_id": "assigner.hungarian",
    "fjsp_config": {
      "priority_rule": "SPT"
    },
    "fjsp_solver_id": "fjsp.greedy",
    "mapf_config": {
      "max_time": 128,
      "seed": 42
    },
    "mapf_solver_id": "mapf.reservation_astar",
    "recipe_id": "recipe.greedy_hungarian_resastar",
    "schema_version": "skycausal.solver-recipe.v1"
  }
}
```

## Counterfactual Outcomes

- Actual terminal outcome: `78.0`
- Best alternative: `SWITCH:recipe.greedy_nearest_resastar:e9615f99add9`
- Actual advantage: `0.0`
- Decision regret: `0.0`

| Alternative | Terminal outcome |
|---|---:|
| `KEEP` | 89.0 |
| `SWITCH:recipe.greedy_nearest_resastar:e9615f99add9` | 78.0 |
| `SWITCH:recipe.greedy_urgency_resastar:3585cbc116f9` | 78.0 |

## First Divergence

- Relative step: `None`

## Mechanism Trace

| Metric | Actual | Counterfactual | Delta | Peak step | First change |
|---|---:|---:|---:|---:|---:|
| `solver.fallback_rate` | 0.2 | 0 | -0.2 | 30 | 10 |
| `production.completed_operations_per_step` | 0 | 0 | 0 | 10 | None |
| `production.critical_machine_load` | 3 | 3 | 0 | 10 | None |
| `production.machine_blocked_ratio` | 0 | 0 | 0 | 10 | None |
| `production.machine_queue_cv` | 0 | 0 | 0 | 10 | None |
| `production.machine_starvation_ratio` | 0 | 0 | 0 | 10 | None |
| `production.remaining_work` | 47 | 47 | 0 | 10 | None |
| `progress.operation_progress_drop` | 0 | 0 | 0 | 10 | None |
| `progress.transport_progress_drop` | 0 | 0 | 0 | 10 | None |
| `solver.planning_failure_count` | 0 | 0 | 0 | 10 | None |
| `solver.replan_rate` | 0.3 | 0.3 | 0 | 10 | None |
| `traffic.edge_hhi` | 0.142857 | 0.142857 | 0 | 10 | None |
| `traffic.maximum_edge_share` | 0.142857 | 0.142857 | 0 | 10 | None |
| `transport.agv_wait_ratio` | 0.1 | 0.1 | 0 | 10 | None |
| `transport.p95_transfer_latency` | 0 | 0 | 0 | 10 | None |
| `transport.recent_transport_completion_rate` | 0 | 0 | 0 | 10 | None |
| `transport.transfer_backlog_growth` | 0.1 | 0.1 | 0 | 10 | None |

## Evidence Provenance

- Same snapshot: `True`
- Same runtime context: `True`
- Same ExogenousTape: `True`
- Root unchanged: `True`
- Alternatives evaluated: `3`
- Simulated physical steps: `251`

This report describes a controlled paired simulator counterfactual. It does not identify observational mediation effects or a complete causal graph.
