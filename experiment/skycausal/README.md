# SkyCausal routing prevalidation

This directory contains the reproducible routing-system gate for SkyCausal.
It does not yet contain the final causal or offline-RL policy evaluation.

## Artifacts

- `benchmark_routing.py`: paired GridFactoryEnv benchmark.
- `analyze_routing_results.py`: tables and paper figures.
- `intervention_net.py`: PyTorch benefit, quantile, and query-cost predictor.
- `results/routing_baseline_soft_10maps_3seeds.*`: local A* baseline.
- `results/routing_lacam_dock_clearance_10maps_3seeds.*`: rolling LaCAM.
- `results/routing_adaptive_lacam_10maps_3seeds.*`: adaptive LaCAM.
- `results/routing_pibt_soft_10maps_3seeds.*`: PIBT negative control.
- `results/routing_opd_probe_10maps_3seeds_queries.jsonl`: OPD probe data.
- `models/intervention_mlp_opd_v1.pt`: PyTorch checkpoint.
- `figures/`: PNG and PDF paper figures.

Unfinished episodes stay in the denominator and receive the configured capped
makespan. The paper prevalidation uses one J10P5M6 instance, 10 maze layouts,
three seeds, four AGVs, and a 500-step cap.

## CPU smoke run

From the `SkyEngine` repository:

```bash
docker compose -f docker-compose.cpu.yaml up --build --abort-on-container-exit
```

This compose file expects sibling `SkyEngine-FJSP` and `SkyEngine-MAPF`
repositories. Override `FJSP_DATA_DIR` when they are stored elsewhere.

## Intervention model

Build the ARM64-compatible CPU training image:

```bash
docker build -f experiment/skycausal/training.dockerfile \
  -t skycausal-training:torch2.13 .
```

Train with maps `0008` and `0009` held out:

```bash
docker run --rm \
  -v "$PWD/experiment:/workspace/experiment" \
  -w /workspace \
  skycausal-training:torch2.13 \
  python experiment/skycausal/intervention_net.py \
  --data experiment/skycausal/results/routing_opd_probe_10maps_3seeds_queries.jsonl \
  --output experiment/skycausal/models/intervention_mlp_opd_v1.pt \
  --metrics experiment/skycausal/models/intervention_mlp_opd_v1_metrics.json \
  --val-maps medium-mazes-seed-0008,medium-mazes-seed-0009 \
  --epochs 300 --batch-size 64 --seed 42
```

The checkpoint is a predictive prevalidation artifact. It is not yet an online
policy-value result.
