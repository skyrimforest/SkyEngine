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
- `results/pareto_20260802/`: 27 paired MAPF configurations and query traces.
- `figures/mapf_pareto_frontier.{png,pdf}`: compute-quality-completion
  Pareto projection with bootstrap confidence intervals.
- `figures/pareto_summary.{json,csv}`: machine-readable aggregate and explicit
  non-dominated set.
- `results/diagnostics_20260802/`: replayable PBS/LNS2/CBSH2 failure states.
- `results/reliability_20260802/`: 10-map paired reliability expansion.
- `figures/reliability_20260802/`: reliability-expanded Pareto figures.
- `protocols/G1_coupling_value.md`: falsifiable Gate 1 protocol and blockers.
- `results/gate1_static_current_corrected_20260802/`: corrected J10 B0/B1
  two-stage transport matrix and replacement manifest.
- `results/gate1_static_j20_lg_20260802/`: J20 scale-check episodes.
- `figures/gate1_static_multiscale_lg_20260802/`: 63-pair multiscale
  static-coupling summary.
- `protocols/R0_counterfactual_correctness.md`: industrial metric and exact
  twin-replay acceptance protocol.
- `reproducibility.py`: metric/state schemas and hashed run manifests.
- `validate_r0_counterfactual.py`: branch-state twin replay validator.
- `results/r0_counterfactual_20260802/`: four exact twin-replay results and
  clean run manifests from commit `94bafa2`.
- `protocols/R1_disruption_cascade.md`: preregistered disruption and
  hierarchical-recovery acceptance protocol.
- `run_r1_cascade.py`: paired machine/AGV/road disruption runner.
- `results/r1_cascade_20260802/`: 564 completed R1 episodes, structured
  solver/target failures, analysis, and clean manifests.
- `figures/r1_cascade_20260802/r1_hierarchical_recovery_ci.{png,pdf}`:
  paired bootstrap comparison of U1/U2/U3 escalation.

Unfinished episodes stay in the denominator and receive the configured capped
makespan. The paper prevalidation uses one J10P5M6 instance, 10 maze layouts,
three seeds, four AGVs, and a 500-step cap.

## Publication rerun

The clean publication contract is implemented by:

- `protocols/publication_rerun_v1.json`: frozen cohort, seed, capture, budget,
  fallback, and statistical settings.
- `run_publication_rerun.py`: ordered `capture`, `planning`, `heldout`, and
  `pair-manifest` phases.
- `publication_rerun.py`: strict validation and failure-as-cost analysis.

Candidate selection performs two action-independent captures. Both must be
eligible and have the same semantic signature. Snapshot file SHA256 values may
differ because runtime audit identifiers remain in each raw artifact; the
semantic signature binds the canonical physical state, schedule audit, target,
and deterministic capture policy.

Formal execution rejects an `implementation_gate` config and requires exact
runtime commit/image provenance in:

```text
SKYENGINE_CODE_COMMIT
FJSP_CODE_COMMIT
MAPF_CODE_COMMIT
SKYENGINE_IMAGE_DIGEST
FJSP_IMAGE_DIGEST
MAPF_IMAGE_DIGEST
```

No publication data may be generated until the config status is
`frozen_for_execution` and the external protocol SHA256 is final.

The first/second-batch Pareto gate uses two maze layouts, paired seeds 40-44,
four AGVs, and a 500-step cap. Any exception or solver failure terminates that
episode as incomplete and receives the full cap; an early failure timeline is
never treated as a short makespan.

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

## Classical MAPF services

Build the unified ARM64 C++ image from `SkyEngine-MAPF`, then select a backend
with `MAPF_BACKEND`. SkyEngine's rolling client accepts:

- `suboptimality`: EECBS bound.
- `planning_horizon` and `execution_window`: RHCR-style rolling execution.
- `lg_window`: LG-LaCAM guide window.
- `lns_neighbor_size`: MAPF-LNS2 neighborhood.
- `lns_init_algo` / `lns_replan_algo`: MAPF-LNS2 initialization and repair.
- `eecbs_sipp`, `lns_sipp`, `cbsh2_sipp`: explicit low-level search switches.

The service records native solver runtime, SOC, path makespan, objective name,
bound, and structured failure attempts in every query event. Failed events
include the grid, starts, assigned goals, HTTP response, failure type, seed,
and attempted budget. RHCR-style results use PBS plus a client-side execution
window and must not be labeled as native RHCR.

The verified robust defaults are:

- EECBS: Space-Time A* low-level search (`SIPP=0`);
- MAPF-LNS2: `EECBS` initialization, `PP` repair, `SIPP=0`;
- CBSH2-RTC: `SIPP=0`, while retaining no-solution outcomes as failures.

On 10 maps x 3 paired seeds, EECBS and the robust MAPF-LNS2 configuration both
completed 30/30 episodes. LG-LaCAM also completed 30/30; LaCAM3 completed
29/30 without a solver exception.

## Gate 0/1 boundary

`--transport-mode bfs` injects the BFS estimator into the fixed greedy
schedule. Every task now executes empty travel to a declared source followed by
loaded travel to its destination. First-operation material uses fixed depots;
depots, AGV starts, and machines are sampled from one connected component.
Episode output audits machine assignment, operation order, AGV assignment,
pickup location, and pickup/delivery timestamps.

The corrected J10 matrix has 54 paired units over maze and random-obstacle
topologies. B1 improves capped makespan by 29.17% on average
(paired-bootstrap 95% CI 27.27%-31.39%) and wins all 54 pairs. The J20
scale check improves by 32.22% over nine pairs. These results support static
coupling value, not B3 route-feedback repair; Gate 1 remains `NOT_PASSED`.

Example paired run:

```bash
uv run python experiment/skycausal/benchmark_routing.py \
  --data-dir /tmp/skycausal-dataset \
  --maps medium-mazes-seed-0000,medium-mazes-seed-0001 \
  --solvers rolling_mapf_http --seeds 40,41,42,43,44 \
  --service-url http://localhost:18101 \
  --mapf-label EECBS-w1.2-b200 \
  --mapf-time-limit-ms 200 --mapf-suboptimality 1.2 \
  --max-steps 500 \
  --output experiment/skycausal/results/pareto_20260802/eecbs_b200.json
```

Regenerate the figures and 5,000-sample bootstrap intervals:

```bash
uv run python experiment/skycausal/analyze_routing_results.py \
  --inputs experiment/skycausal/results/pareto_20260802 \
  --output-dir experiment/skycausal/figures \
  --bootstrap-samples 5000 --seed 20260802
```

Analyze paired static coupling:

```bash
uv run python experiment/skycausal/analyze_coupling_results.py \
  --baseline \
    experiment/skycausal/results/gate1_static_current_corrected_20260802/b0_maze.json \
    experiment/skycausal/results/gate1_static_current_corrected_20260802/b0_random.json \
    experiment/skycausal/results/gate1_static_j20_lg_20260802/b0_j20.json \
  --treatment \
    experiment/skycausal/results/gate1_static_current_corrected_20260802/b1_maze.json \
    experiment/skycausal/results/gate1_static_current_corrected_20260802/b1_random.json \
    experiment/skycausal/results/gate1_static_j20_lg_20260802/b1_j20.json \
  --output-dir experiment/skycausal/figures/gate1_static_multiscale_lg_20260802 \
  --bootstrap-samples 10000 --seed 20260802
```

## R0 counterfactual validation

Every formal benchmark now writes a sibling `*_manifest.json` containing
metric/state schema versions, command, config, Git state, optional image
digests, and SHA256 records for inputs and outputs.

Validate a local-solver branch:

```bash
uv run python experiment/skycausal/validate_r0_counterfactual.py \
  --data-dir /tmp/skycausal-dataset \
  --fjsp J10P5M6.json \
  --mapf-file medium_maps.yaml \
  --map medium-mazes-seed-0000 \
  --branch-step 20 --horizon 40 \
  --exogenous-seed 1042 \
  --output /tmp/skycausal_r0_twin.json
```

Use `--route-solver rolling_mapf_http --service-url <url>` to validate a
stateful MAPF service. The client reconstructs the saved remote trajectory,
seeks to the saved frame, and rejects an action-prefix mismatch.

The current FJSP JSON files do not provide due dates. Delivery metrics therefore
report `due_job_count=0`; zero tardiness from those files is undefined coverage,
not evidence of on-time delivery.
