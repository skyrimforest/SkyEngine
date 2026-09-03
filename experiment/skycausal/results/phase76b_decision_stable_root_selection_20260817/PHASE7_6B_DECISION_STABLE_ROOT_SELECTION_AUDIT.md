# Phase 7.6B Decision-Stable Root Selection Audit

## 1. Status

```text
Phase:                              7.6B
Specification SHA-256:              dc374c73d678764f5bdc72c8914c7e66523d119348470659df7e1e701147a94a
Protocol fingerprint:               3b1984b18d7c863d6c823b1430cbbf370d99aec70e381be691e5ae089859ade1
Independent root contexts:          216 / 216
Development / confirmation:         180 / 36
Canonical action evaluations:       10368
Seed-29 semantic replay:            12 / 12
Selected policy:                    ridge
Final route:                        B3_STABLE_ORACLE_MODEL_FAILS
Phase 8 preregistration:            NOT AUTHORIZED
Phase 8 outcomes:                   NOT AUTHORIZED
STOP:                               YES
```

The original Phase 7.6 verdict `EXPECTED_Q_LABEL_STABILITY=WEAK` remains
unchanged. Phase 7.6B evaluates cost-sensitive decisions and does not rescue
the unique-winner label gate.

## 2. Dataset And Arithmetic

The specification states 7,488 action evaluations but also requires four
evaluation futures for all 180 development roots. The complete estimand is:

```text
216 roots × (8 K_dev + 4 K_eval) × 4 actions = 10,368
```

The missing 2,880 development-evaluation actions were included. Root and
future integrity checks passed with zero overlap against Phase 7/7.5/7.6.

## 3. Stable Headroom Replication

```text
Mean Expected-Q gain:               2.488%
95% root-bootstrap CI:              [1.227%, 4.082%]
Better / tie / worse:               60 / 107 / 13
Completion regressions:             0
Stable headroom replicated:         YES
```

## 4. Practical Ties

```text
Exact multi-optimal roots:           102 / 180
Within-1% multi-optimal roots:       108 / 180
Within-3% multi-optimal roots:       132 / 180
Median relative top-two margin:      0.000%
```

These rates explain why exact Top-1 identity is diagnostic rather than the
primary decision target.

## 5. Development Selector

```text
Selected policy:                    ridge
Selection reason:                   best_available_no_policy_passed
Development mean gain:              0.523%
Development 95% CI:                 [-0.268%, 1.617%]
Development headroom capture:       26.800%
Mean decision regret:               6.240
Development success gate:           FAIL
Fine-grained context signal:        GO
```

Workload×Topology incremental gain over Context-Best is
-3.927%. The simplicity gate was
not triggered.

## 6. Untouched Confirmation

```text
Mean gain:                           0.742%
95% root-bootstrap CI:              [-0.670%, 2.221%]
Headroom capture:                    37.931%
Mean decision regret:               2.000
Completion regressions:              0
Confirmation gate:                  FAIL
Generalization:                      WEAK
```

The selector, feature set, hyperparameters, and decision rule were atomically
frozen before any confirmation outcome was generated. No retraining occurred.

## 7. Final Questions

1. Stable headroom replication: **yes**.
2. Practical ties at 1%: **60.000%** of development roots.
3. Workload×Topology sufficiency: **insufficient under the frozen selection rule**.
4. Fine-grained regret reduction: **GO**.
5. Selected development headroom capture: **26.800%**.
6. Untouched confirmation: **FAIL**.
7. Phase 8 candidate: **neither**.

## 8. Compute, Integrity, And Replay

```text
Observed canonical wall time:        4565.014 s
Simulated steps:                     1286100
Artifact size before cost report:    47.075 MB
Replay action-table equality:        12 / 12
Replay terminal-status equality:     12 / 12
Replay semantic-hash equality:       12 / 12
```

## 9. Stop Boundary

No Phase 8 outcome, post-confirmation model change, K increase, dynamic
reselection, trigger, MCTS, Depth-2/3, RL, PPO, or GRPO was run. If Phase 8
preregistration is authorized, the only allowed next step is writing that
protocol.

## 10. Figures

- `figures/figure1_expected_q_margins.png`
- `figures/figure2_decision_stability.png`
- `figures/figure3_policy_cost.png`
- `figures/figure4_decision_regret.png`
- `figures/figure5_headroom_capture.png`
- `figures/figure6_feature_ablation.png`
- `figures/figure7_generalization_gap.png`

## 11. Evidence Index

| Artifact | SHA-256 |
| --- | --- |
| `phase76b_protocol.json` | `b20de8a66cbaaa6d6b12874f37e0cc61f6ab960fe54437109b21c27009b3fccc` |
| `phase76b_root_manifest.json` | `0f2028703f5a4e2995d5e1c36ac4448993fb2e2d8827722661d4af6b879db594` |
| `phase76b_feature_schema.json` | `36057db09540559d760602823d9ace1c1895e5e3ac025efbb8c50905c4c1ee14` |
| `phase76b_future_manifest.json` | `9020331a976cfeaacd0fd291e182bdda0d45eb8a064bd9fd3c6fcd55f2d7221d` |
| `phase76b_action_outcomes.json` | `cd42b6a04c989f42fc2acb7751cea3e645e283f5fa7b732cae8d2e5deec87f6c` |
| `phase76b_expected_q_table.json` | `b1979a56444570ca43b70726a58ca2e23e023011e49d2debeac2d2e362b9ec74` |
| `phase76b_practical_ties.json` | `1a67fc4b210fcd9607cced8a1705e0050979edd4cbdbc798e661d6c8e3908187` |
| `phase76b_stable_headroom.json` | `f278d934c99d0c9410decffbe3d90d526d536e4b96414ebc9031b849d8470634` |
| `phase76b_baseline_results.json` | `946c4828014a6bd9bb45bec26141ceac86ecd69477a448fa80227d631472aae1` |
| `phase76b_cv_results.json` | `21cc812cc547bb473dd4c51005dd08a2d9b0b695d76276c6e789c40f6427b3e9` |
| `phase76b_model_results.json` | `88bb259ff0ebddee2e8d07b68c234389f0fa5001e1d7b33c4cf44bc5e2fb6019` |
| `phase76b_decision_regret.json` | `a230c5be32eb062fe3dd374da9ee5a5aa422a7d5b8606eabd48408a3fe68db81` |
| `phase76b_headroom_capture.json` | `d33cb8bd160365eba4c3eac99bf036bc4e2fe81c2fe1fca08b7a17679e6a1df4` |
| `phase76b_feature_ablation.json` | `11ea2319e1cb3b67cafb8a7c15850aaae11a4738923a763cf484cd577f6cfa4b` |
| `phase76b_stratified_analysis.json` | `5c0fbc4d39681df3d1dbc886279d698fc82b37eaaafe497292534a23fb572346` |
| `phase76b_confirmation_results.json` | `2908b12851cc60bf412723ebd887253ccc1edba8a4c1c1bfde9dae0e80dfbdde` |
| `phase76b_replay_report.json` | `c4611c7a43e32b8b60a088ff70180b500544ad4e30e8b6a0b81cb8ec02c508fa` |
| `phase76b_cost_report.json` | `3213ecc3bf6f66013680dab16271d0342e8411b2353fe43f42e973a4c650a1ed` |
| `phase76b_frozen_selector.json` | `4fd3de444eb1eb544633252aeb5043b7f8b53d415a5718e9858314820d58d7de` |
