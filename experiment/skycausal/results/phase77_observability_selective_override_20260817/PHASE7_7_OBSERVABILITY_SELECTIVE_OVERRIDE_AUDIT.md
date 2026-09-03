# Phase 7.7 Observability & Selective Override Audit

## 1. Status

```text
Phase:                              7.7 artifact-only diagnosis
Specification SHA-256:              13286bc0b5edbf5183f222fe63fd06b64677e4cf7300bb6c46353d1ad4021025
Protocol fingerprint:               688c20b94c4cb1742a5fc7d3600f9650c28d6c76db83b666238e6bcc39b0fe87
Development roots analyzed:         180 / 180
Confirmation outcomes used:         NO
New simulator outcomes:             0
New selector trained:               NO
Route:                              77-B_REPRESENTATION_BOTTLENECK
Phase 8 authorized:                 NO
STOP AND REVIEW:                    YES
```

## 2. Gain Calibration

```text
Root-level Spearman:                0.0048
Decile-mean Spearman:               0.7531
Verdict:                            GAIN_CALIBRATION=POSITIVE
```

The preregistered decile-level calibration rule
passes.
However, the root-level Spearman is 0.0048;
combined with the selective-signal result below, this is not usable
per-root confidence.

## 3. Selective Override

```text
100% selector mean gain:            0.523%
100% harmful override/root rate:    13.333%
Best <=50% target coverage:         30.000%
Best <=50% actual override rate:    30.000%
Best <=50% mean gain:               0.523%
Best <=50% harmful override rate:   13.333%
Selective signal:                   SELECTIVE_SIGNAL=NO-GO
```

All coverage thresholds were selected from OOF predicted-gain quantiles in
the other four folds. Validation-fold outcomes were not used to choose them.

## 4. Opportunity Concentration

```text
Top 5% headroom share:              78.292%
Top 10% headroom share:             85.392%
Top 20% headroom share:             95.020%
Top 30% headroom share:             99.077%
Top 50% headroom share:             100.000%
Gini-style concentration:           0.9242
```

## 5. Override Error Decomposition

At the 1% material-opportunity threshold:

| Group | Count | Rate | Total regret |
| --- | ---: | ---: | ---: |
| `benign_nonopportunity_override` | 96 | 53.333% | -469.2500 |
| `captured_opportunity` | 19 | 10.556% | 13.2500 |
| `harmful_override` | 24 | 13.333% | 132.2500 |
| `missed_opportunity` | 0 | 0.000% | 0.0000 |
| `safe_keep` | 0 | 0.000% | 0.0000 |
| `uncaptured_opportunity_override` | 41 | 22.778% | 1447.0000 |

```text
Dominant primary failure:           harmful_override
Missed positive-headroom share:     0.000%
Large missed-opportunity mass:      False
```

Among the two preregistered primary alternatives, harmful override dominates
missed opportunity. The residual `uncaptured_opportunity_override` group is
reported separately and carries substantial regret; it is not silently
reclassified as either primary category.

## 6. Observability And Aliasing

```text
NN contradiction @1%:              35.222%
NN contradiction @3%:              22.333%
NN p90 relative cross-regret:       13.987%
Aliasing verdict:                   OBSERVATION_ALIASING=STRONG

F4 cross-fitted DeltaQ R²:          -0.0916
F4 rank correlation:                0.2396
F4 unexplained residual variance:   2866.6560
Current observability:              WEAK
F4 diagnostic decision regret:      7.8042
F4 high-confidence precision:       32.353%
```

The diagnostic per-action ridge and F0–F4 attribution are mechanisms only.
They do not define or authorize a replacement policy.

## 7. Final Questions

1. Predicted gain monotonicity: **GAIN_CALIBRATION=POSITIVE**.
2. High-confidence override advantage: **SELECTIVE_SIGNAL=NO-GO**.
3. Oracle opportunity concentration: top 20% captures **95.020%**.
4. Main failure contribution: **harmful_override**.
5. Observation aliasing: **OBSERVATION_ALIASING=STRONG**.
6. Current-feature explained variance: **-0.0916 R²**.
7. Next route: **77-B_REPRESENTATION_BOTTLENECK**.

## 8. Route Decision

```text
Selective signal:                   SELECTIVE_SIGNAL=NO-GO
Material representation issue:      True
Representation bottleneck:          True
Large missed-opportunity mass:      False
Final route:                        77-B_REPRESENTATION_BOTTLENECK
Next direction:                     preregister richer deployable root observables; do not increase model complexity first
```

Candidate missing observables remain hypotheses only. No feature was added
and no model was retrained.

## 9. Stop Boundary

No confirmation threshold selection, confirmation feature selection, new
simulator matrix, Phase 8, new feature, new selector, GNN, Transformer,
MCTS, dynamic search, RL, PPO, or GRPO was run.

## 10. Figures

- `figures/figure1_predicted_vs_realized_gain.png`
- `figures/figure2_coverage_gain_curve.png`
- `figures/figure3_oracle_headroom_concentration.png`
- `figures/figure4_feature_distance_vs_cross_regret.png`
- `figures/figure5_override_error_decomposition.png`
- `figures/figure6_feature_group_predictability.png`

## 11. Evidence Index

| Artifact | SHA-256 |
| --- | --- |
| `phase77_protocol.json` | `ac5834b2ea8b5c9a31665ef234238d3d822eb8efef98a81682f99818ca7f3b05` |
| `phase77_root_diagnosis_table.json` | `ee85fb3658262df88d208c19a5f07b88e22b129f3d04364b5333ee7245d563f0` |
| `phase77_gain_calibration.json` | `60f3c173fa5317db5587e02c101ac171b7648b3b6006502752a2fb670afa751f` |
| `phase77_coverage_gain.json` | `63a84e21fedc93ac43c2043ade2c4ace9c9f03ab14b3e2ed51e781b79082a93c` |
| `phase77_opportunity_concentration.json` | `6e0fe6b86d2e49092fe430a39e2e6a6b14829b1156f1af67a9b40ddb1536206d` |
| `phase77_override_error_decomposition.json` | `7722fc43a5e5c8a970bb7722e2094155c65f0173328471bf3de709ed991c5b95` |
| `phase77_confidence_analysis.json` | `0a9503c1e1420e40c3064ceeea7d8064056cd90b3fe22b428706b471d1bcae0f` |
| `phase77_nearest_neighbor_analysis.json` | `9797a6912d43ec2bfa91a62a6cca94141f0ec02502b59da2442f07ccf5312359` |
| `phase77_observability_analysis.json` | `97ace250b379cc41143eab356b4d3657cf8dc468d4ee8619314792bd6f0b8b6d` |
| `phase77_feature_group_analysis.json` | `439b09131fe74e773fec7927a7650418af92f8dce9ab81310262e1079e32ab51` |
| `phase77_route_verdict.json` | `fe50fb0020b1ad1a838f38db7f368b4d26d798ea83f7c2b8323ac072bdcd1f77` |
