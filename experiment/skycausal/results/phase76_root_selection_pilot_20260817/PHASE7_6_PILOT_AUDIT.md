# Phase 7.6 Deployable Root Selection Pilot Audit

## 1. Status

```text
Phase:                              7.6 bounded pilot
Specification SHA-256:              5d53536750c2116ee10c5415c274b981e35ebbd399f2d6269ba046c403a1dc2c
Protocol fingerprint:               c81171664a45625e482a72fc4b313e22889d1db4fce10708a520c70dda893252
Independent root contexts:          36 / 36
Selected development futures/root:  NONE (K=8 failed)
Analyzed development futures/root:  8
Held futures/root:                  2
Four-action exact evaluations:      1440
Seed-29 semantic replay:            12 / 12
PILOT VERDICT:                      NO_GO_LABEL_STABILITY
FULL DEVELOPMENT AUTHORIZED:        NO
PHASE 8 AUTHORIZED:                 NO
STOP AND REVIEW:                    YES
```

This pilot tests future-stable initial solver selection followed by runtime
commitment. It does not test model predictability, dynamic reselection,
learned triggers, MCTS rescue, or Phase 8 performance.

## 2. Adaptive K

The frozen rule selects the smallest `K` for which at least 80% of roots
have top-two paired-difference Monte Carlo SE no greater than 1% of root
mean cost.

| K | Passing roots | Pass rate | Gate |
| ---: | ---: | ---: | --- |
| 4 | 23/36 | 63.889% | FAIL |
| 6 | 26/36 | 72.222% | FAIL |
| 8 | 28/36 | 77.778% | FAIL |

```text
Selected K:                          NONE (K=8 failed)
Expected-Q label stability:          EXPECTED_Q_LABEL_STABILITY=WEAK
Strict winner stability:             79.861%
Exact-tie-aware stability:           83.681%
Practical winner stability:          85.417%
Exact expected-Q ties:                24 / 36
Practical expected-Q ties:            25 / 36
```

## 3. Held-Future Stable Headroom

`Context-Best` is refit from Phase 7.6 development evidence only. The
Expected-Q action is selected using development futures only. Neither
selection rule accesses held outcomes.

The paired convention is:

```text
D = Expected-Q held cost - Context-Best held cost
negative D means Expected-Q is better
```

```text
Mean paired difference:              -2.333
Median paired difference:            0.000
95% paired bootstrap CI:             [-4.472, -0.639]
Better / tie / worse roots:           6 / 29 / 1

Mean stable relative gain:            2.128%
Median stable relative gain:          0.000%
95% paired bootstrap CI:             [0.541%, 4.086%]
Mean clairvoyant relative gain:       3.136%
Stable/clairvoyant headroom capture:  66.667%
Completion regressions:               0
Stable-headroom verdict:              DEPLOYABLE_ROOT_HEADROOM=GO
```

The frozen stable-headroom gate is PASS:

| Check | Result |
| --- | --- |
| Mean held relative gain > 0 | PASS |
| Strict global winner stability >= 0.50 | PASS |
| Completion regression = 0 | PASS |

The K=8 Expected-Q policy preserves positive held-future headroom and
captures 66.667% of the
same-set clairvoyant absolute headroom. Therefore the pilot does not support
a pure clairvoyance explanation. However, the adaptive-K precision failure
means these root labels do not satisfy the preregistered stability standard.
It also does not establish that a deployable feature model can recover the
Expected-Q action.

## 4. Predictability Boundary

```text
H(A*):                               0.944 bits
H(A* | workload):                    0.536 bits
H(A* | workload, topology):          0.000 bits
Model training performed:            NO
Fine-grained predictability claim:   NOT AUTHORIZED
```

The pilot has one independently generated root per workload-topology cell.
Therefore `H(A* | workload, topology)=0` mechanically. It cannot estimate
within-cell generalization, topology incremental value, model decision
regret, or model headroom capture.

## 5. Compute And Storage

```text
Calibration seconds/root-future-action: 2.237
Pilot simulated steps:                 177834
Pilot artifact size:                   6.983 MB
Projected full wall time at K=8: 4026.907 s
Projected full artifact size:          23.606 MB
Projected wall gate:                   PASS
Projected storage gate:                PASS
```

The projection includes the frozen 1.25 safety factor and six-worker cap.
It is below the 4-hour and 10 GB Phase 7.6 guardrails.

## 6. Integrity And Replay

```text
Stage-0 integrity:                    PASS
Unique root workloads:               36 / 36
Phase 7 workload overlap:            0
Unique future Tapes:                 360 / 360
Exact branch convergence:            PASS
Root unchanged after branches:       PASS
Terminal/MAX_STEPS coherence:        PASS
Atomic outcome count used:           360
Replay action-table equality:        12 / 12
Replay terminal-status equality:     12 / 12
Replay semantic-hash equality:       12 / 12
```

Replay selection used the 12 lowest canonical root-future identity hashes,
then reversed task order and all four action evaluation orders under
`PYTHONHASHSEED=29`. Outcome values were not used for case selection.

## 7. Pilot Decision

```text
EXPECTED_Q_LABEL_STABILITY:          WEAK
DEPLOYABLE_ROOT_HEADROOM:             GO
COMPUTE_PROJECTION:                  PASS
PILOT:                               NO_GO_LABEL_STABILITY

ROUTE 76-A CLAIRVOYANT-ONLY:         NOT SUPPORTED BY PILOT
ROUTE 76-B/C/D:                      NOT IDENTIFIABLE BEFORE MODEL DEVELOPMENT
```

The stable-headroom gate passes, but the adaptive-K gate fails at the frozen
maximum. Therefore the pilot does not satisfy the preregistered prerequisite
for the 216-context full development matrix. Increasing K beyond 8 or
changing the 80%/1% rule would require a new protocol, not an automatic
continuation. No model-training or Phase 8 authorization follows.

## 8. Required Stop

No remaining 180 full-development contexts were generated. No model was
trained. No grouped CV, feature ablation, dynamic reselection, trigger,
MCTS, Depth-2/Depth-3, RL/PPO/GRPO, or Phase 8 outcome was run.

## 9. Evidence Index

| Artifact | SHA-256 |
| --- | --- |
| `phase76_protocol.json` | `3f30275f2baa621dbf29c4429b96fe733eef466c75698e99e761f418f5c32165` |
| `phase76_feature_schema.json` | `013bd5a7786d0c5065f1e3363224360a71f351b768c64a92609086b7bd96d021` |
| `phase76_future_distribution.json` | `201ebad2de09bffd464481199bcafeed1c1516e639246bb69826d284cfd4e6c9` |
| `phase76_model_manifest.json` | `6d510e337ea75f6ae4a4219c8c6bad02fd2e9cba01100cf03c21278b4d9fe3b9` |
| `phase76_root_manifest.json` | `9f9678bd6de55aa6b7208f0c227f35857317e2e471cea2ec8e0f01d1ce813911` |
| `phase76_future_manifest.json` | `265a7466b3e365a0035ede938ebdcb6b893d2d93e5889afa57313545f0561a29` |
| `phase76_stage0_report.json` | `32e8cd2fbac5135fca2cc02c231889827c6c374520eda8f22cb46e40bee109e2` |
| `phase76_calibration.json` | `f23c2d20da3e582b677e0d5235e42233bd620bf6a5ee51a00a708804ba8fadd0` |
| `phase76_action_outcomes.json` | `6d2210efff969d2d4d55c6f43d2e9f97ed02a60ca84623e2add7bfe01de7ddc4` |
| `phase76_expected_q_targets.json` | `deb2b26e46f0fd3b702977bb944ddd006dbd683a1099635bdeaf684b5a973ba7` |
| `phase76_label_stability.json` | `97eb7c6230fe489ae91f7561d9084d42d1c8fdb649096197ddeac84884d74e6e` |
| `phase76_pilot_stable_headroom.json` | `c918e32d51f9701a7b0401286cf759608fb4dbe18611de357f3f497bb8eaf745` |
| `phase76_predictability_audit.json` | `b3a6b662303f0bf22ab6726f77121ad60e81e8b84836f535a615b1f87c18d23a` |
| `phase76_replay_report.json` | `30010b0601361649ff932c9878a38decde292ea110be31eb046c3455b6b22206` |
| `phase76_cost_report.json` | `b62406d0b076e2442d9ca60d08edb3ed10dc0d93d6bb7020fa17e86ecdc37deb` |
| `phase76_pilot_analysis.json` | `f969b3f46e6860225ae416c5d47b58f9f9ee6ec4ad7372ebd4ad4704379b7ef8` |
