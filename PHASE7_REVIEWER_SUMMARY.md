# Phase 7 Paper-Grade Evaluation Reviewer Summary

## 1. 审阅状态

本文档汇总 Phase 7 的当前正式证据、主要科学结论、完整性边界和运行成本。
它是供独立审阅使用的交接摘要，不替代尚未完成的最终审计文件
`PHASE7_PAPER_GRADE_EVALUATION_AUDIT.md`。

截至 2026-08-15：

```text
Phase 7 implementation:                         COMPLETE
Seed-11 canonical matrix:                       936 / 936 COMPLETE
Canonical pair completeness:                    PASS
Root immutability:                              PASS
Search-error audit:                             PASS
Outcome-coherence audit:                        PASS
Host regression:                                554 passed, 3 skipped
Docker regression:                              554 passed, 3 skipped
Host/Docker experiment fingerprint equality:    PASS
Seed-29 reversed-order replay:                   28 / 312 PARTIAL
Partial replay semantic equality:                28 / 28 PASS
Full cross-PYTHONHASHSEED replay:                INCOMPLETE
Final Phase 7 audit:                             NOT WRITTEN
Active Phase 7 processes:                        NONE
```

当前四项冻结 verdict 为：

```text
DYNAMIC_ORCHESTRATION_VALUE = NO-GO
SEQUENTIAL_DEPTH2_VALUE     = NO-GO
BUDGETED_SEARCH_EFFICIENCY  = WEAK
PAPER_READY                 = NO
```

简要结论：

> 冻结的 `Periodic-30 + Depth-2 MCTS + B=8` 方法没有获得 paper-grade
> 的端到端价值证据。Depth-2 和 MCTS allocation 均未产生增量价值，
> 而静态 Context-Best Fixed 与 Root-only One-Shot 是更简单、更强的对照。
> 唯一得到强支持的机制是 runtime continuity，即 warm KEEP 状态不能被
> cold reselection 替代。

## 2. 冻结研究问题

Phase 7 不发明新算法，只评估已有系统：

```text
Periodic-30
+ Depth-2 MCTS
+ B=8
+ H*=50
+ c=4.0
+ mean-value root selection
+ terminal leaf evaluation
+ warm KEEP / cold SWITCH
```

主要问题是：

1. 动态闭环 orchestration 是否优于固定策略和不搜索策略？
2. Depth-2 是否相对 Depth-1 提供增量价值？
3. MCTS allocation 是否优于 Uniform 或 Random？
4. 搜索频率和计算成本是否形成可接受的 Pareto 前沿？
5. 收益是否依赖未来故障？
6. runtime continuity 是否是必要机制？
7. 延迟和反事实计算量是否支持在线部署？

下列工作不在 Phase 7 授权范围：

```text
Causal-UCT
learned causal prior
learned trigger
RL / PPO / GRPO
neural value / neural MCTS
Depth-3 main method
new online search algorithm
Phase 8
```

## 3. 正式实验设计

### 3.1 统计单位

正式统计单位是独立 episode：

```text
6 workload families
x 6 topology families
x 2 state-local Tapes
= 72 episodes
```

每个 episode 对全部 13 个 policy 使用相同 workload、topology、初始
physical snapshot 和 ExogenousTape：

```text
72 episodes x 13 policies = 936 paired outcomes
```

### 3.2 Workload 与 topology

Workload families：

```text
small_sparse
medium_balanced
deep_chain
burst_priority
staggered_flow
transport_intensive
```

Topology families：

```text
wide_open
single_bottleneck
dual_corridor
asymmetric_placement
central_hub
long_haul
```

### 3.3 Tape composition

```text
no_failure                     36
processing_variation           18
transport_obstacle              6
future_agv_recovery             6
combined_transport_recovery     6
```

按“无未来 machine/AGV failure”的冻结定义，no-failure 子集为
`60 / 72 = 83.33%`。

### 3.4 Policies

```text
never_current
best_fixed
context_best_fixed
one_shot_mcts_b8
periodic30_depth1_mcts_b8
periodic30_uniform_b8
periodic30_mcts_b8
periodic30_random_b8
periodic10_mcts_b8
periodic20_mcts_b8
periodic40_mcts_b8
always_mcts_b8
periodic30_stateless_mcts_b8
```

`best_fixed` 和 `context_best_fixed` 只使用冻结 development evidence。
`context_best_fixed` 仅按静态 workload family/scale 映射，不使用在线特征。

## 4. Outcome 与完整性契约

### 4.1 非终局 outcome

正式运行发现部分策略在 `terminal_max_steps=520` 内不能终局。丢弃这些
episode 会产生选择性缺失，因此 v2 协议显式保存：

```text
terminal_status = MAX_STEPS
terminal_makespan = null
evaluation_makespan = initial_step + terminal_max_steps + 1000
```

统计报告严格区分：

```text
completion rate
terminal-only makespan
penalized closed-loop cost
```

所有 paired bootstrap、better/tie/worse 和 Pareto 比较使用完整配对的
`evaluation_makespan`。罚值不被表述为真实 terminal makespan。

### 4.2 v1 到 v2 的修复

首轮 runner 将任何非终局 outcome 当成 hard exception，导致策略失败
不能被保存，并且 `ProcessPoolExecutor` 在主线程停止消费结果后仍继续
执行已排队任务。该行为不满足正式审计要求。

修复内容：

1. 将合法 `MAX_STEPS` 保存为 censored policy outcome。
2. 对 terminal/status/cost 不一致继续 fail closed。
3. search error、root mutation 和配对缺失继续作为 hard failure。
4. 并行 runner 改为最多 `workers` 个 in-flight futures。
5. protocol schema 升级为 v2，并生成新 experiment fingerprint。
6. 旧首轮结果不进入正式证据，v2 canonical 从零执行。

修复后使用一个真实 stateless episode 验证：

```text
terminal_status:          MAX_STEPS
terminal_makespan:        null
evaluation_makespan:      1520
optimization searches:    17
rollouts:                 136
simulated steps:          61,928
root unchanged:           true
artifact integrity:       PASS
```

### 4.3 Canonical integrity

Seed-11 canonical：

```text
Expected rows:                 936
Accepted rows:                 936
Terminal rows:                 870
MAX_STEPS rows:                 66
Overall completion rate:    92.95%
Duplicate pairs:                 0
Missing pairs:                   0
Unexpected pairs:                0
Invalid outcomes:                0
Root mutations:                  0
Search errors:                   0
```

其中 66 个 `MAX_STEPS` 主要来自：

```text
periodic30_stateless_mcts_b8: 54
periodic30_random_b8:           9
always_mcts_b8:                 1
periodic10_mcts_b8:             1
best_fixed:                     1
```

## 5. 主要结果

所有 cost 均为越低越好。下表的 mean closed-loop cost 包含明确的
`MAX_STEPS` 罚值；completion 为真实终局率。

| Policy | Mean cost | Completion | Mean simulated steps |
| --- | ---: | ---: | ---: |
| Context-Best Fixed | 108.264 | 100.00% | 0 |
| One-Shot MCTS B=8 | 110.667 | 100.00% | 1,146 |
| Uniform B=8, P30 | 122.667 | 100.00% | 3,463 |
| Depth-1 MCTS B=8, P30 | 123.500 | 100.00% | 1,580 |
| MCTS B=8, P40 | 125.861 | 100.00% | 2,082 |
| MCTS B=8, P20 | 126.056 | 100.00% | 5,123 |
| **Frozen proposed P30** | **127.514** | **100.00%** | **3,027** |
| Never Current | 129.847 | 100.00% | 0 |
| Best Fixed | 131.486 | 98.61% | 0 |
| Always MCTS B=8 | 146.847 | 98.61% | 11,778 |
| Random B=8, P30 | 314.125 | 87.50% | 10,981 |
| Stateless MCTS B=8, P30 | 1,178.000 | 25.00% | 51,306 |

注意：`best_fixed` 的 mean cost 被一个 `MAX_STEPS` episode 强烈影响。
其 terminal-only mean makespan 为 `111.930`。因此不能只看
Proposed 对 Best Fixed 的算术平均差，必须同时查看 median、
better/tie/worse 和 Context-Best 对照。

## 6. Paired 统计结论

差值定义为：

```text
method cost - baseline cost
```

负值表示 Proposed 更好，正值表示 Proposed 更差。

| Comparison | Mean difference | 95% paired bootstrap CI | Better/Tie/Worse | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Proposed vs Never | -2.333 | [-5.167, 1.361] | 34 / 36 / 2 | 小幅均值改善，不显著 |
| Proposed vs Best Fixed | -3.972 | [-45.459, 19.445] | 17 / 1 / 54 | 被单个 baseline 非终局主导，不显著 |
| Proposed vs Context-Best | +19.250 | [14.569, 24.653] | 11 / 1 / 60 | Proposed 显著更差 |
| Proposed vs One-Shot | +16.847 | [11.805, 22.417] | 9 / 10 / 53 | Receding search 显著更差 |
| Depth-2 vs Depth-1 | +4.014 | [0.958, 8.028] | 0 / 64 / 8 | Depth-2 无增量价值且显著更差 |
| MCTS vs Uniform | +4.847 | [1.208, 9.556] | 1 / 62 / 9 | MCTS allocation 显著更差 |

### 6.1 Dynamic orchestration

Proposed 相对 Never 的平均改善为 `2.333`，但置信区间跨 0。72 个
episode 中有 36 个完全持平，只有 34 个更好；两个反例的损失分别达到
`59` 和 `91`。现有证据不支持稳定的动态 orchestration 主张。

### 6.2 Sequential depth

Depth-2 相对 Depth-1：

```text
Mean cost difference:       +4.014
95% CI:                     [0.958, 8.028]
Depth-2 better episodes:      0 / 72
Depth-2 mean sim steps:       3,027
Depth-1 mean sim steps:       1,580
```

Depth-2 约使用 1.92 倍反事实计算，却没有任何 episode 优于 Depth-1。

### 6.3 Search backend

MCTS 与 Uniform 在 62 个 episode 上相同，但 MCTS 仅 1 个 episode 更好，
9 个更差，最差差值为 `+106`。MCTS tree allocation 没有获得正式支持。

Random 的完成率仅 `87.5%`，mean cost 为 `314.125`，不能作为可靠替代。

### 6.4 Frequency 与 Pareto

经验 Pareto 前沿仅包含：

```text
never_current
periodic40_mcts_b8
```

Proposed P30 被 P40 同时以更低 mean cost 和更少 simulated steps 支配：

```text
P30: cost 127.514, simulated steps 3,027
P40: cost 125.861, simulated steps 2,082
```

P10 与 Always 产生相同语义结果，mean cost 为 `146.847`，但计算量约为
P30 的 3.89 倍，并各有一个非终局 outcome。

### 6.5 No-failure subset

60 个 no-failure episode 上，Proposed 相对 Never：

```text
Mean difference:       -2.467
95% CI:                [-5.800, 2.017]
Better/Tie/Worse:      31 / 27 / 2
```

收益仍不显著，因此不能将主结果解释为“不发生故障时稳定有效”。

### 6.6 Runtime continuity

Warm/stateful Proposed 与 stateless cold-reselection：

| Metric | Warm/stateful | Stateless |
| --- | ---: | ---: |
| Completion | 72 / 72 | 18 / 72 |
| Mean closed-loop cost | 127.514 | 1,178.000 |
| Mean simulated steps | 3,027 | 51,306 |
| Mean search calls | 3.79 | 13.97 |
| Mean switches | 0.54 | 11.36 |

Paired mean difference为 `-1050.486`，95% CI 为
`[-1176.723, -917.566]`。

这项结果强烈支持：

> warm runtime continuity 是系统正确性和效率的重要组成部分。

它不支持：

> Depth-2 MCTS 动态 orchestration 本身有效。

continuity 是必要工程语义，不能被当作 MCTS 搜索算法的贡献。

## 7. Scaling 与延迟

Proposed 的 decision latency：

```text
Overall p50:     54.7 ms
Overall p90:     34.6 s
Overall p95:     59.2 s
Maximum:         146.7 s
```

按 workload scale：

```text
Small p95:        2.45 s
Medium p95:      30.62 s
Large p95:       76.90 s
```

这些 wall-clock 值来自 6-worker 并行 benchmark，受到本机资源竞争影响，
不应直接解释为单请求生产延迟。更稳定的主要 compute metric 是
counterfactual simulated physical steps。不过，large-scale 的数量级仍然
足以否定当前实现的实时部署准备度。

Scale 分析显示：

```text
Largest relative gain scale: medium
Weakest relative gain scale: large
```

## 8. Verdict 与 Gate

```text
Gate 1: Proposed vs Best Fixed          FAIL
Gate 2: Depth-2 vs Depth-1              FAIL
Gate 3: Empirical Pareto                FAIL
Gate 4: No-failure positive gain        FAIL
Gate 5: Runtime continuity              PASS
```

因此：

```text
DYNAMIC_ORCHESTRATION_VALUE = NO-GO
```

原因不是 Proposed 完全没有局部收益，而是其总体收益不显著、存在大幅反例，
并且显著弱于 Context-Best Fixed 和 One-Shot。

```text
SEQUENTIAL_DEPTH2_VALUE = NO-GO
```

Depth-2 相对 Depth-1 计算量接近翻倍，正式 paired 结果反而显著更差。

```text
BUDGETED_SEARCH_EFFICIENCY = WEAK
```

P40 位于经验 Pareto 前沿，说明预算化搜索存在局部 cost-benefit 信号；
但冻结的 P30、Depth-2 和 MCTS backend 均没有通过。

```text
PAPER_READY = NO
```

当前证据不能支持“冻结动态 orchestration 方法在 held-out 条件下稳定有效”
的论文主张。

## 9. Cross-seed Replay 状态

冻结 replay 计划为：

```text
24 episodes x 13 policies = 312 rows
PYTHONHASHSEED=29
reverse execution order
```

该运行因耗时被人工停止。停止后实际原子提交 28 行：

```text
Completed replay rows:              28 / 312
Matching canonical semantic hashes: 28 / 28
Mismatches:                           0
Fingerprint mismatches:               0
Replay report:                 NOT GENERATED
```

因此可以陈述：

> 已完成的 28 个 seed-29/reversed-order replay rows 全部逐行复现。

不能陈述：

> 完整 24 x 13 cross-seed replay 已通过。

科学 NO-GO 结论已由完整 seed-11 paired matrix 给出，但 paper-grade
determinism audit 仍然不完整。

## 10. 运行成本复盘

936-row canonical 的累计 decision latency 约为 `132.24 worker-hours`。
它不是 21 小时 wall-clock 的直接等价量，但可以用于定位成本来源：

| Policy | Worker-hours | Share |
| --- | ---: | ---: |
| Stateless continuity | 87.30 | 66.0% |
| Random | 14.16 | 10.7% |
| P10 MCTS | 9.90 | 7.5% |
| Always MCTS | 9.85 | 7.5% |
| P20 MCTS | 3.54 | 2.7% |
| Uniform P30 | 2.44 | 1.8% |
| Proposed P30 | 2.13 | 1.6% |
| P40 MCTS | 1.45 | 1.1% |
| Depth-1 P30 | 0.90 | 0.7% |
| One-Shot | 0.55 | 0.4% |

核心 Proposed 本身不是主要瓶颈。66% 的成本来自 full-scale stateless
continuity ablation；Random、P10 和 Always 又占约 25.7%。

后续正式实验应使用强制分级门禁：

1. 先用 6 个严格分层 episode 做 ETA calibration。
2. 预计超过 2 小时或 10 GB 时必须暂停并获得人工确认。
3. 先跑 Core Gate：Fixed、Never、One-Shot、Depth-1、Uniform、P30、P40。
4. Core Gate 通过后才运行 P10、P20、Always、Random。
5. Stateless continuity 单独使用 12 或 24 个严格分层 episode。
6. Replay 只覆盖可能受 hash/order 影响的搜索 policies。
7. 按预计耗时从长到短调度，减少最后少数 long-tail futures。

若坚持原始 `72 x 13 + 24 x 13 replay`，则只能通过 transition cache、
日志降载、artifact 去重和更多机器缩短 wall-clock，不能在不修改协议的
情况下声称等价地减少实验量。

## 11. 审阅人应重点检查

1. v2 的 `MAX_STEPS` 罚值和完整配对统计是否可接受。
2. `best_fixed` 单个非终局对 mean difference 的影响是否被充分披露。
3. Context-Best 的 development-only selection 与静态映射是否无在线泄漏。
4. Depth-1 是否严格只有一次 intervention，未将 Depth-2 重命名。
5. One-Shot 是否只在 root 调用一次。
6. Warm KEEP、cold SWITCH、evaluation-only RESTART 的语义是否正确。
7. simulated steps 是否应作为主 compute metric，wall-clock 只作为辅助。
8. 28-row partial replay 是否足以关闭当前 NO-GO，或仍要求完整 determinism
   audit 后才能正式封存 Phase 7。

## 12. 证据索引

Canonical result directory：

```text
experiment/skycausal/results/phase7_paper_grade_v2_20260815/
```

Partial seed-29 replay：

```text
experiment/skycausal/results/
phase7_paper_grade_v2_hashseed29_replay_20260815/
```

关键 machine-readable artifacts：

```text
phase7_protocol.json
phase7_episode_manifest.json
phase7_method_manifest.json
phase7_baseline_manifest.json
phase7_closed_loop_records.json
phase7_result_manifest.json
phase7_run_report.json
phase7_analysis.json
main_results.json
paired_statistics.json
depth_ablation.json
backend_ablation.json
frequency_frontier.json
no_failure_analysis.json
continuity_ablation.json
scaling_analysis.json
latency_profile.json
mechanism_summary.json
explanation_cases.json
paper_tables.json
figure_manifest.json
```

Canonical identifiers：

```text
Experiment fingerprint:
e745291d881723b45226a0593ef4ad1fc712fb57aab344d0a512fe01a11ecb13

Canonical records semantic hash:
30830d98a5dc691bf719781d9b78c26b6acc062a69125e7bd90f5b7842f0c178

Analysis hash:
46c52bb6c0184de82f5ab5520bba55b757490f3efa5455be94ff698057e67065
```

六张主图位于：

```text
experiment/skycausal/results/phase7_paper_grade_v2_20260815/figures/
```

已知展示问题：Figure 2 中 P10 与 Always 的语义结果和坐标完全相同，
两个文本标签发生重叠。该问题不影响 underlying JSON、paired statistics
或 verdict，但在论文级排版前需要修正。

## 13. 建议审阅结论

建议将当前证据分成两层接受：

```text
Substantive scientific conclusion: ACCEPT AS NO-GO
Paper-grade determinism closure:   INCOMPLETE
```

建议停止对冻结 Depth-2 MCTS 主方法的继续扩展，不启动 Phase 8，也不进行
结果驱动的 algorithm rescue。若后续目标是形成可部署的简化系统，应另行
授权评估：

```text
Context-Best Fixed
Root-only One-Shot
Depth-1 or Uniform as diagnostic baselines
```

这些方向不能被当前 Phase 7 结果自动升级为新主方法，需要新的预注册协议。
