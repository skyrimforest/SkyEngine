# 机器故障改单工序 v3 成本估计结果

日期：2026-08-04

状态：

- Infrastructure Gate：`PASSED`；
- v3 raw Estimator Gate：`NOT_PASSED`；
- v3 leave-one-instance-out Gate：`NOT_PASSED`；
- Selector Value Gate：`NOT_PASSED`。

## 数据

开发实例：

- Fattahi `mfjs01`；
- Brandimarte `mk01`；
- Fattahi `mfjs02`；
- Kacem `k2`。

配置：

- maze/random；
- seeds 0-4；
- low/medium/high；
- 40 cases；
- 120 wait-vs-single-reassignment outcome units。

诊断从 clean commit 采集：

```text
6001b969b6063ba343eab62210e470c95e3c1d8c
dirty=false
```

## Infrastructure Gate

| 检查 | 结果 |
|---|---:|
| branch point | 40/40 cases |
| runner errors | 0 |
| diagnostic rows | 120/120 |
| v1 available | 120/120 |
| v2 available | 120/120 |
| v3 available | 120/120 |
| outcome merge | 120/120 |

v3 只计算诊断，没有改变候选工序、候选机器或 terminal treatment。

## 原始估计器比较

| Estimator | Pearson | Sign accuracy | MAE |
|---|---:|---:|---:|
| v1 operation completion | -0.064 | 46.7% | 43.64 |
| v2 local end-to-end | -0.068 | 48.3% | 45.27 |
| v3 physical cost | +0.268 | 53.3% | 51.78 |

v3 的相关性明显改善，但仍低于 `0.30`，且方向准确率远低于 `65%`。

## 正优势触发策略

规则：

```text
estimated advantage > 0 -> single_operation_reassignment
否则 -> wait_for_repair
```

| Estimator | Reassign / Wait | Mean | 95% CI | Win / Tie / Loss |
|---|---:|---:|---:|---:|
| v1 | 82 / 38 | -2.19 | [-11.26, 7.00] | 36 / 42 / 42 |
| v2 | 70 / 50 | -0.92 | [-9.64, 7.67] | 31 / 54 / 35 |
| v3 raw | 32 / 88 | +3.22 | [-1.86, 8.81] | 15 / 92 / 13 |
| v3 LOIO ridge | 78 / 42 | -6.33 | [-17.73, 4.19] | 30 / 46 / 44 |

v3 raw 是首个在 120 units 上得到正均值的物理成本估计器，但 CI 仍跨 0。

## 留一实例校准

固定模型：

```text
standardized ridge regression
ridge penalty = 10.0
fold = leave-one-FJSP-instance-out
```

模型仅输入五个物理分量，实例、family、topology、seed、severity 和 outcome 均不
进入模型。

总体结果：

```text
Pearson:      -0.199
Sign accuracy: 40.0%
MAE:          45.06
```

| Held-out instance | Pearson | Sign accuracy | MAE |
|---|---:|---:|---:|
| `k2` | -0.206 | 50.0% | 29.04 |
| `mfjs01` | -0.079 | 10.0% | 64.77 |
| `mfjs02` | +0.012 | 53.3% | 51.78 |
| `mk01` | +0.017 | 46.7% | 34.65 |

线性权重在实例间不稳定，不能冻结为在线选择器。

## v3 物理分量

| 分量 | Pearson |
|---|---:|
| Alternative-machine externality avoidance | +0.391 |
| Transport-duration advantage | +0.376 |
| Failed-machine externality advantage | +0.330 |
| Loaded-route congestion advantage | +0.249 |
| Job-completion advantage | -0.153 |

三个分量单独具有超过 `0.30` 的 pooled 相关性，但留一实例校准失败，说明相关
关系仍受实例结构影响，不能在本数据上继续搜索权重组合。

## 结论

v3 支持以下判断：

1. 完整机器外部性和运输差异确实比 v1/v2 的局部完工时间包含更多信号；
2. 当前固定物理公式尚不能可靠判断收益方向；
3. 基于相同 120 units 拟合线性权重不能跨实例泛化；
4. 当前 `single_operation_reassignment` 仍由 v1 选择候选机器，v3 只评估该
   候选。下一步应检查“候选机器选择错误”是否是信号上限，而不是继续调 selector
   权重。

Causal、BNN、Offline RL 和 CBQ-IQL 继续阻塞。

## 图

- `figures/machine_reassignment_estimator_v3.png`
- `figures/machine_reassignment_estimator_v3.pdf`

## 证据哈希

```text
raw.json:
3f6c40eb3ce2ae7eb3d466001c14af4802008429e8aaa67037c0901f92c2364f

raw.json.gz:
7ccea9b6236bdcc1bec2abffe6f3fb61a38abc651f594dc0595766b08da4f6c3

raw_manifest.json:
5fb043e61ad43daf1c7da81a2bf40850f9791ad3ae46a3429d7ab77e81bf7348

analysis.json:
5b04fc55fbf3fad814400f048c649590c11c4d1f28a24d5ff09355210fd16078
```
