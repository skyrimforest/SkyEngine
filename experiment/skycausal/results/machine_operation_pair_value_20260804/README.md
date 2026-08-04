# 机器故障工序-机器组合选择 Value Gate

日期：2026-08-04

状态：

- Coverage Gate：`PASSED`；
- Infrastructure Gate：`PASSED`；
- Value Gate：`NOT_PASSED`。

## 实验

clean commit：

```text
3ce248d3122ff6610587c5109ed9e79712ea1081
dirty=false
```

矩阵：

- `mfjs01/mk01/mfjs02/k2`；
- maze/random；
- seeds 0-4；
- low/medium/high；
- 40 clusters；
- 120 units；
- 360 terminal branches。

动作：

```text
wait_for_repair
physical_cost_single_operation_reassignment
physical_cost_operation_machine_reassignment
```

## Infrastructure Gate

| 检查 | 结果 |
|---|---:|
| runner errors | 0 |
| complete outcomes | 360/360 |
| invariant pass | 360/360 |
| disagreement clusters | 15 |
| agreement units | 78 |
| agreement physical hash mismatch | 0 |

Infrastructure Gate 全部通过。

## 主结果

主比较：

```text
固定最早工序 v3 makespan
- 全 operation-machine pair v3 makespan
```

只在 operation-disagreement cohort 上统计：

```text
42 units
15 independent clusters
21 win / 1 tie / 20 loss
mean improvement: -5.55
95% CI: [-24.17, 12.53]
```

Value Gate 未通过。

全 120 units：

```text
mean improvement: -1.94
95% CI: [-8.62, 4.38]
```

agreement cohort：

```text
78/78 makespan ties
78/78 physical hashes identical
```

说明实验差异确实只来自 operation-machine pair 选择。

## 实例异质性

| Instance | Units | Win/Tie/Loss | Mean | 95% CI |
|---|---:|---:|---:|---:|
| Kacem `k2` | 20 | 14/1/5 | +13.35 | [-13.43, 34.67] |
| Brandimarte `mk01` | 22 | 7/0/15 | -22.73 | [-43.00, -1.46] |

`mk01` 上全 pair 选择显著更差；不能用 `k2` 的正均值覆盖该失败。

## 预测校准

| Cohort | Mean predicted gain | Mean realized | Pearson | Sign accuracy |
|---|---:|---:|---:|---:|
| Overall | +33.21 | -5.55 | -0.116 | 50.0% |
| `k2` | +20.80 | +13.35 | +0.548 | 70.0% |
| `mk01` | +44.50 | -22.73 | -0.036 | 31.8% |

v3 在 `mk01` 上预测收益最大，但真实损失也最大，说明当前 job-tail 与机器外部性
估计不能跨实例迁移。

## Topology 与强度

| Subgroup | Mean improvement | 95% CI |
|---|---:|---:|
| maze | +0.26 | [-30.72, 30.71] |
| random | -10.35 | [-31.95, 9.38] |
| high | +0.14 | [-17.29, 17.07] |
| medium | -10.20 | [-34.27, 12.47] |
| low | -6.31 | [-31.23, 16.31] |

没有 topology 或 severity 子组通过 Value Gate。

## 相对等待

| Action | Mean improvement vs wait | 95% CI |
|---|---:|---:|
| 固定最早工序 v3 | -4.01 | [-16.32, 7.80] |
| 全 pair v3 | -5.95 | [-18.74, 6.86] |

两个固定触发改派动作均未优于等待。

## 结论

扩大为 operation-machine pair 提供了足够动作差异，但没有产生稳定价值。失败
原因不是样本无分歧、执行错误或 branch 污染，而是 v3 对不同 FJSP 结构的收益
映射方向不一致。

下一步只能做 `mk01` 与 `k2` 的物理误差分解，检查 job-tail propagation、候选机
插队外部性和跨 job 关键性遗漏；不得继续扩大动作范围或引入学习算法。

## 图

- `figures/machine_operation_pair_value.png`
- `figures/machine_operation_pair_value.pdf`

## 哈希

```text
raw.json:
0699cacf3600977ae76c1494637e0558c2305a3c72f9221ccaf6445719b724a2

raw.json.gz:
c482c85c52d54ceedbf088678bc1d14349d6482d81c0e5f9231ad329610a9f67

raw_manifest.json:
66ea88a81c447d51f94302fd6a4dda6cf1b75ce814875a4f05cf2e0a979b849f

analysis.json:
abbb63c096cbc106efdd1c8e2ae20c22a3691212c2ad7c0cacbd3c147a2c8355
```
