# 机器故障在线动作选择器回顾性筛选

状态：特征防泄漏 Gate 通过；改派估计器和选择器 Gate 未通过。

## 研究边界

本结果复用已被分析过的 60 个 paired units，因此属于
`retrospective_hypothesis_screen`，不是独立验证结果。

策略预测时只能读取 branch point 在线特征和 eligibility mask。terminal makespan
仅用于训练折拟合和测试折评分，不传给 `choose()`。

## 特征 Gate

- 在线特征：20 个；
- 禁止字段进入策略：0；
- 非有限数值：0；
- family、topology、seed、severity 仅用于分组和报告。

特征防泄漏 Gate：`PASSED`。

## 改派估计器校准

| 指标 | 结果 |
|---|---:|
| Mean estimated advantage | +4.47 |
| Mean realized improvement | -14.80 |
| Pearson correlation | -0.04 |
| Sign accuracy | 50.0% |
| MAE | 46.70 |

混淆：

- 预计正、真实正：12；
- 预计正、真实非正：21；
- 预计非正、真实正：9；
- 预计非正、真实非正：18。

当前在线估计几乎不能判断改派方向。估计器 Gate：`NOT_PASSED`。

### v2 诊断估计

v2 在不改变 treatment 的情况下增加 AGV empty travel、loaded travel、替代机器
future workload 和 successor slack：

| 指标 | v1 | v2 |
|---|---:|---:|
| Mean estimated advantage | +4.47 | +3.62 |
| Pearson correlation | -0.04 | +0.05 |
| Sign accuracy | 50.0% | 51.7% |
| MAE | 46.70 | 45.35 |

v2 advantage > 0 策略选择改派 38 次、等待 22 次，得到 15/22/23
win/tie/loss，mean `-4.93`，95% CI `[-19.12, 9.60]`。

v2 只有轻微改善，估计器 Gate仍为 `NOT_PASSED`。

## Leave-one-seed-out 结果

每折使用 4 seeds、48 units 拟合，在剩余 1 seed、12 units 上测试。

| 策略 | 动作选择 | Mean improvement | 95% CI | Win/Tie/Loss |
|---|---|---:|---:|---:|
| Estimated advantage > 0 | 改派 33、等待 27 | -6.77 | [-19.37, 6.20] | 12/27/21 |
| Fitted reassignment threshold | 等待 60 | 0.00 | [0.00, 0.00] | 0/60/0 |
| Fitted reassignment scope | 改派 24、等待 36 | +6.47 | [-0.75, 14.50] | 15/36/9 |
| Fitted scope/duration | 局部重调度 10、等待 50 | -3.70 | [-12.23, 5.00] | 4/50/6 |
| Fitted joint threshold | 局部重调度 10、等待 50 | -3.70 | [-12.23, 5.00] | 4/50/6 |

Scope 改派规则是唯一正均值策略，但 cluster-bootstrap CI 下界仍为负。没有策略
同时满足 mean improvement 为正且 CI 下界大于 0。选择器 Gate：
`NOT_PASSED`。

## 结论

当前仍处于基础机制修正阶段，但修复对象已从物理执行转为在线成本信号：

```text
物理动作和反事实可信
        ↓
在线成本估计失真
        ↓
透明规则无法泛化
```

下一步重点补齐时变拥堵、完整未来 workload、多后继 delay propagation 和计划
变更成本。估计器校准通过前，不增加决策树深度，也不启动 Causal、BNN 或 RL。

## 证据

- 输入：`machine_response_value_20260803/raw.json`；
- v2 诊断输入 SHA256：
  `4d0b6d68705652667b188a8b79c87c31c04e8735918f3db231ddb59e1510995f`；
- analysis SHA256：
  `25e4845e425e51783972e67a2fa2ce85d14be5033e6731c58bfe4db8ea8d1a2a`；
- 图：`figures/machine_response_selector_screen.{png,pdf}`。
