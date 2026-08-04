# 机器故障全局 Makespan 关键性筛查协议

状态：projection v1/v2 均未通过 Gate，terminal 实验停止

日期：2026-08-04

## 一、问题

现有 v3 operation-machine pair 在不同实例上方向反转：

```text
k2:   mean +13.35
mk01: mean -22.73
```

`mk01` predicted pair gain 平均 `+44.50`，真实收益却为 `-22.73`。主要缺失是
局部 job completion 没有映射到全局 makespan 关键性。

## 二、新诊断

新增：

```text
global_makespan_projection
```

对 wait 和 reassignment 分支分别构造固定计划图：

- 节点：未承诺 PENDING operations；
- job edge：直接工序前后继与机器间运输；
- machine edge：按 branch-point 计划顺序排列；
- release：planned start、运输到达、机器修复和物理可用时间；
- duration：branch-specific machine processing time。

使用 max-plus 拓扑传播计算：

```text
projected completion of every operation
projected completion of every job
projected global makespan
```

估计收益：

```text
wait projected global makespan
- reassignment projected global makespan
```

如果图产生环、运输不可达或 selected operation 不可投影，返回结构化
`unavailable`，不得退化为旧 v3。

## 三、新互斥动作

历史对照：

```text
physical_cost_operation_machine_reassignment
```

新动作：

```text
global_makespan_operation_machine_reassignment
```

两个动作枚举完全相同的 eligible operation-machine pairs。前者最大化 v3 局部
物理收益，后者最大化 projected global makespan improvement。

## 四、在线可见量

允许：

- branch-point planned start/finish；
- planned job completion；
- planned global makespan；
- selected job planned slack；
- 其它 job planned completion maximum；
- 当前机器/运输/AGV 状态；
- 固定计划图的在线传播结果。

禁止：

- terminal makespan；
- realized improvement；
- no-event outcome；
- realized critical path；
- `current_operation_on_critical_path`；
- oracle action。

## 五、筛查矩阵

- `mfjs01/mk01/mfjs02/k2`；
- maze/random；
- seeds 0-4；
- low/medium/high；
- 40 clusters；
- 120 units。

运行：

```text
physical_cost_operation_machine_reassignment
global_makespan_operation_machine_reassignment
```

仅 eligibility-only。

## 六、已有 outcome 校准

新筛查中的历史 v3 pair 选择必须与已完成 terminal 实验中的 pair 选择一致。将其
global projection estimate 与已有 wait-vs-pair realized improvement 合并，
无需重跑 terminal。

Estimator Gate：

```text
coverage >= 95%
Pearson >= 0.30
sign accuracy >= 65%
每个样本数 >= 10 的实例 sign accuracy >= 50%
```

## 七、新动作 Coverage Gate

若要运行新 global action terminal：

```text
v3/global selection disagreement clusters >= 10
```

同时要求分歧覆盖至少两个实例和 maze/random；后两项作为报告项，不通过时不得
包装成跨实例结果。

## 八、停止条件

只有 Estimator Gate 与 selection disagreement Gate 同时通过，才运行 terminal
实验。

任一 Gate 失败：

- 保留诊断负结果；
- 不调整阈值；
- 不在相同 outcomes 上拟合权重；
- 不扩大动作范围；
- Causal、BNN、Offline RL 和 CBQ-IQL 继续阻塞。

## 九、projection v1 筛查与修复

v1 clean commit：

```text
0f5cf5d06a90e691a79e76ea9d0529fbe1698c07
dirty=false
```

结果：

```text
coverage: 92/120 = 76.7%
Pearson: 0.288
sign accuracy: 63.0%
selection disagreement clusters: 10
```

28 个 unavailable units 全部来自 `mk01`。根因是 v1 用：

```text
(planned_start, operation key)
```

重建机器顺序；`mk01` 存在大量相同 planned start，该任意 tie-break 与 job
precedence 合并后制造了原计划中不存在的环。

这属于 Infrastructure Gate 失败，不能解释为 estimator value 失败。projection
v2 改为使用 solver artifact 的权威：

```text
operation_order
```

只有被改派到新机器、未出现在该机器原顺序中的 selected operation，才按预计
开始时间插入。v1 原始结果保留，不覆盖；v2 使用独立结果目录复筛，Gate 不变。

## 十、projection v2 结果

v2 clean commit：

```text
ad1d47b
dirty=false
```

结果：

```text
coverage: 99/120 = 82.5%
Pearson: 0.288
sign accuracy: 60.6%
selection disagreement clusters: 11
```

分实例校准：

```text
k2:     Pearson +0.387, sign 56.7%
mfjs01: Pearson -0.682, sign 90.0%
mfjs02: Pearson +0.118, sign 33.3%
mk01:   Pearson +0.395, sign 66.7% (9 units)
```

v2 将 `mk01` 可校准数量从 2 提高到 9，但：

- coverage 仍低于 95%；
- overall Pearson 仍低于 0.30；
- overall sign accuracy 仍低于 65%；
- `mfjs02` sign accuracy 低于 50%。

selection disagreement Gate 单独通过：

```text
11 clusters
3 instances
2 topologies
```

Estimator Gate 未通过，因此不运行新动作 terminal experiment。按照停止条件，
不再在相同 120 outcomes 上修改计划投影或拟合权重。
