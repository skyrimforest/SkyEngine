# 机器故障单工序改派候选机器排序筛查结果

日期：2026-08-04

状态：

- Infrastructure Gate：`PASSED`；
- Candidate Coverage Gate：`NOT_PASSED`；
- Terminal Value Experiment：`STOPPED_BY_PROTOCOL`。

## 修复内容

保留历史动作：

```text
single_operation_reassignment
```

其候选机器仍由 v1 局部预计完工时间选择。

新增互斥动作：

```text
physical_cost_single_operation_reassignment
```

新动作对同一 eligible operation 的全部健康可达候选机器计算 v3 物理成本，
选择 estimated reassignment advantage 最大的机器。两个动作只允许目标机器
不同。

## 工程验收

- 87 项 Docker SkyCausal 回归通过；
- v1 历史选择语义未改变；
- v3 全候选 unavailable 时结构化返回 `not_applicable`；
- v1/v3 operation scope 保持一致；
- v3 tie-break 确定性；
- PlanRevision 可激活 v3 选择的机器；
- 热力图写入底层 `_penv(env)`，无 Gym wrapper shadow state。

## 正式筛查

实验 commit：

```text
87d1a36a9e1312d5013232f5a402764a4adad9f6
dirty=false
```

矩阵：

- `mfjs01/mk01/mfjs02/k2`；
- maze/random；
- seeds 0-4；
- low/medium/high；
- 40 independent clusters；
- 120 severity units。

结果：

| 检查 | 结果 |
|---|---:|
| branch-point cases | 40/40 |
| paired eligibility units | 120/120 |
| runner errors | 0 |
| missing pairs | 0 |
| ineligible pairs | 0 |
| operation-scope mismatch | 0 |
| multi-candidate clusters | 25/40 |
| v1/v3 disagreement clusters | 6/40 |

按实例：

| Instance | Multi-candidate | Disagreement |
|---|---:|---:|
| Fattahi `mfjs01` | 0 | 0 |
| Brandimarte `mk01` | 5 | 1 |
| Fattahi `mfjs02` | 10 | 3 |
| Kacem `k2` | 10 | 2 |

6 个分歧 clusters 覆盖 3 个实例和 maze/random 两类 topology。v3 相对 v1
候选的平均预测优势为 `19.50`，但这是 estimator 自身预测，不是 terminal
makespan 改善。

## Gate 判定

预注册要求：

```text
multi-candidate clusters >= 15
disagreement clusters >= 10
disagreement instances >= 2
disagreement topologies >= 2
```

实际只有 disagreement clusters 未通过：

```text
6 < 10
```

三个 severity 在同一 cluster 中选择完全相同，因此 18 个 disagreement units
只有 6 个独立样本，不能按 18 个样本做 bootstrap。

## 结论

候选机器排序机制已经修复并可执行，但当前开发矩阵中 v1/v3 选择高度一致。
按照预注册停止条件，不运行只有 6 个独立分歧样本的 terminal Value Gate，也不
事后降低门槛。

这排除了“仅替换目标机器排序就能形成稳定论文增益”的当前证据。下一轮若继续
修基础机制，应检查的是 operation-machine pair 选择，而不是继续调整 v3 机器
排序权重。

## 图

- `figures/machine_candidate_ranking_screen.png`
- `figures/machine_candidate_ranking_screen.pdf`

## 证据哈希

```text
raw.json:
374381943ad0cba882b06b5f6afa6a481b02af5707bbb623c999867adea161d9

raw.json.gz:
b76556a8e3bb4fb90641db6111b4465065544f6d77edce6233f05eeccbe24425

raw_manifest.json:
74f84e211b6c7e0e06318e4246192d12f57c0a4a47f7ac4457e8b62d908e1746

analysis.json:
992757caf7877a54460b26036bc7984b415bbdeb4a2b183ec0fb464ddf81e23b
```
