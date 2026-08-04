# 机器故障全局 Makespan 关键性筛查

日期：2026-08-04

状态：

- projection v1 Infrastructure Gate：`NOT_PASSED`；
- projection v2 Estimator Gate：`NOT_PASSED`；
- 新动作 terminal experiment：`STOPPED_BY_PROTOCOL`。

## 修复内容

新增全局计划投影：

```text
global_makespan_projection
```

它在 branch point 联合传播：

- job 前后继；
- 机器计划顺序；
- 机器间运输；
- 机器维修和当前可用时间；
- 每个 job projected completion；
- projected global makespan。

新动作：

```text
global_makespan_operation_machine_reassignment
```

对全部 eligible operation-machine pairs 选择 projected global improvement
最大者。历史 v3 pair 动作保持不变。

## 工程验收

- 97 项 Docker SkyCausal 回归通过；
- terminal/oracle 字段不进入投影；
- 其它 job 主导 makespan 时，局部工序提前不产生伪全局收益；
- 图环、运输不可达和缺失计划结构化返回 unavailable；
- 新动作继续复用单工序 PlanRevision 和物理承诺规则。

## projection v1

clean commit：

```text
0f5cf5d06a90e691a79e76ea9d0529fbe1698c07
dirty=false
```

| 指标 | 结果 | Gate |
|---|---:|---:|
| Coverage | 76.7% | >=95% |
| Pearson | 0.288 | >=0.30 |
| Sign accuracy | 63.0% | >=65% |
| Selection disagreement clusters | 10 | >=10 |

28 个 unavailable units 全部来自 `mk01`。原因是按 planned-start tie 任意重建
机器顺序，制造了原计划不存在的 precedence cycle。

## projection v2

修复：

```text
使用 solver artifact 的 authoritative operation_order
```

clean commit：

```text
ad1d47b
dirty=false
```

结果：

| 指标 | v1 | v2 | Gate |
|---|---:|---:|---:|
| Coverage | 76.7% | 82.5% | >=95% |
| Pearson | 0.288 | 0.288 | >=0.30 |
| Sign accuracy | 63.0% | 60.6% | >=65% |
| Selection disagreement clusters | 10 | 11 | >=10 |

v2 提高了 `mk01` 可投影数量，但没有改善总体校准。

按实例：

| Instance | Count | Pearson | Sign accuracy |
|---|---:|---:|---:|
| `k2` | 30 | 0.387 | 56.7% |
| `mfjs01` | 30 | -0.682 | 90.0% |
| `mfjs02` | 30 | 0.118 | 33.3% |
| `mk01` | 9 | 0.395 | 66.7% |

`mfjs01` 虽然大多能正确判断“不要改派”，但估计幅度与真实收益负相关；
`mfjs02` 的方向判断接近反向。全局投影仍不能跨实例校准。

## 新动作覆盖

```text
28 disagreement units
11 independent disagreement clusters
3 FJSP instances
2 MAPF topologies
```

选择分歧 Gate 通过，但 Estimator Gate 未通过，因此不运行 terminal rollout。

## 结论

全局关键性修复消除了“局部 job 提前必然改善 makespan”的直接错误，但固定计划
图投影仍不足以模拟真实在线执行。主要剩余差异包括：

- 运输到达驱动的动态机器队列重排；
- 当前 committed operation 的完成传播；
- AGV 竞争导致的跨任务时序变化；
- 在线执行与原 CP-SAT operation order 的偏离。

按照冻结协议停止本路线，不继续在相同 outcomes 上调整投影或权重。

## 图

- `figures/machine_global_makespan_screen.png`
- `figures/machine_global_makespan_screen.pdf`

## 证据哈希

projection v1：

```text
raw.json:
f5af3718fcf6c72c5b32859b5676514aab903ae0189c459a047af1739cee6020

raw.json.gz:
a82e2e26e7e2aae47924e5ca2f0a40ab790fd41a0dd1b7052376a330a9c9d656

analysis.json:
ec699e06c5ed5ca6cb081157ef68e5883de582191880ad38c74f69c707dd6f6a
```

projection v2：

```text
raw.json:
038b0dc0c32ca307cf52f222e20fc4a84435bb15a19a707e96178e4db19738a7

raw.json.gz:
702d8f32524034d7acf1995fdbbbf8404921f9587c62b155e27efe1b6485adb8

raw_manifest.json:
3287f44a029de06f149c9d495349b0080f6a1a682bdf4efc318839f89e4fd456

analysis.json:
b01c5e746d47fd479b7e619f1356ae4d31b0c7ade251c73c62965c7aa0b47122
```
