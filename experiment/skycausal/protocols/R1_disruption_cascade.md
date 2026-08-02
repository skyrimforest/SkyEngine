# R1 多源扰动与跨层级联验证协议

状态：`COMPLETED__NOT_PASSED`

执行提交：`a03db7a49b43d60295655f0189f3d9b3e0e6fc7d`

术语更新：后续统一使用 `Recovery Level L0-L4`。本协议执行时使用的历史标签
`U0-U3` 与 `L0-L3` 一一等价。为保持结果 JSON、manifest 和图表哈希不变，
第 10 节正式结果保留历史 `U` 标签。

## 1. R1 只回答什么

R1 验证机器故障、AGV 故障和临时道路封锁是否会沿

`资源/路网异常 -> 运输或加工延迟 -> 机器饥饿 -> 实际关键路径 -> 终端交付`

传播，并比较无需学习的分层恢复动作。R1 不训练 BNN、因果模型或 RL，
也不把相关性事件链表述为已识别的因果效应。

## 2. 冻结的交期规则

每个实例、地图和布局种子先运行无扰动参考轨迹。作业交期固定为：

`due_j = ceil(1.10 * C_j_ref)`

其中 `C_j_ref` 是该作业在无扰动参考轨迹中的实际完成时刻。所有扰动和恢复
分支复用同一组交期。参考轨迹未完成时，该 case 不进入交付指标统计。

该规则只用于 R1 内部的 paired delivery comparison，不宣称代表某一行业订单
分布。后续泛化实验必须单独改变 tightness factor。

## 3. 分支点与共同外生随机数

1. 先计算无扰动实际关键链和 makespan。
2. 将无扰动 makespan 作业的工序链作为目标链，并从
   `floor(0.70 * makespan_ref)` 开始搜索。
3. 机器故障取目标链上第一个实际加工且存在健康可选机器的状态。
4. AGV 与道路扰动取目标链 loaded leg 上最后一个仍可干预的状态；道路单元还
   必须位于 solver 当前缓存执行路径上。
5. 冻结完整环境、事件、solver 和 RNG 状态。
6. 在该状态上注入一个确定目标、确定持续时间的事件。
7. Recovery Level L0-L3 从同一个快照开始，使用相同加工时长和后续异常随机流。
8. 每个 case 记录 snapshot hash、事件目标、动作日志和终端 trace hash。

## 4. 扰动强度

| 扰动 | Low | Medium | High |
|---|---:|---:|---:|
| machine breakdown | 5 | 15 | 30 |
| AGV breakdown | 5 | 15 | 30 |
| temporary road blockage | 5 | 12 | 24 |

持续时间单位均为离散环境步。道路单元必须为自由单元、非机器/AGV 当前占用单元，
且封锁后保持自由区域连通。

## 5. Recovery Level

- `L0`（legacy `U0`）：不追加恢复动作；保留运行时必需的安全控制。
- `L1`（legacy `U1`）：L0 + 立即废弃路径缓存并从当前状态重新规划。
- `L2`（legacy `U2`）：L1 + 对故障 AGV 上未完成运输执行物料交接和 AGV 重分配。
- `L3`（legacy `U3`）：L2 + 对受影响的未完成工序执行 partial schedule repair。
- `L4`：从当前 residual problem 触发生产、AGV 分配和路径的 joint full
  rescheduling；R1 尚未实现，不得混入历史结果。

L2 的物料交接点固定为故障 AGV 当前单元，只在健康空闲 AGV 到交接点的 BFS
距离小于剩余维修时间时执行。历史 L3 采用保守 restart 语义：已经发生的加工进度不
抵扣替代机器加工时长；只在“运输到替代机 + 完整重启加工”小于“剩余维修 +
原机剩余加工”时迁移。不存在健康可选机器或成本门槛不通过时不得伪造恢复。

动作代价必须同时报告：route replan 次数、AGV reassignment 次数、machine
reassignment 次数、migrated operation 次数和 schedule nervousness。

## 6. 指标与级联证据

主要终点：

- terminal makespan；
- total weighted tardiness；
- on-time delivery rate；
- job completion rate；
- 相对 L0 和无扰动 twin 的 paired loss。

机制指标：

- loaded/empty transport delay；
- inbound starvation area；
- operation material lateness；
- processing interruption area；
- 实际关键路径上的受扰工序和饥饿时间；
- disturbance 到第一项下游影响的时间差。

仅当时间顺序、operation/transfer identity 和实际关键路径三者均可追溯时，才将
事件标记为 `auditable_cascade=true`。

## 7. 实验矩阵

阶段 A 使用进程内 reservation A* 完成全部 case screening：

- FJSP family：Brandimarte、Fattahi；
- topology：maze、random；
- disruption：machine、AGV、road；
- severity：low、medium、high；
- recovery：L0、L1、L2、L3；
- layout/exogenous seed：至少 5 个。

独立 local A* 仅作为失败诊断对照：预实验中 J10 maze 无扰动轨迹在 1500 步仍未
完成，因此不进入要求 95% completion 的主 Gate。

阶段 B 使用 LG-LaCAM rolling MAPF 复核阶段 A 中 high-severity 的代表性 case，
至少覆盖两个 FJSP family、两个 topology 和三类扰动。

## 8. 预注册验收条件

R1 通过必须同时满足：

1. 至少 95% 的正式 episode 完成，失败不得静默丢弃。
2. 三类扰动均至少有一个 `auditable_cascade=true` 的 case。
3. 扰动相对无扰动 twin 的 makespan 或 TWT paired loss 在至少两个 topology
   和两个 FJSP family 上为正。
4. 对每类扰动，其最小充分恢复层级相对下一低层级在主要终点上产生正向 paired
   改善，且 paired bootstrap 95% CI 下界大于 0：
   - road：L1 对 L0；
   - AGV：L2 对 L1；
   - machine：L3 对 L2。
5. 结论在 LG-LaCAM 复核集方向一致。

任一条件未满足时，R1 状态必须保持 `NOT_PASSED`，不得进入因果估计或 RL。

## 9. 允许与禁止的表述

R1 通过后允许表述：

- 扰动在当前受控基准中产生了可审计的跨层级联；
- 分层恢复范围会改变终端结果；
- 更高层恢复动作存在进一步研究价值。

R1 仍不允许表述：

- 已识别真实工业系统中的因果效应；
- learned intervention policy 优于 baseline；
- BNN、CATE 或 offline RL 已被证明必要。

## 10. 正式验收结果

正式证据：

- `results/r1_cascade_20260802/`
- `figures/r1_cascade_20260802/r1_hierarchical_recovery_ci.png`

主 screening 共得到 17 个有效 case、540 个完成 episode；另有 3 个
Brandimarte/maze case 因 reservation A* 找不到 prioritized plan 而结构化失败。
加入两组 LG-LaCAM high-severity 复核后，共分析 564 个完成 episode。

三类扰动都出现了可审计级联：

- machine breakdown：153 个 episode；
- AGV breakdown：102 个 episode；
- temporary road blockage：79 个 episode。

分层恢复的 paired makespan 结果：

| 对比 | Mean improvement | Bootstrap 95% CI | W/T/L |
|---|---:|---:|---:|
| Road U1 - U0 | +0.43 | [0.30, 0.57] | 19/25/0 |
| AGV U2 - U1 | -1.59 | [-3.05, -0.50] | 0/26/18 |
| Machine U3 - U2 | -8.89 | [-14.21, -4.08] | 7/23/23 |

LG-LaCAM 两组复核方向一致：道路 U1 为正，AGV U2 和 machine U3 为负。

因此 R1 只支持“多源扰动存在跨层级联”和“固定扩大恢复范围可能有害”，不支持
当前 U1/U2/U3 嵌套动作满足单调收益。由于 hierarchy CI、solver error 和
target coverage 三项未通过，R1 状态为 `NOT_PASSED`，R2、Causal 和 RL 保持
阻塞。下一步应先改进有选择的 U2/U3 action proposal，而不是训练策略。
