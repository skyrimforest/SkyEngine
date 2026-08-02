# Recovery Level 与在线 FJSP 反事实架构计划

状态：`AWAITING_USER_APPROVAL`

本文只冻结术语、架构和验收顺序。用户批准前不实现 gateway，不修改 FJSP
镜像，不启动新一轮 R1/R2 实验。

## 1. 统一术语

前沿工作常用 `schedule repair`、`partial rescheduling`、
`event-driven/reactive rescheduling`、`full rescheduling` 和
`rescheduling scope selection`。本项目使用统一上位概念：

| Recovery Level | 恢复动作 | 对应前沿术语 |
|---|---|---|
| L0 | 不追加恢复 | no-response / neglect |
| L1 | MAPF 路径修复 | route repair / replanning |
| L2 | AGV/物料重分配 | transport reassignment |
| L3 | 局部排程修复 | schedule repair / partial rescheduling |
| L4 | 生产-物流联合完全重调度 | full / joint rescheduling |

简称固定为 `L0-L4`，不用 `RL0-RL4`，避免与 Reinforcement Learning 混淆。
历史 JSON、manifest 和图中的 `U0-U3` 不重写；分析层只增加
`Ux -> Lx` 兼容映射。

## 2. 在线 FJSP 的正确语义

系统不维护一个固定不变的初始序列，而是维护计划版本链：

```text
初始求解 -> V0
事件 e1 -> 按 Recovery Level 继续 V0 或生成 V1
事件 e2 -> 按 Recovery Level 继续 V1 或生成 V2
...
```

每次扰动、偏差或周期触发都允许调用在线 FJSP。快照保存的是“当前物理状态 +
当前计划版本 + 执行游标 + 历史版本”，不是只有 V0。

## 3. 计划版本

新增 `PlanRevision`：

```text
revision_id
parent_revision_id
created_at
trigger_event
recovery_level
input_state_hash
solver/image/config/seed
frozen_operations
reschedulable_operations
machine assignments
operation sequence
planned start/end
transfer requests
output_hash
```

`GridFactoryEnv.get_state()` 保存当前 revision、revision ledger 和本地执行游标。
fork 后各分支从同一 revision 开始，但可以生成各自的新 revision。

## 4. 任意时刻的 residual problem

在线重调度不把原始实例从头求解，而是构造当前时刻的
`ResidualFJSPProblem`：

- 已完成工序：移出待求解集合；
- 正在加工工序：冻结机器和已发生进度，记录剩余时间；
- 已运输/排队物料：记录当前位置、release time 和目标机器；
- 未开始工序：保留 precedence、候选机器和加工时间；
- 故障机器：记录不可用区间或移除候选；
- 机器队列：记录已承诺任务和最早可用时间；
- 当前时间、due date、扰动和共同外生 seed。

L3 只开放受影响邻域，冻结其余决策；L4 开放全部未开始工序，并在 FJSP
输出后重新运行 assigner 和 MAPF。

## 5. 统一 FJSP Gateway

新增 `OnlineFJSPGateway`：

```text
reschedule(
    residual_problem,
    recovery_level,
    frozen_operations,
    solver_name,
    seed,
) -> PlanRevision
```

现有 CP-SAT、DE、PSO、DRL 镜像继续使用 `/init`、`/plan`、`/reset`。
gateway 负责：

1. 将 residual problem 转成镜像输入；
2. 调用镜像并收集完整新计划；
3. 规范化为 `PlanRevision`；
4. 缓存请求、响应、image digest 和 hash；
5. fork 恢复时直接恢复 revision，不依赖容器内部全局游标。

普通算法镜像不需要实现环境 snapshot。只有无法从完整 residual state 重建的
有隐藏状态算法，才额外提供 hidden-state export 或 observation-prefix replay。

## 6. 同源反事实

在分支时刻 `t`：

```text
L0: S_t + V_k -> 继续当前计划
L1: S_t + V_k -> 只生成新路径
L2: S_t + V_k -> 只生成新运输分配
L3: S_t + V_k -> partial FJSP reschedule -> V_(k+1,L3)
L4: S_t + V_k -> full residual FJSP + assigner + MAPF -> V_(k+1,L4)
```

所有分支共享 `S_t`、当前 revision、故障持续时间、加工随机数和后续事件流。
Recovery Level 是唯一主动改变的 treatment。

不同 FJSP 算法不要求在扰动时刻状态相同。CP-SAT、DE、PSO、DRL 分别在自己的
轨迹内做 L0-L4 paired fork，然后比较各算法内部的 paired improvement。

## 7. 实施阶段

### F0：术语与兼容层

- 新输出使用 `recovery_level=Lx`；
- 保留 legacy `strategy=Ux` 读取兼容；
- 历史证据文件不重写。

### F1：PlanRevision 与 residual schema

- 实现两个版本化 schema；
- 将当前 greedy schedule 先接入 revision ledger；
- snapshot/fork 覆盖 revision 和 cursor；
- 不接 Docker，先验证状态语义。

### F2：CP-SAT 镜像最小闭环

- 实现 `OnlineFJSPGateway`；
- 首先只接 `skyengine-fjsp-best`；
- 任意时间点触发 residual rescheduling；
- 验证容器重启后可由 request/artifact 完整重放。

### F3：Recovery Level L3

- 冻结完成、执行中和未受影响工序；
- 只修故障影响邻域；
- 记录 changed operations、machine changes 和 start-time shift；
- 与 L0/L1/L2 做同源 paired comparison。

### F4：Recovery Level L4

- 重调度全部未开始工序；
- FJSP 新计划生成后重新运行 assigner；
- 废弃受影响 MAPF cache 并重新规划；
- 统计求解时间、调整成本和 schedule nervousness。

### F5：扩展 FJSP 算法

- 接入 DE、PSO、DRL；
- 每个镜像只实现输入/输出适配，不重复实现 snapshot；
- 分别验证相同 residual state + seed 的 artifact replay；
- 对 GPU 非确定性算法保存实际输出 artifact，不依赖重新推理复现。

### F6：正式实验

- FJSP：CP-SAT、DE、PSO、DRL；
- Recovery Level：L0-L4；
- disturbance：machine、AGV、road；
- topology：maze、random；
- 指标：makespan、TWT、OTD、completion、compute cost、nervousness；
- 分析：算法内部 paired effect、跨算法方向一致性和 worst-group。

## 8. 进入实验前的验收门

必须全部通过：

1. 同状态、同 revision、同 seed 的无干预 twin trace 完全一致；
2. 相同 residual request 的输入 hash 一致；
3. FJSP 输出 artifact 可在不依赖原容器游标时恢复；
4. L0 不产生新 revision；
5. L3 只改变允许修复的邻域；
6. L4 的 FJSP、assigner、MAPF revision 可完整追溯；
7. 容器 timeout、重启和无解均为结构化失败；
8. 四类 FJSP 算法至少各通过一个 terminal-complete smoke case。

## 9. 推荐审批范围

建议本轮只批准并执行 `F0-F2`：

- 先验证计划版本链和 CP-SAT 在线重调度闭环；
- 不同时改 L3、L4 和四个算法；
- F2 验收通过后，再审批 F3-F5；
- R2、Causal、BNN 和 RL 继续阻塞。

## 10. 术语依据

- Duan et al., *A Multi-Trigger Mechanism Design for Rescheduling Decision
  Assistance in Smart Job Shops Based on Machine Learning*, Sustainability
  2025, DOI: `10.3390/su17052198`。使用 rescheduling timing、scope selection
  和 disturbance response hierarchy。
- Lv et al., *Schedule repair for flexible job shops under machine
  breakdowns by deep reinforcement learning*, CIE 2025,
  DOI: `10.1016/j.cie.2025.111256`。使用 schedule repair 和 affected
  operation rescheduling。
- 动态 FJSP 文献普遍使用 event-driven/reactive rescheduling，将已完成工序
  冻结，并对故障时刻之后的 remaining operations 重新求解。
