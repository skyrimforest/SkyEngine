# 在线 FJSP 反事实基础设施验证协议

验收状态：前三步历史验收通过；动态激活的后续协议已通过。

## 一、验证目标

本阶段只验证：

1. 恢复等级新字段能兼容历史结果；
2. 当前工厂状态能够转换为稳定的剩余 FJSP 问题；
3. 初始计划和后续计划修订能够进入环境快照；
4. CP-SAT 镜像能够无状态返回完整计划；
5. 同一 branch point 的输入和计划决策能够严格复现；
6. 初始 CP-SAT 计划能够完成最小端到端 episode。

本协议冻结 2026-08-02 的查询/回放基础设施边界，不实现局部排程修复或联合
完全重调度。动态激活见
`experiment/skycausal/protocols/动态计划替换与局部排程修复协议.md`。

## 二、数据结构

### 剩余 FJSP 问题

Schema：`skycausal.residual-fjsp-problem.v1`

记录：

- 当前时间；
- Job、Operation 状态与候选机器；
- 已完成、加工中、机器队列和运输承诺；
- 机器状态、维修时间和最早可用时间；
- 活动运输阶段；
- 冻结工序和可重调度工序；
- canonical input SHA256。

### 计划修订

Schema：`skycausal.plan-revision.v1`

记录：

- 当前修订和父修订；
- 触发事件与恢复等级；
- solver、镜像配置和 seed；
- 输入问题及其 hash；
- machine actions 和 transfer requests；
- 计划决策 hash；
- 包含求解遥测的完整 artifact hash。

### 修订账本

Schema：`skycausal.plan-revision-ledger.v1`

修订账本与 JobSolver 本地游标一同进入 Coordinator snapshot。HTTP session 和
容器全局游标不进入反事实状态。

## 三、CP-SAT 服务语义

新增 `/solve`：

```text
完整当前问题 -> 单次 CP-SAT 求解 -> 完整计划 artifact
```

该接口：

- 不读取或修改 `/init`、`/plan` 使用的全局 solver；
- 接收 seed、worker 数、Job release time 和 machine available time；
- 返回全部 machine actions 和 transfer requests；
- 反事实验证固定 `num_workers=1`。

旧 `/init`、`/plan`、`/reset` 保留兼容。

## 四、回放语义

初次求解后，SkyEngine 保存完整计划 artifact，并在本地维护：

- 当前计划修订；
- 待触发运输请求；
- task id；
- 求解请求和输出 cache。

恢复快照时不访问 FJSP 容器。相同剩余问题再次请求时，gateway 直接返回已保存
artifact。

## 五、动态查询与动态激活

本协议验收时允许：

```text
任意 branch point -> 构造剩余问题 -> CP-SAT -> 新计划修订
```

本协议验收时禁止：

```text
新计划修订 -> 立即替换环境执行中的全部运输和机器队列
```

禁止原因是环境中可能同时存在：

- buffered transport；
- 已分配但未取料的 transport；
- loaded transport；
- machine input queue。

在没有定义取消、保留、替换和 task-id 去重协议前，动态激活可能重复运输物料。
因此该历史版本的非初始计划 `activate=True` 必须显式失败。该限制已由后续
原子替换协议取代。

## 六、验收条件

1. 服务调用前后 `/health.initialized` 均为 false；
2. 独立求解的输入 hash 相同；
3. 独立求解的计划决策 hash 相同；
4. cache 回放不访问 HTTP；
5. 初始 CP-SAT 端到端 smoke terminal completion；
6. HTTP 禁用后本地计划仍完成 episode；
7. 加工中工序进入冻结集合；
8. 未开始后继工序进入可重调度集合；
9. 同一 branch point 双分支输入 hash 相同；
10. 同一 branch point 双分支决策 hash 相同。

正式结果：10/10 通过。

## 七、后续门禁执行结果

进入恢复等级 3/4 实现前要求补齐：

1. 动态计划替换协议；
2. buffered 和 assigned transport 的取消规则；
3. loaded transport 的冻结规则；
4. machine queue 的局部保留规则；
5. assigner 与 MAPF cache 的同步失效；
6. 端到端动态修订 terminal case。

以上恢复等级 3 基础设施项已在 SkyEngine `51e6dd4` 完成，并通过真实 CP-SAT
23/23 项检查。恢复等级 4、其它 FJSP 算法和恢复收益实验仍未开放。
