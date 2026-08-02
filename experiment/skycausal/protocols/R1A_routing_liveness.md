# R1A 路由存活性与运输兜底协议

状态：`INFRASTRUCTURE_ACCEPTED__R1_STILL_NOT_PASSED`

执行提交：`b4ed45d10efb1512af2e3124fe809e60a7897b1c`

术语更新：新文档使用 `Recovery Level L0-L4`；本文涉及的历史 `U0-U3`
结果分别对应 `L0-L3`，原始证据文件不重写。

## 1. 执行边界

R1 主 screening 不同时拉起 FJSP 和 MAPF 镜像：

- SkyEngine、GreedyJobSolver、assigner、local A* 和 reservation A* 均运行在
  本地 `.venv` Python 进程；
- FJSP 实例直接读取 sibling `SkyEngine-FJSP` 的 JSON；
- reservation A* 和 PIBT fallback 均为进程内实现，不调用 MAPF HTTP；
- 仅 LG-LaCAM 复核调用独立 MAPF Docker 服务。

因此 FJSP 镜像或 MAPF 镜像不是主 screening 的运行前提。

## 2. local A* 的冻结语义

`astar` 对每台 AGV 独立执行局部、逐步重规划：

1. 输入为该 AGV 的局部 Pogema observation；
2. 局部其他 AGV 被视为当前帧的静态障碍；
3. 每步从 observation 中心到局部目标重新运行单智能体 A*；
4. 只返回下一步动作，不维护跨车时空 reservation；
5. 默认以 0.2 概率随机探索。

它不是多智能体完备算法，也不保证无活锁。原实现的
`randint(1, 4)` 不会采样动作 4，本协议将上界改为动作表长度，使探索覆盖
上、下、左、右四个方向。

## 3. 两种失败必须分开

- local A* 失败：不抛 solver exception，但 AGV 可能振荡或互相等待，最终只因
  episode cap 结束；这表示运输和生产任务没有完成。
- reservation A* 失败：24 个 priority order 和最多 256 个时间层均找不到
  prioritized plan 时，原实现直接抛出
  `reservation_astar could not find a prioritized plan`。

前者是执行层无进展，后者是有界 prioritized planner 的显式失败。二者均需要
兜底，但不能混为“地图数学上无解”。

## 4. 升级状态机

默认状态机为：

`local A* -> stall detector -> reservation A* -> PIBT-style stepper`

- stall detector：活动运输连续 12 步未刷新到当前目标的最佳 Manhattan
  距离时触发；
- reservation A*：使用 vertex reservation、edge-swap reservation、唯一等待
  单元和 task-aware pickup/delivery goal；
- PIBT-style stepper：reservation 搜索失败后执行单步 priority inheritance，
  递归要求阻塞 AGV 让路，并保证下一帧无 vertex conflict 和 edge swap；
- fallback signature：目标/路网不变时保持 PIBT 模式，避免每步重复执行已知
  失败的 24-order 搜索；
- hand-back：固定恢复窗口结束后交还 local A*；若再次无进展可重新升级；
- 故障 AGV：`status != OK` 时固定在当前位置，不参与活动目标规划。

执行使用 Pogema `soft` 碰撞语义。它仍禁止 vertex conflict 和 edge swap，
但允许无冲突的同步跟随移动，和 reservation 轨迹的时间语义一致。

## 5. 同帧状态修复

旧环境在物理 AGV 移动前生成 task observation，导致
`task_observation.agents[*].pos` 比 occupancy grid 慢一帧。fallback 因此持续
从旧坐标重规划并误判 execution divergence。

当前 `GridFactoryEnv.step()` 在物理移动和事件处理后刷新 agents、machines、
pending transfers、timeline 和 obstacle grid。回归测试要求任务层位置与
Pogema grid 完全一致。

## 6. 验收结果

### local A* liveness case

Brandimarte mk01、maze、seed 0：

- R1A 前的 local A*：1500 步后 clean reference 未完成，job completion 为 0；
- 只加入方向偏置和同帧状态修复后，plain local A* clean makespan 为 1102，
  但 12 个 high-severity 分支只完成 10 个；AGV breakdown 的 U2/U3 分支均
  在 90% job completion 停止；
- liveness guard：752 makespan 完成 clean run；
- 12 次 fallback activation，共接管 383 步；
- 同一 case 的 12 个 high-severity R1 分支全部 terminal completion。

### 原 reservation failure seeds

| Seed | Clean done | Makespan | Clean PIBT fallback | 12 branches done |
|---:|---|---:|---:|---|
| 1 | yes | 578 | 2 | 12/12 |
| 2 | yes | 480 | 1 | 12/12 |
| 4 | yes | 573 | 2 | 12/12 |

三组不再产生 solver error。seed 1 的逐步运输审计：

- finished routing tasks：55/55；
- 合法 `assign <= pickup <= finish`：55/55；
- `pickup_at == source`：55/55；
- vertex conflicts：0；
- edge swaps：0。

liveness guard clean run 同样达到 55/55 合法 pickup/delivery，vertex conflict
和 edge swap 均为 0。

## 7. 可声明与不可声明

当前证据支持：已知失败 seeds 上，弱 local A* 可由存活性 supervisor 接管，
prioritized reservation failure 可由 PIBT 单步解堵，并最终完成全部运输和生产
任务。

当前不能无条件声称任意地图必达。eventual delivery 至少要求：

- source 与 destination 位于同一自由连通分量；
- 临时障碍最终解除，机器 dock 不永久封锁；
- 存在足够空单元供 AGV 调位；
- episode cap 大于恢复所需时长；
- fallback 在该拓扑上持续取得进展。

PIBT 不是任意图上的完备 MAPF solver。若未来需要更强保证，最终升级层应接入
远端 EECBS/CBS 或“安全停车位 + loaded AGV 串行路由”，并分别报告
`no_solution`、timeout 和执行失败。

## 8. Gate 影响

R1A 只修复执行基础设施和 solver-error Gate。它不改变 U2/U3 的负收益：

- R1 仍为 `COMPLETED__NOT_PASSED`；
- R2、Causal、BNN 和 RL 继续阻塞；
- 修订 U2/U3 后重跑 R1 时，应使用本协议的存活性栈。
