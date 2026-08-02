# R0 指标与反事实状态正确性协议

状态：`PASSED_FOR_R1`

执行 commit：`94bafa226fee5f53836a80cb72c08d2e6f3fe49d`

## 1. 目标

R0 只验证测量和反事实基础设施，不验证任何恢复策略收益：

1. 工业指标进入主 MetricsHub；
2. 状态分支覆盖环境、外生随机性和 solver 决策状态；
3. 相同 branch state、相同动作策略和相同 exogenous seed 严格复现；
4. 正式运行具备 schema、commit、镜像和文件哈希清单。

## 2. 指标口径

Metric schema：`skycausal.metrics.r0.v1`

交付指标：

- `total/mean/max_tardiness`；
- `total_weighted_tardiness`；
- `on_time_delivery_rate`；
- `throughput_jobs`。

当数据集没有 due date 时，必须同时报告 `due_job_count=0`，不得将
`total_tardiness=0` 解释为没有延期。

恢复指标分为：

- resource-state recovery：资源故障到恢复的离散步数；
- `resource_disruption_loss_area`：machine/AGV/obstacle outage steps 总和；
- terminal performance recovery：只能由后续 paired rollout outcome 判断。

前两项不能替代产出恢复结论。

计划稳定性不再只使用 changed-count。Schedule revision audit 包含：

- changed operations；
- machine assignment changes；
- operation predecessor/sequence changes；
- total/max planned start-time shift；
- revision count 和带 timeline 的 revision events。

## 3. Snapshot 边界

State schema：`skycausal.counterfactual-state.v1`

快照包含：

- 生产对象、运输任务、AGV、机器和动态栅格；
- Pogema occupancy grid、agent positions/goals 和内部 RNG；
- Python/NumPy RNG；
- exception schedule/index/history/active obstacle/RNG；
- processing-time RNG；
- MetricsHub history、heatmaps 和前一步位置；
- JobSolver、Assigner、RouteSolver 和 schedule revision tracker；
- rolling MAPF 最后一次 `/init` payload、已消费步数和动作前缀。

Rolling MAPF 恢复时重新执行保存的 `/init`，seek 到保存帧，并逐帧校验动作
前缀。前缀不一致会失败，不允许静默继续。

## 4. 验收矩阵

验证脚本：

`experiment/skycausal/validate_r0_counterfactual.py`

| FJSP | Topology | RouteSolver | Branch/Horizon | Events | Trace SHA256 |
|---|---|---|---:|---:|---|
| J10P5M6 | maze-0000 | local A* | 20/40 | 10 | `4b3e518c...f4cc` |
| J10P5M6 | random-000 | local A* | 15/30 | 4 | `d5b1b4d6...8d5d` |
| J20P10M10 | maze-0001 | local A* | 15/30 | 6 | `ac01da67...1f3` |
| J10P5M6 | maze-0000 | LG-LaCAM HTTP | 5/15 | 6 | `339e7675...76a` |

每一对均满足：

- action hash 相同；
- event hash 相同；
- terminal hash 相同；
- full trace hash 相同；
- resource outage area 可由 event log 重算。

正式结果与 clean manifests：

`experiment/skycausal/results/r0_counterfactual_20260802/`

所有 manifest 均记录 `dirty=false`。LG-LaCAM case 在 branch point 的远端
cache 非空并已消费 3 帧。

单元与回归测试：

- SkyCausal：31 项；
- Exception/processing/preemption：17 项；
- 合计：48 项。

仓库环境未安装 pytest，以上使用标准 `unittest` 执行。Python compile 和
`git diff --check` 通过。

## 5. 已修正问题

1. 原 state 只恢复 `positions_xy`，没有恢复 Pogema occupancy grid，导致相同
   动作产生不同位置；
2. Pogema action sampler RNG、grid RNG 和 per-agent RNG 未保存；
3. exception/processing RNG、事件游标和 active obstacles 未保存；
4. machine/AGV episode metrics 在 reset 后未清零；
5. MetricsHub 把 nested task/agent false 错当成 episode 未结束；
6. rolling MAPF 的远端轨迹 cache 无法随 Python 对象 deepcopy；
7. 正式结果缺少 metric/state schema 和输入输出哈希。

## 6. 证据边界

R0 通过仅说明 paired counterfactual rollout 可被可靠执行。它没有证明：

- 任一种扰动存在跨生产-物流级联；
- U1/U2/U3/U4 中任何动作优于 U0；
- static BFS 之外的动态恢复有价值；
- uncertainty、causal 或 RL 方法有必要。

下一阶段只能进入 R1 扰动级联验证。
