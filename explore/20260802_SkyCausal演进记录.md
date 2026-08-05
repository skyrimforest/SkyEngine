# SkyCausal 演进记录

> 状态：持续维护
> 代码分支：`trae/skycausal-evolution`
> 研究目标：在真实路径执行约束下联合评估 FJSP 与 MAPF，并学习何时值得调用昂贵路径优化。

## 维护约定

后续发生以下变化时，应在本文追加记录：

1. 修复会改变环境语义、终止性或指标口径的问题；
2. 增加求解器、网络、数据管线或实验能力；
3. 完成一组可复现实验或发现重要负结果；
4. 生成论文可用图表、checkpoint 或数据集；
5. 提交与 SkyCausal 相关的里程碑 commit。

实验数字必须来自落盘结果，不使用估算值。预验证、最终主实验和未验证设想应明确区分。

详细的实验门禁、文档职责、停止条件和论文准入规则见：

- `explore/20260802_SkyCausal实验优先推进与文档规划.md`

## 2026-08-02：柔性制造实际问题与科研边界扩展调研

本轮只完成文献调研、代码能力审计和研究定位，没有新增算法实现或实验结果。

调研将项目从单一 FJSP-MAPF 联合问题扩展到真实柔性制造中的多源扰动恢复，
但保留现有 FJSP-MAPF 作为核心执行底座。推荐总问题为：

> 多源扰动下的因果风险感知柔性制造恢复决策：在有限计算与调整预算下，
> 判断何时采取何种粒度的路径、运输和生产重调度干预。

源码审计确认当前系统已经具备：

- 机器故障、AGV 故障和临时路障的计划/概率注入与恢复；
- 全局、机器级和工序级随机加工时间；
- 带优先级与交期的急单插入、重规划和阶段跟踪；
- 生产、AGV、网格与事件状态序列化；
- 多 FJSP/MAPF 求解器、查询日志和失败类型。

当前仍缺：

- 正式 tardiness、OTD、恢复时间和 schedule nervousness 指标；
- 包含求解器与随机数状态的完整 paired-counterfactual API；
- 机器退化与维护动作；
- 质量检测/返工、能耗/碳和人员资源模型。

研究优先级：

1. P0：多源扰动后的分层恢复动作选择；
2. P1：急单接受、交期承诺与资源预留；
3. P1：生产-运输-维护联合决策；
4. P2：质量返工、能源与人员资源扩展。

BN/DBN 用于扰动传播，BNN 或 ensemble 用于校准不确定性，因果推断用于估计
恢复动作的条件效果。只有 myopic/knapsack 基线不足时，才进入预算化离线 RL。

详细文献、问题-能力映射、方法边界、实验基线和历史门禁体系见：

- `../../research/20260802_柔性制造实际问题与SkyCausal科研机会调研.md`

## 2026-08-02：MAPF 基线与论文图审计

本轮只完成调研，未下载新 solver，也未修改实验图片。

主要结论：

- 完成率图的柱顶标注、legend 和顶部空间相互挤压；
- 当前 query-success 图只有三个聚合点，不足以称为 Pareto frontier；
- 正式 Pareto 需要多算法、多预算点、paired interval 和显式 non-dominated set；
- 第一批候选基线为 EECBS、PBS、MAPF-LNS2 和 LaCAM3；
- RHCR、CBSH2-RTC、LG-LaCAM 作为第二批结构性基线；
- USC Research License 与 MIT solver 必须分别保留完整许可和 upstream commit。

详细调研、许可证和集成顺序见：

- `explore/20260802_MAPF基线与论文图重构调研.md`

## 2026-08-02：首轮路由系统预验证

### 分支与提交

| 仓库 | 基线 | 演进分支 | 本轮实现提交 |
|---|---|---|---|
| SkyEngine | `origin/0704insert@527bc18` | `trae/skycausal-evolution` | `4f41785` |
| SkyEngine-MAPF | `origin/main@e06fe8e` | `trae/skycausal-evolution` | `08fe161` |
| SkyEngine-FJSP | `origin/main@3d476b2` | `trae/skycausal-evolution` | 暂无代码变更 |

上述分支目前均为本地演进分支，未设置 upstream。

### 错误修正

#### 1. Pogema 坐标重复偏移

机器和运输目标已经使用带 `obs_radius` padding 的内部坐标，原执行器再次增加 radius，导致 AGV 到达真实机器后无法交货。

修正：

- 删除 `_to_internal_xy()` 二次转换；
- 交货判断和 `finishes_xy` 写入统一使用内部坐标；
- 同机器瞬时交货使用相同坐标口径。

涉及文件：

- `sky_executor/grid_factory/factory/assign_env.py`

#### 2. LaCAM 请求类型与栅格语义错误

初次调用存在两个独立问题：

- `starts/goals` 使用普通 list，LaCAM 内部需要可哈希的 `Config`；
- SkyEngine 使用 `1=obstacle`，pycam 使用 `True=traversable`。

修正：

- 服务端显式构造 `pycam.mapf_utils.Config`；
- API 增加 `grid_encoding`，对 obstacle encoding 做逻辑反转；
- 空 solution 不再被误报为成功。

#### 3. PIBT 部分轨迹误报成功

PIBT 原服务只检查 plan 非空，没有验证最后一个 configuration 是否到达全部 goals。

修正：

- 强制验证 `plan[-1] == goals`；
- 无完整路径时显式返回失败。

该修正暴露了真实负结果：当前窄通道迷宫中 PIBT 仅完成 1/30 episode。

#### 4. Pogema 与标准 MAPF 的同步语义不一致

Pogema `priority` 模式按 agent 顺序执行，会拒绝标准 MAPF 合法的 convoy follow，导致规划轨迹和实际执行偏离。

修正：

- 正式 MAPF 实验使用 `collision_system=soft`；
- `run.py` 在选择 `rolling_mapf_http` 时自动设置全局 MAPF observation 和 soft collision；
- 保留 `forbid_follow` 作为兼容旧 priority 模式的诊断选项。

#### 5. 多 AGV 共享机器 dock 导致静态无解

标准 MAPF 要求唯一终点，但多个运输任务可能同时指向同一台机器。空闲 AGV 还可能长期占据 dock 或单宽通道。

修正：

- active AGV 优先保留真实 dock；
- 其他 AGV 分配唯一 waiting cell；
- waiting cell 优先选择 degree 大于等于 3 的 junction；
- 空闲 AGV 若阻塞 active dock approach，则移动到安全 junction；
- active/idle mask 纳入目标签名，状态变化会触发重规划。

#### 6. Counterfactual probe 污染后续 solver seed

`/probe` 虽不覆盖活动轨迹，但旧客户端使用总查询次数生成未来 LaCAM seed，导致 probe 间接改变后续执行结果。

修正：

- 单独维护 `_solver_seed_count`；
- base planning 推进 solver seed；
- counterfactual probe 不推进 solver seed；
- 相同 case 在无 probe 和 50% probe 下均得到 makespan 315。

#### 7. 更差 refinement 覆盖较短活动轨迹

时间受限的 LaCAM* candidate 偶尔比 base plan 更长，旧服务仍会覆盖活动缓存。

修正：

- refinement 返回 candidate 长度和最终 selected 长度；
- 只有更短 candidate 才替换活动轨迹；
- 更差 candidate 继续作为负训练 outcome；
- 最终实验中拒绝 5 个更长 candidate。

#### 8. macOS/ARM64 运行与依赖问题

原 compose 强制 NVIDIA reservation，且挂载整个仓库会覆盖容器内 `.venv`。

修正：

- 新增 `docker-compose.cpu.yaml`；
- 只挂载需要热更新的代码和数据目录；
- LaCAM/PIBT 镜像使用 `pip install --no-deps`，避免安装 notebook 等运行无关依赖；
- 新增独立 ARM64 CPU PyTorch 训练镜像。

### 新增能力

#### Rolling MAPF HTTP 路由器

新增 `rolling_mapf_http`：

- 消费 LaCAM/PIBT 返回的完整联合轨迹；
- 目标、任务 active mask 或执行偏差变化时滚动重规划；
- 将 task observation 传入路由层；
- 支持 duplicate dock reservation、junction waiting 和 dock clearance；
- 记录 plan length、query count、失败数、wall-clock 和 refinement 统计。

主要实现：

- `sky_executor/grid_factory/factory/Component/RouteSolver/http_solver/http_route_solver.py`
- `sky_executor/grid_factory/factory/Component/Coordinator/coordinator.py`

#### Adaptive LaCAM

当前启发式策略：

1. 先运行低成本 LaCAM；
2. 初始轨迹超过 40 steps 时，追加 500ms LaCAM*；
3. 仅接受更短 candidate；
4. 记录未接受 candidate 作为干预负样本。

#### OPD 风格 counterfactual probe

LaCAM 服务新增 `/probe`：

- 在学生实际访问状态上调用教师；
- 返回反事实轨迹长度；
- 不修改活动轨迹和时间步；
- 支持随机 probe rate 和独立查询预算；
- 输出 JSONL 训练事件。

这对应 On-Policy Distillation 中“在学生状态分布上获取教师监督”的核心思想，但当前仍是监督学习数据管线，不宣称为 RL 结果。

#### PyTorch 干预预测网络

新增 `BudgetedInterventionNet`，包含共享 MLP encoder 和三个 head：

- refinement 是否有正收益；
- 轨迹缩短量 P10/P50/P90；
- 查询 wall-clock 成本。

输入为 16 个查询前特征，包括地图密度、active agents、duplicate goals、BFS 距离、junction 比例、初始轨迹长度和 base query 时间。

主要产物：

- `experiment/skycausal/intervention_net.py`
- `experiment/skycausal/models/intervention_mlp_opd_v1.pt`
- `experiment/skycausal/models/intervention_mlp_opd_v1_metrics.json`

#### 实验与论文图管线

新增：

- 真实 `GridFactoryEnv` 批量基准入口；
- JSON、CSV、query JSONL 结果输出；
- 完成率、查询成本 Pareto 和 paired makespan 热图；
- CPU Compose 复现入口；
- rolling MAPF 单元测试。

入口文档：

- `experiment/skycausal/README.md`

### 实验协议

- FJSP：`J10P5M6`
- 地图：10 张 `medium-mazes`，maze seed `0000` 至 `0009`
- 系统 seed：`40, 41, 42`
- AGV：4
- 每方法：30 episodes
- horizon：500
- 未完成 episode 保留在分母，capped makespan 记为 500
- 所有方法共享 greedy job solver 和 seeded random assigner

### 路由预验证结果

| 方法 | 完成 | Job 完成率 | Operation 完成率 | Capped makespan | Stationary | 查询时间/episode |
|---|---:|---:|---:|---:|---:|---:|
| Local A* | 1/30 | 67.3% | 81.6% | 495.8 | 267.9 | 0.00s |
| Rolling LaCAM | 27/30 | 96.0% | 98.5% | 321.4 | 57.0 | 0.27s |
| Adaptive LaCAM | 30/30 | 100.0% | 100.0% | 303.5 | 51.1 | 1.96s |

Adaptive LaCAM 相对 Local A*：

- capped makespan 降低 38.79%；
- tasked stationary 降低 80.94%；
- 成功率从 3.3% 提升到 100%。

Adaptive LaCAM 相对 Rolling LaCAM：

- capped makespan 进一步降低 5.58%；
- 成功率从 90% 提升到 100%；
- 平均增加约 1.68 秒 MAPF 查询时间。

103 次 refinement 中，89 次缩短轨迹，5 个更差 candidate 被拒绝；18/30 episodes 触发至少一次昂贵查询。

### PyTorch 预验证结果

最终 OPD 数据：

- 学生访问状态：2528；
- observed outcomes：600；
- 成功随机 probe outcomes：490；
- 正收益：208；
- 零或负收益：392。

按地图划分训练和验证：

- 训练地图：`0000` 至 `0007`；
- 未见验证地图：`0008`、`0009`；
- validation samples：105。

| 指标 | v0，无随机 probe | v1，加入随机 probe |
|---|---:|---:|
| Accuracy | 65.2% | 80.0% |
| Precision | 65.2% | 60.0% |
| Recall | 100.0% | 37.5% |
| Delta MAE | 5.20 steps | 0.85 steps |
| Query-cost MAE | 0.153s | 0.047s |

v0 退化为全部查询。v1 能拒绝多数无收益查询，但其 accuracy 只略高于未见地图的多数类基线，且尚未在线替代 40-step threshold。

### 验证状态

已通过：

- 4 个 `rolling_mapf_http` 回归测试；
- LaCAM `/init`、`/probe` 和 keep-shorter API 验证；
- 30/30 adaptive 完成性实验；
- probe seed 隔离复跑；
- Python 编译检查；
- `docker-compose.cpu.yaml` 配置解析；
- staged diff whitespace 检查。

### Beam Search 与 RL 决策

Beam search 不替代底层 MAPF 安全求解器。后续只考虑用于：

- 高层机器选择和工序候选；
- duplicate dock winner 与 waiting junction 候选；
- 不同 refinement budget 的候选组合。

每个 beam candidate 仍由 LaCAM/PBS/ECBS 验证可行性。

当前不急于引入 RL。先用监督网络完成在线查询门控；只有预算跨时序分配确实需要长期信用分配时，再引入 IQL、distributional critic 或 CBQ-IQL。

### 当前证据边界

可以支持：

- 局部 A* 在当前拥堵迷宫中存在严重活锁；
- 显式联合 MAPF 显著改善完成率和 capped makespan；
- 选择性 LaCAM* 存在明确的计算成本与执行质量 trade-off；
- 学生状态上的随机教师 probe 能缓解固定阈值数据的选择偏差。

暂不能支持：

- learned policy 优于固定阈值；
- 跨 FJSP 规模、AGV 数量和地图拓扑的稳定泛化；
- CATE、DR/AIPW 或因果图已经识别真实干预效应；
- CBQ-IQL、CVaR 或 Offline RL 已带来端到端收益；
- 当前结果达到论文最终主实验标准。

`transport_delay_ratio` 和 `transport_blocking_delay_mean` 仍存在负值口径问题，当前论文结果不使用这两个指标。

### 下一阶段

1. 将 PyTorch checkpoint 接入在线 query gate；
2. 比较 never、always、40-step threshold、learned gate 和 outcome oracle；
3. 增加 query budget 与 refinement time 消融；
4. 扩展多个 FJSP family、AGV 数量和 held-out map topology；
5. 加入插单、机器故障、动态障碍和加工时间不确定性；
6. 生成随机干预数据并验证 CATE、DR/AIPW；
7. 完成尾部 makespan、P90/P95 和 CVaR 实验；
8. 在高层机器选择与 dock reservation 上验证 beam search。

## 2026-08-02 第一、第二批 MAPF 基线接入与 Pareto Gate

### 工程接入

`SkyEngine-MAPF` 已固定并构建：

- 第一批：EECBS、PBS、MAPF-LNS2、LaCAM3；
- 第二批：RHCR、CBSH2-RTC、LG-LaCAM。

统一 C++ adapter 完成 MovingAI map/scenario 转换、`(row,col)` 与 `(x,y)`
转换、输出解析，以及 obstacle、vertex、edge-swap、单步移动和最终目标校验。
七个 C++ target 均在 macOS ARM64 Docker 上构建通过，统一镜像为
`skyengine-mapf-classical:latest`。

SkyEngine rolling client 新增：

- EECBS `suboptimality`；
- `planning_horizon` 与 `execution_window`；
- LG-LaCAM `lg_window`；
- MAPF-LNS2 `lns_neighbor_size`；
- solver native runtime、SOC、path makespan 和 objective query metadata。

RHCR 上游 binary 已构建，但上游 CLI 绑定其 lifelong simulator，不能直接消费
SkyEngine 的任意 starts/goals。因此系统结果严格标为 `RHCR-style (PBS)`：
PBS 全路径加客户端 execution window，不标为原生 RHCR。

### 测试

- C++ adapter：5/5 unit tests 通过；
- SkyEngine rolling client 与 capped-makespan：7/7 unit tests 通过；
- 七个 backend 的 `/health` 和冲突实例 `/init` 通过；
- 七个 backend 均完成至少一个真实 J10P5M6 端到端 episode；
- Python compile、Compose config、`git diff --check` 通过。

### 正式小规模 Pareto 协议

- FJSP：`J10P5M6`；
- 地图：`medium-mazes-seed-0000/0001`；
- 系统 seed：`40..44`；
- 每配置：10 paired episodes；
- 配置：27；
- 总计：270 episodes；
- AGV：4；
- cap：500；
- bootstrap：5,000 次，单位为 `(map, seed)` episode；
- 目标：最小 MAPF query time、最小 terminal capped makespan、最大 completion；
- reliable frontier gate：completion ≥ 95%。

最终 270 条记录全部通过口径检查：任意未完成 episode 的
`capped_makespan == episode_cap == 500`。

### 结果摘要

| 代表配置 | Completion | Capped makespan | MAPF query time | Failure attempts / episode errors |
|---|---:|---:|---:|---:|
| EECBS-w1.2-b1000 | 100% | 252.5 | 0.490s | 0 / 0 |
| LaCAM3-b5000 | 100% | 263.2 | 0.782s | 0 / 0 |
| LG-LaCAM-b1000 | 100% | 265.9 | 0.573s | 0 / 0 |
| RHCR-style-PBS-h40-w10 | 90% | 281.7 | 0.442s | 3 / 1 |
| CBSH2-RTC-b1000 | 90% | 287.0 | 0.468s | 3 / 1 |
| PIBT | 80% | 319.5 | 0.465s | 7 / 2 |
| PBS-b1000 | 70% | 320.6 | 0.396s | 9 / 3 |
| MAPF-LNS2-b50 | 70% | 345.7 | 0.649s | 9 / 3 |
| LaCAM-b200 | 80% | 362.4 | 0.634s | 3 / 1 |
| Adaptive-LaCAM-b50+r500 | 90% | 362.2 | 3.080s | 7 / 1 |
| Local A* | 0% | 500.0 | N/A | 0 / 0 |

可靠性门槛内只有 EECBS、LaCAM3、LG-LaCAM。EECBS-w1.2-b1000 是
该门槛下唯一 non-dominated 配置。全体三目标非支配集还包含低 completion
配置，但论文主图用黑圈单独标识 reliability-gated frontier，避免把快速失败
误读成优越方案。

多预算点的 terminal makespan 基本不变，而且实测 query time 未随名义预算单调
增长，说明这些 4-AGV 实例通常在预算耗尽前已求解；当前数据不能支持
“增加 budget 改善质量”的结论。

### 新发现并修正的错误

旧 benchmark 在 solver 中途异常时使用早期 `full_makespan`，会让失败 episode
获得不合理的短 makespan，并产生伪 Pareto 点。现已新增
`terminal_capped_makespan()` 和回归测试；所有失败统一计为 cap=500，旧的
错误口径结果已全部覆盖重跑。

### 工件

- 原始 episode 数据：`experiment/skycausal/results/pareto_20260802/`；
- 正式 Pareto：`experiment/skycausal/figures/mapf_pareto_frontier.{png,pdf}`；
- 完成率 dot-and-whisker：
  `experiment/skycausal/figures/routing_completion_rates.{png,pdf}`；
- 汇总与显式 frontier：
  `experiment/skycausal/figures/pareto_summary.{json,csv}`。

### 证据边界

这组结果证明七个新 backend 已能参与真实端到端系统执行，并给出小规模
compute-quality-reliability trade-off。它仍然不是论文最终主实验：只有一个
FJSP 实例、两张地图、五个 seed 和四台 AGV。需要扩大规模、拓扑和动态扰动，
并解释 PBS/LNS/CBS 类 solver 在滚动 dock 状态上的无解/无输出失败。

## 2026-08-02 自主推进：可靠性修复与 Gate 0/1 审计

### MAPF 失败可观测性

新增 replayable failure event。此前最终 503 不进入 query JSONL，现在会记录
grid、starts/goals、active mask、三次重试参数和上游诊断。真实复验表明：

- PBS 的失败状态可被 EECBS 快速求解，但 PBS 2s 仍无解；
- LNS2 的 PP initializer 会卡在一个 conflict，EECBS initializer 可修复；
- CBSH2-RTC 的 SIPP 路径会触发 SIGSEGV，Space-Time A* 可修复崩溃；
- EECBS 自身也存在输入相关 SIPP 无解，Space-Time A* 可修复。

没有给 PBS/CBS baseline 静默加入 EECBS fallback。

### 可靠 backend 复验

扩展到 10 maps × 3 paired seeds：

| 配置 | Completion | Capped makespan | Query time |
|---|---:|---:|---:|
| EECBS, SIPP=0 | 100% | 245.6 | 0.340s |
| LNS2, EECBS init + PP + SIPP=0 | 100% | 252.5 | 0.429s |
| LG-LaCAM | 100% | 253.1 | 0.512s |
| LaCAM3 | 96.7% | 258.4 | 0.743s |

EECBS + Space-Time A* 是扩展集上唯一三目标 non-dominated 配置。

### Gate 0 错误修正

1. `TransferTimeEstimator` 和 coupling metrics 将机器 `(row,col)` 错当成
   `(x,y)`；非方形地图会得到错误或不可达距离。现已统一为 row/col。
2. `Coordinator` 会注入 transfer estimator，但 `GreedyJobSolver.__init__`
   不接收参数，`TRANSPORT_AWARE=1` 实际会失败。现已修复并增加
   `get_schedule_audit()`。
3. 路由延迟原来用 `task.source -> destination` BFS 比较
   `finish_time - assign_time`，但当前执行从 AGV 分配位置直接去 destination，
   会产生负延迟。新增 `assigned_from`，指标改为实际执行起点基线。
4. 当前 one-leg 样本不能校正 machine source/destination pair；估计器现会跳过
   origin 不匹配样本，主循环也不再重复消费同一 finished task。

修复后 Gate 0 smoke 的 transport delay ratio 和 blocking delay 均为正。

### Gate 1 反证 smoke

在相同 J10P5M6、地图和 seed 上：

- zero-transfer schedule：terminal makespan 227；
- static BFS schedule：terminal makespan 283；
- 35/50 operations 改变 machine assignment。

这证明调度器会响应运输代价，但方向是负收益。更重要的是，执行器目前没有
执行 `AGV -> source -> destination` 两段运输，只执行
`AGV assignment position -> destination`。因此该结果不能作为 Gate 1
联合优化证据。

已创建 `experiment/skycausal/protocols/G1_coupling_value.md`，将两段运输、
pickup/loaded 时间戳、decision audit 和 starvation critical-path linkage
列为 Gate 1 硬前置条件。在这些条件满足前，Gate 1 状态保持
`IMPLEMENTATION_BLOCKED`，不扩写 causal/RL 结论。

## 2026-08-02 自主推进：两段运输与 static coupling 证据

### 语义改造

旧执行器把 AGV 从 assignment position 直接送到 destination，未访问 source。
现已改为：

1. AGV 空驶到 `task.source`；
2. 记录 `pickup_time` 和 `pickup_at`；
3. loaded travel 到 `task.destination`；
4. 分别统计 empty pickup 与 loaded transport；
5. feedback 只消费 `finish_time - pickup_time`。

第一工序不再随机伪造 previous machine。每个 job 的原料 source 使用固定 depot；
depot、AGV starts 和 machines 从 raw map 最大自由连通分量确定性采样。结果中
记录 machine assignment、operation order 和 AGV assignment。

同一 B1/LG-LaCAM map/seed/config 顺序重跑两次，除 wall-clock 和 native
runtime 外的完整 episode JSON 一致；两次均 makespan 263、92 plans、
path SOC total 2756。

因此前一节 one-leg smoke 的 `227 vs 283` 只保留为定位语义错误的负结果，
不能继续用于生产性能比较。

### 新发现并修复的执行错误

1. **Idle clearance replan oscillation**
   - idle AGV 从 dock 附近移开后，其当前位置进入 goal signature；
   - client 每步误判 goal changed，丢弃剩余 plan；
   - 两台 AGV 在两状态间往返，LG-LaCAM plan count 达 699；
   - signature 改为只包含 active task goals 后，同 case 430 step 完成，
     plan count 降至 111。
2. **Random-map disconnected placement**
   - Pogema starts 和 MachineGenerator 可落在不同自由分量；
   - LG-LaCAM 对跨分量 goal 正确返回 process error；
   - 入口现在先在 raw map 最大分量采样 starts，再从剩余格采样 machines，
     并按 `obs_radius` 转为内部坐标。
3. **并发基础设施超时**
   - 四个 Docker benchmark 同时运行产生 3 个 `/plan` ConnectTimeout；
   - 这三条不是 solver failure；
   - 保留原记录，并以完全相同配置顺序重跑；
   - replacement policy 和来源写入 `correction_manifest.json`。

### B0 versus B1 正式结果

B0 是 zero-transfer fixed schedule，B1 是 static BFS-aware fixed schedule。
两者都使用真实两段运输和 LG-LaCAM。

| Matrix | Pairs | Completion | Mean relative improvement | 95% CI | Wins |
|---|---:|---:|---:|---:|---:|
| J10，10 maze + 8 random maps | 54 | 100% / 100% | 29.17% | [27.27%, 31.39%] | 54/54 |
| J20，3 maze maps | 9 | 100% / 100% | 32.22% | [29.80%, 34.58%] | 9/9 |
| Combined | 63 | 100% / 100% | 29.61% | [27.89%, 31.51%] | 63/63 |

Combined matrix 还显示：

- machine assignment change：72.84%；
- operation-order changed case：100%；
- AGV assignment change：65.67%；
- mean inter-machine tasks：62.14 降到 27.25；
- invalid pickup / timestamp violation：0 / 0。

### 当前证据边界

这组结果首次证明“运输代价进入生产层决策”可以稳定改变机器选择并改善 terminal
makespan，且方向在 maze/random 两类拓扑和 J10/J20 两个规模上一致。

它仍然没有证明 SkyCausal 的核心 route-feedback claim：

- B1 只使用静态 BFS，不使用 executed congestion feedback；
- B3 尚未对未开始工序做 repair；
- J20 是同一生成器的规模外推，不是独立 benchmark family；
- starvation 和 realized critical path 尚未建立因果归因；
- Causal、OPD、RL 仍不得写成已验证贡献。

Gate 状态更新为 `B0_B1_SUPPORTED__B3_PENDING`，整体 Gate 1 仍
`NOT_PASSED`。

### 阶段提交

- SkyEngine-MAPF `5966dcc`：
  structured failure type、EECBS/LNS2/CBSH2 稳健默认值和 adapter tests；
- SkyEngine `382f2e5`：
  replayable failures、10-map reliability、Gate 0 坐标/估计器审计；
- SkyEngine `f17c55f`：
  two-stage transport、connected placement、idle-signature 修复、63-pair
  static coupling 结果和正式图表。

## 2026-08-02 基础正确性验收

### 新增能力

1. MetricsHub 新增 tardiness、TWT、OTD、throughput、资源可用率、资源修复时长
   和 outage area；
2. 新增 paired performance loss/recovery 计算，必须显式提供 no-disturbance
   twin，避免把资源修好误写成产出恢复；
3. schedule nervousness 拆为 changed operations、machine changes、
   predecessor/sequence changes 和 planned start-time shift；
4. `GridFactoryEnv.get_state/set_state/fork` 覆盖环境、Pogema 内部状态、
   Python/NumPy RNG、异常/加工 RNG、MetricsHub 和 Coordinator；
5. rolling MAPF 保存 `/init` payload、消费帧和动作前缀，恢复时重建远端 cache
   并 seek，前缀不一致立即失败；
6. benchmark 自动生成 `skycausal.run-manifest.v1`，记录 schema、commit、
   image digest、命令和输入输出 SHA256。

### 定位并修复的错误

- 旧 state 只恢复 `positions_xy`，没有恢复 Pogema occupancy grid；
- grid RNG、action sampler RNG 和 per-agent RNG 未保存；
- active obstacles、exception cursor、processing RNG 和 metric history 未保存；
- machine/AGV 累积指标跨 episode 泄漏；
- MetricsHub 因 nested task/agent termination 为 false，未识别 job terminal。

### 验收结果

四组 no-intervention twin replay：

| FJSP | Topology | RouteSolver | 结果 |
|---|---|---|---|
| J10P5M6 | maze | local A* | exact |
| J10P5M6 | random | local A* | exact |
| J20P10M10 | maze | local A* | exact |
| J10P5M6 | maze | LG-LaCAM HTTP | exact |

所有组的 action、event、terminal 和 full-trace hash 一致，且 resource outage
area 可由 event log 重算。基础正确性验收通过。

证据边界：尚未证明扰动级联和任一恢复动作收益；下一阶段只能进入扰动级联验证。

实现提交：SkyEngine `94bafa2`。

## 2026-08-02 多源扰动与分层恢复预验证

### 新增能力

1. 预注册 machine/AGV/road 的 low/medium/high 扰动、reference due date 和
   恢复等级 0-3 动作语义；
2. 新增 `HierarchicalRecoveryController`：
   - 恢复等级 1：主动 route replan；
   - 恢复等级 2：带 BFS 成本门槛的 loaded-material handoff；
   - 恢复等级 3：带 restart/repair 成本门槛的健康替代机迁移；
3. 新增进程内 prioritized space-time reservation A*，用于不依赖 Docker 的
   screening，并显式检查 vertex/edge-swap conflict；
4. 新增真实关键链、material lateness、starvation area 和 terminal loss
   级联审计；
5. 新增 paired bootstrap 分析和 recovery escalation CI 图。

### 工程问题与修复

- local A* 在 J10 maze 的无扰动 case 1500 步仍不能完成，不进入主 Gate；
- reservation A* 最初允许已到 goal 的低优先级 agent 与高优先级路径发生未来
  vertex conflict，改为 goal-safe reservation；
- 全排列 × 超长时间层会组合爆炸，正式版本固定 24 个 order 和 256 时间层；
- 故障 AGV 曾被 assigner 当作 idle agent，现按 `status == OK` 过滤；
- 道路目标最初来自静态 BFS 而非实际执行路径，现要求位于 solver cache path；
- 运输重分配和局部排程修复最初无条件升级，现加入 handoff 与
  restart-vs-repair 成本门槛。

### 正式结果

执行提交：`a03db7a`

- 17 个有效主 case、540 个完成 episode；
- 2 个 FJSP family、2 类 topology、5 seeds、3 个 severity；
- 2 组 LG-LaCAM high-severity 复核，总分析 episode 为 564；
- 所有正式 manifest 均为 `dirty=false`。

| 对比 | Mean makespan improvement | 95% CI | W/T/L |
|---|---:|---:|---:|
| 道路：等级 1 - 等级 0 | +0.43 | [0.30, 0.57] | 19/25/0 |
| AGV：等级 2 - 等级 1 | -1.59 | [-3.05, -0.50] | 0/26/18 |
| 机器：等级 3 - 等级 2 | -8.89 | [-14.21, -4.08] | 7/23/23 |

三类扰动均产生可审计级联，但运输重分配和局部排程修复的固定升级显著有害；
LG-LaCAM 的方向与
screening 一致。另保留 3 个 Brandimarte/maze prioritized-plan failure 和
3 个 Fattahi loaded-target missing case。

扰动级联验证状态：未通过。恢复策略价值验证、因果方法、BNN 和强化学习保持
阻塞；下一步不是训练模型，而是收缩恢复等级 2/3 的作用域并重新验证
non-monotonic recovery trade-off。

## 2026-08-02 路由存活性与运输兜底验证

### 执行环境澄清

- 扰动级联主 screening 是本地 SkyEngine Python 进程，直接读取
  SkyEngine-FJSP JSON；
- 本地 reservation A* 和 PIBT 不依赖 MAPF Docker；
- 只有 LG-LaCAM 复核调用独立 MAPF HTTP 镜像；
- 没有同时拉起 FJSP/MAPF 两类镜像作为主实验前提。

### 定位并修复的问题

1. local A* 是每车独立的局部单步 A*，其他 AGV 只作为当前帧静态障碍，
   无跨车 reservation、无 progress detector、无自动升级；
2. local A* 的 `randint(1, 4)` 因 NumPy 上界排除规则永远不采样动作 4，
   已改为覆盖 1-4；
3. reservation A* 的 24-order 有界搜索失败后直接抛异常，已加入
   PIBT-style priority inheritance 单步 fallback；
4. 加入 fallback signature，避免目标/路网不变时每步重复昂贵失败搜索；
5. 新增 `liveness_guard`：活动运输连续 12 步未改善时由 reservation
   A*/PIBT 接管，恢复窗口后交还 local A*；
6. 发现 task observation 中 AGV 位置比物理网格慢一帧，导致 fallback 持续
   从旧状态规划；现改为 agent step 后同帧刷新。

### 端到端证据

- Brandimarte/maze seed 0：修复前 local A* 1500 步仍为 0% job completion；
- 修复随机方向和同帧状态后，plain local A* clean makespan 为 1102，但 12 个
  high-severity 分支只完成 10 个；
- 加 liveness guard 后 clean makespan 752，55/55 运输合法完成；
- 同一 case 的 12 个高强度扰动分支全部完成；
- 原 reservation failure seeds 1/2/4 均完成，clean makespan 分别为
  578/480/573；
- 三个 seed 的 36 个扰动分支全部完成且无 solver error；
- seed 1 clean 中 PIBT 接管 2 次、4 步，55/55 pickup/delivery timestamp
  合法，vertex conflict 与 edge swap 均为 0；
- 59 项联合回归通过，包括 counterfactual fork 和 rolling MAPF state restore。

协议：
`experiment/skycausal/protocols/R1A_routing_liveness.md`。

### 证据边界

当前可证明已知失败 case 被修复，不能证明任意图上的无条件必达。PIBT 并非完备
MAPF solver；形式上的 eventual delivery 仍依赖连通性、临时障碍最终解除、
可移动空格、足够 episode horizon 和 fallback 持续进展。需要更强保证时应追加
远端 CBS/EECBS 或安全停车位下的 loaded-AGV 串行路由。

该阶段仅通过执行基础设施验收，不改变运输重分配和局部排程修复的负收益。
扰动级联验证仍未通过，恢复策略价值验证保持阻塞。

## 2026-08-02 恢复动作与在线 FJSP 架构冻结

- 新术语统一为“恢复等级 0-4”；
- 五级动作分别为不追加恢复、路径修复、运输重分配、局部排程修复和联合完全
  重调度；
- 历史 `U0-U3` 只作为兼容标签，原始 JSON、manifest 和图表不重写；
- 在线 FJSP 不再描述为固定初始序列，而是维护“初始计划、第 1 次计划修订、
  第 2 次计划修订……”；
- 恢复等级 3/4 可在任意扰动时刻从当前 `ResidualFJSPProblem` 生成新
  `PlanRevision`；
- 统一 `OnlineFJSPGateway` 负责镜像适配、artifact 缓存和 fork replay，
  普通 CP-SAT/DE/PSO/DRL 镜像无需各自实现环境 snapshot。

实施计划状态：等待用户审批。推荐首轮只执行前三步，即兼容层、计划修订/剩余
问题 schema 和 CP-SAT 镜像最小闭环；恢复等级 3/4、DE/PSO/DRL 扩展和新实验
待下一次审批。

## 2026-08-02 在线 FJSP 反事实基础设施验收

### 新增能力

1. 恢复动作统一输出 `recovery_level` 和 `recovery_action`，历史 `strategy`
   字段继续兼容；
2. 新增 `skycausal.residual-fjsp-problem.v1`，记录工序状态、运输承诺、机器
   最早可用时间、冻结集合和可重调度集合；
3. 新增 `skycausal.plan-revision.v1` 和计划修订账本；
4. greedy 初始计划也进入计划修订账本和 Coordinator snapshot；
5. CP-SAT 镜像新增无状态 `/solve`，不修改旧 `/init`、`/plan` 游标；
6. CP-SAT 真正消费 seed、worker 数、Job release time 和 machine available
   time；
7. 新增 `online_fjsp` JobSolver，完整计划只调用容器一次，后续本地回放；
8. gateway cache、URL、配置和 timeout 均可 snapshot/restore；
9. `env.step()` 与 `env.observe()` 现在暴露一致的运输和 machine process
   context。

### 定位并修复的问题

- 旧 CP-SAT `/init` 会消费首个时间片，不能作为完整计划导出接口；
- 旧 FJSP 服务使用进程级全局 solver，反事实分支会共享游标；
- CP-SAT 配置中的 seed 和 worker 数此前没有传入底层求解器；
- `env.step()` 缺少 `machine_process_time`，同一状态经 `observe()` 重建后会
  产生不同剩余问题 hash；
- buffered transport 最初被误判为不可撤销承诺，导致未开始后继工序无法进入
  可重调度集合；
- 完整 artifact 含非确定的 `wall_time`，现拆分计划决策 hash 和完整 artifact
  hash；
- gateway 构造参数最初未全部进入快照，跨进程恢复可能改变缓存键。

### 验收

- SkyEngine：`30b2b75`；
- SkyEngine-FJSP：`0c5b6aa`；
- CP-SAT image：
  `sha256:d2d0f9c748981bae6c502eb557d9da23d8193d237d0309bb763ad1437b790025`；
- 真实镜像 10/10 检查通过；
- 49 项 SkyCausal、18 项环境、2 项镜像内测试通过；
- 初次求解后禁用 HTTP session，最小 episode 仍在 13 步完成；
- 加工中工序 `0:0` 冻结，后继 `0:1` 从同一 branch point 两次生成相同输入和
  计划决策 hash。

### 证据边界

当前只完成动态计划查询和回放，不激活动态修订。非初始计划的
`activate=True` 会显式失败，因为 buffered、assigned、loaded transport 和
machine queue 的替换规则尚未实现。恢复等级 3/4、DE/PSO/DRL 和恢复策略价值
实验继续阻塞，等待下一次审批。

## 2026-08-03 动态计划替换与局部排程修复验收

### 新增能力

1. 新增独立 `PlanRevisionActivator`，以事务方式撤销旧运输并安装新计划；
2. 未发出、pending、buffered、待分配和 assigned-before-pickup 运输可撤销；
3. loaded transport、machine input queue、加工中和已完成工序保持冻结；
4. 恢复等级 3 的作用域按“受故障机器影响的最早未开始工序 + 同 Job 后缀”
   展开，避免上游机器变化后保留错误的下游取料源；
5. 激活时同步更新工序机器分配、清理 urgent reservation、分配唯一 task id，
   并失效 route cache 和停滞状态；
6. 激活失败恢复环境、JobSolver future tasks/task cursor 和 RouteSolver state；
7. 计划修订新增独立 activation audit，不进入计划决策 hash；
8. 仅查询或激活失败的修订不会覆盖最近已激活执行计划；
9. `HierarchicalRecoveryController` 对 `online_fjsp` 优先调用 CP-SAT 局部修复，
   非在线 solver 继续保留旧 restart migration baseline。

### 定位并修复的问题

- assigned-before-pickup 曾因挂在 AGV/active queue 上被误判为 committed，现
  只有 loaded transport 才构成运输承诺；
- 直接对 Gym wrapper 属性赋值会形成 shadow state，导致回滚恢复底层环境后
  表面容器仍是半替换状态；激活器现先定位真正持有任务状态的底层环境；
- 初始完整 artifact 曾附加本地 effective schedule，破坏 gateway cache 的
  字节级回放；现只对局部修订生成合并后的 effective schedule；
- 仅查询或失败修订曾可能被误当成下一次修复的父执行计划，现显式区分 ledger
  current 与 latest activated revision；
- 取消高优先级任务若不清理 `urgent_reservations`，机器会永久等待已撤销物料；
  现由替换事务同步清除；
- 首次动态 terminal 场景把机器放在 Pogema padding 障碍格 `(1,4)`，导致 AGV
  无法到达；验收改用已确认自由格 `(3,3)`。

### 验收

- 实现提交：SkyEngine `51e6dd4`；
- SkyEngine-FJSP：`0c5b6aa`；
- CP-SAT image：
  `sha256:d2d0f9c748981bae6c502eb557d9da23d8193d237d0309bb763ad1437b790025`；
- 52 项 SkyCausal、18 项环境与异常、2 项镜像内测试通过；
- 真实 CP-SAT 在线闭环 23/23 检查通过；
- 时间 10 触发机器故障，局部范围为 `1:0`，机器分配从 0 改为 1；
- 加工中的 `0:0` 不重启，旧 task 1 被取消，新 task 2 被安装；
- 两个工序各完成一次运输，38 步后 terminal，Job 完成时间为 46 和 41；
- 两次同源分支输入 hash、决策 hash、激活审计和终态一致；
- 强制任务撤销后抛出异常，事务前后物理执行状态一致。

### 证据边界

本阶段只通过动态执行基础设施 Gate。单个 smoke case 不能证明恢复等级 3
改善 makespan。恢复等级 4、其它 FJSP adapter、大规模收益实验、因果模型、
BNN 和强化学习继续阻塞；下一步需审批恢复等级 0-3 的小规模同源 paired value
Gate。

## 2026-08-03 恢复等级 3 价值预验证

### 实验实现

1. 新增独立 value runner，不修改历史扰动级联结果；
2. 使用真实无状态 CP-SAT、nearest assigner 和 liveness-guard MAPF；
3. 从同一 snapshot 分别运行恢复等级 0、1、2、3；
4. 未完成 episode 统一按 1500 capped makespan；
5. 使用 `(family, topology, seed)` cluster bootstrap，三个 severity 同组重采样；
6. 每个恢复等级 3 分支记录即时冻结检查、activation、transport conservation、
   schedule nervousness 和 solver wall time；
7. 新增 paired value 图和 nervousness trade-off 图。

### 执行中修复

- runner 曾把 `truncated` 中的嵌套 list/dict 当成布尔真值，导致第一步提前停止；
  现只按绝对 episode cap 和 `job_done` 终止；
- 大实例中受故障工序之前可能仍有 PENDING 前驱，只开放受影响工序会缺失前驱
  release 和物料来源；范围现扩展为受影响 Job 的最早可重排工序及后缀；
- run manifest 原先只有 SkyEngine/MAPF image 字段，新增显式 FJSP image digest；
- 31 MB raw JSON 使用确定性 gzip 压缩到 1.3 MB，并同时记录压缩与解压 SHA256。

### 正式样本

- Fattahi `mfjs01`、Brandimarte `mk01`；
- maze、random；
- 5 seeds、3 severity；
- 20/20 case target 命中；
- 60 paired units、240 扰动 episode；
- 0 runner error；
- manifest commit `cdaaad0`，`dirty=false`。

### 工程结果

- 恢复等级 3 activation：60/60；
- 冻结和物料不变量：60/60；
- 恢复等级 1/2 物理结果一致：60/60；
- 所有分支 completion：100%；
- duplicate delivery、canceled-task execution 和 solver failure 均为 0；
- CP-SAT wall time p95 为 0.0462 秒。

### 价值结果

```text
恢复等级 3 对恢复等级 1
18 win / 6 tie / 36 loss
mean improvement: -15.78 steps
mean relative improvement: -2.52%
cluster bootstrap 95% CI: [-32.38, 0.68]
```

Fattahi mean 为 `-27.90`，low severity mean 为 `-28.25`，均呈稳定负方向。
Brandimarte 为 16 胜 14 负，方向不稳定。

### 后验诊断

- 当前加工工序不在 clean realized critical path：mean `-28.72`；
- 当前加工工序位于 clean realized critical path：mean `+8.24`，但 CI 跨 0；
- 等级 1 相对 no-event 无正损失时，恢复等级 3 mean `-20.98`；
- 平均 repair scope 11.80、changed operations 14.48、start-time shift
  1529.83。

以上 critical-path 结果是事后 oracle，只用于定位问题，不作为在线计划贡献。

### 阶段结论

恢复等级 3 的执行基础设施通过，但固定触发的价值 Gate 未通过。当前主问题
进一步收敛为“何时触发、影响是否进入关键区域、计划变更成本是否值得”。下一步
只允许验证故障持续时间、计划 slack、影响范围和改派成本等简单在线 baseline。
恢复等级 4、DE/PSO/DRL、Causal、BNN 和强化学习继续阻塞。

## 2026-08-03 异质动态事件与事件专属动作设计修订

### 定义问题复核

机器故障价值实验运行了历史 `recovery_level=0,1,2,3`，但进一步复核确认：

- level 0、1、2 在 60/60 个 paired units 中产生完全相同的物理结果；
- 路径缓存刷新不能修复故障机器，AGV handoff 分支也未被机器故障触发；
- 三个分支只能作为工程一致性检查，不能作为三个论文 baseline；
- 当前实验的有效 treatment 只有“等待维修并继续原计划”和“始终进行受影响
  Job 的 CP-SAT 局部重调度”。

原始 episode、结果哈希、bootstrap 和 `-15.78` 步均值不变。修订的是研究问题
解释，不是实验数值。

### 新设计

新增
`explore/20260803_异质动态事件与专属干预动作_设计文档.md`，冻结以下原则：

1. 统一决策流程，不统一跨事件动作含义；
2. 分离事件类型、事件强度、物理状态、响应动作和修复范围；
3. 机器故障、AGV 故障、道路阻塞和紧急订单并列作为四类主事件；
4. 每类事件维护独立动作表和 eligibility mask；
5. 动作等级只允许在同一事件内部排序；
6. 加工中、机器输入队列和已装载运输默认不可撤销；
7. 紧急订单主实验采用非抢占加工。

同步修订：

- 科研阶段与恢复动作命名规范；
- 在线 FJSP 反事实架构实施计划；
- 实验优先推进与文档规划；
- 机器故障固定局部重调度协议；
- 正式结果 README；
- 项目级预验证报告。

### 紧急订单代码审计

当前分支已具备：

- `POST /sim/insert_jobs` 批量插单；
- priority、due、request id 和插单阶段事件；
- PSO + nearest 重规划；
- 优先级运输和可选加工暂停；
- 插单校验、并发 id 和重规划失败测试。

但尚不能直接作为 SkyCausal 主实验：

- 仅支持 PSO + nearest，未接在线 CP-SAT `PlanRevision`；
- 插单请求队列和请求阶段未完成同源 snapshot/fork 验收；
- 尾部追加、slack 插入和局部插入未拆成独立 treatment；
- `_run_loop` 仍残留对不存在的 `_drain_pending_inserts()` 调用；
- `priority >= 200` 的加工暂停不符合主实验默认物理承诺。

### 下一步

当前优先级：

1. 建立 `event_type + response_action + response_scope + eligibility` 数据契约；
2. 补齐机器故障的“源头等待”和“单工序原子改派”；
3. 复用既有 60 个 branch points 运行有效机器动作集合；
4. 随后把紧急订单接入 CP-SAT、计划修订和同源反事实；
5. AGV、道路和四类主矩阵在上述基础 Gate 通过后执行。

联合完全重调度、DE/PSO/DRL 扩展、Causal、BNN 和强化学习继续阻塞。

## 2026-08-03 机器故障事件专属动作首轮价值验证

### 新增能力

1. 新增 `EventResponseRegistry` 和结构化 eligibility 契约；
2. 机器故障四个动作改为互斥原子 treatment，不再执行历史 `level >= n` 嵌套；
3. 实现未取料物料源头等待，覆盖 assigned-before-pickup AGV 释放；
4. 实现单工序原子改派，并通过 `PlanRevisionActivator` 原子激活；
5. 复用受影响 Job 的 CP-SAT 局部重调度；
6. 不适用动作返回 `not_applicable`，不生成伪 outcome；
7. 新 runner 支持逐 case 原子 checkpoint、`--resume` 和 fresh branch isolation；
8. 新 analyzer 使用 pairwise eligible cohort 和 cluster bootstrap；
9. 新增固定动作 effect、oracle selection 和 family subgroup 图。

### 执行中发现并修复

- 首次 formal run 在 Brandimarte maze 上超过 20 分钟。原因是 liveness guard
  每次重新进入 fallback 都清除同目标签名的 PIBT 失败记忆，重复执行
  `24 priority orders × 256 time layers`。现保留同目标 PIBT 状态，并将
  supervisor 内 Reservation A* 限为 4 orders、128 时间层，失败后确定性转
  PIBT；
- runner 原先只在全部 cases 完成后写 raw，中断会丢失已完成结果。现每个 case
  使用临时文件和 `os.replace` 原子 checkpoint；
- `hold -> reassign -> partial` 在一个 case 中产生 unresolved commitments，
  但三个动作单独运行均成功。确认共享 env/coordinator 存在 branch-order
  污染；现每个动作创建 fresh env/coordinator 后恢复同一 snapshot；
- 首次隔离 formal run 中源头等待 36/36 全部 capped。根因是
  `machine_response._penv()` 返回 Gym wrapper，集合赋值创建 shadow attribute，
  未修改真实 `AssignEnv`，并重复注入运输任务。现所有物理修改统一作用于
  `pogema_env.unwrapped`；
- 旧 eligibility `30/60` 和 `48/60` 受共享分支污染，已作废。clean 复跑为
  源头等待 `36/60`、单工序改派 `60/60`。

### 正式样本与工程 Gate

- commit：`a1ec96b7ed6899c8c5667a3fd461559059a44591`；
- 20/20 cases 找到 branch point；
- 60 paired units；
- 240 动作资格分支、216 eligible terminal outcomes；
- runner errors：0；
- 216/216 即时物理和终局运输不变量通过；
- 所有 eligible 动作 completion：100%；
- manifest：`dirty=false`。

基础设施 Gate：`PASSED`。

### 固定动作价值

```text
源头等待 vs 等待维修
13 win / 12 tie / 11 loss, n=36
mean improvement: -1.56
95% CI: [-11.16, 6.86]

单工序改派 vs 等待维修
21 win / 0 tie / 39 loss, n=60
mean improvement: -14.80
95% CI: [-34.82, 4.45]

局部重调度 vs 等待维修
20 win / 6 tie / 34 loss, n=60
mean improvement: -11.80
95% CI: [-27.30, 3.92]
```

没有固定动作同时满足均值为正和 CI 下界大于 0。固定动作价值 Gate：
`NOT_PASSED`。

### 动作异质性上界

post-hoc oracle 在 60 units 中选择：

- 等待 32；
- 源头等待 1；
- 单工序改派 17；
- 局部重调度 10。

oracle 为 28 win / 32 tie / 0 loss，mean improvement `+18.43`，cluster
bootstrap 95% CI `[9.27, 28.57]`。该结果使用 terminal outcome，只说明选择
空间存在，不是在线方法贡献。

### 下一步

固定动作路线终止。下一步只实现简单、可审计、只使用 branch point 在线信息的
选择规则，优先特征为：

1. FJSP family/规模描述；
2. 维修持续时间；
3. 当前计划 slack；
4. 受影响范围；
5. 等待与单工序改派的在线 completion estimate 差；
6. 计划变更成本和运输重建数量。

只有简单规则在独立验证集上通过后，才重新评估 Causal、BNN 或 Offline RL。
联合完全重调度、DE/PSO/DRL 和四事件大矩阵继续阻塞。

## 2026-08-03 机器故障在线动作选择器首轮筛选

### 阶段定位

本阶段开始从“动作和反事实是否可信”转向“在线信号能否支持动作选择”。现有
60 units 已参与固定动作和 oracle 分析，因此本轮明确标记为回顾性假设筛选，
不作为独立验证。

### 新增能力

1. 冻结 20 个 branch-point 在线特征；
2. 显式禁止 terminal makespan、TWT、OTD、clean critical path 和 oracle 动作
   进入策略；
3. 策略 `choose()` 只接收特征字典和 eligibility mask；
4. 实现 leave-one-seed-out，五折各含两类 FJSP 和两种 topology；
5. 实现固定改派优势规则、训练折改派阈值、scope/duration 阈值和联合阈值；
6. 新增改派 estimated advantage 对 realized improvement 的校准诊断；
7. 新增选择器 effect 和估计器校准图。

源头等待暂不进入首个选择器：它只有 36 个 eligible units，且 oracle 仅选中
1 次。

### 执行中修复

初版使用“训练最大值加一点”表示永不干预。当测试折出现更大的改派优势时，该
阈值会意外触发动作。现改用不可达哨兵，并在结果中序列化为 `null`。修复后
训练折选择“永不改派”的五个模型在测试折均保持等待。

### 特征与估计器 Gate

- 特征白名单完全匹配；
- 禁止字段：0；
- 非有限数值：0。

特征防泄漏 Gate：`PASSED`。

当前改单工序改派估计器：

```text
mean estimated advantage: +4.47
mean realized improvement: -14.80
Pearson correlation: -0.04
sign accuracy: 50.0%
MAE: 46.70
```

其中“预计改派有利但真实不利”21 次，“预计不利但真实有利”9 次。估计器 Gate：
`NOT_PASSED`。

### Cross-fitted 结果

```text
estimated advantage > 0
12 win / 27 tie / 21 loss
mean: -6.77
95% CI: [-19.37, 6.20]

fitted reassignment threshold
0 win / 60 tie / 0 loss
mean: 0.00

fitted scope/duration
4 win / 50 tie / 6 loss
mean: -3.70
95% CI: [-12.23, 5.00]

fitted joint threshold
4 win / 50 tie / 6 loss
mean: -3.70
95% CI: [-12.23, 5.00]
```

在线选择器 Gate：`NOT_PASSED`。

### 下一步

当前仍需修基础机制，但对象是在线成本估计，不是物理执行。下一步优先补齐：

1. AGV 到 source 的 empty travel；
2. loaded route 拥堵代理；
3. 目标机器已承诺但未进入 input queue 的 workload；
4. downstream operation slack；
5. 计划变更和运输重建惩罚。

估计器必须先达到 Pearson `>= 0.30`、sign accuracy `>= 65%`，再冻结简单规则并
使用新 FJSP 实例独立验证。复杂模型继续阻塞。

### v2 端到端估计诊断

在不改变改单工序改派 treatment、候选工序和候选机器的前提下，新增
`v2_diagnostic`：

- 估计每台 AGV 完成当前任务后的最早可用时间；
- 计算到 source 的 empty distance；
- 分别计算等待和改派的 loaded distance；
- 统计替代机器在计划中先于目标工序的 future workload；
- 使用 successor planned start 计算 slack-adjusted impact。

clean commit `68e3a5d` 上完成 60/60 units 诊断采集，0 errors，
`dirty=false`。

```text
v1:
  Pearson -0.04
  sign accuracy 50.0%
  MAE 46.70

v2:
  Pearson +0.05
  sign accuracy 51.7%
  MAE 45.35
```

按 v2 advantage > 0 触发改派得到：

```text
15 win / 22 tie / 23 loss
mean improvement: -4.93
95% CI: [-19.12, 9.60]
```

v2 只带来边际改善，仍未通过估计器 Gate。这进一步排除了“只补 empty travel
和当前候选机 workload 就足够”的解释。下一版必须建模时变拥堵、完整未来
workload、多后继 delay propagation 和 plan-change penalty。

### 最小 Scope 规则冻结

在增加 v3 复杂特征前，先审计所有已有在线量。`repair_scope_size` 与真实改单工序
改派收益的开发集相关性为 `0.64`，明显高于 v2 的 `0.05`。

按 seed 留一拟合 scope 阈值得到：

```text
15 win / 36 tie / 9 loss
mean improvement: +6.47
95% CI: [-0.75, 14.50]
```

均值为正但 CI 仍跨 0，因此不算通过。开发集 OLS 零点为 `17.27`，冻结规则：

```text
repair_scope_size >= 18 -> 单工序改派
否则 -> 等待维修
```

该阈值不得再用验证集调整。初始独立验证实例为 Fattahi `mfjs02` 和
Brandimarte `mk02`；开发实例 `mfjs01/mk01` 由 analyzer 硬拒绝。

正式 outcome rollout 前的 eligibility-only 检查发现 `mk02/maze/seed-2` 的
clean reference 在 1500 和 3000 steps 都不能完成。没有查看 treatment
terminal outcome，且没有删除单个失败 seed。按 1500-step clean completion
和 branch-point 覆盖筛选后，Kacem `k2` 在 10/10 topology-seed cases 中全部
通过，因此第二个验证实例修订为 `k2`。阈值和其它实验条件保持不变。

#### Scope 规则独立验证结果

正式实验使用 clean commit `b8a4b7a`，验证实例为 `mfjs02/k2`：

```text
Infrastructure Gate: PASSED
20/20 branch points
0 runner errors
60/60 selected completion
60/60 selected invariants
```

但验证 scope 全部落在 2-10，冻结阈值 18 从未触发：

```text
selection: 60 wait / 0 reassignment
mean improvement: 0.00
95% CI: [0.00, 0.00]
Value Gate: NOT_PASSED
```

固定改单工序诊断：

```text
mean improvement: +7.03
95% CI: [-7.82, 22.43]
33 win / 4 tie / 23 loss
```

这说明失败的是 scope-only 外推关系，不是动作必然无价值。开发集的 scope 更像
实例规模代理，不能作为论文机制。按预注册停止条件终止该路线，不在验证集调
阈值。下一版估计器回到等待阻塞传播、完整未来机器承诺、AGV 拥堵、多后继传播
和计划变更成本；`mfjs02/k2` 只能作为开发数据，后续确认需使用第三组实例。

### v3 物理成本估计器实现

新增 `diagnostic_estimate_v3`，保持单工序改派 treatment 和候选排序不变，仅在
branch point 只读计算：

- empty/loaded 路径的 occupancy、transit 和当前 AGV 冲突暴露；
- 故障机器与候选机器的完整未来 commitments；
- 目标工序之后全部 job successors 的延迟传播；
- 从故障机器移除目标工序带来的外部性收益；
- 向候选机器插入目标工序造成的外部性成本；
- transport rebuild 和 route-duration delta；
- remaining operation/job/processing-time 上下文。

当前 PlanRevision 激活不消耗仿真时间，因此没有人为添加固定“重调度惩罚”；
物理变更成本只通过路线和被延迟工序进入估计。

新增独立 analyzer，比较 v1/v2/v3 原始估计，并使用固定 ridge penalty `10.0`
对五个物理分量做透明线性校准。验证切折由 leave-one-seed-out 改为：

```text
leave-one-FJSP-instance-out
```

实例名只用于切折，不作为模型输入。系统规模上下文只记录、不进入首轮模型，
避免重演 scope 代理 benchmark size 的错误。

#### v3 正式诊断结果

clean commit `6001b96` 上完成四个实例、40 cases、120 units 采集：

```text
Infrastructure Gate: PASSED
120/120 diagnostics available
0 runner errors
dirty=false
```

估计器比较：

```text
v1: Pearson -0.064, sign 46.7%, policy mean -2.19
v2: Pearson -0.068, sign 48.3%, policy mean -0.92
v3: Pearson +0.268, sign 53.3%, policy mean +3.22
```

v3 policy 95% CI 为 `[-1.86, 8.81]`，仍未通过 Value Gate。留一实例 ridge
进一步恶化：

```text
Pearson -0.199
sign accuracy 40.0%
policy mean -6.33
95% CI [-17.73, 4.19]
```

三个物理分量的 pooled Pearson 超过 0.30：

- 候选机器外部性避免：`+0.391`；
- 运输时长优势：`+0.376`；
- 故障机器外部性优势：`+0.330`。

这说明 v3 找到了增量信号，但信号到收益的映射不能跨 FJSP 实例稳定。当前原子
动作仍由 v1 局部完工时间选择候选机器，v3 只评估该既定候选；下一步优先验证
候选机器排序是否限制了估计上限，不在相同 120 units 上继续搜索权重。

### 单工序改派候选机器排序修复

保留历史 `single_operation_reassignment` 的 v1 候选机器语义，新增互斥实验
动作：

```text
physical_cost_single_operation_reassignment
```

新动作对同一 selected operation 的全部健康可达机器计算 v3 物理成本，并选择
estimated reassignment advantage 最大的候选。两个动作共享 source、ready
time、PlanRevision 和执行路径，只允许目标机器不同。

实现额外保证：

- v3 全部候选 unavailable 时返回 `not_applicable`，不静默退化为 v1；
- v1/v3 selected operation 必须一致；
- v3 tie-break 确定性；
- eligibility audit 保存全部候选诊断、两种机器选择和分歧标志；
- wrapper 热力图测试必须写入 `_penv(env)`，防止 shadow state。

新增 eligibility-only screen，按 independent cluster 而非 severity unit 判断
多候选与分歧覆盖率。只有至少 15 个多候选 cluster、10 个分歧 cluster，且分歧
跨两个实例和两类 topology，才允许启动 terminal value 实验。

#### 候选机器排序筛查结果

clean commit `87d1a36` 完成 40 clusters、120 severity units：

```text
40/40 branch points
120/120 paired eligibility
0 errors
0 operation-scope mismatch
```

覆盖率：

```text
multi-candidate clusters: 25/40
v1/v3 disagreement clusters: 6/40
disagreement instances: 3
disagreement topologies: 2
mean predicted ranking gain: 19.50
```

分歧 cluster 按实例为：

```text
mfjs01: 0
mk01:   1
mfjs02: 3
k2:     2
```

唯一未通过项是 independent disagreement cluster `6 < 10`。三个 severity
在每个 cluster 中机器选择完全相同，不能将 18 个 severity rows 当作 18 个独立
样本。按预注册停止条件不运行 terminal experiment，也不事后下调门槛。

工程修复保留，但当前证据不支持“只改候选机器排序”作为后续主路线。若继续基础
机制诊断，应扩大到 operation-machine pair 选择，而不是继续调整相同 v3 排序
权重。

### 工序-机器组合选择实现

新增互斥实验动作：

```text
physical_cost_operation_machine_reassignment
```

该动作仍只改派一个工序，但不再固定 planned start 最早的 operation。实现顺序：

1. 枚举全部 eligible operations；
2. 为每个 operation 选择 v3 advantage 最大的健康可达机器；
3. 在所有 operation-machine pairs 中选择 predicted advantage 最大者；
4. 使用既有单工序 PlanRevision 激活。

历史 v1 动作和固定最早工序的 v3 机器排序动作均保持不变。新增审计字段覆盖：

- eligible operation count；
- eligible operation-machine pair count；
- v1 selected operation；
- global pair selected operation/machine；
- operation disagreement；
- 每个 operation 的最佳 v3 pair estimate。

pair tie-break 固定为 advantage、planned start、operation key、machine id。
91 项 Docker SkyCausal 回归通过。Coverage Gate 仍要求至少 15 个多工序 cluster、
10 个 operation-disagreement cluster，且跨两个实例与两类 topology。

#### 工序-机器组合 Coverage Gate

clean commit `80d1a97` 的 eligibility-only 结果：

```text
multi-operation clusters: 17/40
operation-disagreement clusters: 15/40
disagreement instances: 2
disagreement topologies: 2
mean predicted pair gain: 33.21
```

分歧主要来自：

```text
mk01: 8/10 clusters
k2:   7/10 clusters
```

maze/random 分别为 7/8 个分歧 clusters。全部预注册 Coverage Gate 通过，允许
进入 terminal paired value 实验。terminal 分析器已冻结：主比较只使用
operation-disagreement cohort，并要求 completion/invariants 100%、cluster
bootstrap CI 下界大于 0、两个实例的平均改善均为正；agreement cohort 必须物理
hash 一致。

#### 工序-机器组合 terminal Value Gate

clean commit `3ce248d` 完成 40 cases、360 terminal branches：

```text
Infrastructure Gate: PASSED
360/360 completion
360/360 invariants
0 runner errors
78/78 agreement outcomes and physical hashes identical
```

operation-disagreement cohort：

```text
42 units / 15 clusters
21 win / 1 tie / 20 loss
mean improvement: -5.55
95% CI: [-24.17, 12.53]
Value Gate: NOT_PASSED
```

实例结果方向相反：

```text
k2:   mean +13.35, CI [-13.43, 34.67]
mk01: mean -22.73, CI [-43.00, -1.46]
```

在线 predicted pair gain 的校准也发生反转：

```text
k2:   Pearson +0.548, sign 70.0%
mk01: Pearson -0.036, sign 31.8%
```

因此扩大 operation-machine pair 虽然产生了足够动作差异，但不能稳定提高
makespan。失败已排除 branch 污染、动作空操作和样本无分歧，当前问题收敛为
v3 对 FJSP 结构异质性的建模错误。下一步只做 `mk01/k2` 误差分解，不继续扩大
动作或引入学习方法。

### 全局 Makespan 关键性投影

误差分解显示，旧 v3 的局部 job completion 与故障机释放分量在 `mk01` 上无法
映射到全局收益。新增固定计划图投影：

```text
global_makespan_projection
```

它联合传播：

- job 直接前后继；
- 机器计划顺序；
- 机器间运输；
- 机器维修和物理可用时间；
- 所有 job projected completion。

最终只比较 wait/reassignment 的 projected global makespan，不再将局部 job
提前量直接作为系统收益。新互斥动作：

```text
global_makespan_operation_machine_reassignment
```

对照动作仍为旧 v3 operation-machine pair。计划图环、运输不可达或 selected
operation 不可投影时结构化 unavailable，不静默回退。

新增测试验证：当其它 job 的 planned completion 已主导 makespan 时，局部工序
提前不会产生伪全局收益。97 项 Docker 回归通过。下一步 eligibility-only 筛查
同时验证已有 terminal outcomes 上的 Pearson/sign calibration 和新旧选择分歧
覆盖率，两项 Gate 同时通过才允许新 terminal 实验。

#### 全局投影 v1 Infrastructure Gate

clean commit `0f5cf5d` 首轮筛查：

```text
coverage 92/120 = 76.7%
Pearson 0.288
sign accuracy 63.0%
selection disagreement clusters 10
```

28 个 unavailable units 全部来自 `mk01`。诊断发现 v1 按 planned start 与
operation key 重新排序机器队列；`mk01` 的 planned-start ties 使该任意顺序与
job precedence 形成 38 个 wait/reassignment 计划图环。

这属于基础设施失败，不能进入 estimator value 解释。projection v2 改为直接
消费 solver artifact 的权威 `operation_order`；只有改派到新机器后缺失的
selected operation 才按预计开始时间插入。v1 证据保留，v2 复筛沿用原 Gate。

#### 全局投影 v2 筛查

clean commit `ad1d47b`：

```text
coverage 99/120 = 82.5%
Pearson 0.288
sign accuracy 60.6%
selection disagreement clusters 11
```

权威 machine order 将 `mk01` 可校准 units 从 2 提升到 9，但没有改善总体相关性，
且方向准确率下降。分实例：

```text
k2:     Pearson +0.387, sign 56.7%
mfjs01: Pearson -0.682, sign 90.0%
mfjs02: Pearson +0.118, sign 33.3%
mk01:   Pearson +0.395, sign 66.7%
```

selection disagreement 覆盖 11 clusters、3 instances、2 topologies，但
Estimator Gate 未通过。因此不运行 global action terminal rollout，不继续在
相同 120 outcomes 上修改图传播或拟合权重。当前已验证固定计划图不足以近似
AGV 到达驱动的动态在线执行。

## 2026-08-04 DecisionBackend 策略后端

完成统一 typed decision contract：

```text
DecisionState
DecisionAction
SolverProfile
DecisionBudget
Decision
```

首批后端：

```text
FixedDecisionBackend
PriorityDecisionBackend
PortfolioDecisionBackend
```

事件控制器先执行 eligibility，再把 legal actions 交给后端；decision audit
保存完整配置、候选 score、预算和 selected action。strict config factory 对未知
字段直接报错，防止策略配置被静默丢弃。带 solver profile 的动作在缺少真实
`profile_activator` 时禁止执行，避免只有标签差异而没有物理 solver 差异。

机器故障透明策略：

```text
wait_only
v1_positive_advantage
v3_physical_positive_advantage
global_projection_positive_advantage
```

DecisionBackend 聚焦回归 9/9、SkyCausal 全量 Docker 回归 106/106 通过。
受控测试证明不同配置可产生四种不同 selected action；真实动态修复夹具进一步
证明 `wait_only` 保持原计划，而 `v1_positive_advantage` 实际触发单工序改派、
改变 assigned machine 并新增计划修订。该结果只通过接口级基础设施测试，不推翻
已有 v1/v3/global estimator 的负面 Value Gate。下一步先执行端到端 Strategy
Integrity Gate，再接真实 solver profile activator 和 Portfolio Headroom Gate。

## 2026-08-05 DecisionBackend 训练底座

批准并开始执行神经后端训练设计，但不把 `train()` 加入在线
`DecisionBackend`。新增：

```text
DecisionTransition
DatasetSplitManifest
DecisionDatasetManifest
TrainingRecipe
ModelArtifactManifest
```

event decision audit 通过严格 adapter 转成 transition。audit 已有 state、legal
actions、selected action 和 backend config；snapshot hash、behavior propensity、
planning/execution seed、duration、cost 与 terminal outcome 必须由物理 fork
rollout 显式提供，禁止猜测。

数据集按 cluster 切分，同 snapshot 和 counterfactual group 不跨 split；固化后
拒绝覆盖。artifact 将模型权重、feature/action schema、recipe、dataset/split
manifest、calibration、evaluation、model card、代码 commit 和镜像 digest 绑定
到 SHA256，并按 estimator、calibration、shadow、terminal value 顺序验证发布
证据。

`docker-compose.train.yaml` 提供无网络、只读根文件系统的独立契约入口。现有
Assigner trainer 算法未修改，包入口改为惰性加载，使纯契约工具不依赖未锁定的
PyTorch。

验证：

```text
训练契约聚焦 Docker 回归 10/10
SkyCausal 全量 Docker 回归 116/116
```

真实 solver profile activator 与 Portfolio Headroom Gate 未完成，因此尚未采集
正式训练集，也未实现或训练 action-value、BNN、MCTS prior/value、offline RL
模型。
