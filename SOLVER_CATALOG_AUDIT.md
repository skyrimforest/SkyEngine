# Solver Catalog Audit - Phase 2

审计日期：2026-08-12

审计基线：

```text
branch: trae/skycausal-research
base commit: 7ee6c46
Phase 0 stable base: 71dfb59
```

本报告区分三类对象：

1. **Runtime Factory entry**：可由执行内核三个既有 Factory 创建的
   solver，共 20 个。
2. **Admitted manifest**：已有 `SolverManifest` 的外部 FJSP 服务，共
   3 个。
3. **Discovered only**：源码、Docker、实验或 utility 中存在，但没有
   进入运行时 Factory 或正式 manifest 的实现。这些实现不得被后续
   Candidate Generator 自动准入。

Phase 2 只统一控制面，不改变 FJSP、Assigner、MAPF 各自的业务
decision，也没有实现 Candidate Generator、MCTS、UCT 或学习策略。

## 1. Gate 结论

- 三个既有 Factory 是运行时实例注册的唯一事实来源，没有新增第二套
  实例 registry。
- `SolverCatalog` 现在同时支持既有外部 manifest 和 Factory 派生的
  runtime entry。
- 20 个 runtime solver 均有显式 capability、lifecycle、状态导入导出
  和结构化失败语义。
- Coordinator 的旧 `plan()` 调用链保持不变；新研究代码按需通过
  `LegacySolverAdapter.solve()` 使用统一控制面。
- 本地已准入 solver 不直接修改 env、机器、工序或 AGV；它们只修改
  自身 plan、cursor、cache、RNG 和诊断状态。decision 仍由
  Coordinator / Executor 显式应用。
- `fjsp.http`、`mapf.http`、`assigner.nn` 已明确标为
  `snapshot_compatible=False`，不能进入要求 branch replay 的候选池。
- 可以进入**受 capability 过滤和 allowlist 约束**的 Candidate
  Generator 设计阶段；不能把全部发现到的 solver 无条件加入候选池。

## 2. Runtime Catalog 总览

`Y` 表示 capability 明确支持；`N` 表示明确不支持。Snapshot 的 `N`
是准入阻断条件，不是未调查状态。

| Solver ID | Domain | Online | Dynamic | Stateful | Warm Start | Deterministic | Snapshot | Time Budget | Replan | Fallback |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fjsp.greedy` | FJSP | Y | N | Y | N | Y | Y | N | N | none |
| `fjsp.http` | FJSP | Y | N | Y | N | N | N | N | N | none |
| `fjsp.online_fjsp` | FJSP | Y | Y | Y | N | N | Y | Y | Y | none |
| `assigner.adaptive_coupling` | Assigner | Y | Y | N | N | Y | Y | N | N | `internal.greedy_match` |
| `assigner.coupling_hungarian` | Assigner | Y | Y | N | N | Y | Y | N | N | `internal.greedy_match` |
| `assigner.fifo` | Assigner | Y | Y | N | N | Y | Y | N | N | none |
| `assigner.greedy` | Assigner | Y | Y | N | N | Y | Y | N | N | none |
| `assigner.hungarian` | Assigner | Y | Y | N | N | Y | Y | N | N | `internal.greedy_match` |
| `assigner.least_congestion` | Assigner | Y | Y | N | N | Y | Y | N | N | none |
| `assigner.load_balance` | Assigner | Y | Y | N | N | Y | Y | N | N | none |
| `assigner.nearest` | Assigner | Y | Y | N | N | Y | Y | N | N | none |
| `assigner.nn` | Assigner | Y | N | Y | N | N | N | N | N | none |
| `assigner.random` | Assigner | Y | N | Y | N | N | Y | N | N | none |
| `assigner.sjt` | Assigner | Y | Y | N | N | Y | Y | N | N | none |
| `assigner.urgency` | Assigner | Y | Y | N | N | Y | Y | N | N | none |
| `mapf.astar` | MAPF | Y | N | Y | N | N | Y | N | N | none |
| `mapf.http` | MAPF | Y | N | Y | N | N | N | N | N | none |
| `mapf.liveness_guard` | MAPF | Y | Y | Y | N | N | Y | N | N | `mapf.reservation_astar` |
| `mapf.reservation_astar` | MAPF | Y | Y | Y | N | Y | Y | N | N | `internal.pibt_step` |
| `mapf.rolling_mapf_http` | MAPF | Y | N | Y | N | N | Y | Y | Y | `internal.wait_and_replan` |

三个正式外部 FJSP manifest：

| Solver ID | Algorithm | Dynamic | Stateful in client | Warm Start | Deterministic claim | Snapshot | Time Budget | Global RNG | Admission |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `fjsp.cp_sat` | CP-SAT / Best | Y | N | Y, schedule hint | N, conservative | Y, request-isolated | Y | N | shadow |
| `fjsp.de` | Differential Evolution | Y | N | N | N | Y, process-isolated | Y | Y, worker process | shadow |
| `fjsp.pso` | Particle Swarm | Y | N | N | N | Y, process-isolated | Y | Y, worker process | shadow |

这里的 `snapshot=Y` 表示 manifest 调用是独立请求，恢复依赖输入、seed、
config 和 incumbent artifact，不表示可保存外部进程的任意内存。

## 3. 统一输入和输出边界

### FJSP

输入仍是：

```text
{"jobs": list[Job], "machines": list[Machine]}
```

输出仍是包含 `machine_actions` 和/或 `transfer_requests` 的 mapping。
runtime adapter 不把它转换成 MAPF 或 Assigner decision。

### Assigner

输入仍是 task observation，主要字段是：

```text
agents
machines
pending_transfers
env_timeline
prev_metrics
```

输出仍是：

```text
{"assignments": {agv_id: RoutingTask | None},
 "pending_transfers": list[RoutingTask]}
```

### MAPF

`astar` 和 Liveness Guard 的 primary 使用 Pogema 局部 observation；
Reservation A* 和 rolling client 使用全局 obstacles、starts、goals。
输出仍是每个 AGV 的单步 action sequence。

## 4. Runtime Solver 详细审计

### 4.1 FJSP

#### `fjsp.greedy`

- 源码：
  `sky_executor/grid_factory/factory/Component/JobSolver/priority_solver/solver.py`
- 初始化参数：`transfer_time_estimator`, `priority_rule`。
- 调用入口：`JobSolverFactory.create("greedy")`，Coordinator 每步调用
  `plan(job_observation)`。
- 行为：第一次调用生成固定全局计划，之后按 `time_stamp` 逐步弹出
  ready transfer；不会针对动态机器故障重新求解。
- 内部状态：`initialized`, `fixed_plan`, `transfer_requests`,
  `time_stamp`, `task_idx`, `PlanRevisionLedger`。
- RNG：主 `priority_greedy` 路径不使用 RNG；输入 observation 不被修改。
- 失败：缺机器由 adapter 返回 `INFEASIBLE`；动态故障约束返回
  `UNSUPPORTED`；真正实现错误继续抛异常。
- Snapshot：显式 `get_state/set_state` 覆盖 fixed plan、cursor、待触发
  transfer 和 revision ledger。
- Budget/fallback：没有 compute budget，也没有隐式 fallback。

#### `fjsp.http`

- 源码：
  `sky_executor/grid_factory/factory/Component/JobSolver/http_solver/http_job_solver.py`
- 初始化参数：`service_url`, `algorithm`, `config`, `timeout`。
- 调用入口：`JobSolverFactory.create("http")`，远端 `/plan`；仅 PSO
  legacy 路径暴露 `/replan`。
- 行为和副作用：只序列化 observation 并发 HTTP，不修改 env；远端
  legacy server 持有模块级全局 solver，session/branch 隔离不成立。
- RNG/确定性：由远端算法及全局服务状态决定。
- 失败：HTTP timeout、HTTP status 和 transport error 由 adapter 映射
  为 `TIMEOUT`、`INVALID_INPUT` 或 `ERROR`。
- Snapshot：本地静态配置可复制，但无法捕获远端全局 solver，因此
  capability 明确为 `snapshot_compatible=False`。
- Budget：`timeout` 是 transport timeout，不是可审计的 solver compute
  budget，故 capability 为 false。
- Fallback：无。

#### `fjsp.online_fjsp`

- 源码：
  `sky_executor/grid_factory/factory/Component/JobSolver/http_solver/replayable_http_job_solver.py`
  和 `online_fjsp_gateway.py`。
- 初始化参数：`service_url`, `algorithm`, `config`, `timeout`, `gateway`。
- 调用入口：`JobSolverFactory.create("online_fjsp")`；gateway 调用隔离的
  full-plan `/solve` 协议。
- 内部状态：transfer cursor、plan revision ledger、schedule audit、
  solver config、artifact cache、request counters 和诊断。
- 副作用：修改自身 cache/ledger，不修改 env；计划激活由
  `PlanRevisionActivator` 显式执行。
- RNG/确定性：client 自身无全局 RNG；结果依赖远端算法、deadline 和
  wall-clock，故不声明 deterministic。
- Dynamic/replan：支持 residual problem、计划 revision、partial repair
  和 freshness/rebase 所需上下文。
- Snapshot：显式保存 solver 和 gateway 状态；存在 unresolved async
  request 时拒绝 snapshot，而不是保存不完整状态。
- Budget：`SolverBudget.time_limit_ms` 绑定到 gateway `budget_ms` 和
  solver config。iteration/node limit 未绑定，返回 `UNSUPPORTED`。
- 失败：`OnlineFJSPGatewayError.failure_type` 映射到 `TIMEOUT`,
  `INFEASIBLE`, `INVALID_INPUT`, `ERROR`。
- Fallback：无静默算法替换。

### 4.2 Assigner

所有规则式 Assigner 都通过 `AssignerFactory` 创建，读取同一 task
observation，构造新的 assignments/remaining list，不写 AGV、
RoutingTask、Machine 或 env。它们没有 wall-clock 依赖，也没有
compute budget。

| Solver | 源码目录 | 初始化参数 | 决策规则 | 状态/RNG/限制 |
|---|---|---|---|---|
| `adaptive_coupling` | `adaptive_coupling_assigner` | 五个 base weight | 按拥堵、饥饿、等待和积压动态调整代价，再 Hungarian | 无跨调用状态；无 SciPy 时 greedy match |
| `coupling_hungarian` | `coupling_hungarian_assigner` | 五个固定 weight | 八维耦合特征加权 Hungarian | 无跨调用状态；无 SciPy 时 greedy match |
| `fifo` | `fifo_assigner` | none | task create time 优先，再选最近 AGV | 无跨调用状态 |
| `greedy` | `greedy_assigner` | `wait_weight` | distance 减 wait bonus 的逐 AGV greedy | 无跨调用状态 |
| `hungarian` | `hungarian_assigner` | none | 最小总距离 Hungarian | 无跨调用状态；无 SciPy 时 greedy match |
| `least_congestion` | `least_congestion_assigner` | `congestion_weight` | distance 加目标区域拥堵代价 | 无跨调用状态 |
| `load_balance` | `load_balance_assigner` | none | 已完成任务少的 AGV 优先，再选最近 task | 无跨调用状态 |
| `nearest` | `nearest_assigner` | none | 先保留最高 priority task，再做最近距离 greedy | 无跨调用状态 |
| `nn` | `nn_assigner` | none | Torch score matrix 后翻译为 assignment | 模型惰性 cache；当前缺 Torch；见下文限制 |
| `random` | `random_assigner` | `seed` | 从剩余可行 task 随机选择 | 实例私有 `random.Random`，state 可恢复 |
| `sjt` | `sjt_assigner` | none | 短运输 task 优先，再选最近 AGV | 无跨调用状态 |
| `urgency` | `urgency_assigner` | `distance_weight` | MWKR-style urgency 加距离 tie-break | 无跨调用状态 |

共同失败语义：

- 没有 pending transfer：`SUCCESS` 加空 decision。
- 有 transfer 但没有 AGV，或全部 AGV 为 DOWN：
  `NO_ASSIGNMENT`，保留 pending transfer。
- legacy solver 返回 `None`：统一为 `NO_ASSIGNMENT`。
- 非 mapping decision：属于 contract/programming error，抛异常。

特殊风险：

- `assigner.random` 原先消费进程级 Python RNG。本阶段改为实例私有
  `random.Random(seed)`，并显式保存 `rng_state`，clone 间不共享 RNG。
  它不会在混合健康/故障车队中过滤 DOWN AGV，因此 dynamic capability
  为 false；统一 adapter 在声明动态故障约束时 fail-closed。旧
  `plan()` 路径未改写，调用方仍必须避免在该条件下选择它。
- `assigner.nn` 在构造时不再立即导入 Torch，Catalog 可完成审计。
  当前锁定环境没有 Torch，`runtime_available=False`。若
  `NN_MODEL_PATH` 不存在，Torch 会用全局 RNG 初始化随机模型，因此
  capability 明确为 `deterministic=False`, `uses_global_rng=True`,
  `stateful=True`, `snapshot_compatible=False`。其 raw feature path
  同样不会过滤部分 DOWN AGV，故 dynamic capability 为 false。该
  solver 当前禁止进入 rollout 候选池。

### 4.3 MAPF

#### `mapf.astar`

- 源码：
  `sky_executor/grid_factory/factory/Component/RouteSolver/astart_solver/astar_solver.py`
- 初始化参数：`random_seed`, `random_rate`。
- 输入/输出：每个 AGV 的局部三通道 observation，返回 action list。
- 状态：每个 agent 的 A* OPEN/CLOSED/obstacle cache、实例私有 NumPy
  `RandomState`、no-path counters。
- RNG：不使用全局 NumPy RNG；`random_rate > 0` 时结果 stochastic。
- Dynamic：每步按当前局部障碍重算，但没有 AGV status context，不能
  保证 DOWN AGV 输出 wait；dynamic failure capability 为 false。它也
  不提供多 AGV 冲突保证。
- No path：旧 `plan()` 为兼容仍返回 wait action；新增诊断
  `last_no_path_agents`，adapter 返回 `NO_PATH`，不再报告为成功。
- Snapshot：adapter 深复制 planner cache、RNG 和 counters；非空
  observation 回放已验证。
- Budget/fallback：固定内部 `max_steps=500`，无外部 budget，无 fallback。

#### `mapf.http`

- 源码：
  `sky_executor/grid_factory/factory/Component/RouteSolver/http_solver/http_route_solver.py`
  的 `HTTPRouteSolver`。
- 初始化参数：`service_url`, `timeout`。
- 行为：每步把 observation 发到远端 `/plan`；不修改 env。
- 状态/随机性：远端 service 的实例、cache、模型和 RNG 不受本地
  snapshot 控制。
- Dynamic：legacy client 没有 task context、AGV status 或 session
  契约，不能可靠处理部分 AGV failure，capability 为 false。
- 失败：HTTP deadline/no-solution/invalid path 分别映射到
  `TIMEOUT`/`NO_PATH`/`ERROR`。
- Snapshot：明确为 false；transport timeout 不等于 compute budget。
- Fallback：client 无 fallback，远端若有算法替换必须由远端协议报告。

#### `mapf.reservation_astar`

- 源码：
  `sky_executor/grid_factory/factory/Component/RouteSolver/reservation_astar_solver.py`
- 初始化参数：`seed`, `max_time`，以及兼容 rolling config 的 kwargs。
- 输入/输出：全局 obstacles、starts、goals，返回冲突规避单步 action。
- 状态：reservation paths、assigned goals、active mask、expected
  positions、goal/obstacle signature、replan serial、PIBT state/counters。
- RNG：当前规划顺序确定，`seed` 作为配置状态保存，不消费全局 RNG。
- Dynamic：目标、障碍或实际位置变化触发显式 replan。
- Fallback：space-time prioritized A* 失败后进入 PIBT-style 单步器；
  `pibt_fallback_count` 和 event 使 adapter 设置
  `fallback_used=True`。
- Snapshot：显式 `get_state/set_state` 覆盖 path、reservation 和 fallback
  状态；Phase 1 全环境 replay 连续 20 步一致。
- Budget：`max_time` 是搜索 horizon 配置，不是在线 wall-clock
  `SolverBudget`。

#### `mapf.liveness_guard`

- 源码：
  `sky_executor/grid_factory/factory/Component/RouteSolver/liveness_guard_solver.py`
- 初始化参数：A* RNG 配置、stall threshold、recovery window 和 fallback
  horizon/order limit。
- 行为：正常使用 local A*；检测 transport stall 后，在 recovery window
  内切换 Reservation A*。
- 状态：primary A* 全状态、fallback 全状态、progress map、stall
  counters、fallback window/reason/events。
- RNG：primary 的实例私有 NumPy RNG；因此 capability 不声明
  deterministic。
- Dynamic：supervisor 忽略 DOWN AGV 的 progress，并在 primary 或
  fallback 返回后显式将 DOWN AGV action 置为 wait；该行为由
  `forced_down_wait_count` 诊断并通过专项测试验证。
- Fallback：`A* -> Reservation A* -> PIBT-style step` 两层路径均有
  counters 和 diagnostics。
- Snapshot：显式保存 primary、fallback 和 supervisor 状态；已验证
  restore 后 fallback action 一致。
- Budget：无统一 wall-clock budget。

#### `mapf.rolling_mapf_http`

- 源码：
  `sky_executor/grid_factory/factory/Component/RouteSolver/http_solver/http_route_solver.py`
  的 `RollingMAPFHTTPRouteSolver`。
- 初始化参数：service/transport timeout、`time_limit_ms`、seed、retry、
  refinement、planning horizon、execution window、LNS/EECBS/CBSH2
  配置、cancel grace 和 deadline fallback。
- 状态：session prefix/id、request serial、goal signature、cached plan
  cursor、consumed action prefix、probe RNG、metrics、failure events。
- RNG：实例私有 probe `RandomState`；远端算法和 wall-clock deadline
  使整体不声明 deterministic。
- Dynamic/replan：目标或障碍变化、计划耗尽、执行偏离会重新查询。
- AGV failure：base client 对带任务但 DOWN 的 AGV 没有强制 hold，
  因此不能声明完整 dynamic failure support。
- Budget：`SolverBudget.time_limit_ms` 绑定 `time_limit_ms`，请求携带
  absolute hard deadline 和 cancel protocol。
- Fallback：deadline 或 transport failure 使用显式
  `wait_and_replan`；result 同时报告 primary `TIMEOUT` 和
  `fallback_used=True`，diagnostics 保留 failure attempts。
- Snapshot：本地保存 cursor、prefix、RNG、counters；恢复时创建远端
  session、重求解并核对已消费动作前缀。它是 snapshot compatible，
  但仍依赖远端 solver 在相同输入/seed 下可重建相同前缀。

## 5. 外部和未准入 Solver Inventory

### 5.1 SkyEngine-FJSP sibling repository

仓库：

```text
../SkyEngine-FJSP
```

| Family | 主要源码 | 服务入口 | 状态、RNG、budget 与限制 |
|---|---|---|---|
| CP-SAT / Best | `OR-solver/best_solver.py`, `online_best_solver.py` | `best_solver_server.py` | 单 worker、seed、time limit；支持 schedule hint；`/solve` 使用 request-local worker；legacy `/plan` 使用全局 solver |
| DE | `FJSP-master/DE_solver/de_solver.py`, `online_de_solver.py` | `de_solver_server.py` | max generation、seed、deadline/stop callback；调用 `np.random.seed`，仅因独立 worker process 才隔离 |
| PSO | `FJSP-master/PSO_solver/pso_solver.py`, `online_pso_solver.py` | `pso_solver_server.py` | max generation、seed、deadline/stop callback；调用全局 NumPy RNG，必须保持 process 隔离 |
| DRL / Multi-PPO | `End-to-end-DRL-for-FJSP-main/online_drl_solver.py` | `drl_solver_server.py` | Torch/CUDA、模型文件、全局 config/service solver；无正式 manifest、session 和 snapshot 契约 |

CP-SAT、DE、PSO 的正式对接使用现有 manifest。DRL 只记录为
discovered-only，不得自动准入。

SkyEngine 主仓库还发现以下未注册 FJSP utility：

- `utils/ORScheduler.py` 的 OR-Tools helper。
- `utils/op_priority_greedy.py` 和 `utils/rule_based_solver.py` 的
  priority/rule helper。
- 两个 utility 文件中的 local search、simulated annealing 和 genetic
  algorithm。

这些 utility 不是 Factory solver。其中 local search、SA、GA 使用
模块级 Python `random`，没有 lifecycle、budget 或 snapshot 契约，
不能作为独立候选。

### 5.2 SkyEngine-MAPF sibling repository

仓库：

```text
../SkyEngine-MAPF
```

| Backend | 主要源码/入口 | 状态、failure、budget 与限制 |
|---|---|---|
| A* HTTP | `A-star/astar_solver.py`, `astar_server.py` | local online A*；简单 service instance，无 rolling session snapshot |
| MAPF-GPT | `MAPF-GPT-main/gpt_solver.py`, `gpt_server.py` | Torch/GPU/大模型权重；模型和 service state 未纳入 snapshot |
| Python LaCAM | `pylacam-pibt/lacam_server.py` | 单 service action cache；没有 classical adapter 同等级 session 隔离 |
| Python PIBT | `pypibt-main/pibt_server.py`, `src/pypibt/pibt.py` | seed/max timestep；单 service cache，session 隔离不足 |
| EECBS | `adapters/classical_http_server.py`, `third_party/eecbs` | per-session cache、request id、hard deadline、process-group kill、结构化 failure |
| PBS | 同一 adapter，`third_party/pbs` | 同上；失败不会静默调用 EECBS |
| MAPF-LNS2 | 同一 adapter，`third_party/mapf_lns2` | 同上；seed/deadline 敏感 |
| LaCAM3 | 同一 adapter，`third_party/lacam3` | 同上；configuration-row 输出解析 |
| CBSH2-RTC | 同一 adapter，`third_party/cbsh2_rtc` | 同上；可配置 SIPP |
| LG-LaCAM | 同一 adapter，`third_party/lg_lacam` | 同上；local-guidance 参数显式传递 |
| RHCR-style PBS | 同一 adapter 的 `rhcr_style_pbs` | PBS full paths 加 client execution window，不是原生 RHCR solver |

原生 RHCR binary 虽在 third-party 中构建，但当前没有任意
starts/goals 的正式 HTTP backend。不能把 `rhcr_style_pbs` 记为原生
RHCR。

Classical adapter 的 solver failure 是结构化 failure，不会在
PBS/CBS/LaCAM 失败后偷偷改跑 EECBS。Python LaCAM/PIBT 和 MAPF-GPT
在补齐 session/snapshot contract 前不得进入 counterfactual branch。

### 5.3 Experiment-only Assigner

发现但未注册：

- `experiment/moe_ppo/moe_assigner.py`
- `experiment/moe_grpo/moe_assigner.py`
- `experiment/grpo_learned/model.py` 的 `GRPOAssigner`

这些对象属于训练/实验代码，依赖 Torch、checkpoint、trainer RNG 和
模型状态，不属于当前稳定执行内核 Catalog。本阶段没有把学习型 policy
提前纳入统一 runtime registry。

## 6. 统一控制面

核心定义位于：

```text
sky_executor/grid_factory/factory/Component/solver_protocol.py
```

统一 lifecycle：

```python
class BaseSolverLifecycle(Protocol):
    def solve(
        self,
        observation,
        *,
        constraints=None,
        budget=None,
        context=None,
    ) -> SolverResult:
        ...

    def reset(self, context=None) -> None:
        ...

    def export_state(self) -> dict:
        ...

    def import_state(self, state) -> None:
        ...

    def capability(self) -> SolverCapability:
        ...
```

统一 result：

```python
@dataclass
class SolverResult:
    status: SolverStatus
    decision: Any | None
    feasible: bool
    runtime_ms: float | None
    diagnostics: dict[str, Any]
    fallback_used: bool = False
```

状态集合：

```text
SUCCESS
INFEASIBLE
TIMEOUT
UNSUPPORTED
ERROR
NO_PATH
NO_ASSIGNMENT
INVALID_INPUT
```

统一 capability：

```text
domain
online
deterministic
supports_dynamic_failure
supports_warm_start
supports_time_budget
stateful
snapshot_compatible
incremental
supports_replan
mutates_observation
uses_global_rng
fallback_solver
```

统一 budget 当前支持：

```text
time_limit_ms
max_iterations
node_limit
```

只有 `fjsp.online_fjsp` 和 `mapf.rolling_mapf_http` 绑定了 runtime
`time_limit_ms`。未绑定的 iteration/node budget 明确返回
`UNSUPPORTED`，不会假装执行了预算。

Catalog 查询：

```python
catalog.list_all()
catalog.list_by_domain("MAPF")
catalog.get("mapf.astar")
catalog.capability("mapf.astar")
catalog.available(
    domain="MAPF",
    require={
        "online": True,
        "supports_dynamic_failure": True,
    },
)
catalog.create_solver("mapf.astar", random_seed=42, random_rate=0.0)
```

`runtime_solver_entries()` 每次从三个既有 Factory 的 `_registry` 读取
实现。如果注册名和 capability metadata 不完全相等，Catalog 立即
报错，防止新增 solver 后漏审计。

## 7. Failure 和 Fallback Semantics

规则：

```text
预期算法失败、无解、超时、依赖缺失 -> SolverResult
invariant violation、类型契约破坏、programming bug -> exception
```

具体映射：

| 条件 | Result |
|---|---|
| FJSP 有 job 但无可运行机器 | `INFEASIBLE` |
| 有 pending transfer 但无可运行 AGV | `NO_ASSIGNMENT` |
| local A* 无路 | `NO_PATH`，保留 legacy wait decision |
| HTTP 408/504 或 hard deadline | `TIMEOUT` |
| 可选依赖缺失 | `UNSUPPORTED` |
| dynamic condition 不在 capability | `UNSUPPORTED` |
| 输入 family/type 不合法 | `INVALID_INPUT` |
| transport/service 非预期失败 | `ERROR` |
| `AssertionError` 或未知程序异常 | 原样 raise |

Fallback 可观测性：

| Primary | Fallback | 触发证据 |
|---|---|---|
| Hungarian variants | internal greedy match | SciPy availability，result diagnostics |
| Reservation A* | PIBT-style step | counters 和 fallback events |
| Liveness local A* | Reservation A* | stall reason、activation/release events |
| Liveness Reservation A* | PIBT-style step | nested counters/events |
| Rolling MAPF remote query | wait-and-replan | query event、failure attempts、policy |

`SolverResult.fallback_used` 和 `diagnostics["fallback"]` 会暴露实际
fallback。外部 classical solver 没有配置跨算法静默 fallback。

## 8. Snapshot、Clone 和实验隔离

验证层次：

1. 20 个 Factory entry 均可实例化为 lifecycle adapter，执行
   `export_state -> import_state -> reset`。`assigner.nn` 在未加载模型
   的控制面可实例化，但 capability 仍禁止 snapshot 准入。
2. 当前可运行的 11 个 Assigner 均用非空 observation 执行
   `S0 -> solve -> restore S0 -> solve`，decision 和最终 state 一致。
3. `assigner.random` 额外验证 RNG replay 以及两个 clone 不共享
   mutable RNG。
4. `mapf.astar` 用非空 grid 验证 RNG、planner cache 和 decision replay。
5. `mapf.liveness_guard` 已有 fallback action restore 测试。
6. `mapf.rolling_mapf_http` 已有 cached plan、consumed prefix 和远端
   rebuild/seek 测试。
7. `fjsp.online_fjsp` 已有 full plan、local cursor、revision ledger 和
   gateway cache restore 测试。
8. Phase 1 从同一 env snapshot 对
   `greedy + nearest + reservation_astar` 连续 20 步重复恢复和独立
   clone，动作、异常、指标、每步 snapshot hash 完全一致。

隔离结论：

- local solver adapter 每次创建独立实例，clone 深复制内部状态。
- Random Assigner 和 A* 不再依赖进程全局 RNG。
- DE/PSO 的全局 NumPy RNG 只能在独立 worker process 中使用，禁止
  同进程并发共享。
- `fjsp.http` 和 `mapf.http` 的远端状态不可控，已通过 capability
  阻止 snapshot-required admission。
- `assigner.nn` 的 Torch 全局 RNG/模型 cache 未完成契约，已阻止准入。
- rolling remote restore 仍依赖相同 seed/config 下的动作前缀一致性；
  divergence 会 raise，不会静默继续。

## 9. 本次代码改造和兼容性

新增：

```text
sky_executor/grid_factory/factory/Component/solver_protocol.py
experiment/skycausal/runtime_solver_catalog.py
test/skycausal/test_phase2_solver_catalog.py
SOLVER_CATALOG_AUDIT.md
```

修改：

- 扩展既有 `experiment/skycausal/solver_catalog.py`，加入 runtime Factory
  entry、capability filter 和 adapter creation。
- Random Assigner 改为实例私有 RNG，并增加显式 state schema。
- local A* 增加 no-path diagnostics。
- NN Assigner 改为惰性加载，缺依赖通过统一 result 报告。
- 冻结 calibration protocol 只同步新增实现文件的 SHA256；workload、
  实验授权、预算和统计语义未修改。

向后兼容：

- 三个 Factory 名称和 `create()` 不变。
- Coordinator 仍直接调用各 solver 的 `plan()`。
- legacy decision shape 不变。
- Phase 1 snapshot schema 和 `ExogenousTape` 语义不变。
- 没有 migration；研究控制层可增量采用 adapter。

## 10. 真实测试结果

最终代码上的结果：

```text
SkyCausal full suite:
393 passed in 12.43s

Phase 2 solver catalog subset:
11 passed in 2.37s

Execution kernel and config regression:
30 passed in 1.55s

Phase 1 snapshot tests in container:
3 passed in 2.72s

Host Phase 0 online smoke:
8/8 PASS
termination_reason=job_done
final_step=77

Docker Phase 0 online smoke:
8/8 PASS
termination_reason=job_done
final_step=77
```

Docker artifact：

```text
image: skyengine-online:phase2-research
digest/id:
sha256:7c93fcf51fafaaf49f7e3c498a9446196da1ccf7c8d12ad82151e205aa8ad741
```

容器 Phase 1 使用镜像内执行源码，只读挂载
`test_snapshot_determinism.py`。Docker online smoke 使用
`Greedy + ReservationAStar + Nearest`，未启用外部 HTTP solver。

旧 `test/env_test/test_lifecycle.py` 仍因仓库缺少正式
`dataset/fjsp` 无法收集，与 Phase 0/1 已记录边界一致；本阶段没有把
它计入 30 项执行内核回归，也没有伪造通过数字。

## 11. Remaining Risks 和 Phase 3 准入条件

当前仍不能安全地把以下对象加入 Candidate Generator：

1. `fjsp.http`：legacy 远端 `/plan` 使用全局 solver，无 session 和
   snapshot 隔离。
2. `mapf.http`：远端 backend、cache、RNG 和 session 契约不明确。
3. `assigner.nn`：缺 Torch/正式模型 artifact；无模型时还会消费 Torch
   全局 RNG。
4. FJSP DRL：模型、设备、全局 service solver 和 snapshot 契约未准入。
5. Python LaCAM/PIBT legacy server：缺少 classical adapter 同等级
   per-session 隔离。
6. MAPF-GPT：GPU/权重、模型状态和 session replay 未准入。
7. utility SA/GA/local search：使用全局 Python RNG，没有 lifecycle
   和 budget。
8. rolling MAPF：虽可 restore，但 wall-clock 和远端重求解仍可能造成
   prefix divergence，必须保留 fail-closed 检查。
9. DE/PSO：只允许 process-isolated worker，不允许同进程多线程复用。
10. 外部 classical/FJSP solver 的 live service admission、镜像 digest
    和 deadline 压测属于后续单独 gate；本阶段完成的是源码与接口审计，
    未把所有 sibling backend 构建并运行一遍。

进入下一阶段时必须：

- 只从 `catalog.available()` 取候选，不按 solver name 写分支。
- Counterfactual rollout 要求
  `snapshot_compatible=True`、`uses_global_rng=False`，或明确使用独立
  process worker。
- 外部 solver 还必须要求 immutable image digest、request/session id、
  seed、hard deadline 和结构化 failure。
- 每个 rollout branch 创建独立 solver adapter；禁止复用 mutable
  solver 实例。
- fallback 必须进入实验日志和比较标签。

结论：统一 Catalog、lifecycle、failure、capability 和本地 branch
隔离基础已经具备。下一阶段可以设计受限 Candidate Generator，但在
上述 exclusion list 清空或建立强制 admission filter 前，不能宣称
“所有 solver 均可安全 counterfactual rollout”。

## 12. Phase 2 Definition of Done

```text
[x] 所有现有 FJSP runtime、external、utility solver 已盘点
[x] 所有现有 Assigner runtime 和 experiment-only 实现已盘点
[x] 所有现有 MAPF runtime 和 sibling backend 已盘点

[x] 所有 runtime solver capability 明确
[x] failure semantics 明确
[x] fallback 明确
[x] RNG 来源明确
[x] statefulness 和 cache 明确

[x] snapshot compatibility 已逐项判定并验证准入实现
[x] 不安全 shared mutable state 已修复或通过 capability 阻断

[x] 复用既有 Factory 和 SolverCatalog
[x] 建立统一 lifecycle/result/capability
[x] 旧在线 plan 路径保持兼容

[x] Phase 0 host regression PASS
[x] Phase 1 regression PASS
[x] Phase 2 tests PASS
[x] Docker regression PASS
[x] SOLVER_CATALOG_AUDIT.md 完成
```
