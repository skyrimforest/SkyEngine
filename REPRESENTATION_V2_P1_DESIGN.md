# 环境属性建模 V2（StructuredStateExporter）详细设计

状态：设计稿，供 P1 评审。未授权任何实现、训练或 R1–R5。
上游依据：
- `REPRESENTATION_V2_P0_AUDIT.md`（P0 清单与源契约缺陷）
- `PHASE7_7_OBSERVABILITY_SELECTIVE_OVERRIDE_AUDIT.md`（混叠诊断与 77-B 路由）
- `PHASE7_6B_DECISION_STABLE_ROOT_SELECTION_AUDIT.md`（B3 失败模式）

---

## 1. 设计目标

本 infra 要解决一个具体问题：

> Phase 7.7 证明"逐状态隐藏分数"在 R0 静态聚合特征下不可估计
> （root Spearman 0.0048、跨拟合 R²=-0.09、NN 混叠率 35%@1%）。
> V2 的目标是为 ΔQ(s, switch) 预测提供充分、无混叠、决策时刻可观测的
> 结构化环境状态。

三条硬性设计约束：

1. **可部署性**：任何字段在真实决策时刻（含 t=0）可观测，禁止依赖未来
   Tape、分支结果、Q 标签。
2. **无混叠**：实体级信息不得在导出前被聚合抹平（P0 混叠案例中
   15/15 对在 R0 聚合下不可区分，但 processing 矩阵与 job 元数据均不同）。
3. **确定性**：同状态 → 同字节 → 同语义哈希；实体重排不改变导出。

## 2. 分层架构

```text
L0  源数据层     sky_executor/grid_factory/factory/
                 grid_factory_env.py（Job/Operation/Machine/RoutingTask/AGV/pogema）
                 snapshot.py（env_snapshot / runtime_snapshot 既有机制）
L1  契约修复层   config → runtime 元数据传播（P1a，先行独立交付）
L2  导出层       experiment/skycausal/representation_v2/exporter.py（新建）
                 StructuredStateExporter：唯一导出入口
L3  校验层       契约测试 + 置换不变性 + 防火墙 + 混叠复诊断
L4  消费层       特征组 F0–F4（只读 RootObservation，不允许反向依赖）
```

依赖方向严格单向 L0→L1→L2→L4，L3 横切。导出器不得修改环境状态，
不得调用求解器，不得读取 `ExogenousTape`。

## 3. Schema：六个模型输入域 + 三个禁止域

Schema 版本号：`skycausal.structured-state.v2`。全部为 canonical JSON
（sorted keys、finite floats），沿用 v1 `feature_schema.py` 的
`_json_value` 规则，保证语义哈希稳定。

### 3.1 `global_context`

| 字段 | 类型 | 来源 | t=0 可用 |
|---|---|---|---|
| `timestamp_sim` | int | `env_snapshot.env_timeline` | 是 |
| `current_event_state` | obj | `pogema_env.last_events / event_metrics / active_exception_obstacles` | 是 |
| `epoch_marker` | str | 决策根所属 episode/决策点标识 | 是 |

### 3.2 `production_graph`（离散实体图，非向量）

节点/边类型（来自 P0 字段映射，全部为 `candidate_input`）：

```text
operation_node:
  identity        {job_id, op_id}
  status          ops[].status
  duration_state  {proc_time, nominal_proc_time, sampled_proc_time}
  known_uncertainty {processing_time_config, processing_time_distribution}
  temporal_state  {created_at, arrive_machine_at, start_process_at, finish_process_at}
  execution_state {wait_for_machine_time, remaining_proc_time,
                   accumulated_process_time, preemption_count}
machine_node:
  identity        {id, location}
  availability    {status, repair_remaining, down_reason}
  remaining_busy  machine_process_time[id]
  control_state   {suspended_ops, urgent_reservations}
  queue_state     input_queue[] → machine_queue_edges（保序、显式）
job_context:
  {job_id, arrival_time/release, due_time, priority, name,
   completion_time}   ← 仅在 L1 契约修复后解除 blocked
edges:
  precedence_edges        ops[i]→ops[i+1]（DAG）
  operation_machine_edges machine_options / machine_options_with_time
                           （兼容性 + 加工时间，实体级而非聚合）
  current_assignment_edge ops[].{assigned_machine, assigned_robot, assigned_node}
                          + machines[].current_op（双向一致性校验）
  machine_queue_edges     machines[].input_queue[]
```

### 3.3 `transport_graph`

```text
transfer_task_node:
  identity        {task_id, job_id, op_id}
  spatial         {source, destination, candidate_machines, current_goal}
  temporal_state  {create_time, assign_time, pickup_time, finish_time}
  priority_state  {ready_time, priority, request_id}
  load_state      {assigned_from, assigned_agent_id, pickup_at, is_loaded}
task_operation_edges     task ↔ operation
task_machine_edges       task ↔ candidate machines
task_agv_edges           {pending, buffered, to_assign, active} 四队列全量
agv_finished_task_counts agv_finished_tasks 汇总（保序）
```

### 3.4 `agv_mapf` 与 `mapf_interaction`（7.7 未测假设的主战场）

```text
agv_nodes:
  current_vertex      grid_state.positions_xy[]
  observation_goal    finishes_xy[] + is_active/was_on_goal
  availability        {agv_status, agv_repair_remaining, agv_down_reason}
  current_plan_context runtime_snapshot.mapf_state._paths/_assigned_goals/
                       _active_mask/_expected_positions
  reference_path_tokens 由 (current_position, current_goal, current_map)
                       计算的确定性最短路 token 化（derived，非仿真未来）
mapf_interaction_graph:
  conflict_edges   参考路径对之间的顶点/边冲突（离散时间窗）
  following_edges  同通道前后车关系（间距、速差）
map_graph:
  adjacency_and_current_blocks  obstacles（含临时障碍）
  static_cache                  config.topology（gridWidth/Height/zones/waypoints）
  vertex_features               度、割点、死端、corridor_id（derived）
```

**可用性条件（关键设计点）**：`reference_path_tokens`、
`mapf_interaction_graph`、`temporal_context` 标注为
`availability: "runtime"`——t=0 恒为空容器（不是 null，不是合成值），
t>0 决策根才填充。schema 中每个节点带 `availability` 字段，消费层据此
自动降级，杜绝 P0 第 4 条入口条件禁止的"合成缺失证据"。

### 3.5 `control_context`（求解器运行时）

```text
current_solver   {recipe_id, recipe_hash}
fjsp_runtime     {initialized, fixed_plan 摘要, transfer_requests,
                  time_stamp, task_idx, plan_revision_ledger}
mapf_runtime     {query_count, failure_count, plan_count,
                  last_plan_length, steps_since_replan}
failure_state    {fallback_count, planning_failure_count, no_path_count,
                  last_no_path_agents}
```

### 3.6 `temporal_context`

```text
machine_history   {total_work_time, processed_ops_count, history_ops 摘要}
agv_history       agv_stats[agent_id].{dist, loaded, empty, idle}
metrics_history   metrics_hub.{step, prev_positions, history, ideal_makespan}
positions_history animation_history（先经语义校验，再决定保留形态）
```

### 3.7 禁止域（导出器输出中不得出现，CI 强制）

```text
forbidden_infrastructure  python/numpy/grid RNG 状态、action_sampler 状态
forbidden_telemetry       query_time_seconds、solver_runtime_ms、wall_time、
                          perf_counter（成本核算侧专用，禁止作模型输入）
forbidden_future          ExogenousTape、分支 outcome、Q/oracle 标签
```

## 4. L1 源契约修复（P1a，先行）

P0 事实：`release` 368 处、`due` 660 处、`priority` 660 处不一致——
配置值留在 `config.jobs.job_list`，执行层 `Job/Operation` 为默认值。

修复规则：

1. **唯一权威源**：`config.jobs.job_list`。FormalWorkload 生成器与
   运行时构造器都必须从它读取，禁止各自默认。
2. **传播链测试**：`config → FormalWorkload → pogema_env.jobs[].ops[]`
   逐字段断言相等；对既有 180 roots 回放校验修复后全一致。
3. **fail-loud**：任何 mismatch 抛异常并拒绝导出，不落默认值。
4. **旧结论边界声明**：修复改变特征分布，7.6B/7.7 结论标记为
   "基于污染特征的诊断"，其 NO-GO 中"表征不可用"部分需复检；
   Phase 7 的 outcome 级结论不受影响。

## 5. 导出器接口

```python
# experiment/skycausal/representation_v2/exporter.py
@dataclass(frozen=True)
class ExportBudget:
    max_bytes: int          # 单根导出上限，超限 fail-loud
    path_token_limit: int   # 参考路径 token 截断上限

class StructuredStateExporter:
    def export_root_observation(
        self,
        env,            # GridFactoryEnv 只读视图
        runtime,        # runtime_snapshot 只读视图
        *,
        budget: ExportBudget,
    ) -> RootObservation: ...

# RootObservation 提供：
#   canonical_json()   # sorted-keys 确定性序列化
#   semantic_hash()    # SHA-256，重放一致性断言用
#   domain(field)      # 字段所属域查询（供防火墙测试）
#   availability()     # 返回各 runtime 域是否填充
```

实现约束：

- 挂载 `snapshot.py` 既有快照机制旁路，**只读**，不产生副作用；
- v1 `StateFeatureVector` 通道原样保留（shadow 对照），V2 为新增工件；
- 实体排序键固定：`(job_id, op_id)`、`machine_id`、`agv_id`、
  `task_id`、`(x, y)`；集合字段输出前排序；
- 截断只允许发生在显式声明的 `*_limit` 字段上，且截断必须确定性。

## 6. L3 校验层（全部进 CI / 回归）

| 测试 | 断言 | 对应 P1 入口条件 |
|---|---|---|
| 传播测试 | config↔runtime 元数据全等；180 roots 回放 0 mismatch | 条件 1 |
| 域隔离测试 | 输出不含禁止域字段；RNG/telemetry/future 三防火墙 | 条件 2 |
| 置换不变测试 | 实体列表任意重排 → `semantic_hash` 不变 | 条件 3 |
| 可用性测试 | t=0 根的 runtime 域为空容器；无合成路径/历史 | 条件 4 |
| 快照幂等测试 | 同状态下连续导出两次 → 同哈希；导出后环境字节级不变 | 约束 3 |
| 尺寸测试 | 全部 72 个 Phase 7 episode 的决策根导出 ≤ budget | 工程约束 |

## 7. 数据缺口：必须补采 t>0 决策根

P0 population facts：现有 180 开发根**全部 t=0、机器全闲、无路径、
无运输任务**。因此：

- 交互域（conflict/following/transport interaction）与时序域在新 schema
  下依然是空容器——**修复特征后若仍只在 t=0 根上评估，7.7 的复诊断
  无法检验 7.7 未测的假设**（P0 第 5 节明示 0/15 案例可辨路径/时序）。
- 方案：在既有 72 episode 协议的 episode 内，按冻结的决策时刻采样
  t>0 决策根（数量、分层与采样规则进入新预注册；不触碰 confirmation
  split）。P0 的未来防火墙对 t>0 根同样生效：只导出决策时刻前的
  已实现历史，Tape 未来部分仍属 label 侧。

## 8. 验收 Gate（P1 完成的判定）

```text
G1  源契约修复后 180 roots 全字段一致            PASS 必须
G2  六域 schema + 禁止域防火墙测试全绿           PASS 必须
G3  置换不变 + 快照幂等 + 尺寸约束               PASS 必须
G4  t>0 决策根采集并导出（新预注册授权后）       PASS 必须
G5  混叠复诊断：NN contradiction @1% 相对 35.2% 显著下降   目标，非门槛
G6  root-level 增益预测 Spearman 相对 0.0048 显著改善      目标，非门槛
```

G5/G6 是科学目标不是工程门槛：即使不达标，V2 infra 本身交付了
"干净、无混叠、可审计"的状态层，负结果同样可写进诊断论文主线。

## 9. 实施顺序

```text
P1a  源契约修复 + 传播测试                 小，先行独立合入
P1b  schema 定义 + 导出器 + L3 全套测试      中
P1c  t=0 全量导出 + 与 P0 清单逐字段比对    小
P1d  t>0 决策根采集预注册 + 采样 + 导出      中，需显式评审
P1e  混叠复诊断 + F1–F4 特征组重评（dev only）
STOP：任何选择器训练、confirmation 复用、Phase 8 均需新预注册
```

## 10. 风险与边界

1. 修复契约后特征分布漂移，7.6B 标签需重算——只重算开发侧，
   confirmation 根负载从未被读取，不受污染。
2. 实体级表征维度上升而根数量有限（180）——样本效率是真实约束，
   特征组 F1–F4 必须分组消融，禁止一次性全量入模。
3. t>0 根采集扩大了与 episode 协议的耦合面——采样规则必须先冻结，
   防止"看完结果再挑根"。
4. 本设计不授权：新选择器、阈值选择、confirmation 复用、Phase 8、
   任何搜索/RL 组件。
