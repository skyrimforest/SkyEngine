# 特征提取 V2（状态 → 特征）模块化设计

状态：设计稿，供评审。上游：`REPRESENTATION_V2_P1_DESIGN.md`（L2 导出层）。
本文档设计 L4 消费层：如何从 `RootObservation` 提取模型可用的特征。

---

## 0. 设计原则（针对 7.6B/7.7 失败模式）

Phase 7.6B 的 R0 契约（`phase76b/features.py`）里 A_workload、B_precedence、
C_machine、D_transport、E_topology、F_interaction 六组**全部是聚合量**
（mean/std/p90/max/cv/entropy）。7.7 的结论：分位层校准阳性
（decile Spearman 0.753）但根层为零（0.0048，R²=-0.09）——
信号存在，被聚合抹掉了。

因此 V2 确立三条原则：

1. **实体特征是主信号**：每个 operation/machine/AGV/task 输出定长 token，
   聚合禁止发生在特征层；聚合只允许发生在模型头内部（且可消融）。
2. **差分特征是一等公民**：Δfeature 与 feature 本身同等重要，
   显式输出，供无训练的规则判断直接使用。
3. **旧聚合向量降级为辅助信号**：R0 的 A–F 组原样保留，重命名为
   `aggregation_features`，仅作 baseline/对照/小样本兜底。

## 1. 模块化架构

```text
RootObservation (P1 L2 导出)
      │
      ▼
FeatureModuleRegistry
      ├── M1 static_context        场景常量（family/规模）
      ├── M2 operation_tokens      工序实体 token      ← 主信号
      ├── M3 machine_tokens        机器实体 token       ← 主信号
      ├── M4 transport_tokens      AGV/运输任务 token   ← 主信号
      ├── M5 graph_structure       边与结构不变量       ← 主信号
      ├── M6 interaction_features  路径冲突/跟车/拥堵   ← 主信号（7.7 未测）
      ├── M7 delta_features        决策点间差分与窗口   ← 主信号（复用 v1
      │                            MonitoringWindow 机制）
      └── M8 aggregation_features  R0 旧向量，降级辅助
      │
      ▼
FeatureBundle（冻结 schema + 语义哈希）
      │
      ▼
消费头：H1 规则头（无训练）/ H2 线性-树头 / H3 集合-图编码头
```

每个模块实现统一契约：

```python
class FeatureModule(Protocol):
    name: str                      # "M2_operation_tokens"
    source_domains: tuple[str, ...]   # 声明读取的 RootObservation 域
    output_kind: str               # scalars | entity_tokens | edges | delta
    def extract(self, obs: RootObservation,
                ctx: ExtractContext) -> FeatureBlock: ...
```

`ExtractContext` 携带：决策点序号、上一决策点的 feature 快照（供 M7）、
冻结的归一化统计量（仅 development split 拟合）。模块**无状态**、
**只读**、**确定性**（依赖 L2 的实体排序保证）。

## 2. 模块与特征清单

### M1 static_context（kind: scalars）

| 特征名 | 定义 | 来源 |
|---|---|---|
| `static.workload_family` | 6 类 one-hot | categorical |
| `static.topology_family` | 6 类 one-hot | categorical |
| `static.job_count / op_count / machine_count / agv_count` | 计数 | global/production |
| `static.sim_timestamp` | 决策时刻 | global_context |

### M2 operation_tokens（kind: entity_tokens，主信号）

每个 operation 一个定长向量 `op_token[i] ∈ R^{d_op}`（d_op≈24）：

```text
op_token[i] =
  [ status_onehot(4),                     # pending/waiting/processing/done
    remaining_proc_time,
    nominal_proc_time_best_option,
    proc_time_uncertainty_cv,              # known_uncertainty 域
    due_slack_norm,                        # (due - t) / horizon
    priority_norm,                         # 契约修复后的真实 priority
    release_slack_norm,
    ops_before / ops_after,                # DAG 位置
    is_on_critical_path_static,            # 静态关键路径标记
    assigned_machine_id_embed(8),          # 未分配=全零
    wait_for_machine_time_norm,
    arrive_machine_age_norm,
    preemption_count,
    n_compatible_machines,
    compatible_machine_load_mean/std,      # 该工序可选机器的当前负载
    transport_required,                   # 前后工序是否跨机器
    transport_distance_to_next_norm
  ]
```

### M3 machine_tokens（kind: entity_tokens，主信号）

```text
machine_token[j] =
  [ status_onehot(5),                      # idle/busy/down/repairing/suspended
    repair_remaining_norm,
    remaining_busy_norm,
    input_queue_len_norm,
    queue_priority_sum_norm,
    urgent_reservation_flag,
    suspended_ops_count,
    processed_ops_count_norm,
    total_work_time_norm,
    machine_type_onehot(K),
    location_embed(8),                      # 网格坐标 sin/cos
    option_count_norm,                      # 等待该机器的兼容工序数
    downstream_bottleneck_flag
  ]
```

### M4 transport_tokens（kind: entity_tokens，主信号）

AGV token（d_agv≈20）：

```text
agv_token[k] =
  [ status_onehot(4),                      # idle/moving/loaded/down
    repair_remaining_norm,
    pos_embed(8),
    goal_embed(8),
    dist_to_goal_norm,
    is_loaded_flag, is_active_flag,
    loaded_dist_norm, empty_dist_norm, idle_dist_norm,   # agv_stats 历史
    n_assigned_tasks_norm,
    current_path_len_norm,                 # mapf_runtime 计划上下文
    expected_delay_norm                    # 计划位置 vs 预期位置偏差
  ]
```

运输任务 token（d_task≈16）：

```text
task_token[m] =
  [ queue_state_onehot(4),                 # pending/buffered/to_assign/active
    source_embed(8), dest_embed(8),
    candidate_machine_count_norm,
    ready_time_slack_norm, priority_norm,
    age_norm,                              # t - create_time
    is_loaded_flag, assigned_agv_embed(8),
    current_goal_slack_norm
  ]
```

### M5 graph_structure（kind: edges，主信号）

```text
edges.precedence       [(op_i → op_j)]                     # 工艺 DAG
edges.compatibility    [(op_i, machine_j, proc_time)]      # 兼容+加工时间
edges.assignment       [(op_i, machine_j)]                 # 当前指派
edges.machine_queue    [(machine_j, op_i, position)]       # 保序队列
edges.task_op          [(task_m, op_i)]
edges.task_agv         [(task_m, agv_k)]
invariants             dag_depth/width、critical_path（结构量，非统计量）
```

边集以**邻接表**输出，不做任何汇总。GNN 与非 GNN 头共用同一边集。

### M6 interaction_features（kind: entity_tokens + scalars，7.7 未测假设）

```text
conflict_edge[(agv_k, agv_l, window_offset)]   参考路径对的时空冲突窗
following_edge[(agv_k, agv_l, gap_norm)]       同通道跟车，含间距
corridor_occupancy[c]                          各 corridor 当前占用计数
hotspot_vertex_load[v]                         顶点被参考路径引用次数
interaction.n_conflict_edges                   （仅此层允许的少量计数，
                                                供规则头直接阈值判断）
interaction.n_following_edges
interaction.max_hotspot_load
```

### M7 delta_features（kind: delta，一等公民）

对下列量在"上一决策点 → 当前决策点"窗口上输出差分与短期趋势
（复用 v1 `MonitoringWindow` 管线，t=0 首点输出全零并置
`delta.valid=False`）：

```text
delta.completion_ratio_rate          完成率增速
delta.makespan_gap_to_ideal_rate     与理想 makespan 差距的收敛速率
delta.queue_len_mean/max_gradient    排队增长梯度
delta.n_active_conflicts_gradient    冲突数趋势
delta.fallback_rate_gradient         求解器 fallback 频率趋势
delta.no_path_rate_gradient          MAPF 无路径率趋势
delta.throughput_ema                 完成 op/单位时间 EMA
delta.agv_idle_ratio_delta           AGV 空闲比例变化
delta.bottleneck_machine_switch_count 瓶颈机器切换次数
delta.plan_revision_rate             计划修订频率（fjsp_runtime ledger）
```

### M8 aggregation_features（kind: scalars，**降级辅助**）

即 7.6B R0 的 A–F 六组 + categorical，原样保留、冻结不动，
更名为 `aggregation_features`。用途限定：baseline 对照、小样本兜底、
与实体特征的增量消融。**禁止作为新选择器的唯一输入。**

## 3. 组装输出（冻结契约样例）

```python
feature_bundle = extract_features(obs, ctx)

# ── 主信号：实体 token（进集合/图编码器）──
feature_bundle.op_tokens        # FloatTensor[N_op, 24],  canonical 序
feature_bundle.machine_tokens   # FloatTensor[N_m, 14]
feature_bundle.agv_tokens       # FloatTensor[N_agv, 20]
feature_bundle.task_tokens      # FloatTensor[N_task, 16]
feature_bundle.edges            # dict[str, Adjacency],   M5 六类
feature_bundle.interaction      # conflict/following 边 + 少量计数
feature_bundle.delta            # M7 全部差分量 + valid 标志

# ── 辅助信号 ──
feature_bundle.aggregation_features   # R0 旧向量, 60 维

# ── 元数据 ──
feature_bundle.schema_version    # skycausal.feature-bundle.v2
feature_bundle.semantic_hash     # 重放一致性断言
feature_bundle.availability      # 各域填充状态（继承 L2）
feature_bundle.padding_masks     # N_op/N_m/... 对齐预算用
```

## 4. 消费头（对应用户的两种使用方式）

| 头 | 输入 | 形态 | 对应用途 |
|---|---|---|---|
| H1 规则头 | `delta.*` + `interaction.n_*` | 显式阈值规则，零训练 | "用 feature 本身的变化直接判断" |
| H2 线性-树头 | 实体 token 的**分组池化**（mean/max/quantile 各一组，池化方式入消融）+ delta + aggregation | ridge / GBDT | 180 根小样本主战场 |
| H3 集合-图头 | op/machine/agv/task tokens + edges | DeepSets / GNN，读边集 | 分类当前状态（intervene/keep），P1d 补采 t>0 根后解锁 |

关键约束：**池化发生在头内部且可消融**，特征层永不池化。H2 的每种池化
作为独立特征组进入分组消融，从而直接回答"实体粒度相对聚合粒度的增量"。

## 5. 防泄漏、归一化与确定性

1. 归一化统计量仅在 development split 拟合后冻结，
   confirmation split 只读复用；
2. token 维度与基数预算（`MAX_OPS` 等）在 schema 冻结时定死，
   超限截断必须确定性且记录截断率；
3. 实体顺序完全继承 L2 canonical 排序 → 同状态同 bundle 同哈希；
4. M6 参考路径为"当前地图+当前位置+当前目标"的确定性派生，
   不读取任何 Tape 未来（L2 防火墙已保证，特征层再断言一次）；
5. t=0 首点 delta 全零 + `valid=False`，禁止用 0 冒充真实变化。

## 6. 消融与验收

延续 7.6B 的 F0–F4 分组消融纪律，V2 的消融矩阵：

```text
G0 = aggregation_features only            （= 旧 R0，复现失败基线）
G1 = G0 + delta
G2 = G0 + entity tokens pooled
G3 = G0 + delta + entity tokens pooled
G4 = G3 + interaction
G5 = G4 + edges（H3 图头专用）
```

判定 Gate（复诊断，dev only）：

```text
A1  G2 相对 G0：root-level Spearman 显著改善      主判定
A2  G1 相对 G0：差分信号独立增量                  主判定
A3  G4 相对 G3：交互域增量（首次可测）            主判定
A4  NN contradiction @1% 相对 35.2% 显著下降      辅助
A5  H1 规则头在 delta 上达到 >0 的选择性覆盖增益  可选
```

A1–A3 任一通过即证明"聚合丢信息"假设；全部失败则表征瓶颈假设
需要在 H3/图结构层面重新评估。

## 7. 实施顺序

```text
F1a  M8（旧向量迁移冻结）+ M1+M2+M3 基础 token     小
F1b  M4+M5+M7（依赖 v1 MonitoringWindow 复用）      中
F1c  M6 交互特征（依赖 P1b 的 mapf_interaction 域） 中
F1d  H2 头 + G0–G4 消融（dev only）                 中
F1e  H3 图头 + G5（依赖 P1d t>0 根）                后置
```

与 P1 的依赖：M2/M3/M5 依赖 L1 契约修复（真实 due/priority）；
M6 依赖 L2 的 runtime 域；M7 的多窗口依赖 t>0 决策根（P1d）。
任何选择器激活、confirmation 复用、Phase 8 仍需新预注册。
