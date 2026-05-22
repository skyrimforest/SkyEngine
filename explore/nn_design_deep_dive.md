# 天工系统深度设计：从信息流到架构决策

基于 `nn_design.md`（网络设计方法论）和 `gpt_think.md`（系统级信息流）的框架，结合天工系统实际代码，逐层解剖现有架构的得失，并给出更深的设计思考。

---

## 一、先回答最根本的问题：天工的信息流是什么？

`gpt_think.md` 提出了六类信息流。我现在对照天工的实际代码，逐一定位每条信息流在哪里、缺了什么。

### 1.1 六条信息流的现状审计

#### 信息流 1：状态流（State Flow） — 系统当前发生了什么

**天工现状**：

```
task_observation = {
    "agents": [...],           # AGV: pos, current_task, loaded/empty/idle time
    "machines": [...],         # Machine: location, current_op, history_ops, input_queue
    "pending_transfers": [...], # Task: source, destination, job_id, create_time, ready_time
    "env_timeline": int        # 全局时间
}
```

**诊断**：这条信息流基本完整。AGV 有位置和状态，Machine 有工序和队列，Task 有来源/目的地/紧急度。

**缺失点**：

| 缺失信息 | 为什么重要 | 当前影响 |
|----------|-----------|---------|
| AGV 运动方向/速度 | 预测碰撞和到达时间 | congestion 特征只能数人头，不能预判 |
| Machine 维护/故障状态 | 突发约束变化 | 无容错能力 |
| Buffer/暂存区容量 | 死锁检测 | 多 AGV 同时送同一 machine 时可能堵死 |
| 任务的历史轨迹 | credit assignment | 只看最终结果，无法归因哪步分配导致延迟 |

**设计启示**：状态流的天花板不在网络结构，而在**传感器（observation）的覆盖度**。当前 FeatureExtractor 只用了 5 维特征，但环境提供的信息远比 5 维丰富。改进优先级应该是**扩展特征维度**而不是**加深网络**。

#### 信息流 2：约束流（Constraint Flow） — 硬规则和工艺依赖

**天工现状**：

约束存在于三处，但**没有统一表示**：

1. **JobSolver** 持有工艺约束（job 的 operation 顺序）
2. **RouteSolver**（MAPF）处理空间约束（AGV 碰撞）
3. **Assigner** 完全不感知约束！

**这是当前架构最大的结构性缺陷**。

考虑这个场景：
- Job A 的下一个 operation 要去 Machine M1
- 但 M1 正在处理一个长工序，还要 50 步才完成
- Assigner 把一个 AGV 派去给 M1 送料
- 结果 AGV 到了 M1 只能等着 → transport delay 飙升

**根源**：Assigner 的 5 维特征里有 "starvation"（机器是否空闲），但**没有 "machine_availability_time"**（机器什么时候空闲）。前者是二元信号，后者是连续时间预测。前者告诉你"现在空不空"，后者告诉你"送过去来不来得及"。

**改进**：在 FeatureExtractor 中增加第 6 维特征：

```python
# 6. machine_ready_time: 目标机器预计何时空闲
if dest_machine.current_op is not None:
    remaining_time = estimate_remaining_processing_time(dest_machine)
    # 考虑运输时间 vs 处理时间：如果 AGV 运过去要 20 步，机器还要 50 步才空
    # 那 "过早配送" 的惩罚 = max(0, remaining_time - estimated_travel_time)
    machine_ready_penalty = max(0, remaining_time - estimated_travel_time)
else:
    machine_ready_penalty = 0.0
raw[i, j, 5] = machine_ready_penalty
```

这不是网络设计问题，是**特征工程问题**。但按 `nn_design.md` 的框架，这是 Step 2（定位信息瓶颈）中"信息过多/缺失"的典型案例。

#### 信息流 3：因果流（Causal Flow） — 延迟反馈与信用分配

**天工现状**：

GRPO 的 reward 设计：

```python
reward = -α × Δ(transport_delay_ratio) - β × Δ(machine_starvation) + γ × Δ(agv_utilization)
```

**诊断**：

1. **Credit assignment 方式粗糙**：当前 GRPO 用 `rollout_steps=20` 步的累计 reward 来评价一次分配决策。但一次分配的影响远不止 20 步——AGV 被派去送一个工件，送完可能要 40-60 步。20 步 rollout 看不到完整后果。

2. **Reward 的 delta 形式有陷阱**：`Δ(transport_delay_ratio)` 是当前步和上一步的差值。但 transport delay 是累积指标——一次坏分配可能在前几步看起来没事（AGV 还在赶路），直到 30 步后才爆发。GRPO 的组内对比（K=4）部分缓解了这个问题，但没根治。

3. **没有 value function**：纯 policy gradient（GRPO），没有 baseline network。GRPO 的组内 relative ranking 本身就是 baseline，但这只在组内可比时有效。如果 K=4 个方案都差，relative ranking 不告诉你"整体方向对不对"。

**深层问题**：这不是 loss 设计问题，而是 **仿真粒度与决策粒度的错配**。天工的决策频率是"每步"，但分配的影响跨度是"几十步"。这本质上是一个 **multi-scale** 问题（对应信息流 4）。

#### 信息流 4：多尺度流（Multi-scale Flow）

**天工现状**：**完全缺失**。

Coordinator 的 `decide()` 每步调用，每步做一次三层级联：

```
JobSolver.plan() → Assigner.plan() → RouteSolver.plan()
```

但现实中：

| 时间尺度 | 决策内容 | 当前处理方式 |
|---------|---------|------------|
| 毫秒级 | AGV 避障/加减速 | RouteSolver（MAPF）每步重规划 |
| 秒级（~10步） | AGV-Task 匹配 | Assigner 每步重分配 |
| 分钟级（~100步） | 工序调度/机器选择 | JobSolver 每步重新决策 |
| 全局 | makespan / throughput | 无全局优化机制 |

**问题**：JobSolver 每步都重新调度 → 频繁改变计划 → Assigner 追着 JobSolver 的变动跑 → 整体不稳定。

**这是一个系统级信息流问题，不是单个网络能解决的。**

理想设计应该是：

```
JobSolver: 每次新 job 到达或 machine 状态变化时触发（事件驱动，非每步）
Assigner: 每个 transfer task ready 时触发（事件驱动）
RouteSolver: 每步执行（频率最高）
```

这需要改变 Coordinator 的调度范式，从"轮询式"改为"事件驱动式"。但在论文阶段，这不是必须的。

#### 信息流 5：空间流（Spatial Flow） — 布局与路径拓扑

**天工现状**：

空间信息通过两种方式编码：

1. **Manhattan 距离**（FeatureExtractor）：`distance = |x1-x2| + |y1-y2|`
2. **BFS 最短路**（coupling metrics）：考虑障碍物的真实最短路

**诊断**：

Manhattan 距离在 `FeatureExtractor` 中用作 distance 特征。但工厂不是空旷平面——有障碍物、通道、瓶颈区域。Manhattan 距离可能严重偏离真实最短路。

```
Manhattan: 8 步        BFS 最短路: 15 步（绕障碍物）
   A ──── B            A ──→ ──→ ──→ ──↓
                        ↑              ↓
                        ──← ──← ──← ──→ B
```

**这直接导致距离盲区的第二种形式**：不是 FJSP 的距离盲区（那个用 TransferTimeEstimator 解决了），而是 Assigner 的距离盲区——Assigner 以为 AGV 离目标很近，其实要绕一大圈。

**改进**：用 BFS 距离替代 Manhattan 距离。`_get_bfs_cache(penv)` 已经在 coupling.py 中实现了，但 FeatureExtractor 没有用它。

这又是一个**信息缺失**问题，不是网络结构问题。

#### 信息流 6：闭环反馈流（Closed-loop Feedback）

**天工现状**：

TransferTimeEstimator 的 Level-2 是唯一的闭环反馈机制：

```python
# 历史反馈校正：收集实际运输时间，更新校正比率
correction = actual_transport_time / bfs_shortest
self.history_correction[start, end] = ema(correction)
```

**诊断**：这是好的开始，但只覆盖了"运输时间估计"这一个点。系统没有其他闭环：

- 没有反馈"这次分配的 transport delay 是多少"
- 没有反馈"这个 expert 在当前状态下表现如何"
- 没有 episode-level 的经验回放

---

## 二、现有 MoE-GRPO 架构的深度审计

现在用 `nn_design.md` 的四步方法论来审视当前的 MoE-GRPO 设计。

### 2.1 Step 1：数据拓扑分析

天工 Assigner 的数据天然形状是什么？

**输入**：
- N 个 AGV（各有位置、状态）
- M 个 Task（各有源/目的地、紧急度）
- K 个 Machine（各有位置、状态、队列）
- 网格地图（障碍物）

**输出**：
- N × M 的匹配矩阵（经过匈牙利算法得到二分图匹配）

**天然数据结构**：**二分图**（Bipartite Graph）。左侧是 AGV 节点，右侧是 Task 节点，边上有 5 维特征。外加一组全局环境特征。

**当前方案**：Expert 网络直接对每条边 `[AGV_i, Task_j]` 的 5 维特征打分。

**问题**：这个设计**丢失了图结构信息**。每条边独立打分，不知道：
- AGV_i 旁边还有 AGV_k 也在竞争同一个 Task_j
- Task_j 附近有多个 Machine 正在饥饿
- AGV_i 已经被连续分配了远距离任务，需要"休息"（往近处走）

这就是 `nn_design.md` 说的：

> **先刻画数据的拓扑结构**。数据天然是什么形状，决定了你应该用什么基本结构。

当前方案把二分图"拍扁"成了独立的边，丢失了结构信息。

### 2.2 Step 2：信息瓶颈定位

问：**MoE-GRPO 的模型到底缺什么？**

| 瓶颈 | 类型 | 当前处理 | 缺失 |
|------|------|---------|------|
| AGV 间竞争关系 | 特征组合不足 | 无 | 需要知道"其他 AGV 也想要这个 Task" |
| 时空动态 | 长程依赖断裂 | 无 | AGV 过去的分配历史影响未来 |
| 环境复杂度 | 参数容量不够？ | **不是** | Expert 只有 5→16→1，足够小 |
| 推理速度 | 不缺 | 匈牙利算法 O(n³) 已足够快 |
| 训练信号 | 信息过多/噪声大 | GRPO K=4 组内对比 | 样本效率低 |

**核心瓶颈不是网络结构，而是特征表示**。

当前 5 维特征 + 全局 5 维统计量总共 10 维信息，远不足以描述一个动态工厂的状态。一个 3×3 的 9 格工厂，4 AGV，4 Machine，4 Task 的状态空间已经是连续 + 组合爆炸的了。5 维特征是对这个状态的极度压缩。

### 2.3 Step 3：理想中间表示分析

> 如果有完美的特征，它应该长什么样？

**理想表示 = 每条 (AGV, Task) 边上的"真实匹配价值"**。

这个价值应该包含：

1. **即时价值**：距离、拥堵、紧急度（当前已有）
2. **时间价值**：送过去后机器的预期空闲时间（缺失）
3. **机会成本**：派这个 AGV 去送这个 Task，意味着它不能送其他 Task（缺失）
4. **序列价值**：这个 Task 完成后，下一个 Task 的去向（缺失）
5. **竞争价值**：还有多少其他 AGV 也能送这个 Task（缺失）

当前 5 维只覆盖了 #1。#2-#5 全部缺失。

**关键洞察**：Expert 网络再深再复杂，也无法从 5 维输入中恢复 #2-#5 的信息。这是信息论上的不可能——你无法从压缩后的信号中恢复被丢掉的信息。

**所以当前最大的改进空间不是网络结构，而是 FeatureExtractor 的特征工程。**

### 2.4 Step 4：Loss 与结构的关系

当前 Loss：

```python
loss = -Σ_k advantage[k] × log_prob[k]  # GRPO loss
reward = -α × Δ(transport_delay) - β × Δ(starvation) + γ × Δ(utilization)
```

**诊断**：

1. **Reward 和 Loss 是一致的**：GRPO loss 直接优化 reward，没有 policy-value 不一致的问题。
2. **但 reward 本身有问题**（见因果流分析）：20 步 rollout 看不到完整效果。
3. **Temperature annealing**（tau 从 1.0 → 0.3）是正确的——从探索到利用的退火。

**改进方向不是改 loss 形式，而是改 reward 的计算方式**：

- 增加 rollout_steps 到更合理的值（至少覆盖一个完整运输周期）
- 或者引入 value function 作为 baseline（但会显著增加复杂度）

---

## 三、现有 GRPO Learned Assigner（ScoreNetwork）的对比审计

天工有两套学习方案：

| | MoE-GRPO | GRPO ScoreNetwork |
|---|---------|-------------------|
| **输入** | 5 维 pairwise 特征 + 5 维全局统计 | 5D AGV + 6D Task + 3D pairwise（共 14 维） |
| **结构** | 6 个小 expert (5→16→1) + gating | AGV Encoder + Task Encoder + Score Head |
| **交叉方式** | 隐式（通过匈牙利） | 显式（concat + MLP） |
| **参数量** | ~600 | ~10,000 |
| **可解释性** | 强（每个 expert 对应规则） | 弱（端到端黑盒） |
| **归纳偏置** | 强（规则初始化） | 弱（随机初始化） |

**关键差异**：ScoreNetwork 的编码更丰富（14 维 vs 5 维），但它的 pairwise 只有 3 维（distance, congestion, starvation），比 MoE 的 5 维少。

**两者的共同缺陷**：都没有充分利用图结构信息。

---

## 四、更深的设计思考：什么才是天工 Assigner 的正确架构？

### 4.1 从信息流出发重新设计

回顾 `gpt_think.md` 的核心观点：

> 不要从"单模型结构"思考，而要从"系统级信息交换架构"思考。

**天工 Assigner 需要的信息交换架构**：

```
输入层：观察编码
  ├── AGV 状态编码器  → agv_embed [N_a, d]
  ├── Task 状态编码器  → task_embed [N_t, d]
  ├── Machine 状态编码器 → mach_embed [N_m, d]
  └── 空间拓扑编码器    → spatial_bias [N_a, N_t]

交互层：二分图信息传播（不是独立打分！）
  └── AGV-Task 二分图上的 GNN 层
      ├── AGV → Task 消息传递："我能来，代价是 d"
      ├── Task → AGV 消息传递："我需要你来，紧急度是 u"
      └── 多轮传播后每条边上有融合特征

决策层：匹配
  └── 融合特征 → score matrix → 匈牙利匹配
```

### 4.2 为什么是 GNN 而不是 MLP/Attention？

回到 `nn_design.md` 的 Step 1：**数据天然是什么形状**。

天工的数据是：
- AGV 和 Task 构成**二分图**
- Machine 之间有**空间邻接关系**（工厂布局）
- Job 的 operation 之间有**工序依赖**（DAG）

这天然是**图**。MLP 把每条边独立处理，丢失了图结构。GNN 能让信息在图上流动。

具体来说：

```python
# 当前 MoE 方案（无图信息传播）
for i, j in all_pairs:
    score[i,j] = expert(features[i,j])  # 每条边独立

# 理想方案（图信息传播）
# Round 1: 每个 Task 告诉附近的 AGV "我需要帮助"
task_msg = task_encoder(task_features)  # [N_t, d]
# Round 2: 每个 AGV 综合所有 Task 的请求，决定优先级
agv_msg = agv_encoder(agv_features, task_msg_aggregated)  # [N_a, d]
# Round 3: 边上特征融合
edge_feat = concat(agv_msg[i], task_msg[j], pair_features[i,j])
score[i,j] = score_head(edge_feat)
```

**这 3 轮传播解决了 #3（机会成本）和 #5（竞争价值）的缺失**：
- AGV 知道有哪些 Task 在竞争它（Round 2 的聚合）
- Task 知道有哪些 AGV 能来帮忙（Round 1 的广播）

### 4.3 但 GNN 对天工真的必要吗？

**诚实回答：对论文阶段，不一定。**

理由：

1. **问题规模小**：典型场景 4-8 AGV，4-16 Task。GNN 的信息传播优势在大规模图上才明显（100+ 节点）。小规模下，MLP + 好特征工程可能足够。

2. **训练复杂度**：GNN 引入新的 message passing 机制，GRPO 的 rollout 需要每步跑 GNN 前向 → 训练变慢。当前 Expert 5→16→1 只有 ~100 参数，GNN 版本会大 10 倍以上。

3. **论文贡献清晰度**：MoE-GRPO + 规则初始化 的故事已经很清晰。加 GNN 会模糊主线——审稿人会问"你到底是 MoE 的贡献还是 GNN 的贡献？"

**我的判断**：

- **短期（论文阶段）**：保持 MoE-GRPO 架构，但**大幅改进特征工程**（见 4.4）
- **长期（系统演化）**：向 GNN 方向迁移，因为这是信息论上的正确方向

### 4.4 短期最有效的改进：特征工程 + Expert 增强

不改架构，只改特征和网络细节：

#### 改进 1：扩展特征维度到 8-10 维

```python
# 当前 5 维
FEATURES = [distance, congestion, starvation, urgency, wait_time]

# 建议 8 维
FEATURES_ENHANCED = [
    distance,           # 0: BFS 距离（替代 Manhattan）
    congestion,         # 1: 目的地拥堵
    starvation,         # 2: 机器饥饿
    urgency,            # 3: MWKR 紧急度
    wait_time,          # 4: 任务等待时间
    competition,        # 5: 能到达此 Task 的空闲 AGV 数量（新增）
    machine_ready_time, # 6: 目标机器预计空闲时间（新增）
    agv_workload,       # 7: AGV 累计负载率（新增）
]
```

这三维新特征直接解决前面分析的信息缺失：
- `competition`：AGV 知道有多少竞争者 → 解决 #5（竞争价值）
- `machine_ready_time`：知道送过去能不能立即加工 → 解决 #2（时间价值）
- `agv_workload`：避免过度使用某个 AGV → 隐式解决 #3（机会成本）

**改动量**：只修改 `FeatureExtractor.extract()` 方法，Expert 的 `feature_dim` 从 5 改为 8。工作量 1-2 小时。

#### 改进 2：Expert 网络适度加深

当前 Expert 是 5→16→1（含残差），只有 ~100 参数。

特征增加到 8 维后，建议：

```python
# 当前
Expert: linear(5→1) + nonlinear(5→16→1)

# 建议
Expert: linear(8→1) + nonlinear(8→32→16→1)
```

理由：
- 8 维输入需要更多参数来学习特征交互
- 32→16→1 是两层隐藏层，可以学非线性组合（如 "distance 大 AND machine_ready_time 小" → 强烈不推荐）
- 残差结构保留：线性路径保证规则基线，非线性路径学习偏差

**参数量变化**：~100 → ~500。仍然很小，训练和推理无负担。

#### 改进 3：Gating Network 输入增强

当前 Gating 的输入是 5 维全局统计量。建议增加**时间相关的状态**：

```python
# 当前 env_stats: [avg_cong, starvation_ratio, avg_wait, pending_ratio, loaded_util]
# 建议 env_stats_v2:
[
    avg_cong, starvation_ratio, avg_wait, pending_ratio, loaded_util,
    episode_progress,       # 当前步数 / 预计总步数（新增）
    recent_transport_delay, # 最近 10 步的平均 transport delay（新增）
]
```

`episode_progress` 让 Gating 知道"现在处于 episode 的什么阶段"——早期应该探索更多（urgency expert 权重高），晚期应该追求稳定（nearest expert 权重高）。

`recent_transport_delay` 让 Gating 知道"当前系统是否堵"——如果堵，应该增加 congestion expert 的权重。

---

## 五、关于训练策略的深度思考

### 5.1 GRPO 在天工场景的真正挑战

GRPO 的核心假设是：**K 个采样方案的 reward 可以组内对比，消除绝对 reward 的噪声**。

这个假设在天工场景下部分成立，但有一个微妙的问题：

**天工的 reward 信号是高度稀疏的**。

考虑：
- K=4 个方案在某个决策点的差异很小（只是 AGV-Task 匹配不同）
- 但匹配差异的影响在 20-50 步后才体现
- 20 步 rollout 中，其他随机事件（碰撞、新的 Job 到达）可能掩盖了这次分配的效果

**结果**：K=4 个方案的 reward 差异可能主要来自噪声，而不是分配质量。GRPO 的优势（相对排名消除噪声）退化为"用噪声信号做梯度更新"。

### 5.2 可能的改进：Episode-level GRPO

不是在每个决策点做 GRPO 更新，而是在整个 episode 结束后，**对比多个完整 episode 的性能**：

```
方案 A：运行完整 episode（使用固定策略）
方案 B：运行完整 episode（使用另一个策略）
...
方案 K：运行完整 episode

→ 整个 episode 的 makespan / throughput 作为 reward
→ GRPO 组内对比
```

**优势**：
- Reward 信号是全局的（makespan），没有短期噪声
- Credit assignment 自动解决——好的策略自然导致短的 makespan

**劣势**：
- 样本效率极低——每个 GRPO 更新需要 K 个完整 episode
- 不能定位"哪个决策点做错了"

**折中方案**：混合 granularities。大部分训练用 step-level GRPO（当前方式），每 N 步做一次 episode-level 评估作为验证。

### 5.3 Expert 初始化的深层分析

当前 6 个 Expert 的规则初始化是精心设计的：

```python
"nearest":    [-1.0,  0.0,  0.0,  0.0,  0.0]   # 纯距离
"congestion": [ 0.0, -1.0,  0.0,  0.0,  0.0]   # 纯拥堵
"urgency":    [ 0.0,  0.0,  0.0,  1.0,  0.0]   # 纯紧急
"wait":       [ 0.0,  0.0,  0.0,  0.0,  1.0]   # 纯等待
"starvation": [ 0.0,  0.0,  1.0,  0.0,  0.0]   # 纯饥饿
"coupling":   [-1.0, -2.0,  3.0,  2.0,  1.5]   # 融合
```

**这个设计隐含了一个强假设：每个维度独立作用。**

但现实中，维度之间有交互：
- "距离近 + 拥堵低" 的组合价值 > 距离近的价值 + 拥堵低的价值（协同效应）
- "紧急 + 距离远" 的组合价值 < 紧急的价值 - 距离远的代价（冲突效应）

Expert 的非线性路径（MLP）理论上可以学习这些交互，但只有 16 个隐藏单元的表达力有限。

**建议**：保持当前设计不变。理由：
1. 线性路径保证了安全基线（不会比规则差太多）
2. 非线性路径有足够的自由度学习简单交互
3. 如果增加特征维度到 8，隐藏层到 32，交互学习空间足够

---

## 六、系统级设计的终极思考

### 6.1 天工作为"分层智能 OS"的架构远景

`gpt_think.md` 提出：

> 天工最终会演化成"分层智能操作系统"——world model、planning、simulation、memory、optimization、feedback 解耦但协同。

对照当前天工的实现，各层的对应关系：

| 分层 OS 概念 | 当前天工对应 | 成熟度 |
|-------------|-------------|-------|
| World Model | GridFactoryEnv（仿真环境） | ★★★☆ 仿真已有，但不是学习型世界模型 |
| Memory | TransferTimeEstimator Level-2 | ★★☆☆ 只有运输时间的记忆 |
| Planning | Coordinator + 三层 Solver | ★★★★ 最成熟的部分 |
| Simulation | GridFactoryEnv | ★★★★ 可交互仿真是核心优势 |
| Optimization | MoE-GRPO | ★★★☆ 架构好，但训练未完成 |
| Feedback | Coupling metrics | ★★★☆ 指标好，但没闭环回决策 |

### 6.2 短期（论文阶段）应该聚焦的

**不搞大架构重构。把现有的三层（Transport-Aware + Coupling-Aware + MoE-GRPO）跑通、跑好。**

具体优先级：

1. **跑通完整实验**（最高优先）：11 Assigner × 8 FJSP × 3 MAPF = 264 组实验
2. **改进特征工程**：FeatureExtractor 从 5 维 → 8 维（半天工作量）
3. **MoE-GRPO 训练收敛**：确认在至少一个场景上优于所有 baseline
4. **消融实验**：证明每个组件的贡献

### 6.3 中期（论文后）可以探索的

1. **GNN 版 Assigner**：二分图上的信息传播
2. **Episode-level GRPO**：全局 reward 信号
3. **TransferTimeEstimator Level-3**：拥堵溢价
4. **事件驱动 Coordinator**：非每步轮询

### 6.4 长期愿景

如果天工要成为一个真正的"分层智能 OS"，核心不在于单个网络的结构，而在于：

> **信息如何在整个工业闭环中稳定流动。**

这需要解决的根本问题是**状态表示**（Sufficient State Representation）：

- 什么状态是决策真正必要的？
- 什么状态可以丢弃？
- 什么状态需要跨时间记忆？
- 什么状态需要跨空间传播？

当前天工对这四个问题的回答都是"直觉驱动"的（比如 5 维特征的选择）。未来应该用**数据驱动**的方式回答——通过消融实验、信息论分析、可视化来验证每个状态维度的边际贡献。

---

## 七、总结：设计与实现的优先级矩阵

| 改进项 | 类型 | 预期收益 | 实现难度 | 论文价值 | 优先级 |
|-------|------|---------|---------|---------|-------|
| FeatureExtractor 5维→8维 | 特征工程 | ★★★★ | ★ | ★★★ | **P0** |
| BFS 距离替代 Manhattan | 特征工程 | ★★★ | ★ | ★★ | **P0** |
| Expert 网络 5→32→16→1 | 网络结构 | ★★ | ★ | ★ | P1 |
| Gating 输入 5维→7维 | 特征工程 | ★★ | ★ | ★ | P1 |
| Rollout_steps 调参 | 训练策略 | ★★★ | ★ | ★★ | P1 |
| GNN 二分图传播 | 架构重构 | ★★★★ | ★★★★ | ★★★★ | P2 |
| Episode-level GRPO | 训练策略 | ★★★ | ★★★ | ★★★ | P2 |
| Value function baseline | 训练策略 | ★★★ | ★★★ | ★★ | P2 |
| 事件驱动 Coordinator | 系统架构 | ★★★★ | ★★★★ | ★★ | P3 |

**一句话总结**：

> 天工 Assigner 的瓶颈不在网络结构的深度或宽度，而在**信息流的完整度**——5 维特征是这个系统的信息瓶颈。先补齐信息（P0），再谈网络设计（P1），最后考虑架构升级（P2-P3）。
