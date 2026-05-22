# Milestone 3: FJSP运输感知 + GRPO学习型Assigner 完整设计

**日期**: 2026-05-08

## 一、研究背景

基于 pre_design.md 的分析和代码深入调研，确认了以下核心发现：

### 1.1 距离盲区的根因

FJSP调度器在选机器时有一个预留接口 `transfer_time_estimator`，但**默认值恒为 0.0**，且从未被覆盖：

```python
# rule_based_solver.py:26
transfer_time_estimator: Callable[[int, int], float] = lambda a, b: 0.0

# 调用处 rule_based_solver.py:100-106
for mid in candidates:
    transfer = transfer_time_estimator(prev_machine, mid)  # 恒为 0.0!
    cand_start = max(m_avail[mid], prev_finish + transfer, op.release)
```

这意味着 FJSP 完全忽略运输时间，只按加工时间选机器——这是耦合损失的最大来源。

### 1.2 信息隔离的架构约束

Coordinator 的 `decide()` 顺序调用三个 Solver：
```
job_observation → JobSolver (只有jobs+machines，无AGV/距离信息)
task_observation → Assigner (有AGV+tasks+machines)
agent_observation → RouteSolver (只有Pogema栅格观测)
```

三层各拿到一部分信息，互不可见。

## 二、FJSP运输感知方案

### 2.1 TransferTimeEstimator 设计

运输时间预估分三个层次：

**Level 1: 栅格最短路（基础层）**
- 在环境 reset 时，用 BFS 预计算机器两两之间的最短路距离
- 障碍物栅格可从 `pogema_env.grid.get_obstacles()` 获取
- 机器位置已知 `machine.location`
- 结果缓存为距离矩阵，O(M²) 空间

**Level 2: 历史反馈修正（在线层）**
- 仿真运行中收集实际运输时间 `(task.assign_time → task.finish_time)`
- 计算校正系数 `correction_ratio = actual / estimated`
- 使用滑动窗口均值平滑校正

**Level 3: 拥堵溢价（进阶层）**
- 基于当前AGV密度分布，对高拥堵区域加价
- 实现 MAPF → FJSP 的信息回馈

### 2.2 修改范围

| 文件 | 改动 | 说明 |
|------|------|------|
| `Utils/transfer_estimator.py` | **新建** | TransferTimeEstimator 类 |
| `JobSolver/template_solver/` | **新建** | JobSolver 基类 |
| `JobSolver/greedy_solver/` | **新建** | 本地贪心 JobSolver，传入 estimator |
| `Coordinator/coordinator.py` | **修改** | 创建 estimator 并传给 JobSolver |
| `grid_factory_env.py` | **修改** | reset 时提供 grid 信息给 estimator |

### 2.3 改动最小原则

- `rule_based_solver` 和 `op_priority_greedy` **无需修改**（已支持 `transfer_time_estimator` 参数）
- HTTP 外部 FJSP 服务暂不改动（可通过 payload 传递距离矩阵）
- 本地 greedy solver 直接受益于真实 estimator

## 三、GRPO 学习型 Assigner 方案

### 3.1 MDP 建模

**状态（观察）**: task_observation 的向量化编码
- AGV 特征: `[x, y, is_idle, loaded_util, finished_count]` × N_agv
- Task 特征: `[dest_x, dest_y, urgency, wait_time, transport_dist]` × N_task
- Machine 特征: `[x, y, is_idle, queue_len]` × N_machine
- Pairwise 特征: `[agv-task距离, 目标拥塞度, 机器饥饿度]`

**动作**: Score Matrix `[N_agv × N_task]`
- 策略网络输出每个 (AGV, Task) 对的匹配得分
- 通过匈牙利算法将 score matrix 转化为实际分配

**奖励**: 耦合指标改善量
- `r_t = -α × Δ(transport_delay_ratio) - β × Δ(machine_starvation) - γ × Δ(swap_conflicts)`
- Episode 奖励: `R_episode = -makespan + completion_bonus`

### 3.2 GRPO 训练流程

```
1. 对同一 obs，Policy π_θ 采样 K 个 Score Matrix（加噪声/不同温度）
2. 每个 Score Matrix → 匈牙利匹配 → K 个分配方案
3. 每个方案在仿真中执行若干步 → 收集 coupling metrics
4. 组内相对排名: advantage_k = R_k - mean(R_1..K)
5. PPO-style 策略更新（clip）
6. 在 4×FJSP × 2×MAPF 场景上轮流训练 → 跨场景泛化
```

### 3.3 实现文件

| 文件 | 说明 |
|------|------|
| `learned_assigner/model.py` | 策略网络（AGV/Task/Machine 编码器 + Score Head） |
| `learned_assigner/grpo_trainer.py` | GRPO 训练循环 |
| `learned_assigner/encoder.py` | 观察编码器（将 obs → tensor） |
| `learned_assigner/__init__.py` | 注册为 "grpo" Assigner |
| `experiment/train_grpo.py` | 训练脚本 |

### 3.4 训练数据策略

**不需要预采集数据**。GRPO 是在线强化学习方法：
1. 直接在仿真环境中交互
2. 每步生成 K 个候选方案
3. 在仿真中执行并收集 reward
4. 组内对比更新策略

**训练场景矩阵**: 4种FJSP × 2种MAPF = 8种组合
- 每个组合上训练若干 episode
- 验证跨场景泛化能力

## 四、实验计划

### Phase 1: FJSP 运输感知验证
- 固定 MAPF=astar, Assigner=nearest
- 对比: transport_aware=F/T × FJSP=greedy/HTTP × 3 seeds
- 验证假设: 运输感知能显著降低 transport_delay_ratio

### Phase 2: GRPO Assigner 训练
- 在8种 FJSP×MAPF 组合上训练
- 验证收敛性和跨场景泛化

### Phase 3: 全矩阵对比实验
- transport_aware × assigner × FJSP × MAPF
- 记录所有耦合指标
- 撰写实验报告

## 五、预期贡献

1. **实证验证**: 传统 FJSP-MAPF 解耦架构的耦合损失量化
2. **运输感知调度**: 在 FJSP 代价函数中引入运输维度的有效性
3. **学习型Assigner**: GRPO 在多场景下自适应分配策略的优势
4. **方法论贡献**: 三层协同优化框架（FJSP运输感知 + 智能Assigner + 反馈通道）
