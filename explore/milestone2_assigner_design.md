# Milestone 2: 改进Assigner策略设计与实现

**日期**: 2026-05-08

## 研究动机

通过文献调研和现有9种Assigner的深入分析，发现以下关键问题：

1. **无多维信息融合**: 现有Assigner各只考虑1-2个维度（距离、紧急度、拥塞等），没有策略综合所有信息
2. **无全局优化**: 除HungarianAssigner外，所有策略都是贪心的局部匹配，无法保证全局最优
3. **FJSP-MAPF耦合缺失**: 没有Assigner同时考虑FJSP层（机器状态、Job紧急度）和MAPF层（拥塞）信息
4. **固定策略**: 所有策略的参数/行为是固定的，不能根据环境状态自适应调整

## 设计方案

### 策略1: CouplingHungarianAssigner (coupling_hungarian)

**核心创新**: 将多维信息融合到匈牙利算法的代价矩阵中

**代价函数**:
```
cost(agv, task) = w_d × norm(distance)
               + w_c × norm(congestion)
               - w_s × norm(starvation_bonus)
               - w_u × norm(urgency_bonus)
               - w_w × norm(wait_bonus)
```

**五个维度**:
1. **运输距离** (w_distance=1.0): AGV到目的地的曼哈顿距离
2. **拥塞回避** (w_congestion=2.0): 目的地附近AGV密度
3. **机器饥饿奖励** (w_starvation=3.0): 目标机器空闲且队列为空时优先
4. **作业紧急度** (w_urgency=2.0): MWKR原则，剩余工序多的Job优先
5. **任务等待时间** (w_wait=1.5): 等待久的任务优先

**技术特点**:
- 各维度线性归一化到[0,1]后加权
- 匈牙利算法保证全局最优匹配
- scipy不可用时退化为贪心匹配

### 策略2: AdaptiveCouplingAssigner (adaptive_coupling)

**核心创新**: 在CouplingHungarian基础上增加动态权重调整

**自适应规则**:
- 拥塞严重 (AGV平均间距<4) → congestion权重 ×2.0
- 机器空闲多 (>60%) → starvation权重 ×2.0
- 任务积压严重 (平均等待>20步) → urgency ×1.5, wait ×2.0
- 任务/AGV比率高 (>3) → urgency ×1.3

**优势**: 根据系统实时状态自适应调整，在多变环境下更鲁棒

## 与相关工作的对比

| 特性 | Li2026 | DDQN-MCTS | 本工作 |
|------|--------|-----------|--------|
| 调度层 | DQN | DDQN | 外部FJSP Solver |
| 任务分配 | 简单映射 | 隐式 | **多维融合匈牙利** |
| 路径规划 | PBS | 隐式 | 外部MAPF Solver |
| 机器状态感知 | 无 | 无 | **有(饥饿奖励)** |
| 拥塞感知 | 无 | 无 | **有(密度惩罚)** |
| 自适应 | 无 | 无 | **有(动态权重)** |
| 全局优化 | 无 | 部分 | **有(匈牙利)** |

## 文件位置

- CouplingHungarianAssigner: `Component/Assigner/coupling_hungarian_assigner/assigner.py`
- AdaptiveCouplingAssigner: `Component/Assigner/adaptive_coupling_assigner/assigner.py`

## 下一步

设计实验对比新策略与现有9种策略的性能差异
