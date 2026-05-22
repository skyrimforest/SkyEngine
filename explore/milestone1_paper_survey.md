# Milestone 1: FJSP-MAPF 论文调研

**日期**: 2026-05-08

## 调研概况

针对 SkyEngine 系统的核心问题——FJSP（柔性作业车间调度）与 MAPF（多智能体路径规划）的耦合优化，进行了全面的文献调研。

## 已下载论文

1. **Li et al. (2026)** - "A New Framework for Job Shop Integrated Scheduling and Vehicle Path Planning Problem"
   - 来源: Sensors (MDPI), Vol. 26, Issue 2, Article 543
   - 文件: `Li2026_JSP_MAPF_Framework.pdf`
   - **核心价值**: 三层框架（调度层DQN → 任务分配层 → 路径规划层PBS），与SkyEngine架构高度一致
   - 关键创新: D3QPN改进DQN，PBS冲突避免，9.7%性能提升

2. **Wang et al. (2025)** - "Where Paths Collide: A Comprehensive Survey of Classic and Learning-Based Multi-Agent Pathfinding"
   - 来源: arXiv:2505.19219
   - 文件: `MAPF_Survey_2025_Wang.pdf`
   - **核心价值**: 最全面的MAPF综述，200+论文，涵盖经典方法(CBS/PBS/LNS)和学习方法(RL/监督学习)
   - 关键发现: 经典方法支持1000+智能体，学习方法仅10-100

3. **DRL JSP Survey (2025)** - "Empirical Evaluation of Learning-Based MAPF"
   - 来源: Robotics and Autonomous Systems
   - 文件: `DRL_JSP_Survey_2025.pdf`
   - **核心价值**: 学习型MAPF方法的系统实证评估

## 核心发现与研究机会

### 研究趋势
1. **FJSP-AGV/MAPF耦合是快速增长领域** (2024-2026爆发)
2. **DRL主导FJSP调度**: DQN、PPO、MARL、Transformer
3. **MAPF经典方法仍占优**: CBS/PBS/LNS保证最优性
4. **混合方法成为趋势**: RL + PBS/CBS，DDQN + MCTS

### 关键研究空白
1. **紧密耦合的FJSP-MAPF联合优化**仍无完整解法，大多数采用顺序/分解方法
2. **Assigner层面的智能决策**（SkyEngine的核心创新点）缺乏深入研究
3. **实时反馈闭环**：从MAPF到FJSP的信息回馈机制有待探索

### 对SkyEngine的启示
- SkyEngine的三层架构（FJSP Solver → Assigner → MAPF Solver）与前沿研究一致
- Assigner模块是差异化竞争力的关键——可以设计更智能的耦合策略
- 可以借鉴的改进方向：
  - 拥塞感知的任务分配（参考LeastCongestionAssigner的扩展）
  - 基于反馈的自适应分配策略
  - 多目标权衡（makespan vs. 拥塞 vs. 利用率）

## 下一步
- 深入阅读Li2026论文，提炼可借鉴的技术细节
- 基于论文启发，设计改进的Assigner策略
- 设计对比实验验证改进效果
