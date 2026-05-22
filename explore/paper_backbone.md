# Transport-Aware Integrated Scheduling for Flexible Job Shop with Multi-Agent Path Finding: A Coupling Optimization Framework

> **论文骨干 (Backbone)** — 2026-05-08 (v2)
> 本文提出一种三层协同优化框架，解决柔性作业车间调度（FJSP）与多智能体路径规划（MAPF）之间的耦合损失问题。核心贡献：(1) 面向FJSP的运输感知代价函数；(2) 耦合感知的多维任务分配策略；(3) 基于MoE-GRPO的群智学习型分配器，其中专家为规则蒸馏初始化的可学习残差网络。

---

## 1 Introduction

### 1.1 研究背景

智能制造系统中，自动导引车（AGV）承担了跨机器的物料搬运任务。生产调度与物流运输形成紧密耦合的双层决策系统：上层 **FJSP**（Flexible Job Shop Scheduling Problem）决定工件在哪些机器上加工、以何种顺序执行；下层 **MAPF**（Multi-Agent Path Finding）规划AGV的无冲突搬运路径。

然而，现有研究普遍将两层独立求解 [Li2026, DDQN-MCTS2025]。FJSP 以加工时间最小化为唯一目标选择加工机器，完全忽略后续搬运环节的实际耗时；MAPF 接收搬运请求后独立优化路径效率，对上游调度决策的合理性无感知。**搬运衔接环节无人统筹**，产生严重的耦合损失。

### 1.2 核心问题：三类耦合损失

> **[图1预留位置]** — 耦合损失概念图
>
> **逻辑**: 展示 FJSP-MAPF 双层架构中的三类耦合损失。左侧为 FJSP 层（机器选择），右侧为 MAPF 层（路径规划），中间为 Assigner（任务分配）。三个红色区域分别标注三类损失：
> - (a) **距离盲区**: FJSP 选择远端机器，AGV 长距离搬运
> - (b) **时序错位**: 物料到达时间与机器空闲时间不匹配（机器空等或物料堆积）
> - (c) **拥堵聚集**: 多台AGV同时被派往同一区域，窄通道阻塞
>
> 底部标注信息流方向：FJSP → Assigner → MAPF，箭头为单向，突出"信息隔离"问题。

通过对耦合损失的系统性分析，我们发现：

- **距离盲区是最大损失源**。搬运路程由 FJSP 的机器选择在源头锁定，后续分配和路径优化无法抵消远距离搬运的硬性耗时。
- **传统启发式分配器存在场景局限**。固定规则（如就近分配、负载均衡）仅适配特定场景，无法应对不同 FJSP-MAPF 算法组合产生的差异化特征。

### 1.3 贡献

本文提出一种 **三层协同优化框架 (Coupling-Aware Co-Optimization Framework)**，主要贡献如下：

1. **运输感知调度 (Transport-Aware Scheduling)**：在 FJSP 的机器选择代价函数中引入基于栅格最短路的运输时间预估，结合在线历史反馈校正，从源头削减无效搬运。
2. **耦合感知分配 (Coupling-Aware Assignment)**：设计融合多维信息（AGV距离、机器饥饿度、作业紧急度、区域拥塞、任务等待）的匈牙利最优匹配策略，以及基于环境状态的自适应权重调整机制。
3. **群智学习型分配器 (MoE-GRPO)**：提出基于 Mixture of Experts 架构的群智分配策略，将多种启发式 Assigner 的策略知识蒸馏到小型残差神经网络中作为专家，通过 GRPO 训练的可学习门控网络动态融合专家策略，专家网络在训练中可超越初始规则发现新策略，实现跨场景自适应。
4. **系统性实验验证**：在多种 FJSP-MAPF 算法组合上量化三类耦合损失，验证各层级优化的独立贡献和协同效果。

---

## 2 Related Work

### 2.1 柔性作业车间调度（FJSP）

FJSP 是经典的 NP-hard 组合优化问题。近年来的方法可分为三类：

- **精确算法**：分支定界、混合整数规划（MIP），适用于小规模实例。
- **元启发式算法**：粒子群优化（PSO）、差分进化（DE）、遗传算法（GA）等，在中等规模问题上表现良好 [FJSP_Survey_EJOR2024]。
- **深度强化学习**：DQN、PPO 等端到端调度方法逐渐成为主流，代表工作包括 Lei-Kun 的多动作 DRL 框架 [End2End_DRL_FJSP2024]。

**关键空白**：上述方法在机器选择时仅考虑加工时间，忽略运输环节。本文的 FJSP_Survey_EJOR2024 综述指出，考虑运输时间的 FJSP（FJSP-PT）仍是开放问题 [FJSP_PT_Review2025]。

### 2.2 多智能体路径规划（MAPF）

MAPF 研究可分为经典方法和学习方法：

- **经典方法**：CBS（Conflict-Based Search）、PBS（Priority-Based Search）、LNS（Large Neighborhood Search）在保证最优性或近优性的前提下可处理 1000+ 智能体 [MAPF_Survey_Wang2025]。
- **学习方法**：RL、监督学习、混合方法逐步兴起，但测试规模远小于经典方法（10-100 智能体）[Learning_MAPF_Survey2025]。

### 2.3 FJSP-MAPF 集成

近年来，将调度与运输联合优化的研究快速增长：

- **Li et al. (2026)** [Li2026_Sensors] 提出三层框架：DQN 调度层 → 任务分配层 → PBS 路径规划层，首次显式建模 JSP-MAPF 联合问题，实验显示调度层较 PPO 提升 9.7%，但分配层未考虑耦合信息。
- **Zhang et al. (2025)** [DDQN_MCTS2025] 提出 DDQN-MCTS 融合算法用于 FJSP-AGV 联合优化，通过 MCTS 评估联合动作值，但路径冲突处理隐式融入 RL 策略，缺乏可解释性。
- **Exact Decomposition (2025)** [ExactDecomp2025] 指出基于分解的 FJSP 与无冲突路由联合优化仍是**尚未充分探索的领域**。

**本文的定位**：与上述工作不同，我们不修改 FJSP 和 MAPF 求解器本身，而是通过 **Assigner 中间层** 的智能化改造和 **FJSP 代价函数的运输维度扩展**，在不改变现有求解器架构的前提下实现耦合优化。

> **[表1预留位置]** — 相关工作对比表
>
> **逻辑**: 对比本文与 Li2026、DDQN-MCTS2025、ExactDecomp2025、GreenFJSP2025 等工作的异同。列维度：调度方法、分配策略、路径规划、机器状态感知、拥塞感知、自适应能力、全局优化。突出本文在"多维耦合感知"和"跨场景自适应"方面的独特性。

---

## 3 Problem Formulation

### 3.1 系统架构

> **[图2预留位置]** — 三层决策架构图
>
> **逻辑**: 展示本文提出的三层协同优化框架。
> - **上层 (FJSP Solver)**: 输入 Job/Machine 信息，输出加工计划和搬运请求。标注 "运输感知代价函数" 的增强点。
> - **中间层 (Assigner)**: 输入搬运请求 + AGV状态 + 机器状态，输出 AGV-Task 匹配方案。标注 "多维耦合感知" 和 "GRPO学习" 两种策略。
> - **下层 (MAPF Solver)**: 输入 AGV 位置和目标，输出无冲突路径。
> - **反馈通道**: 从 MAPF 层到 FJSP 层的虚线箭头，标注"运输时间反馈校正"。
> - 与 Li2026 的图1（三层框架图）形成呼应，但标注本文的差异化增强点。

### 3.2 形式化定义

**FJSP 层**：给定工件集合 $\mathcal{J}=\{J_1,...,J_n\}$，每个工件 $J_i$ 包含有序工序 $\{o_{i,1},...,o_{i,n_i}\}$，每道工序可在机器子集 $\mathcal{M}_{i,k} \subseteq \mathcal{M}$ 上加工，加工时间为 $p_{i,k,m}$。FJSP 需为每道工序选择机器 $\mu_{i,k} \in \mathcal{M}_{i,k}$ 并确定加工顺序，最小化 makespan $C_{max}$。

**运输层**：当工序 $o_{i,k}$ 的前序工序 $o_{i,k-1}$ 在不同机器上加工时，需要 AGV 将物料从 $\mu_{i,k-1}$ 搬运至 $\mu_{i,k}$，产生运输时间 $T(\mu_{i,k-1}, \mu_{i,k})$。

**耦合损失**：传统 FJSP 的机器选择目标为：

$$\min \; C_{i,k} = \max\big(C_{i,k-1},\; A_{\mu_{i,k}}\big) + p_{i,k,\mu_{i,k}}$$

其中 $C_{i,k}$ 为完工时间，$A_m$ 为机器 $m$ 的可用时间。**运输时间 $T(\mu_{i,k-1}, \mu_{i,k})$ 被忽略**。

### 3.3 耦合损失的数学刻画

定义三类耦合损失指标：

**运输延迟率 (Transport Delay Ratio)**：

$$\text{TDR} = \frac{1}{|\mathcal{T}|} \sum_{\tau \in \mathcal{T}} \frac{T_{actual}(\tau) - T_{shortest}(\tau)}{T_{shortest}(\tau)}$$

**机器饥饿率 (Machine Starvation Ratio)**：

$$\text{MSR} = \frac{1}{|\mathcal{M}|} \sum_{m \in \mathcal{M}} \frac{\text{idle\_waiting}_m}{C_{max}}$$

**区域拥塞度 (Area Congestion)**：

$$\text{AC}(r) = \sum_{a \in \mathcal{A}} \mathbb{1}\big[\text{dist}(pos_a, r) < R\big]$$

---

## 4 Methodology

### 4.1 运输感知调度 (Transport-Aware Scheduling)

#### 4.1.1 问题根因分析

> **[图3预留位置]** — 运输时间对调度决策的影响示意图
>
> **逻辑**: 对比两种机器选择策略的甘特图。上图为无运输感知：FJSP选择加工最快的机器M3（距前序机器M1较远），导致AGV运输耗时远超加工节省。下图为有运输感知：FJSP选择稍慢但距离近的机器M2，全局makespan更优。用红色标注运输时间，绿色标注加工时间。此图直观说明"距离盲区"问题。

在传统 FJSP 的机器选择中（如 [FJSP_Survey_EJOR2024]），代价函数为：

$$C_{i,k}^{cand} = \max\big(A_m,\; C_{i,k-1} + T(m_{prev}, m),\; r_{i,k}\big) + p_{i,k,m}$$

当运输时间估计 $T(\cdot,\cdot) \equiv 0$ 时，FJSP 倾向于选择加工时间最短但可能距离最远的机器。

#### 4.1.2 多层次运输时间预估

我们提出三层递进的运输时间预估策略：

**Level 1 — 栅格最短路（静态层）**：在环境初始化阶段，基于障碍物栅格图，用 BFS 预计算所有机器对之间的最短路径距离，构建距离矩阵 $D \in \mathbb{R}^{|\mathcal{M}| \times |\mathcal{M}|}$。该方法考虑了实际障碍物布局，比曼哈顿距离更准确。

$$D_{i,j} = \text{BFS\_Shortest\_Path}(loc_i, loc_j, \text{Grid})$$

**Level 2 — 历史反馈校正（在线层）**：在仿真运行过程中，收集实际运输时间数据，计算校正系数：

$$\hat{T}(m_i, m_j) = D_{i,j} \cdot \bar{\rho}_{i,j}$$

其中 $\bar{\rho}_{i,j}$ 为机器对 $(m_i, m_j)$ 间历史实际运输时间与预估时间的滑动窗口平均比值。

**Level 3 — 拥堵溢价（进阶层，预留）**：根据当前 AGV 密度分布，对高拥堵区域加价。

#### 4.1.3 信息反馈机制

> **[图4预留位置]** — 运输感知信息流图
>
> **逻辑**: 展示从 MAPF 执行层到 FJSP 调度层的信息反馈闭环。左下方为 MAPF 执行（AGV实际运输），右上方为 FJSP 调度（机器选择）。中间的 TransferTimeEstimator 模块接收实际运输时间（蓝箭头），更新校正系数（橙箭头），为下一次 FJSP 调用提供修正后的运输时间预估（绿箭头）。与 [DDQN_MCTS2025] 的图3（DDQN-MCTS架构）对比，突出本文"不改求解器、只改信息"的轻量级思路。

### 4.2 耦合感知任务分配 (Coupling-Aware Assignment)

#### 4.2.1 多维信息融合

> **[图5预留位置]** — Assigner 多维信息融合架构图
>
> **逻辑**: 左侧为输入信息源（分为三组）：AGV状态（位置、利用率）、Task属性（目的地、紧急度、等待时间）、Machine状态（空闲、队列长度）。中间为特征交叉计算层：AGV-Task距离、目标区域拥塞度、机器饥饿度。右侧为代价矩阵构建和匈牙利匹配。底部标注各维度的权重参数。此图与 [Li2026] 的任务分配层（简单的映射）形成对比。

Assigner 的决策可建模为二部图匹配问题：给定空闲 AGV 集合 $\mathcal{A}_{idle}$ 和待分配任务集合 $\mathcal{T}_{pending}$，寻找最优匹配 $\pi: \mathcal{A}_{idle} \rightarrow \mathcal{T}_{pending}$。

我们构建多维代价矩阵 $C \in \mathbb{R}^{|\mathcal{A}| \times |\mathcal{T}|}$：

$$C_{a,t} = w_d \cdot \hat{d}(a,t) + w_c \cdot \hat{c}(t) - w_s \cdot \hat{s}(t) - w_u \cdot \hat{u}(t) - w_w \cdot \hat{w}(t)$$

其中：
- $\hat{d}(a,t)$: AGV $a$ 到任务 $t$ 目的地的归一化距离
- $\hat{c}(t)$: 任务 $t$ 目的地区域的归一化 AGV 拥堵度
- $\hat{s}(t)$: 目的机器的归一化饥饿度奖励（空闲机器 → 高奖励 → 减少代价）
- $\hat{u}(t)$: 任务所属 Job 的归一化紧急度奖励（MWKR 原则，剩余工序多 → 高奖励）
- $\hat{w}(t)$: 任务归一化等待时间奖励

通过匈牙利算法求解 $\min_\pi \sum_{a} C_{a,\pi(a)}$，获得全局最优一对一匹配。

#### 4.2.2 自适应权重调整

在不同运行状态下，各维度的重要性不同。我们提出基于环境状态的自适应权重机制：

| 环境条件 | 权重调整 | 目的 |
|---------|---------|------|
| AGV平均间距 < 4 | $w_c \times 2.0$ | 拥堵严重时强化回避 |
| 空闲机器 > 60% | $w_s \times 2.0$ | 机器饥饿时优先送料 |
| 平均任务等待 > 20步 | $w_w \times 2.0, w_u \times 1.5$ | 积压严重时加速消化 |

### 4.3 群智学习型分配器 (MoE-GRPO)

#### 4.3.1 动机：固定规则的场景局限性与专家选择困境

> **[图6预留位置]** — 不同FJSP-MAPF组合下各Assigner的雷达图
>
> **逻辑**: 展示多种传统Assigner在4×2=8种 FJSP-MAPF 组合下的性能雷达图。每个子图展示一组 FJSP-MAPF 组合，雷达图维度为 makespan、transport_delay、machine_starvation、agv_utilization、swap_conflicts。突出不同场景下最优 Assigner 不同，证明固定规则存在场景局限性。参考 [MAPF_Survey_Wang2025] 的图8（方法对比雷达图）格式。

实验表明，不同 FJSP-MAPF 算法组合产生完全不同的任务分布特征，导致固定规则分配器无法全局适配。然而，直接从中选择"最优专家"存在根本困境：(1) 专家数量本身是超参数；(2) "最优"因场景而异，无法预先确定；(3) 行为克隆（BC）等方法需要预知最优专家标签，陷入循环依赖。

为此，我们提出 **群智分配框架 (Swarm Intelligence Assigner)**，借鉴 Mixture of Experts (MoE) [Shazear2017] 的思想：将多种分配策略视为专家池，通过可学习的门控网络动态计算各专家的权重，实现场景自适应的策略融合。

#### 4.3.2 统一特征向量与 Score Matrix 接口

> **[图7预留位置]** — MoE-GRPO 架构图
>
> **逻辑**: 上方为输入（task_observation → FeatureExtractor → 5维特征矩阵 [n_agv, n_task, 5] + 环境统计量 [5]）。中间左为门控网络 g_θ(env_stats) → softmax → 权重向量 w = [w_1,...,w_N]。中间下方并行展示 N 个专家网络，每个专家输入 pair_features → 输出 Score Matrix S_i。右侧为加权融合 S = Σ w_i·S_i → 匈牙利匹配 → 分配方案。与标准 MoE [Shazear2017] 的图1对比，突出本文将离散任务分配问题映射为 MoE 的创新。同时与 [Li2026] 的简单任务映射层对比。

所有专家共享统一的输入接口。对每对 (AGV $a$, Task $t$)，提取5维特征向量 $\mathbf{x}_{a,t} \in \mathbb{R}^5$：

$$\mathbf{x}_{a,t} = [\hat{d}(a,t),\; \hat{c}(t),\; \hat{s}(t),\; \hat{u}(t),\; \hat{w}(t)]^\top$$

其中各维度与 4.2 节耦合感知 Assigner 的代价矩阵一致，归一化至 $[0,1]$。每个专家 $e_i$ 接收特征矩阵 $\mathbf{X} \in \mathbb{R}^{|\mathcal{A}| \times |\mathcal{T}| \times 5}$，输出 Score Matrix $S_i \in \mathbb{R}^{|\mathcal{A}| \times |\mathcal{T}|}$，其中 $S_i[a, t]$ 表示专家 $i$ 对"将 Task $t$ 分配给 AGV $a$"的偏好得分。

#### 4.3.3 可学习专家网络与规则蒸馏初始化

**核心设计**：每个专家是一个小型残差神经网络（而非固定规则函数），其初始化权重来自启发式 Assigner 的已知系数，训练过程中可以偏离初始规则、发现新策略。

每个专家的残差结构为：

$$S_i(a,t) = \underbrace{\mathbf{w}_i^{(lin)\top} \mathbf{x}_{a,t} + b_i}_{\text{线性路径 (初始化为规则)}} + \underbrace{f_{\theta_i}(\mathbf{x}_{a,t})}_{\text{非线性路径 (初始≈0)}}$$

其中 $f_{\theta_i}$ 为单隐层 MLP ($5 \to 16 \to 1$, ReLU)，其输出层权重初始化为 $\mathcal{N}(0, 0.01)$，使得初始时 $f_{\theta_i}(\mathbf{x}) \approx 0$。

**规则蒸馏初始化**：线性路径权重 $\mathbf{w}_i^{(lin)}$ 直接设置为对应启发式 Assigner 的已知系数：

| 专家 | 规则来源 | $\mathbf{w}_i^{(lin)}$ |
|------|---------|----------------------|
| $e_1$ | 距离优先 | $[-1, 0, 0, 0, 0]$ |
| $e_2$ | 拥塞回避 | $[0, -1, 0, 0, 0]$ |
| $e_3$ | 紧急度优先 | $[0, 0, 0, 1, 0]$ |
| $e_4$ | 等待优先 | $[0, 0, 0, 0, 1]$ |
| $e_5$ | 饥饿优先 | $[0, 0, 1, 0, 0]$ |
| $e_6$ | 耦合融合 | $[-1, -2, 3, 2, 1.5]$ |

> **[图7a预留位置]** — 专家残差结构示意图
>
> **逻辑**: 展示单个专家网络的内部结构。输入 x ∈ R^5 分为两条路径：(1) 线性路径 Linear(x)，权重用不同颜色标注对应5个维度的系数；(2) 非线性路径 MLP(x)，用虚线框标注"初始≈0"。两条路径相加输出标量 score。下方展示6个专家各自的 linear 权重热力图（5列的条形图），直观对比不同专家的策略侧重。

**残差结构的优势**：
1. **冷启动安全**：初始输出 = 规则输出，保证训练初期的分配质量不劣于启发式
2. **训练中可偏离**：GRPO 更新非线性路径参数，专家可以发现规则未覆盖的模式
3. **可解释性**：训练后分析 linear 层权重偏离程度，量化"学到了多少超出规则的知识"
4. **参数高效**：每个专家仅 $5 \times 16 + 16 + 16 + 1 = 113$ 个参数，$N$ 个专家总计 $113N$ 个参数

#### 4.3.4 门控网络与加权融合

门控网络将全局环境统计量 $\mathbf{s}_t \in \mathbb{R}^5$（平均拥堵度、机器空闲率、平均等待、任务积压比、AGV利用率）映射为专家权重：

$$\mathbf{w} = \text{softmax}\big(W_2 \cdot \text{ReLU}(W_1 \cdot \mathbf{s}_t)\big) \in \mathbb{R}^N, \quad \sum_{i=1}^{N} w_i = 1$$

最终 Score Matrix 为各专家输出的加权融合：

$$S_{final} = \sum_{i=1}^{N} w_i \cdot S_i$$

通过匈牙利算法从 $S_{final}$ 获得实际分配方案。

门控网络学习的是**环境状态 → 策略组合**的映射：拥堵严重时提高拥塞回避专家的权重，机器大面积空闲时提高饥饿感知专家的权重。学到的权重组合可能超越任何单一专家的能力。

#### 4.3.5 GRPO 训练：联合优化门控与专家

GRPO 的核心思想是对同一决策点采样 $K$ 组不同的专家权重，在仿真中评估各组效果，通过**组内相对排名**同时更新门控网络和所有专家网络，无需价值网络（Critic）。

**与固定专家 MoE 的关键区别**：所有专家均参与 GRPO 训练。门控网络学习"何时信任哪个专家"，专家网络学习"更好的打分策略"。训练信号完全来自仿真环境的耦合指标，无需额外的监督信号。

**训练过程**：
1. 提取特征矩阵 $\mathbf{X}_t$ 和环境统计量 $\mathbf{s}_t$
2. 门控网络输出基础权重 $\mathbf{w}_{base} = g_\theta(\mathbf{s}_t)$
3. 采样 $K$ 组权重：$\mathbf{w}_k = \text{softmax}((\log(\mathbf{w}_{base}) + \epsilon_k) / \tau)$，$\epsilon_k \sim \text{Gumbel}(0,1)$
4. 每组权重 → 加权融合 $S_k = \sum_i w_{k,i} \cdot e_i(\mathbf{X}_t)$ → 匈牙利匹配 → 分配方案
5. 每个方案在仿真中执行 $H$ 步，收集耦合指标作为奖励 $R_1, ..., R_K$
6. 计算组内相对优势：$\hat{A}_k = (R_k - \bar{R}) / \sigma_R$
7. **联合更新**所有参数 $\Theta = \theta_g \cup \theta_{enc} \cup \{\theta_{e_1}, ..., \theta_{e_N}\}$：
$$\mathcal{L} = -\frac{1}{K} \sum_{k=1}^{K} \hat{A}_k \cdot \log p(\mathbf{w}_k | g_\theta)$$

**温度退火**：$\tau$ 从 1.0 指数衰减至 0.3（$\tau \leftarrow \tau \times 0.995$），训练前期高温增加探索，后期降温聚焦利用。

**奖励函数**：
$$r_t = -\alpha \cdot \Delta(\text{TDR}) - \beta \cdot \Delta(\text{MSR}) - \gamma \cdot \Delta(\text{AC}) + \delta \cdot \Delta(\text{AGV\_util})$$

**跨场景训练**：在 $4$ 种 FJSP $\times$ $2$ 种 MAPF $= 8$ 种组合上轮训，增强泛化能力。

> **[图7b预留位置]** — 训练过程可视化
>
> **逻辑**: 三子图。(a) 门控权重分布：堆叠面积图，横轴为仿真步数，纵轴为各专家权重，展示动态切换行为。(b) 专家权重演化：6个专家的 linear 层权重随训练 episode 的变化热力图，展示偏离初始规则的程度。(c) 训练曲线：avg_reward 随 episode 的变化（含方差带）。

#### 4.3.6 推理模式与部署

训练完成后，MoE-GRPO 的推理非常轻量。所有参数（门控网络 + $N$ 个专家的 linear/nonlinear 权重）导出为纯 NumPy 格式，无需 PyTorch 依赖。推理过程为：

$$\mathbf{s}_t \xrightarrow{\text{Encoder}} \mathbf{z} \xrightarrow{\text{softmax}} \mathbf{w} \in \mathbb{R}^N, \quad S_{a,t} = \sum_{i=1}^N w_i \big(\mathbf{w}_i^{(lin)\top}\mathbf{x}_{a,t} + f_{\theta_i}(\mathbf{x}_{a,t})\big) \xrightarrow{\text{匈牙利}} \pi$$

可注册为标准 Assigner，与现有 Assigner 统一接口。

#### 4.3.7 与相关方法的对比

| 方法 | 策略来源 | 专家形式 | 可超越规则 | 训练信号 |
|------|---------|---------|-----------|---------|
| 固定启发式 | 人工设计 | 规则函数 | 否 | 无 |
| BC | 模仿最优专家 | 规则函数 | 否 | 监督信号 |
| 纯 RL (从零学习) | 环境交互 | 神经网络 | 是 | 环境奖励 |
| 固定 MoE (规则专家) | 专家先验 + 门控学习 | 规则函数 | 否 | 环境奖励 |
| **MoE-GRPO (本文)** | **规则蒸馏初始化 + 联合训练** | **残差网络** | **是** | **组内相对奖励** |

---

## 5 Experiments

### 5.1 实验平台

基于 SkyEngine 仿真平台，包含：
- **FJSP 求解器**: PSO、Branch-and-Bound (Best)、DE、DRL 四种算法（HTTP 微服务）
- **MAPF 求解器**: A*、GPT 两种算法（HTTP 微服务）
- **问题实例**: J10P5M6（10工件5工序6机器）、J20P10M10（20工件10工序10机器）
- **仿真参数**: 8 AGV, 16×16 栅格, 500 步上限
- **统计**: 每组配置 3 个种子（42, 123, 456），报告均值和标准差

### 5.2 实验设计

#### 实验1: 运输感知的效果验证

> **[图8预留位置]** — 运输感知对比柱状图
>
> **逻辑**: 分组柱状图，横轴为 FJSP 算法（4种），纵轴为 makespan。每组两个柱子：无运输感知（TRANSPORT_AWARE=0）vs 有运输感知（TRANSPORT_AWARE=1）。误差棒表示 3 个种子的标准差。预期结果：有运输感知的 makespan 显著降低，且 transport_delay_ratio 下降。参考 [Li2026] 的 Table 2（调度性能对比）格式。

- **变量**: TRANSPORT_AWARE ∈ {0, 1}
- **固定**: MAPF=A*, Assigner=nearest
- **假设**: 运输感知显著降低 transport_delay_ratio 和 makespan

#### 实验2: Assigner 横评

> **[图9预留位置]** — Assigner 横评热力图
>
> **逻辑**: 热力图，行为 11 种 Assigner（random, fifo, nearest, sjt, load_balance, urgency, greedy, least_congestion, hungarian, coupling_hungarian, adaptive_coupling），列为 FJSP×MAPF 组合（8种）。颜色深浅表示 makespan。预期结果：(1) 无单一 Assigner 在所有场景最优；(2) coupling_hungarian 和 adaptive_coupling 整体表现最好。参考 [MAPF_Survey_Wang2025] 的图10（方法对比热力图）格式。

- **变量**: Assigner (11种) × FJSP (4种) × MAPF (2种)
- **固定**: TRANSPORT_AWARE=1
- **假设**: coupling_hungarian 和 adaptive_coupling 在多数场景下优于传统启发式

#### 实验3: GRPO 学习型 Assigner

> **[图10预留位置]** — GRPO 训练曲线 + 泛化测试
>
> **逻辑**: 双子图。(a) 左图为训练曲线：横轴 episode，纵轴为 avg_reward（含阴影方差带），显示 GRPO 收敛过程。(b) 右图为泛化测试柱状图：在训练场景和未见场景上对比 GRPO Assigner vs Top-3 传统 Assigner。参考 [End2End_DRL_FJSP2024] 的图5（训练曲线）格式。

- **训练**: 在 8 种 FJSP×MAPF 组合上各训练 50 episodes
- **评估**: 在相同和未见场景上测试
- **假设**: GRPO Assigner 达到或超过最优传统 Assigner，且跨场景鲁棒性更好

#### 实验4: 消融实验

> **[图11预留位置]** — 消融实验堆叠柱状图
>
> **逻辑**: 堆叠柱状图，展示逐步叠加各优化模块的 makespan 变化。四组：(1) Baseline（无运输感知 + random assigner）(2) +Transport Aware (3) +Coupling Assigner (4) +GRPO。每柱内分色标注三类损失（距离、时序、拥堵）的贡献。参考 [DDQN_MCTS2025] 的消融实验格式。

### 5.3 评估指标

| 类别 | 指标 | 说明 |
|------|------|------|
| FJSP | machine_utilization | 机器利用率 |
| FJSP | operation_queue_waiting_time_mean | 工序平均排队等待时间 |
| MAPF | swap_conflict_count | AGV 交换冲突数 |
| MAPF | agv_loaded_utilization | AGV 负载利用率 |
| **耦合** | **transport_delay_ratio** | 运输延迟率（核心指标） |
| **耦合** | **machine_waiting_for_inbound_transfer_ratio** | 机器饥饿等待率 |
| Episode | completed_makespan | 完工 makespan |
| Episode | job_completion_rate | 工件完成率 |

---

## 6 Expected Results and Discussion

### 6.1 预期发现

1. **运输感知的独立贡献**：在所有 FJSP-MAPF 组合中，运输感知应显著降低 transport_delay_ratio（预期 20-40% 降低），从而改善 makespan。
2. **耦合感知 Assigner 的优势**：coupling_hungarian 在多数场景下优于单一维度 Assigner（nearest、urgency 等），证明多维信息融合的必要性。
3. **自适应权重的价值**：adaptive_coupling 在极端场景（高拥堵/高饥饿）下优于固定权重的 coupling_hungarian。
4. **GRPO 的泛化能力**：学习型 Assigner 在未见场景上的性能应接近最优传统 Assigner，且在训练场景上可能超越。
5. **三层协同的叠加效果**：运输感知 + 耦合感知 Assigner 的组合应显著优于任何单层优化。

### 6.2 理论分析

> **[图12预留位置]** — 三类耦合损失随优化层级叠加的递减趋势图
>
> **逻辑**: 折线图，横轴为优化层级叠加（Baseline → +Transport → +Coupling → +GRPO），纵轴为三类损失的归一化值。三条线分别对应距离损失、时序损失、拥堵损失。预期：运输感知主要削减距离损失，Coupling Assigner 主要削减时序和拥堵损失，GRPO 进一步优化。

---

## 7 Conclusion

本文针对 FJSP-MAPF 系统的耦合损失问题，提出三层协同优化框架。通过在 FJSP 代价函数中引入运输时间预估、设计多维信息融合的耦合感知分配策略、以及基于 GRPO 的学习型分配器，在不修改现有 FJSP 和 MAPF 求解器的前提下，实现了跨层信息桥接和动态优化。

未来工作方向：
1. 将运输感知扩展到 HTTP 外部 FJSP 服务（通过 payload 传递距离矩阵）
2. 在更大规模实例（50+ 工件）上验证框架的可扩展性
3. 探索 MAPF 层的信息反馈（将实际路径延迟回传 FJSP）
4. 结合 LLM 进行调度规则的自动化发现

---

## References

- [FJSP_Survey_EJOR2024] "The Flexible Job Shop Scheduling Problem: A Review", European Journal of Operational Research, 2024
- [FJSP_PT_Review2025] Xin et al., "A Review of FJSP Considering Transportation Vehicles", FITEE, 2025
- [Li2026_Sensors] Li et al., "A New Framework for Job Shop Integrated Scheduling and Vehicle Path Planning Problem", Sensors, 2026
- [DDQN_MCTS2025] Zhang et al., "DDQN-MCTS: Integrated Optimization for Multi-Load AGVs and FJSP", Expert Systems with Applications, 2025
- [ExactDecomp2025] "An Exact Decomposition-Based Approach to Conflict-Free Routing in FJSP", COR, 2025
- [MAPF_Survey_Wang2025] Wang et al., "Where Paths Collide: A Comprehensive Survey of Classic and Learning-Based MAPF", arXiv, 2025
- [End2End_DRL_FJSP2024] Lei-Kun, "A Multi-Action Deep RL Framework for FJSP", 2024
- [Learning_MAPF_Survey2025] "Empirical Evaluation of Learning-Based MAPF", Robotics and Autonomous Systems, 2025
- [GreenFJSP2025] "Green Flexible Job Shop Integrated Scheduling for AGVs", SAGE, 2025

---

## Appendix A: 当前进展总结

### 已完成

| 模块 | 状态 | 文件位置 |
|------|------|---------|
| TransferTimeEstimator (BFS + 反馈) | ✅ 已实现并验证 | `Utils/transfer_estimator.py` |
| GreedyJobSolver (支持 estimator) | ✅ 已实现并验证 | `JobSolver/greedy_solver/` |
| Coordinator 改造 | ✅ 已实现 | `Coordinator/coordinator.py` |
| CouplingHungarianAssigner | ✅ 已实现并验证 | `Assigner/coupling_hungarian_assigner/` |
| AdaptiveCouplingAssigner | ✅ 已实现并验证 | `Assigner/adaptive_coupling_assigner/` |
| MoE-GRPO 设计文档 | ✅ 已更新 (可学习专家) | `explore/moe_grpo_design.md` |
| MoE-GRPO 特征提取器 | ✅ 已实现 | `experiment/moe_grpo/feature_extractor.py` |
| MoE-GRPO 专家网络 | ✅ 已实现 (残差结构+规则蒸馏) | `experiment/moe_grpo/expert.py` |
| MoE-GRPO 门控网络 | ✅ 已实现 | `experiment/moe_grpo/gating_network.py` |
| MoE-GRPO 融合与匹配 | ✅ 已实现 | `experiment/moe_grpo/moe_assigner.py` |
| MoE-GRPO 训练器 | ✅ 已实现 | `experiment/moe_grpo/trainer.py` |
| MoE-GRPO 训练脚本 | ✅ 已实现 | `experiment/moe_grpo/train.py` |
| GRPO 从零学习框架 (旧版) | ✅ 已实现 | `experiment/grpo_learned/` |
| 论文调研 (3篇核心) | ✅ 已下载 | `/data1/home/wuhao/project/finalpro/paper/` |
| 论文 backbone | ✅ 已更新 | `explore/paper_backbone.md` |

### 待完成

| 任务 | 优先级 | 前置依赖 | 说明 |
|------|--------|---------|------|
| Docker 中运行完整仿真测试 | P0 | Docker 环境 | 验证 TRANSPORT_AWARE=1 完整流程 |
| 实验1: 运输感知对比 | P1 | 仿真测试通过 | TRANSPORT_AWARE=0/1 × 4 FJSP × 3 seeds |
| 实验2: Assigner 横评 | P1 | 仿真测试通过 | 11 Assigner × 8 FJSP×MAPF × 3 seeds |
| 实验3: MoE-GRPO 训练 | P2 | torch 安装 | 100+ episodes × 8 场景，联合更新门控+专家 |
| 实验4: 消融实验 | P2 | 实验1-3完成 | 4 组配置 × 3 seeds |
| 生成论文图表 | P3 | 实验数据 | 对应图1-12 |
| 撰写完整论文 | P3 | 图表完成 | 基于此 backbone |

### 关键环境变量

```bash
TRANSPORT_AWARE=1       # 启用/禁用运输感知
SOLVER_JOB=greedy       # FJSP 求解器 (greedy/http)
SOLVER_ROUTE=http       # MAPF 求解器 (astar 需要 Docker)
SOLVER_ASSIGN=nearest   # Assigner 策略 (11 种)
NUM_AGV=8              # AGV 数量
NUM_STEPS=500          # 仿真步数
SEED=42                # 随机种子
```

### 实验脚本

- `experiment/exp0503/run_assigner_comparison.py` — Assigner 横评（Docker）
- `experiment/exp0503/run_experiments.py` — 全矩阵实验（Docker）
- `experiment/train_grpo.py` — GRPO 训练（旧版，从零学习）
- `experiment/moe_grpo/train.py` — MoE-GRPO 训练（新版，可学习专家）
