# 群智 Assigner (MoE-GRPO) 设计方案

## 一、核心思想

将多种 Assigner 策略的知识**蒸馏到小神经网络**中作为专家，
通过一个可学习的门控网络（Gating Network）动态计算各专家的权重，
加权融合输出最终的任务分配方案。

**关键区别**：每个专家是一个**小型神经网络**（非固定规则），其初始化权重来自规则化 Assigner 的系数，
训练过程中可以偏离初始规则、发现新策略。

训练采用 GRPO：对同一状态采样 K 组不同的专家权重，在仿真中对比各组效果，
通过组内相对排名同时更新门控网络和专家网络参数。

**与 MoE (Mixture of Experts) 的关系**：
- 每个专家神经网络 = 一个 Expert（初始化自规则，但可学习）
- 门控网络 = Router
- 加权融合的 Score Matrix = MoE 的输出
- GRPO = 训练 Router + Expert 的优化算法

---

## 二、架构设计

### 2.1 整体架构

```
输入: task_observation (AGV状态 + Task列表 + Machine状态 + 环境时间)
                    │
                    ▼
            ┌──────────────┐
            │  特征提取器    │  ← 提取统一的5维特征向量 [dist, congestion, starvation, urgency, wait]
            └──────┬───────┘     每对 (AGV, Task) 产生一个特征向量 x ∈ R^5
                   │
          ┌────────┴────────┐
          │                 │
          ▼                 ▼
   ┌──────────────┐  ┌──────────────┐
   │  编码器        │  │  门控网络 g_θ  │  ← 输出权重 w = [w_1, w_2, ..., w_N]
   │  Encoder(z)   │  └──────┬───────┘    softmax, Σw_i = 1
   └──────┬───────┘         │
          │                 │
     ┌────┼─────────────────┼─────────────┐
     │    │                 │             │
     ▼    ▼                 ▼             ▼
┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐
│Expert 1 │  │Expert 2 │  │Expert 3 │  │Expert N │   ← N 个小型神经网络
│nearest  │  │hungarian│  │coupling │  │learned  │     每个输入 x ∈ R^5 → 输出标量 score
│(可学习)  │  │(可学习)  │  │(可学习)  │  │(随机初始化)│
│score=S_1│  │score=S_2│  │score=S_3│  │score=S_N│
└────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘
     │            │            │             │
     └────────────┼────────────┼─────────────┘
                  ▼
        S_final = Σ w_i × S_i     ← 加权融合
                  │
                  ▼
           匈牙利匹配 → 实际分配方案
```

### 2.2 统一特征向量

所有专家共享相同的输入特征。对每对 (AGV_i, Task_j)，提取5维特征：

```python
features = [
    distance,       # AGV到任务目的地的归一化距离
    congestion,     # 目的地附近的AGV密度
    starvation,     # 目的地机器的饥饿程度
    urgency,        # 所属Job的剩余任务数 (MWKR)
    wait_time,      # 任务等待时间
]  # x ∈ R^5, 每项归一化到 [0, 1]
```

这5维特征就是 `CouplingHungarianAssigner` 中使用的5个维度，
直接复用其特征提取逻辑。

### 2.3 专家网络设计（核心）

**每个专家是一个小型残差网络**，不是规则包装器：

```python
class Expert(nn.Module):
    """
    单个专家网络: 输入5维特征 → 输出标量 score

    残差结构:
      output = linear(x) + nonlinear(x)

    - linear: 权重初始化为规则系数，忠实现初始策略
    - nonlinear: 初始输出≈0，训练中可偏离规则、发现新策略
    """
    def __init__(self, feature_dim=5, hidden_dim=16):
        super().__init__()
        # 线性路径: 初始化为规则系数
        self.linear = nn.Linear(feature_dim, 1, bias=True)

        # 非线性路径: 小型 MLP，初始输出≈0
        self.nonlinear = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        # 关键: nonlinear 的最后一层初始化为很小的值
        # 使得初始化时 output ≈ linear(x)，忠实现规则
        nn.init.normal_(self.nonlinear[-1].weight, mean=0.0, std=0.01)
        nn.init.constant_(self.nonlinear[-1].bias, 0.0)

    def forward(self, x):
        """
        x: [batch, 5] 特征矩阵
        return: [batch, 1] 标量得分
        """
        return self.linear(x) + self.nonlinear(x)
```

**为什么用残差结构？**
1. **初始化时 = 规则**：`linear.weight` 精确设置为规则系数，`nonlinear` 输出≈0
2. **训练中可偏离**：GRPO 更新 `nonlinear` 参数，专家可以发现规则未覆盖的模式
3. **训练后可能超越规则**：非线性项可能学到复杂的交互特征

### 2.4 专家初始化策略

每个专家的 `linear` 层权重从对应的规则化 Assigner 的系数直接映射：

| 专家 | 规则来源 | linear.weight 初始化 | linear.bias |
|------|---------|---------------------|-------------|
| Expert 1: nearest | 距离优先 | [-1, 0, 0, 0, 0] | 0.0 |
| Expert 2: congestion | 拥塞回避 | [0, -1, 0, 0, 0] | 0.0 |
| Expert 3: urgency | MWKR优先 | [0, 0, 0, -1, 0] | 0.0 |
| Expert 4: wait | 等待优先 | [0, 0, 0, 0, -1] | 0.0 |
| Expert 5: coupling | 耦合融合 | [w_d, w_c, -w_s, -w_u, -w_w] | 0.0 |
| Expert 6: balanced | 均匀权重 | [-0.4, -0.2, 0.2, 0.1, 0.1] | 0.0 |
| Expert 7+: random | 随机 | 随机正态分布 | 0.0 |

**注意符号**：
- distance 和 congestion 是代价（越大约束）→ 系数为负（score 越小越不选）
- starvation, urgency, wait 是奖励（越大约优先）→ 系数为正

**初始化代码示例**：

```python
def init_expert_from_rule(expert, rule_weights):
    """
    将专家的 linear 层初始化为已知规则系数

    Args:
        expert: Expert 网络实例
        rule_weights: [w_dist, w_cong, w_starv, w_urg, w_wait]
                      正值表示偏好（得分高→优先选）
    """
    with torch.no_grad():
        # linear.weight shape: [1, 5]
        expert.linear.weight.copy_(
            torch.tensor([rule_weights], dtype=torch.float32)
        )
        expert.linear.bias.fill_(0.0)
    # nonlinear 已经通过 __init__ 初始化为≈0
```

**CouplingHungarianAssigner → Expert 5 的映射**：

`CouplingHungarianAssigner` 的权重为 `w_distance=1.0, w_congestion=2.0, w_starvation=3.0, w_urgency=2.0, w_wait=1.5`。

注意耦合分配器中距离/拥塞是正代价，饥饿/紧急/等待是负代价（奖励）。
在 Expert 中我们统一为得分形式（高分=优先选），所以取反：

```python
coupling_weights = [-1.0, -2.0, 3.0, 2.0, 1.5]  # 距离代价取负，奖励取正
init_expert_from_rule(expert_5, coupling_weights)
```

### 2.5 专家池灵活性

专家数量 N 是灵活的超参数：
- **最少**：3个（nearest + coupling + random）即可工作
- **推荐**：6-7个（覆盖单维度规则 + 耦合规则 + 1-2个随机）
- **最多**：可以加入任意多专家，门控网络自动学习权重
- **动态**：训练过程中可以增删专家，只需调整门控网络输出维度

所有专家都参与训练，没有"固定专家"。初始化不同确保了策略多样性。

### 2.6 门控网络 (Gating Network)

```
输入: 全局状态编码 z = Encoder(obs)   z ∈ R^d
输出: w = softmax(Linear(z))          w ∈ R^N

d = 64 (默认隐藏维度)
N = 专家数量
```

门控网络学习的是**环境状态 → 专家权重**的映射：
- 拥堵严重时 → 提高 congestion 专家的权重
- 机器大面积空闲时 → 提高 urgency/wait 专家的权重
- 正常状态 → coupling 专家主导
- 训练中可能发现：不同阶段需要不同专家组合

**Encoder 设计**：
```python
class ObsEncoder(nn.Module):
    """将 task_observation 编码为固定维度向量"""
    def __init__(self, output_dim=64):
        super().__init__()
        # 从环境统计量提取全局特征
        # 输入: [avg_congestion, starvation_ratio, avg_wait, pending_ratio, loaded_util]
        self.net = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, env_stats):
        return self.net(env_stats)
```

### 2.7 Score Matrix 构建与融合

```python
def compute_moe_scores(features, experts, gating_weights):
    """
    features: [n_agv, n_task, 5] — 每对(AGV,Task)的5维特征
    experts: List[Expert] — N个专家网络
    gating_weights: [N] — 门控网络输出的权重

    Returns: [n_agv, n_task] — 最终得分矩阵
    """
    n_agv, n_task, _ = features.shape
    features_flat = features.view(-1, 5)  # [n_agv*n_task, 5]

    S_final = torch.zeros(n_agv * n_task, 1)

    for i, expert in enumerate(experts):
        S_i = expert(features_flat)          # [n_agv*n_task, 1]
        S_final += gating_weights[i] * S_i   # 加权融合

    return S_final.view(n_agv, n_task)
```

---

## 三、训练循环设计 (GRPO for MoE)

### 3.1 为什么 GRPO 适配

GRPO 的核心：对同一输入采样 K 个输出，组内对比，更新策略。

在 MoE 场景下：
- **输入** = 当前 obs → 特征矩阵 + 环境统计量
- **策略输出** = 门控网络的权重向量 w
- **采样 K 组** = 对 w 加噪声得到 K 个不同的权重组合
- **评估** = 每组权重 → 融合 Score Matrix → 匈牙利匹配 → 仿真执行 → reward
- **更新** = 提高高 reward 权重组的概率

GRPO 不需要 Critic（价值网络），只需要组内相对比较。
这比 PPO/A2C 更适合 MoE，因为我们很难估计"一组专家权重的绝对价值"。

### 3.2 GRPO 更新对象

与之前的固定专家设计不同，GRPO 同时更新：

| 参数 | 更新方式 | 说明 |
|------|---------|------|
| 门控网络 θ_g | GRPO 组内相对排名 | 学习"何时信任哪个专家" |
| 专家网络 θ_e | GRPO 组内相对排名 | 学习"更好的打分策略" |
| Encoder θ_enc | 随门控网络梯度回传 | 学习更好的环境表示 |

**关键洞察**：所有参数都通过同一个 GRPO loss 更新，无需额外的监督信号。
训练信号完全来自仿真环境的 reward。

### 3.3 训练循环伪代码

```
初始化:
  专家池 E = [e_1, ..., e_N]    # N 个小型神经网络专家
  门控网络 g_θ                   # Encoder + Linear + softmax
  仿真环境 Env
  特征提取器 (固定，复用 CouplingHungarianAssigner 逻辑)

FOR episode = 1 to M:
  obs = Env.reset()

  FOR step = 1 to T:
    # ---- 特征提取 ----
    features = extract_features(obs)    # [n_agv, n_task, 5]
    env_stats = extract_env_stats(obs)  # [5] 全局统计

    # ---- 门控网络输出基础权重 ----
    z = Encoder(env_stats)
    w_base = g_θ(z)                     # [N], softmax

    # ---- GRPO: 采样 K 组权重 ----
    W = []  # K 个权重向量
    log_probs = []
    for k in 1..K:
      noise = GumbelNoise(shape=[N])
      log_w_k = log(w_base) + noise * τ
      w_k = softmax(log_w_k)
      W.append(w_k)
      log_probs.append(sum(log_w_k * w_k))  # 当前权重下的 log_prob

    # ---- 每组权重 → Score Matrix → 仿真评估 ----
    R = []  # K 个 reward
    for k in 1..K:
      S_k = Σ_i W[k][i] * E[i](features)     # 加权融合
      assignment_k = hungarian_matching(S_k)
      reward_k = simulate(Env, assignment_k, steps=H)
      R.append(reward_k)

    # ---- GRPO 更新 ----
    advantages = (R - mean(R)) / (std(R) + ε)

    loss = 0
    for k in 1..K:
      loss -= advantages[k] * log_probs[k]
    loss = loss / K

    # 同时更新: 门控网络 + Encoder + 所有专家
    θ_all = θ_g ∪ θ_enc ∪ {θ_e1, ..., θ_eN}
    θ_all = θ_all - lr * ∇loss

    # ---- 用最高 reward 的权重推进仿真 ----
    best_k = argmax(R)
    S_best = Σ_i W[best_k][i] * E[i](features)
    assignment = hungarian_matching(S_best)
    obs = Env.step(assignment)

    if episode_done: break
```

### 3.4 Reward 设计

```
r_step = -α × Δ(transport_delay_ratio)
       - β × Δ(machine_starvation_ratio)
       + γ × Δ(agv_loaded_utilization)

# Episode 级别奖励
r_episode = -completed_makespan / max_possible_makespan
          + job_completion_rate
```

### 3.5 训练场景矩阵

跨场景训练，增强泛化：

```
FJSP 求解器: [PSO, Best, DE, DRL]  × 4
MAPF 求解器: [A*, GPT]              × 2
问题实例:    [J10P5M6, J20P10M10]   × 2
─────────────────────────────────────
总计: 16 种场景组合
```

每个 episode 从中随机选一个场景，门控网络学习跨场景适配。

### 3.6 训练超参数建议

| 超参数 | 推荐值 | 说明 |
|--------|--------|------|
| K (采样数) | 4-8 | 太大训练慢，太小方差高 |
| τ (温度) | 0.5 → 1.0 | 训练前期高温增加探索，后期降温 |
| lr (学习率) | 1e-3 → 3e-4 | 专家比门控网络可以用更大的 lr |
| hidden_dim (专家) | 16 | 足够捕捉非线性交互 |
| N (专家数) | 6-7 | 覆盖单维度+耦合+随机 |
| H (rollout步数) | 10-50 | 短 rollout 更快，长 rollout 更准 |
| episode 数 | 500-2000 | 视收敛情况 |

---

## 四、与原始设计的对比

| 维度 | 固定规则 MoE | 可学习 MoE-GRPO (本方案) |
|------|------------|--------------------------|
| 专家本质 | 规则包装器（固定函数） | 小型神经网络（可学习） |
| 冷启动 | 依赖规则实现 | 初始化≈规则，等价冷启动 |
| 训练上限 | 门控网络组合现有规则 | 专家可以超越初始规则 |
| 可解释性 | 好（直接查看系数） | 好（linear层≈规则，nonlinear层≈偏离） |
| 参数量 | 门控网络 ~N*d | 门控网络 + N*5*16 ~很小 |
| 训练难度 | 低（只训门控） | 中（但专家初始化好，收敛快） |
| 发现新策略 | 不能 | 可以（非线性项） |

---

## 五、推理模式（训练完成后）

训练完成后，MoE-GRPO Assigner 的推理非常轻量：

```
obs → 特征提取 → [n_agv, n_task, 5]
            ↓
env_stats → Encoder → 门控网络 → w = [w_1,...,w_N]
            ↓
S = Σ w_i × Expert_i(features)  →  匈牙利匹配  →  分配方案
```

**无需 torch 的推理版本**：
1. 训练完成后，导出所有参数（门控矩阵 + N个专家的 linear/nonlinear 权重）
2. 用纯 numpy 实现：
   ```python
   def inference(features_flat, expert_weights, gating_W, gating_b, encoder_W, encoder_b):
       z = relu(env_stats @ encoder_W + encoder_b)
       w = softmax(z @ gating_W + gating_b)
       scores = sum(w[i] * (features_flat @ expert_weights[i]['linear_W']
                            + expert_weights[i]['linear_b']
                            + relu(features_flat @ expert_weights[i]['nl_W1']
                                  + expert_weights[i]['nl_b1'])
                              @ expert_weights[i]['nl_W2']
                            + expert_weights[i]['nl_b2'])
                    for i in range(N))
       return scores
   ```
3. 注册为 Assigner，和现有 Assigner 一样使用

---

## 六、实现计划

### 文件结构

```
experiment/moe_grpo/
├── feature_extractor.py   # 统一特征提取 (复用 CouplingHungarianAssigner 的逻辑)
├── expert.py              # Expert 残差网络 + 初始化函数
├── gating_network.py      # 门控网络 (Encoder + Linear + softmax)
├── moe_assigner.py        # MoE-GRPO Assigner 主逻辑 (训练+推理)
├── trainer.py             # GRPO 训练循环
├── init_experts.py        # 专家初始化配置 (规则→权重映射)
└── train.py               # 训练脚本入口
```

### 实现优先级

1. **P0**: `feature_extractor.py` — 提取5维统一特征（从 CouplingHungarianAssigner 重构）
2. **P1**: `expert.py` + `init_experts.py` — 残差网络 + 初始化
3. **P2**: `gating_network.py` — 门控网络
4. **P3**: `moe_assigner.py` — 融合逻辑（前向传播 + 匈牙利匹配）
5. **P4**: `trainer.py` — GRPO 训练循环
6. **P5**: `train.py` — 端到端训练脚本

### 关键设计决策总结

1. **专家是网络不是规则**：初始化来自规则，但训练中可偏离
2. **残差结构保证冷启动**：linear 层 = 规则，nonlinear 层 ≈ 0
3. **统一5维特征**：所有专家共享输入，公平比较
4. **全参数 GRPO 更新**：门控+专家+编码器同时优化
5. **训练代码与运行时代码分离**：训练需要 torch，推理可导出为 numpy
