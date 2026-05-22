# 天工系统 Online Adaptation 方案探索与思考

## 1. 核心问题：天工系统需要 Online Adaptation 吗？

### 1.1 结论：需要，但不是所有层都需要

天工系统是一个三层解耦架构（FJSP 调度 → Assigner 分配 → MAPF 路径），每层对"是否需要在线适应"的需求不同：

| 层级 | 在线适应需求 | 理由 |
|------|-------------|------|
| **Assigner（分配层）** | **高** | 决策频率最高（每个 transfer task 一次），环境状态瞬息万变，是最核心的耦合瓶颈 |
| **JobSolver（调度层）** | **中** | 通过 TransferTimeEstimator 已有 Level-2 历史反馈机制，但可以做得更好 |
| **RouteSolver（路径层）** | **低** | MAPF 本身是即时优化问题，每步重新求解已天然适应，不需要额外的学习机制 |

**核心论点**：Online Adaptation 的重心应该放在 Assigner 层，因为它是唯一能同时感知上下两层信息的决策枢纽。

### 1.2 为什么现有离线训练不够？

当前 MoE-GRPO 框架是 **离线训练 + 固定部署** 的模式：

```
[仿真环境训练] → [导出 NumPy 权重] → [部署到 Assigner] → [固定运行]
```

这种模式有以下问题：

1. **分布漂移（Distribution Shift）**：训练时的 AGV 数量、工厂布局、工件分布与实际运行时不完全一致
2. **场景切换**：换产品批次、加机器、改布局——离线模型无法快速适应
3. **非平稳性**：工厂运行本身是非平稳的（高峰/低谷、故障/恢复），固定策略次优
4. **探索不足**：离线训练的 episode 数量有限，无法覆盖所有状态空间

但也要**诚实面对一个反论点**：

> 如果系统已经在仿真中训练了足够多的场景，且 Assigner 的策略空间已被 MoE 的多个 expert 充分覆盖，那么 Online Adaptation 的边际收益可能不大。尤其是当天工系统作为学术贡献时，**离线训练 + 多 expert 覆盖**可能已经足够构成有力的实验结果。

**我的判断**：Online Adaptation 的价值更多体现在 **鲁棒性**（面对未见场景不崩溃）而非 **性能上限**（在已知场景上更好）。对于论文来说，它是一个加分项而非核心贡献。

---

## 2. 适合天工系统的 Online Adaptation 方案

### 2.1 方案总览

我按照 **实现难度 × 收益 × 论文价值** 排序：

| 方案 | 难度 | 预期收益 | 论文价值 | 推荐度 |
|------|------|---------|---------|--------|
| A. Online Expert Weight Adaptation | ⭐ | 中 | 中 | ⭐⭐⭐⭐⭐ |
| B. TransferTimeEstimator 增强 | ⭐ | 中 | 低 | ⭐⭐⭐⭐ |
| C. Multi-Armed Bandit 策略选择 | ⭐⭐ | 中 | 中 | ⭐⭐⭐ |
| D. Online GRPO Fine-tuning | ⭐⭐⭐⭐ | 高 | 高 | ⭐⭐⭐ |
| E. Contextual Bandit for Weight Tuning | ⭐⭐ | 中高 | 中高 | ⭐⭐⭐ |

---

### 2.2 方案 A：Online Expert Weight Adaptation（最推荐）

**核心思想**：不改 expert 本身，只在线调整 gating network 的输出权重。

```
[环境状态 s_t] → [Gating Network] → [expert weights w_t] → [融合打分] → [执行]
                                        ↑
                                   [reward 反馈]
                                   [在线更新 gating]
```

**为什么这个方案最好**：

1. **最小改动**：MoE-GRPO 框架已经完整实现了 gating + expert 架构，只需加一个在线更新循环
2. **安全**：Expert 参数不动，线性组合空间有界，不会出现灾难性遗忘
3. **快速**：Gating network 参数量极小（5D input → 6 expert weights），在线更新代价几乎为零
4. **可解释**：可以追踪哪个 expert 在什么条件下权重升高/降低

**具体实现思路**：

```python
# 在 MoEAssigner 中增加在线适应逻辑
class OnlineMoEAssigner(MoEAssigner):
    def __init__(self, ...):
        super().__init__(...)
        self.reward_buffer = []  # 存储最近的 (state, weights, reward) 三元组
        self.adaptation_lr = 0.01

    def adapt(self, prev_state, prev_weights, reward):
        """每次 episode 结束后调用"""
        self.reward_buffer.append((prev_state, prev_weights, reward))

        if len(self.reward_buffer) >= BUFFER_SIZE:
            # 用最近的经验做几步梯度更新
            # 目标：最大化 gating network 输出的权重配置的期望 reward
            for state, weights, r in self.reward_buffer[-BATCH:]:
                # policy gradient on gating network
                loss = -log_prob(gating(state), weights) * (r - baseline)
                gating.update(loss)
```

**风险控制**：

- 设置权重变化率上限（如每次更新不超过 ±10%），防止策略跳变
- 保留 fallback：当 reward 连续下降时回退到离线训练权重
- 使用滑动窗口 baseline，避免 reward 绝对值的不稳定性

---

### 2.3 方案 B：TransferTimeEstimator Level-3 增强（性价比最高）

当前 TransferTimeEstimator 实现了 Level-1（BFS 最短路）和 Level-2（历史反馈校正），Level-3（拥堵溢价）是预留但未实现的。

**Level-3 拥堵溢价的设计思路**：

```python
class TransferTimeEstimator:
    def estimate(self, start, end, current_time):
        # Level 1: BFS 最短路
        base_distance = self.bfs_shortest(start, end)

        # Level 2: 历史反馈校正
        correction = self.history_correction(start, end)

        # Level 3: 实时拥堵溢价
        congestion_along_path = self.compute_path_congestion(start, end)
        congestion_premium = congestion_along_path * self.congestion_coefficient

        return base_distance * correction + congestion_premium
```

**为什么这是最务实的改进**：

1. 已经有了 BFS 和历史反馈的基础，只差拥堵溢价
2. 直接改善 JobSolver 的机器选择质量
3. 不需要训练任何模型，纯启发式
4. 对耦合损耗中的"拥堵聚集"问题直接有效

---

### 2.4 方案 C：Multi-Armed Bandit 策略选择

**核心思想**：把 11 个 Assigner 策略当作 Bandit 的 arm，用 Thompson Sampling 或 UCB 在线选择最优策略。

```
[Episode t] → 选择策略 i_t → 执行 → 获得 reward r_t → 更新策略 i_t 的后验
```

**优势**：

- 不需要训练任何模型
- 天然支持非平稳环境（Thompson Sampling 的后验会自然衰退）
- 论文中可以作为 baseline 对比

**劣势**：

- 策略间切换可能导致系统行为不稳定
- 探索阶段的 reward 损失是实打实的
- 论文贡献有限（Bandit 选择策略太简单，不够 novel）

**适合的场景**：如果论文实验需要，可以作为"在线适应 baseline"与 MoE-GRPO 对比。

---

### 2.5 方案 D：Online GRPO Fine-tuning（最激进）

**核心思想**：在部署环境中继续运行 GRPO 训练循环，持续更新 expert 和 gating。

```
[运行中] → 每 K 个 episode 采样 N 组权重 → 评估 → 更新 gating + expert → 继续
```

**这是最强但也最危险的方案**：

**风险**：
- Expert 参数在线更新 → 可能偏离初始规则基线 → 策略不可解释
- 训练不稳定 → GRPO 需要足够多的 episode 才能收敛 → 在线环境 episode 可能不够
- 工程复杂 → 需要在生产环境跑 PyTorch → 部署困难
- 灾难性遗忘 → 新数据覆盖旧经验

**我的建议**：除非论文需要强调"持续学习"能力，否则不建议投入太多。如果要做，建议只更新 gating network（退化为方案 A）。

---

### 2.6 方案 E：Contextual Bandit for Weight Tuning

**核心思想**：把 Assigner 的 5 维权重（distance, congestion, starvation, urgency, wait）作为 action space，用 Contextual Bandit 在线学习最优权重组合。

```
[环境状态 s_t] → [Contextual Bandit] → [权重 w_t ∈ R^5] → [Hungarian 匹配] → [reward]
                    ↑_____________________________________________|
```

与方案 A 的区别：
- 方案 A：固定 expert，学 gating weights（6 维）
- 方案 E：直接学匈牙利算法的 cost function 权重（5 维）

**优势**：
- 不依赖 MoE 架构，可以用于 CouplingHungarianAssigner
- Action space 是连续且有意义的
- 可以用 LinUCB 或 Neural Bandit 实现

**劣势**：
- 与 MoE-GRPO 的定位重叠
- 论文中与方案 A 难以区分贡献

---

## 3. 综合推荐路线

### 3.1 如果论文时间紧张（推荐路线 A）

**只做方案 A（Online Expert Weight Adaptation）+ 方案 B（Level-3 拥堵溢价）**

- 方案 A 作为 MoE-GRPO 的自然延伸，工作量小（1-2 天），可以增加一个消融实验
- 方案 B 是工程完善，不涉及论文核心但改善系统整体性能
- 两者独立，可以并行

### 3.2 如果有余力做完整对比实验（推荐路线 B）

**做方案 A + C + E 作为消融对比**：

实验设计：
```
Experiment: Online Adaptation Ablation
- Baseline: MoE-GRPO (offline trained, fixed deployment)
- +MAB Strategy Selection (方案 C)
- +Online Gating Adaptation (方案 A)
- +Contextual Bandit Weights (方案 E)
- +Online GRPO Fine-tuning (方案 D, 如果时间允许)

Metrics:
- Same-scenario performance (已知场景)
- Cross-scenario transfer (未见场景)
- Adaptation speed (多少 episode 后收敛)
- Stability (策略方差)
```

### 3.3 我的真实建议

**作为论文贡献**，天工系统的核心创新点已经很清晰了：

1. Transport-Aware FJSP（解决距离盲区）
2. Coupling-Aware Assignment（多维融合匈牙利）
3. MoE-GRPO（规则初始化的混合专家学习）

Online Adaptation 是第四层的锦上添花。如果前三层的结果已经足够强（在 baseline 对比中显著优于现有方法），那 Online Adaptation 不是必须的。

**如果要做**，方案 A（Online Gating Adaptation）是最佳性价比——最小改动、最大故事力、最安全。它可以被包装为：

> "MoE-GRPO 不仅能在离线训练中学习最优策略，其 gating network 还能在线适应新的工厂条件，展现了持续学习能力。"

这句话在 Discussion 或 Future Work 中提及也有价值，不一定要做完整实验。

---

## 4. 关于"是否需要 Online Adaptation"的深层思考

### 4.1 从学术角度

FJSP-MAPF 集成优化的核心难题是 **耦合损耗**，而不是 **在线适应**。天工系统通过 Transport-Aware + Coupling-Aware + MoE-GRPO 三板斧已经系统性地解决了耦合损耗问题。

Online Adaptation 在这个领域的学术新颖性有限（RL 在线适应已经有很多工作），不如把精力放在：
- 更扎实的实验对比（更多 FJSP/MAPF 组合）
- 更深入的分析（耦合损耗的可视化、归因）
- 更广的泛化性测试（不同规模、不同布局）

### 4.2 从工程角度

如果天工系统未来要真正部署到工厂，Online Adaptation 就是刚需。工厂环境永远是动态的——机器故障、工件更换、AGV 增减、布局调整。一个不能在线适应的系统在真实场景中会很快失效。

但论文阶段 ≠ 工程阶段。当前优先级应该是把离线方案做到极致。

### 4.3 最终结论

> **天工系统需要 Online Adaptation，但不是现在。** 当前阶段应该把离线 MoE-GRPO 做好、实验跑完、论文写出来。Online Adaptation（方案 A）作为 Future Work 或额外的消融实验即可。如果审稿人问起泛化性，方案 A 是最好的回应。

---

## 5. 实现参考：方案 A 的伪代码

```python
class OnlineAdaptiveMoEAssigner:
    """在 MoEAssigner 基础上增加在线适应能力"""

    def __init__(self, gating_network, experts, config):
        self.gating = gating_network      # 从离线训练加载
        self.experts = experts             # 冻结，不在线更新
        self.adaptation_config = config

        # 在线适应状态
        self.experience_buffer = []
        self.running_baseline = 0.0
        self.adaptation_step = 0

    def assign(self, agvs, tasks, env_state):
        """正常分配逻辑 + 记录决策"""
        expert_weights = self.gating(env_state)  # [N_experts]

        # 安全性：限制权重变化范围
        expert_weights = self.clamp_weights(expert_weights)

        scores = self.fuse_and_match(agvs, tasks, expert_weights)
        return scores, expert_weights  # 返回权重用于后续适应

    def adapt(self, env_state, expert_weights, episode_reward):
        """Episode 结束后调用，在线更新 gating network"""
        # 计算优势（减去 baseline）
        advantage = episode_reward - self.running_baseline
        self.running_baseline = 0.95 * self.running_baseline + 0.05 * episode_reward

        # 存储经验
        self.experience_buffer.append({
            'state': env_state,
            'weights': expert_weights,
            'advantage': advantage
        })

        # 每 BUFFER_SIZE 步更新一次
        if len(self.experience_buffer) >= self.adaptation_config.buffer_size:
            self._update_gating()

    def _update_gating(self):
        """Policy gradient 更新 gating network"""
        batch = self.experience_buffer[-self.adaptation_config.batch_size:]

        for exp in batch:
            state = exp['state']
            old_weights = exp['weights']
            advantage = exp['advantage']

            # 当前 gating 输出
            new_weights = self.gating(state)

            # KL 散度约束，防止策略跳变
            kl = compute_kl_divergence(old_weights, new_weights)
            if kl > MAX_KL:
                continue  # 跳过变化过大的更新

            # 梯度更新
            loss = -torch.log(new_weights + 1e-8).dot(old_weights) * advantage
            loss += KL_COEFFICIENT * kl  # 正则化
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.gating.parameters(), MAX_GRAD_NORM)
            self.gating_optimizer.step()

        self.adaptation_step += 1
```

---

## 6. 总结

| 维度 | 建议 |
|------|------|
| **是否需要 Online Adaptation** | 需要但非当前优先级，离线 MoE-GRPO 做好是核心 |
| **最佳方案** | 方案 A：Online Gating Adaptation（只更新 gating，冻结 expert） |
| **论文中的定位** | 消融实验 / Future Work / Discussion 段落 |
| **工程实现量** | 1-2 天（方案 A），5-7 天（含方案 C/E 对比实验） |
| **最大风险** | 在线更新不稳定 → 需要严格的安全性约束（权重限制 + KL 约束 + fallback） |
| **替代方案** | 不做 Online Adaptation，把精力放在更扎实的离线实验上 |
