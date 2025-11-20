好 —— 我把 **MAPF Tower（低层塔）** 当成一个面向**多智能体时空路径规划与冲突解决**的模块化、可组合的编码与决策器。目标是：在 JobTower 给出**高层任务指令 HPE** 的条件下，输出每个 AGV 在每个时刻的 **安全、高效、任务感知** 的动作或轨迹。

下面给出一个**可落地、分层、易扩展**的 MAPF Tower 设计：从输入表示、核心模块（GNN / Local Transformer / Reservation Table）、融合方式、输出与训练方法、到工程实现细节与超参建议——足够你直接在 SkyGPT 中实现并做 ablation。

# 一句话概述

**MAPF Tower = Local Grid / Agent Encoder + Agent Interaction Module (GNN / Attention) + Planner/Policy Head (+ optional trajectory decoder)**，并以 JobTower 的 HPE 作为条件嵌入（conditioning），输出每个 agent 的 action logits 或短期轨迹。

---

# 1. 要解决的核心问题（MAPF 特性）

* 时空冲突（同格冲突、交换冲突、占用冲突）
* 多智能体交互（需要通信或隐式协调）
* 时序连贯性（避免振荡 / 死锁）
* 局部与全局平衡（局部避障 vs 全局任务推进）
* 可扩展性（大量 agent 时仍要保持稳定）

---

# 2. 输入设计（tokens / features）

两个层次的输入：**环境格子级（grid-level）** 和 **agent-level**。

## 2.1 Grid / Cell Token（局部视野）

对每个 agent，定义一个固定半径的 FOV（例如 9×9 / 15×15）：
每个格子的 feature：

* cell_type（free / static obstacle / machine / charging station）→ one-hot embedding
* occupancy（是否有 agent, 若有则 agent_id embedding 或 agent type）
* time_reserved_until（若使用 reservation table，写到格子的时间可用窗口）
* distance_to_goal_estimate（heuristic，例如 manhattan）
* dynamic_cost (如 traffic level)

将这些平铺为序列 token 送入 Local Transformer。

## 2.2 Agent Token（每个 AGV）

每个 agent 的 token 包含：

* agent_id embedding
* current position (x,y) / heading
* goal position / target machine
* remaining_task_time / steps_to_deadline
* velocity / planned path prefix
* local battery / capacity（若考虑）
* HPE condition embedding（来自 JobTower，用作 conditioner）

Agent token 也作为 GNN 节点特征。

## 2.3 Global / Shared Context

* Global time step (or phase)
* Machine states（若需要）
* Global HPE (CLS token or per-job embeddings)
  这些可以作为额外 tokens 或注入到 attention keys/values。

---

# 3. 核心模块设计（模块化，便于 ablation）

## 模块A — Local Per-Agent Encoder（Local Transformer）

对每个 agent 的 FOV 使用一个小型 Transformer 编码器（共享权重）：

* 输入：flattened FOV tokens + local agent token + HPE (as prefix)
* 输出：agent-local context embedding (e_i^{loc})

用途：

* 捕获 local geometry、邻居短期动态、障碍物分布

参数建议：2–4 层，dim 128–256，heads 4。

## 模块B — Agent Interaction Module（GNN / Sparse Attention）

目的：在 agent 间建立交互；避免 O(N^2) 全连接成本时使用稀疏邻接。

两种实现备选（都推荐试）：

### B1: GNN (Graph Neural Network)

* 节点：每个 agent（特征为 (e_i^{loc})）
* 边：基于物理距离（k-NN within radius）、冲突概率、或预估交互需求动态建立
* 迭代消息传递 2–4 步（MPNN / GAT）
* 输出：agent-interactive embedding (e_i^{int})

优点：清晰的交互边定义，解释性好。

### B2: Sparse Multi-Agent Transformer

* Query 为 agent token，Key/Value 为邻域 agents + critical cells
* 使用稀疏 attention（只 attend 最近 K 个 agent / collision candidates）
* 输出同样 (e_i^{int})

选择原则：当 agent 数量较大且交互稀疏时 GNN 更高效；当需要复杂上下文（如 agent+cell 混合 attention）时用 Transformer。

## 模块C — Reservation / Reservation-aware Decoder

* 维护或预测一个短期 Reservation Table（格子被预定的时间窗口）
* Decoder 检查候选动作导致的 reservation 冲突（同格或交叉）
* 作为约束过滤或额外 penalty 的产生器

实现方式：

* Explicit Table：在 environment 模拟中维护真实 reservation（好用做仿真/监督）
* Predictive Table：模块输出格子被占用概率分布（soft reservation）

## 模块D — Policy / Planner Heads

可输出两类形式：

1. **动作级输出（action logits）**：UP/DOWN/LEFT/RIGHT/WAIT（用于 step-by-step 控制）

   * head: MLP on (concat(e_i^{loc}, e_i^{int}, HPE))
   * 对每 agent 输出 logits + value (if RL)
2. **短期 trajectory decoder**：预测接下来的 k 步最优路径（用于 MPC 风格）

   * decoder: autoregressive or sequence decoder conditioned on embeddings
   * 可结合 reservation table 做 feasibility check

同时输出 value head（PPO / MAPPO）和/or safety critic（预测冲突概率）。

---

# 4. 与 JobTower 的条件融合（conditioning）

几种实用方式（都试试，选最合适）：

* **Prefix tokens**：把 HPE token 串在 Local Transformer 输入前（像 system prompt）
* **Cross-attention**：在 Local Transformer 或 Interaction 模块加入 cross-attn 到 JobTower 的 op-level embeddings
* **FiLM / Conditional LayerNorm**：用 HPE 生成 scale/shift 参数去调节 layers（轻量且强）
* **Gate（MoE）**：用 HPE 决定哪组策略专家生效（你若打算上 MoE，这个最好）

建议首选：Cross-attention 或 FiLM，因为它们既 expressive 又容易训练。

---

# 5. 损失与训练方案（supervised + RL + auxiliary）

## 5.1 主训练范式（三选一或混合）

* **Imitation Learning（行为克隆）**：如果有专家解（CBS / optimal solver），用交叉熵训练动作 logits
* **Reinforcement Learning（PPO / MAPPO / MAPGNN）**：环境回报为 makespan、conflict penalty、throughput
* **Hybrid（IL pretrain + RL finetune）**：先用专家数据训练表征，再用 RL 提高适应性（推荐）

## 5.2 Auxiliary losses（非常重要）

* **Collision prediction loss**：预测未来 k 步是否发生冲突（binary CE）
* **Reservation consistency loss**：预测 reservation table 与真实一致性
* **Contrastive loss / NCE（与 JobTower 对齐）**：如前面讨论，把 agent trajectory embedding 与 JobTower HPE 对齐
* **Smoothness / action entropy regularizer**：鼓励平滑轨迹，避免振荡

整体目标函数示例：
[
\mathcal{L} = \lambda_{\text{act}}\mathcal{L}*{\text{action}} + \lambda*{\text{rl}}\mathcal{L}*{\text{RL}} + \lambda*{\text{col}}\mathcal{L}*{\text{collision}} + \lambda*{\text{align}}\mathcal{L}_{\text{NCE}}
]

## 5.3 奖励设计（若用 RL）

* 基本项：任务完成 +1 for finished job / step reward -α * time_step
* 惩罚项：冲突 -β (大), deadlock 重置 -γ
* shaped reward：按距离到目标的减少给予微小正奖励（防止稀疏）

注意：重罚冲突能加速安全性，但过高会导致保守策略（等待过久）。需要调参。

---

# 6. Deadlock / Oscillation 处理策略（实战）

* **Wait-for-Path token**：允许 agent 请求“路径通行权”（reservation）
* **Priority mechanism**：动态优先级（可由 JobTower 的 HPE 决定），低优先级等待
* **Local Deadlock Detector + Escape Policy**：detect simple cycles and trigger escape maneuvers
* **Randomized backoff / jitter**：减少同时决策冲突的概率

---

# 7. 可扩展性和工程实现建议

* **权重共享**：Local encoder 在所有 agents 间共享（scale better）
* **Sparse neighbor selection**：只交互 K 最近 agents or collision candidates
* **Batched env sim**：并行 rollout for RL
* **Mixed-precision & actor-critic parallelism**：提高训练吞吐
* **Replay / Experience buffer**：保存多样轨迹，便于 off-policy training or hard-negative mining

---

# 8. 简单 PyTorch 风格伪码（核心 forward）

```python
class MAPFTower(nn.Module):
    def __init__(self, ...):
        self.local_encoder = LocalTransformer(...)
        self.interaction = GNN_or_SparseTransformer(...)
        self.policy_head = MLP(...)
        self.value_head = MLP(...)
        # optional reservation predictor
        self.res_pred = MLP(...)

    def forward(self, fov_batch, agent_feats, HPE):
        # fov_batch: [B, N_agents, FOV_size, feat_dim]
        # agent_feats: [B, N_agents, feat_dim]
        # HPE: [B, hpe_dim] or per-agent HPE

        # 1) encode per-agent local context (shared weights)
        e_loc = self.local_encoder(fov_batch, agent_feats, HPE)  # [B, N, D]

        # 2) interaction among agents
        e_int = self.interaction(e_loc, positions=agent_feats['pos'])  # [B, N, D]

        # 3) combine and decode policy
        e = torch.cat([e_loc, e_int, HPE.unsqueeze(1).repeat(1,N,1)], dim=-1)
        logits = self.policy_head(e)  # [B, N, action_dim]
        values = self.value_head(e).squeeze(-1)  # [B, N]

        return logits, values
```

---

# 9. 可选高级功能（未来扩展）

* **MPC-style short-horizon planning**：每 step predict k-step plan, execute first action, replan
* **Cost-to-go critic**：为每 agent 学习到终止时间的估计（帮助优先级）
* **Communication channel**：learned message passing with bandwidth constraints
* **World-model predictive module**：model-based rollout to evaluate candidate joint actions cheaply
* **Safety certifier**：用小模块快速验证 action 是否导致 guaranteed collision

---

# 10. 超参数与推荐起点

* FOV：9×9 或 15×15（视地图密度）
* local encoder dim：128–256
* interaction layers：2–4
* GNN message passes：2
* action space：5（UDLR + WAIT）
* RL batch size (steps per agent)：2048 steps total across actors
* learning rate：3e-4 (AdamW)
* entropy coef（RL）：0.01–0.02
* collision penalty β：-10 ~ -100（根据 reward scale）
* NCE temp τ：0.07（若做对齐）

---

# 11. 训练与调试流程（建议）

1. **环境 sanity check**：用 oracle / heuristic 验证环境和 reward 是否合理
2. **IL 预训练**：如果有 CBS/expert 数据，用行为克隆训练 policy head
3. **引入 interaction module**：先短期训练到稳定，再增加 GNN iterations
4. **RL finetune**：PPO / MAPPO，监控 conflict rate、makespan
5. **加入 HPE conditioning**：对比有/无 HPE 的表现差异
6. **加 auxiliary losses**：collision pred、reservation pred、contrastive alignment
7. **做 ablation**：GNN vs SparseTransformer、reservation vs none、MPC vs reactive

---

# 12. 与 JobTower 的协同实例（落地示例）

* JobTower 输出 HPE，包含：job priority vector, bottleneck machine ids, deadline urgency per job
* MAPFTower 使用 HPE 做 FiLM 调整：若某 agent 关联 job urgency 高，则 bias policy toward advancing (lower WAIT penalty)
* 在 reservation gating 上：JobTower 给出优先级，reservation 模块对高优先级 agent 的冲突采取“抢占”策略（但带 preemption cost）

---

如果你愿意，我可以接着：

* 把上面设计转成**一个可运行的 Pytorch 模型文件**（包含 LocalTransformer、GNN、policy head、训练 loop stub），或者
* 给出**一个具体的训练/实验配置（YAML）**，包括环境参数、IL 数据生成脚本、RL 超参与评估指标。

你想先要哪一个？
