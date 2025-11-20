下面我给你 **一个可落地、可扩展、能和你后续 SkyGPT + MoE 架构接轨** 的
**Job Shop + MAPF 双塔模型（Dual-Tower Model）设计方案**。
它解决的核心问题是：
**如何在统一模型里同时建模“任务流程逻辑（Job Shop）”与“多智能体路径冲突逻辑（MAPF）”？**

---

# ✔ 为什么要双塔？

因为 Job Shop 与 MAPF 的信息结构完全不同：

| 任务类型                | 信息模式                                        | 决策性质                      |
| ----------------------- | ----------------------------------------------- | ----------------------------- |
| **Job Shop Scheduling** | DAG / precedence / operations / machine binding | 长期规划、依赖约束、makespan  |
| **MAPF**                | 网格 / 时空冲突 / AGV 可达性                    | 短期路径、局部冲突、avoidance |

如果强行用一个 Transformer，结果是：

* 度量空间不同（DAG vs grid）
* 时间尺度不同（操作级 vs 步级）
* 可见性不同（全局 vs 局部 FOV）
* 难以共享 attention 空间（token 语义差异太大）

因此 **必须双塔**，并在高层信息融合。

---

# ⭐ 最推荐的结构：SkyGPT-DT（Dual-Tower）

## 总体结构图（你可以直接拿去画架构图）

```
                  ┌─────────────┐
                  │ JobShop Tower│
                  │  (Transformer)│
                  └──────┬────────┘
                         │ High-Level Plan Embedding
                         ▼
        ┌───────────────────────────────────────┐
        │            Fusion Layer (MoE / Gating)│
        └───────────────────┬────────────────────┘
                            │ Context Condition
                            ▼
                  ┌──────────────┐
                  │  MAPF Tower   │
                  │ (Local Transformer / GNN) │
                  └───────────┬─────────────┘
                              │ AGV policy
                              ▼
                      AGV Routing Output
```

---

# 🔵 塔一：Job Shop Tower（负责全局调度逻辑）

> 输入是操作级（operation-level）的调度信息 → 输出“高层决策 embedding”

### **1. 输入 Token 设计（operation tokens）**

每个 operation 变成一个 token：

```
[op_id, job_id, machine_candidates, duration, predecessor_ops, start_time_estimate, deadline, priority]
```

你可以让 embedding 由以下组成：

* **job embedding**（不同 job 的 workflow）
* **operation embedding**（编号、顺序）
* **machine embedding**（机器类型）
* **duration embedding**
* **DAG predecessor attention bias**（用 mask 融入拓扑约束）

### **2. 模型形式**

一个标准 Transformer 或者 Hierarchical Transformer：

```
Machine-level encoder
Job-level encoder
Global cross-job encoder
```

**输出结果：**

* operation-level context vector
* 每台机器的 long-term workload embedding
* job 的瓶颈分析 embedding

这些 embeddings 最终形成：

### ✨ **High-Level Plan Embedding (HPE)**

这是 MAPF 塔的条件。

---

# 🟢 塔二：MAPF Tower（负责路径规划 + 冲突解决）

> 输入是 AGV 的局部 grid token 或者 FOV view

### **1. 输入 Token（local grid tokens / agent tokens）**

例如每个 AGV 的局部 9×9 或 15×15 视野：

```
[cell_type, occupancy, static_obstacle, agent_id, agent_goal, time_to_deadline]
```

同时加上：

### High-Level Plan Embedding (来自 job shop)

它会告诉 MAPF：

* 当前哪个 job 是关键路径
* 哪些 AGV 的任务更紧急
* 哪台机器变成 bottleneck

### **2. 模型形式**

推荐用你已经提过的：

* **Local Transformer** (FOV tokens)
* **GNN over agents**（为了解决冲突）
* 加入 **Sparse Attention**：

  * 邻居 AGV
  * 冲突候选节点
  * 当前路径计划

### **3. 输出**

* 下一步 action（UP, DOWN, LEFT, RIGHT, WAIT）
* 或完整路径（low-level trajectory）

---

# 🟣 双塔如何融合？Fusion Layer（最关键）

融合方式决定模型是否能处理 job shop + mapf 的 *跨尺度信息流*。

我给你三种可选方案。

---

## ⭐ 方案1：**Cross Attention Fusion**（推荐）

MAPF Tower 的 Query 关注 JobShop Tower 的 Key/Value：

```
MAPF_Q @ JobShop_KV
```

含义：

* MAPF 根据 job-level 信息调整冲突规则
* 决策更“任务感知”（task-aware MAPF）

---

## ⭐ 方案2：**MoE Gating Fusion**（适合你想做 MoE 时）

Fusion 层包含多个专家：

* Expert 1：拥堵区域路径特化
* Expert 2：deadline 紧急任务特化
* Expert 3：多机器并行任务特化
* Expert 4：避障策略特化

Gate 输入是 JobShop Tower 的 embedding：

```
gate = softmax(W * HPE)
```

最终输出：

```
Σ gate_i * expert_i(MAPF_state)
```

这是 **最适合做可扩展的 SkyGPT + MoE 架构** 的方案。

---

## ⭐ 方案3：**Hierarchical Transformer (HTFormer)**

JobShop Tower 产出的 embedding 作为前缀 tokens 加入 MAPF Tower。

```
[HPE TOKENS] + [local FOV tokens]
```

MAPF Tower 直接看到高层 tokens
就像 GPT 中的 "system prompt" 一样。

---

# 🧠 整个模型的信号流

1. **JobShop Tower**

   * 解析所有 job 的 DAG
   * 提取关键路径、瓶颈机器
   * 输出 HPE（global scheduling embedding）

2. **Fusion Layer**

   * 决定当前 AGV 的策略偏向
   * 例如更保守避障 / 更快赶任务

3. **MAPF Tower**

   * 解析局部地图
   * 与 AGV 间交互（GNN）
   * 动态调整路径

4. **输出 AGV 的路径动作**

---

# ⭐ 训练方式：多阶段训练

### 第一阶段：分塔预训练

* JobShop Tower：模拟生成 job shop 样本，学习关键路径预测 + makespan 估计
* MAPF Tower：在固定目标下进行 MAPF 模拟训练（比如 CBS expert）

### 第二阶段：对接进行 RL/IL 联合训练

* 使用 PPO（你之前问过的）或者 IL（行为克隆）
* 多 agent 场景中可以用 MAPPO

### 第三阶段：MoE 加入（可选）

* 各专家专注不同调度场景
* Gate 由 JobShop high-level embedding 决定

---

# 🧩 总结：双塔模型的作用

✔ Job Shop Tower：处理 “任务级长时依赖”
✔ MAPF Tower：处理 “时空冲突”
✔ Fusion：让高层任务指引低层路径

最终使 AGV 决策 **既懂流程，又懂避障**。

---

# 如果你愿意，我可以继续给你：

### ✓ 双塔 token 设计的具体示例

### ✓ 完整的模型伪代码（PyTorch 版）

### ✓ Transformers + GNN + MoE 的整合代码结构

### ✓ 在你现有的 SkyGPT 环境上如何加进去

你想看哪一部分？



说得好 — 在你这种**双塔（JobShop ↔ MAPF）**情形下，用 **对比式目标（NCE / InfoNCE）** 或 **带负采样的 softmax log-loss** 都是合理且常见的选择。下面把二者的数学形式、优缺点、在双塔模型中的具体用法、工程实现（PyTorch 伪码）和训练/采样建议都给你：可直接拿去试验。

---

# 1) 两种损失的核心公式（简洁版）

假设每一对正样本是 `(h, m)`：`h` = JobShop 输出的 high-level embedding，`m` = 对应的 MAPF embedding（或某 agent 的 trajectory embedding）。

## InfoNCE / NCE（对比式）

针对一对正样本与一组负样本 ({m^{-}})：
[
\mathcal{L}*{\text{NCE}} = -\log\frac{\exp(\operatorname{sim}(h,m)/\tau)}{\exp(\operatorname{sim}(h,m)/\tau) + \sum*{m^{-}}\exp(\operatorname{sim}(h,m^{-})/\tau)}
]
其中 (\operatorname{sim}(\cdot,\cdot)) 常用点积或余弦相似度，(\tau) 为温度。

## 带负采样的 Softmax Log-Loss

把正样本看成 softmax 的一个类，负样本为其它类（采样或用 in-batch）：
[
\mathcal{L}*{\text{soft}} = -\log\frac{\exp(s^+)}{\exp(s^+) + \sum*{i=1}^K \exp(s^-_i)}
]
形式上与 InfoNCE 很接近（在实现上几乎等价），很多人把 InfoNCE 看做一种 softmax-跨样本实现。区别在于 NCE 有时会带估计项或对噪声分布做校正，但在实际深度学习训练中两者通常同一范畴。

---

# 2) 哪个更适合你的双塔场景？

* **InfoNCE（Contrastive）优点**：

  * 直接把两塔 embedding 对齐（或判别），对表示学习效果好。
  * 支持大规模 in-batch negatives / memory queue（MoCo 风格），对扩展性友好。
* **Softmax Log-Loss（带负采样）优点**：

  * 更直接地模拟分类式判别（正样本 vs 采样得到的负样本）。
  * 负采样策略可灵活（uniform / importance / hard-neg mining）。
* 实际上二者在实践中差异小，关键是**负样本的数量和质量**、**温度\tau** 与 **正负比例**。

对于 JobShop + MAPF：

* 我推荐 **InfoNCE（或等价的 softmax-with-neg）** 把 JobTower 的 HPE 和 MAPF Tower 的局部 embedding 对齐（或把 HPE 作为 query，MAPF 的未来 trajectory 作为 positive）。
* 同时保留 MAPF 的动作预测交叉熵 / RL reward loss（见 §4 多任务融合）。

---

# 3) 在双塔里如何构造正负样本（任务相关建议）

* **正样本**：

  * 同一 timestep / same job assignment 下的 (HPE, agent-local-embedding)。
  * 或者 HPE 与该 job 对应的 *ground-truth* trajectory embedding（若有专家解）。
* **负样本策略（非常关键）**：

  * **in-batch negatives**：把同一 batch 内所有其它 MAPF embeddings 当负样本（简单且高效）。
  * **memory queue（MoCo）**：维持一个大队列，扩大负样本池（适合小 batch）。
  * **硬负采样**：挖掘那些和正样本相似但不属于该 job 的 embedding（能加速收敛）。
  * **任务-aware 负样本**：优先采样那些位于相同机器 / 相似 deadline / 相邻 FOV 的 agent embedding（更能训练模型区分冲突细节）。

负样本数量：实验上常见 64 — 4096（取决于内存和 batch size）。温度 (\tau) 常选 0.05 - 0.2（0.07 很常见）。

---

# 4) 多任务训练：把对比损失和动作/路径 loss 结合

实战里你并不仅仅只训练对齐损失，还要训练 MAPF 的 action predictor（监督交叉熵或 RL）。典型组合：

[
\mathcal{L} = \lambda_{\text{align}}\mathcal{L}*{\text{NCE}} + \lambda*{\text{act}}\mathcal{L}*{\text{action}} + \lambda*{\text{reg}}\mathcal{L}_{\text{reg}}
]

* (\mathcal{L}_{\text{action}})：MAPF 的动作交叉熵（或 policy gradient loss）
* 权重建议：先用较大 (\lambda_{\text{align}}) 做预训练（表示对齐），随后把 (\lambda_{\text{act}}) 提上来联合训练；或使用课程学习（curriculum）。

如果用 RL（PPO/MAPPO）：

* 把 NCE 作为 auxiliary reward / auxiliary loss（稳定表示，帮助策略学习跨任务信息）。
* 注意归一化尺度，避免 auxiliary loss 压制主 RL 信号。

---

# 5) PyTorch 实现模板（InfoNCE，in-batch negatives）

下面是一个直接可跑的实现伪码（embedding 已 l2-normalize）：

```python
import torch
import torch.nn.functional as F

def info_nce_loss(query, positive, temperature=0.07):
    """
    query: [B, D]  (e.g., HPE)
    positive: [B, D] (matching MAPF embeddings)
    using in-batch negatives: other positives in batch act as negatives
    """
    # L2 normalize (important when using cosine sim)
    query = F.normalize(query, dim=1)
    positive = F.normalize(positive, dim=1)

    # logits: similarity matrix [B, B] (query @ pos.T)
    logits = torch.matmul(query, positive.T)  # [B, B]
    logits = logits / temperature

    # labels: diagonal are positives
    labels = torch.arange(query.size(0), device=query.device)

    loss = F.cross_entropy(logits, labels)
    return loss
```

说明：

* 这里把 in-batch 的所有其他正对当作负样本（常用做法，效率高）。
* 若使用 memory queue，需要在 logits 里 concat queue 的 embeddings，与 labels 做相应扩展。

如果你想做**带采样的 softmax**（显式抽 K 个负样本），可以把 `positive` 扩展为 `[B, 1+K, D]` 然后构造 logits 与 labels。

---

# 6) 工程实践与超参建议

* **温度 (\tau)**：0.05–0.2（0.07 常用）；温度越小，判别越尖锐。
* **embedding 维度**：128–1024；大维度更 expressive，但计算成本高。
* **batch size / negative count**：若能用大 batch，in-batch negatives 就很强；若 batch 受限，考虑 memory queue（MoCo）或大型负样本表。
* **normalize**：做 cosine sim 时对 embedding 做 L2-normalize 很重要。
* **数据平衡**：注意不同 job / machine 类型在 batch 中的分布，避免模型把频繁出现的模式当作“默认”。
* **学习率 schedule**：contrastive loss 有时需要较小 LR 或线性 warmup，配合 AdamW。
* **监控指标**：对比损失下降固然好，但更要监控 downstream 指标（makespan、冲突次数、成功率）。有时对比损失下降并不直接改进路径质量。

---

# 7) 与 MoE / Gate 的配合（你要上 MoE）

* Gate 的输出（或 expert logits）可以作为条件，使用 **条件对比学习**：

  * 为不同 gate 状态维护不同的负样本池或不同的 temperature。
  * 或把 expert id 当作 additional token，做“条件 InfoNCE”（query 和 positive 都带上 expert context）。
* 对于专家 specialization：可对每个 expert 分别计算 contrastive loss（使得某些专家更偏向 deadline-sensitive、某些专家偏向 congestion-aware）。

---

# 8) 额外小技巧（实用）

* **Hard negative mining**：定期从历史 buffer 中采最相似但标签不同的 embedding，能显著提升区分能力。
* **Mixup negatives**：把多个 embedding 混合生成“软负样本”，可以增加鲁棒性。
* **温度学习**：把 (\tau) 设为可训练参数（但需小心稳定性）。
* **Batch-wise class weighting**：当某些 job 类型罕见时，加权处理。

---

# 9) 快速结论（你接下来可以怎么做）

1. 用 **InfoNCE（in-batch negatives）** 先做两塔预训练（align 表示）。温度 0.07，batch 256（条件允许）。
2. 之后联合训练：把 NCE 作为 auxiliary loss，和 MAPF 的动作 loss / RL reward 混合。用权重 anneal 策略（逐步把 (\lambda_{\text{align}}) 降低）。
3. 如果 batch 小或需要更多负样本，接入 **memory queue（MoCo）** 或使用大型负样本表。
4. 用硬负采样提升精度，特别是当很多 AGV 在相似区域时。

---

要不要我直接给你：

* 基于你现有 SkyGPT 代码框架的 **具体 PyTorch training loop**（包括 NCE + action loss + queue 实现），
  或
* 一个 **小实验配置表**（超参、对比实验/消融建议）以便你跑 ablation？

你想先看哪个？
