# SkyGPT + MOE 架构草图

> 本文档给出一个面向 **Job–AGV 联合调度** 的 SkyGPT（大模型驱动的调度代理）与 MOE（Mixture-of-Experts）混合架构设计草图。目标是兼顾：高吞吐的决策速度（低规划计算时间）、低 makespan、易扩展用于离线/在线训练与可重复实验。

---

## 1. 总体高层架构（模块化）

```
[Environment Simulator / Data Lake]
           |
           v
    [Preprocessor / Tokenizer] ---> [Replay Buffer / Dataset]
           |                             |
           v                             v
    [State Encoder / Embedding]    [Offline Trainer / Data Generator]
           |                             |
           v                             v
    [MOE Gating Network] --------> [Experts Pool (N experts)]
           |                             |
           v                             v
       [Aggregator / Policy Head] --> [Action / Plan]
           |
           v
    [Execution + Planner (low-latency)]
           |
           v
    [Environment (simulate or real)]
```

说明：Execution 部分可内含快速启发式规划器（用于保障实时性），在 MOE 给出高层决策（如 job/machine/AGV assignment 或分区规划）后由本地 planner 细化路径与时间窗口。

---

## 2. 数据流与训练流（两条路线）

* **离线数据流**：环境生成器 → 记录 state-action-next_state 的 trajectory → 存入 Dataset/Replay Buffer → 用于 supervised/behavioral cloning 以及 MOE 专家训练。
* **在线/交互训练**：在仿真环境中部署 SkyGPT 做决策 → 收集回报 → 用 RL（PPO/DPO）或 offline-to-online 微调专家及 gating。

---

## 3. Token / 状态编码设计（核心）

目标是可将复杂的联合调度状态（job graph、机器状态、AGV 网格）编码为一维 token 序列，方便送入 transformer / gating。

### 建议的 Token 分段（顺序示例）

1. Global meta token: [NUM_JOBS, NUM_AGV, GRID_W, GRID_H, seed_id, timestamp]
2. Job tokens: for each job j:

   * [JOB_ID, release_time, deadline, weight, num_ops, criticality]
   * per-op tokens: [OP_ID, proc_time, candidate_machines_mask, predecessors]
3. Machine tokens: for each machine i: [MACHINE_ID, status, available_time, current_job_id]
4. AGV tokens: for each agv a: [AGV_ID, x, y, load_flag, eta_to_next_point, battery]
5. Queue tokens: (per station): [queue_len, head_job_id, avg_wait]
6. Rolling history tokens (optional): 最近 K 步决策 action tokens + outcome summary

每个字段使用定长子 token（数值归一化后量化为 bucket/token；或直接附数值 embedding）。

---

## 4. MOE 设计细节

### Expert 划分（建议初始 6–12 个专家）

* Expert-A: Job-priority（选择下一个要调度的 job）
* Expert-B: Machine-selection（为指定 op 选择机台）
* Expert-C: AGV-assignment（分配哪台 AGV 承担运输）
* Expert-D: Path-planning / Routing（生成 AGV 路径特征或短路径方案）
* Expert-E: Bottleneck-estimator（预测当前资源瓶颈、makespan 影响）
* Expert-F: Short-horizon global planner（对接本地 planner，给出 5-10 步计划）
* Expert-G..N: 任务/工况特化（高速/拥堵/故障场景专家）

> 专家既可以是小型 transformer，也可以是 MLP + 局部结构（取决于输入）。专家参数量可以不均衡——少量大专家 + 多个小专家。

### Gating 网络

* 输入：State embedding（来自 state encoder） + optional context tokens（如 time budget）
* 输出：Top-k 专家选择（k=1..4）与权重（softmax）
* 要点：gating 需要轻量，计算延迟低；可以采用两阶段 gating：

  * 轻量候选 gating（快速）→ top-k
  * 精细权重重计算（并行在 top-k 上）

### Aggregator / Policy Head

* 将被选专家的输出按权重聚合（加权和或 concat + 小型 transformer）→ Actor head 输出 action distributions / plan skeleton。
* Critic head（value estimator）并行计算用于 RL fine-tune。

---

## 5. 推理/执行时延与实时性考虑

* **分层决策**：让 MOE 输出高层（assignment / scheduling decision），把 AGV 路径、slot-level 时间窗交给本地快速 planner（A*/HPA* 或启发式）。
* **时间预算**：为每次决策设 time budget；若 MOE 未在预算内返回，fallback 到启发式策略。
* **专家缓存**：对常见状态用 LRU 缓存 expert 输出，减少重复计算。
* **模型分片**：gating 在 CPU，top-k 小专家在单个 GPU 并行推理，保证延迟。

---

## 6. 训练方案（分阶段）

1. **专家预训练（Supervised）**

   * 用 heuristic / optimal solver 生成 demonstration，训练不同专家拟合特定子任务（e.g., machine-selection）。
2. **Gating 学习（Supervised / Distillation）**

   * 用 demonstration 标注哪个专家效果最好（或用 ensemble 输出），训练 gating 去模仿最优专家分配。
3. **联合微调（End-to-end）**

   * 固定专家或微调专家 + 训练 aggregator/gating，小步长联合优化（PPO / DPO / offline RL）。
4. **在线微调（可选）**

   * 在仿真中部署、收集回报，做 RL 微调。

---

## 7. 损失与目标函数设计

* **监督损失**：cross-entropy / MSE 对 action label
* **RL 损失**：PPO clip + value loss
* **Aux losses**：makespan 预测误差（回归）、延迟惩罚、资源平衡正则
* **计算预算 penalty**：鼓励低推理延迟（可在 reward 中加入 time_penalty）

---

## 8. 可观测性 / 可解释性（便于 debug）

* 记录 gating 的 top-k 选择与权重（用于分析专家职责）
* 对每个 expert 导出 attention / feature importance（若 transformer）
* 将 expert 输出映射回高层决策（可视化 Gantt）

---

## 9. 数据与可复现性（强制要求）

* 所有实验均带 config + seed + env version。
* 统一 trajectory schema（state, action, reward, time_cost）→ jsonl。
* 提供 converter：trajectory → token_sequence（用于模型训练）。

---

## 10. 原型与迭代建议（短期路线）

**Prototype-1（2–4 周）**

* 实现 state tokenizer + small state encoder (1–2 layer transformer 或 MLP)
* 实现 3 个轻量 experts（job-select, machine-select, agv-assign）各为小 MLP
* 简单 gating（MLP 输出 top-1）与 aggregator
* 在仿真环境跑 end-to-end evaluation，重点看 latency 与 makespan

**Prototype-2（4–8 周）**

* 扩展专家池到 6–10，改进 gating 为 top-k，expert 用小 transformer
* 加入 supervised pretraining + gated inference cache
* 生成多情景 dataset（拥堵、故障、高负载）并开始 offline RL 微调

---

## 11. 工程与部署考虑

* 模型存储：按 expert 单元保存（可单独升级/替换）
* 推理服务：REST/gRPC + 本地 planner 微服务
* 监控：metrics（makespan, inference_latency, topk_distribution, expert_utilization）
* 回滚与 A/B：可热切换 gating 或切换 expert 版本做 A/B 测试

---

## 12. 风险与缓解

* **风险**：MOE gating 出错导致选择不当 → **缓解**：fallback 启发式策略 + gating uncertainty 检测
* **风险**：数据分布偏移（仿真→真实） → **缓解**：domain randomization +在线微调
* **风险**：推理延迟过高 → **缓解**：expert pruning + caching + early-exit

---

## 13. 结语 / 下一步

如果你同意，我可以进一步：

* 把上面的 token schema 写成**精确格式**（字段名、量化桶、embedding 长度），便于立刻实现 tokenizer；
* 给出 prototype-1 的**最小可运行代码框架**（包含 state->token->gating->expert->action pipeline 的伪代码或 Python 实现）。


