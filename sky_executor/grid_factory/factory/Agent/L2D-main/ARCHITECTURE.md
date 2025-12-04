# L2D 架构与核心概念详解

## 项目整体架构

```
L2D-main/
├── 核心算法
│   ├── PPO_jssp_multiInstances.py    # PPO 训练主程序
│   ├── JSSP_Env.py                    # Job Shop Scheduling 环境
│   └── models/
│       ├── actor_critic.py            # Actor-Critic 网络
│       ├── graphcnn_congForSJSSP.py   # GNN 特征提取器
│       └── mlp.py                     # MLP 子网络
│
├── 推理与测试
│   ├── test_learned.py                # 在生成的实例上推理
│   ├── test_learned_on_benchmark.py   # 在基准数据上推理
│   └── validation.py                  # 验证模型性能
│
├── 辅助工具
│   ├── agent_utils.py                 # Agent 工具函数
│   ├── mb_agg.py                      # 图聚合函数
│   ├── Params.py                      # 配置文件
│   ├── uniform_instance_gen.py        # 实例生成
│   ├── updateAdjMat.py               # 邻接矩阵更新
│   ├── updateEntTimeLB.py            # 时间下界更新
│   └── permissibleLS.py              # 本地搜索
│
├── 数据
│   ├── DataGen/                       # 训练数据生成脚本
│   ├── BenchDataNmpy/                 # 基准数据集
│   └── SavedNetwork/                  # 预训练模型
│
└── 文档
    ├── README.md
    ├── RUNNING_GUIDE.md               # 运行指南
    └── USAGE_EXAMPLES.md              # 使用示例
```

---

## 核心模块详解

### 1. JSSP 环境 (JSSP_Env.py)

#### 环境定义
- **状态空间**：包含所有任务的特征信息（时长、机器、完成时间等）
- **动作空间**：选择一个可执行的任务进行调度
- **奖励**：负的 makespan 增量（鼓励最小化总时间）
- **终止条件**：所有任务都已完成

#### 关键方法

```python
class SJSSP(gym.Env):
    def __init__(self, n_j, n_m):
        """初始化环境
        Args:
            n_j: job 数量
            n_m: 机器数量
        """
        self.number_of_tasks = n_j * n_m  # 总任务数 = job数 × 机器数
        
    def reset(self, data):
        """重置环境
        Args:
            data: (job_duration_matrix, job_machine_matrix)
        
        Returns:
            adj: 邻接矩阵 (稀疏图表示任务依赖关系)
            fea: 任务特征矩阵 (n_tasks, 2) [完成时间, 机器ID]
            candidate: 候选动作 (n_tasks,) 二进制掩码
            mask: 掩码矩阵
        """
        
    def step(self, action):
        """执行一个动作
        Args:
            action: 选择的任务 ID
        
        Returns:
            adj: 更新后的邻接矩阵
            fea: 更新后的特征矩阵
            reward: 这一步的奖励（负的时间增量）
            done: 是否完成
            candidate: 更新后的候选动作
            mask: 更新后的掩码
        """
        
    def render(self):
        """可视化当前状态"""
```

#### 环境特点

1. **基于图的表示**：任务依赖关系用图表示
   - 节点：任务
   - 边：任务依赖关系（task A 必须在 task B 之前完成）

2. **实时特征更新**：每次 step 后，任务特征会更新
   - 完成时间 (end time)
   - 机器负载 (machine workload)

3. **动作约束**：只能选择可执行的任务（候选动作）

### 2. Actor-Critic 网络 (models/actor_critic.py)

#### 网络架构

```
输入 (特征 + 邻接矩阵)
    ↓
GNN 特征提取器 (graphcnn_congForSJSSP)
    ↓ 提取的节点表示
    ├─→ Actor MLP → π(action|state) [策略]
    └─→ Critic MLP → V(state) [价值函数]
```

#### 网络组件

```python
class ActorCritic(nn.Module):
    def __init__(self, n_j, n_m, num_layers, ..., device):
        self.gnn = GraphCNN(...)           # GNN 特征提取
        self.mlp_actor = MLP(...)          # Actor 网络
        self.mlp_critic = MLP(...)         # Critic 网络
        
    def forward(self, x, graph_pool, padded_nei, adj, candidate, mask):
        """
        Args:
            x: 节点特征 (n_tasks, 2)
            graph_pool: 图池化操作
            padded_nei: 邻域信息
            adj: 邻接矩阵
            candidate: 候选动作掩码
            mask: 动作掩码
        
        Returns:
            pi: 动作概率分布 (n_tasks,)
            val: 状态价值估计 (1,)
        """
        # GNN 提取特征
        node_embeddings = self.gnn(x, adj, ...)
        
        # 全局特征（通过图池化）
        global_feature = graph_pool(node_embeddings)
        
        # Actor 输出：每个任务的选择概率
        actor_out = self.mlp_actor(node_embeddings)
        pi = masked_softmax(actor_out, candidate)  # 只在候选动作上有概率
        
        # Critic 输出：状态价值
        critic_out = self.mlp_critic(global_feature)
        val = critic_out
        
        return pi, val
```

#### 关键设计

1. **动作掩码**：防止选择不合法的动作
2. **图池化**：将节点级表示聚合为全局表示
3. **共享特征提取**：GNN 为 Actor 和 Critic 提供特征

### 3. GNN 特征提取器 (models/graphcnn_congForSJSSP.py)

#### Graph Convolution 层

```python
class GraphCNN(nn.Module):
    """图神经网络特征提取器"""
    
    def forward(self, x, adj):
        """
        Args:
            x: 节点特征 (n_nodes, input_dim)
            adj: 邻接矩阵 (n_nodes, n_nodes) 稀疏矩阵
        
        Returns:
            out: 节点表示 (n_nodes, hidden_dim)
        """
        # Layer 1: x → h1
        h1 = self.graphConv1(x, adj)
        h1 = activation(h1)
        
        # Layer 2: h1 → h2
        h2 = self.graphConv2(h1, adj)
        h2 = activation(h2)
        
        # ...更多层...
        
        return out
```

#### 优点

- 能够捕捉任务间的依赖关系
- 通过消息传递机制学习节点表示
- 可扩展到不同规模的问题

### 4. PPO 算法 (PPO_jssp_multiInstances.py)

#### PPO 更新流程

```
┌─────────────────────────────────────────────────┐
│ 收集轨迹数据 (使用 policy_old)                  │
├─────────────────────────────────────────────────┤
│ FOR each environment:                            │
│   - 初始化环境                                  │
│   - WHILE episode not done:                     │
│     - 使用 policy_old 采样动作                  │
│     - 执行动作，收集奖励和下一个状态            │
│     - 保存到经验池 (Memory)                     │
└─────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────┐
│ 计算 GAE (Generalized Advantage Estimation)     │
├─────────────────────────────────────────────────┤
│ returns = rewards + γ * V(s')                   │
│ advantages = returns - V(s)                     │
│ advantages = (advantages - mean) / (std + ε)   │
└─────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────┐
│ PPO 策略更新 (K epochs)                         │
├─────────────────────────────────────────────────┤
│ FOR k in range(K_epochs):                       │
│   FOR each mini-batch in experiences:           │
│     - 计算新的策略和价值                        │
│     - 计算重要性比率 r_t = π(a|s)/π_old(a|s)   │
│     - 构造 clipped surrogate objective:         │
│       L = min(r_t * A_t,                        │
│               clip(r_t, 1-ε, 1+ε) * A_t)       │
│     - 总损失 = policy_loss + value_loss + ... │
│     - 反向传播和参数更新                        │
│     - 清除经验                                  │
└─────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────┐
│ 更新 policy_old                                 │
│ policy_old.load_state_dict(policy.state_dict())│
└─────────────────────────────────────────────────┘
```

#### 损失函数

```python
L_actor = -E[min(r_t * A_t, clip(r_t, 1-ε, 1+ε) * A_t)]
L_critic = (V(s) - returns)²
L_entropy = E[-π(a|s) * log(π(a|s))]

L_total = λ_1 * L_actor + λ_2 * L_critic + λ_3 * L_entropy
```

#### 代码示例

```python
class PPO:
    def update(self, memories, n_tasks, g_pool):
        """更新策略"""
        # 1. 处理所有环境的数据
        for i in range(len(memories)):
            # 计算累积回报
            rewards = []
            discounted_reward = 0
            for reward, is_terminal in zip(reversed(memories[i].r_mb), 
                                          reversed(memories[i].done_mb)):
                if is_terminal:
                    discounted_reward = 0
                discounted_reward = reward + self.gamma * discounted_reward
                rewards.insert(0, discounted_reward)
            
            # 标准化
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)
        
        # 2. PPO 更新 (K epochs)
        for _ in range(self.k_epochs):
            for i in range(len(memories)):
                # 前向传播
                pis, vals = self.policy(...)
                
                # 计算损失
                logprobs, ent_loss = eval_actions(pis, actions)
                ratios = exp(logprobs - old_logprobs)
                surr1 = ratios * advantages
                surr2 = clip(ratios) * advantages
                
                # 损失 = actor + critic + entropy
                loss = loss_actor + loss_critic + loss_entropy
                
                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        
        # 3. 复制权重
        self.policy_old.load_state_dict(self.policy.state_dict())
```

---

## 关键数据结构

### 1. 邻接矩阵 (adj)

```
adj[i][j] = 1 if task i must be done before task j
adj[i][j] = 0 otherwise

形状: (n_tasks, n_tasks)
稀疏矩阵表示（优化内存和计算）
```

### 2. 特征矩阵 (fea)

```
fea[i][0] = 任务 i 的完成时间 (end time)
fea[i][1] = 任务 i 分配的机器 ID

形状: (n_tasks, 2)
```

### 3. 候选动作 (candidate)

```
candidate[i] = 1 if task i can be executed now
candidate[i] = 0 otherwise

形状: (n_tasks,)
```

### 4. Memory 结构

```python
class Memory:
    adj_mb = []          # 邻接矩阵序列
    fea_mb = []          # 特征序列
    candidate_mb = []    # 候选动作序列
    mask_mb = []         # 掩码序列
    a_mb = []            # 选择的动作
    r_mb = []            # 奖励
    done_mb = []         # 终止标志
    logprobs = []        # 动作的对数概率
```

---

## 工作流程详解

### 训练循环

```python
def main():
    # 1. 初始化
    envs = [SJSSP(n_j=15, n_m=15) for _ in range(4)]  # 4 个并行环境
    ppo = PPO(...)
    
    # 2. 训练循环
    for i_update in range(max_updates):
        
        # ===== 数据收集阶段 =====
        for env in envs:
            # 2.1 重置环境
            adj, fea, candidate, mask = env.reset(random_instance)
            
            # 2.2 运行一个 episode
            while not done:
                # 使用 policy_old 选择动作
                with torch.no_grad():
                    pi, _ = ppo.policy_old(adj, fea, candidate, mask)
                
                # 采样动作（或贪心选择）
                action = sample_action(pi, candidate)
                
                # 执行动作，获得回报
                adj, fea, reward, done, candidate, mask = env.step(action)
                
                # 保存到内存
                memory.append((adj, fea, action, reward, done))
        
        # ===== 策略更新阶段 =====
        loss, v_loss = ppo.update(memories)
        
        # ===== 验证阶段 =====
        if i_update % 100 == 0:
            val_result = validate(ppo.policy, validation_data)
            if val_result < best_result:
                save_model(ppo.policy)
                best_result = val_result
```

### 推理过程

```python
def test_learned():
    # 1. 加载模型
    model = load_model('SavedNetwork/15_15_1_99.pth')
    
    # 2. 加载测试数据
    test_data = load_npy_data('generatedData15_15_Seed200.npy')
    
    # 3. 对每个实例进行推理
    for instance in test_data:
        adj, fea, candidate, mask = env.reset(instance)
        
        # 运行到完成
        while not done:
            # 前向传播（无梯度）
            with torch.no_grad():
                pi, _ = model(adj, fea, candidate, mask)
            
            # 贪心选择动作（最高概率）
            action = argmax(pi)
            
            # 执行动作
            adj, fea, reward, done, candidate, mask = env.step(action)
        
        # 记录结果
        results.append(env.makespan)
    
    # 4. 统计结果
    print(f"平均 makespan: {mean(results)}")
```

---

## 参数对性能的影响

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `num_layers` | 3 | GNN 层数越多，特征提取能力越强，但计算成本增加 |
| `hidden_dim` | 64 | 隐藏维度越大，模型容量越大，但需要更多数据 |
| `num_envs` | 4-8 | 并行环境数越多，数据收集越快，但需要更多显存 |
| `lr` | 2e-5 | 学习率过大容易发散，过小收敛慢 |
| `k_epochs` | 1 | 增加可能过拟合，减少可能欠拟合 |
| `eps_clip` | 0.2 | 控制 PPO 更新的幅度，影响稳定性 |
| `gamma` | 1.0 | 折扣因子，1 表示无折扣 |

---

## 性能优化建议

### 1. 计算效率
- 使用稀疏矩阵表示邻接矩阵
- 批量处理多个环境的数据
- 使用 float32 而不是 float64

### 2. 算法效率
- 调整 `k_epochs` 找到最佳值
- 使用学习率衰减
- 早期停止（早期停止条件）

### 3. 模型效率
- 减少 GNN 层数
- 降低隐藏维度
- 使用更轻量级的网络架构

---

## 扩展方向

1. **支持更大的规模**：优化内存使用，使用分布式训练
2. **迁移学习**：在不同规模间转移知识
3. **多目标优化**：同时优化 makespan 和其他目标
4. **在线学习**：在运行时动态调整策略
5. **混合方法**：结合学习和启发式算法

---

## 参考资源

- PPO 论文：https://arxiv.org/abs/1707.06347
- Graph Neural Networks：https://arxiv.org/abs/1901.00596
- JSSP 定义：https://en.wikipedia.org/wiki/Job_shop_scheduling
- L2D 原论文：https://proceedings.neurips.cc/paper/2020/file/11958dfee29b6709f48a9ba0387a2431-Paper.pdf
