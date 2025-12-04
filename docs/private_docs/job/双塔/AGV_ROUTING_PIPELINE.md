"""
AGV路由时间预测 - 完整数据收集和训练管道
Complete Pipeline for AGV Routing Time Prediction Training

整个流程说明：
1. 收集数据 (agv_routing_data_collector.py)
   - 运行GridFactoryEnv环境
   - 使用Coordinator做出调度决策
   - 记录每个决策时刻的系统状态（地图、任务队列、候选路线）
   - 记录真实的AGV运输时间（最优调度的观测值）
   
2. 转换数据 (routing_to_torch.py)
   - 解析JSONL格式的原始数据
   - 将地图、任务队列特征编码为张量
   - 拆分训练集/验证集
   - 创建PyTorch DataLoader
   
3. 训练模型 (solver_trainer.py)
   - 使用改进的双塔架构训练AGVTimePredictor
   - System Tower (CNN ResNet): 编码物理环境
   - Query Tower (Transformer): 捕捉任务队列竞争关系
   - 输出: 运输时间的预测分布（均值+标准差）
"""

# =============================================================================
# STEP 1: 数据收集
# =============================================================================

"""
#!/bin/bash

# 收集10个训练episodes，每个最多500步
python -m dataset.agv_routing_data_collector \\
    --n 10 \\
    --out ./data/agv_routing \\
    --max_steps 500 \\
    --seed 42

# 输出:
#   ./data/agv_routing/routing_agv_routing_0000_20250415_120000.jsonl
#   ./data/agv_routing/routing_agv_routing_0001_20250415_120010.jsonl
#   ...
"""

# =============================================================================
# STEP 2: 数据转换
# =============================================================================

"""
#!/bin/bash

# 验证数据格式并创建PyTorch DataLoaders
python -m dataset.routing_to_torch \\
    --data_dir ./data/agv_routing \\
    --batch_size 32 \\
    --train_split 0.8

# 输出:
#   ✓ Created dataloaders:
#   - Train: 450 samples
#   - Val: 110 samples
#   - Batch size: 32
"""

# =============================================================================
# STEP 3: 模型训练
# =============================================================================

"""
#!/bin/bash

# 训练改进的双塔模型
python -m sky_executor.grid_factory.factory.Component.JobSolver.duel_solver.solver_trainer \\
    --data_dir ./data/agv_routing \\
    --output_dir ./models/duel_solver \\
    --epochs 50 \\
    --batch_size 32 \\
    --lr 1e-3 \\
    --embed_dim 64

# 输出:
#   Using device: cuda
#   Model parameters: 456,789
#   
#   Loading data from ./data/agv_routing...
#   Train samples: 450
#   Val samples: 110
#   
#   Training for 50 epochs...
#   
#   Epoch 1/50
#   Train loss: 0.8234
#   Val loss: 0.7123
#   Val MAE: 0.4356
#   ✓ New best model! (loss: 0.7123)
#   
#   [... more epochs ...]
#   
#   Training complete!
#   Saved training history to ./models/duel_solver/training_history.json
"""

# =============================================================================
# 数据格式详解
# =============================================================================

"""
JSONL Episode文件格式:

{
  "episode_id": "agv_routing_0000",
  "seed": 42,
  "n_jobs": 10,
  "n_machines": 5,
  "map_size": 100,
  "created_at": "2025-04-15T12:34:56",
  
  "decisions": [
    {
      "t": 0,  // 时间步
      
      "map_state": {  // 地图和环境状态
        "map_size": {"h": 100, "w": 100},
        "obstacle_count": 342,
        "obstacle_indices": [100, 200, 300, ...],
        "agv_positions": [  // AGV当前位置
          {"id": "A1", "pos": [10, 10]},
          {"id": "A2", "pos": [50, 50]},
          ...
        ],
        "congestion_samples": [  // 拥堵热力图采样点
          {"x": 0, "y": 0, "val": 0.1},
          {"x": 4, "y": 0, "val": 0.2},
          ...
        ]
      },
      
      "all_jobs": [  // 当前系统中所有待处理工序
        {
          "job_id": "J1",
          "op_id": "O1",
          "status": "waiting",
          "machine": 1,
          "duration": 50
        },
        ...
      ],
      
      "candidates": [  // 候选路由（本次决策的选项）
        {
          "job_id": "J1",
          "op_id": "O1",
          "start_pos": [10, 10],      // 当前位置
          "target_machine": [20, 20], // 目标机器位置
          "priority": 1.0,
          "path_length": 20,          // 曼哈顿距离
          "true_transport_time": 5.2, // ★ 真实标签：Coordinator运行的实际时间
          "job_queue_size": 3,        // 当前待处理任务数（需求侧）
          "system_busy_ratio": 0.6    // AGV系统繁忙率（供给侧）
        },
        ...
      ]
    },
    ...
  ],
  
  "episode_stats": {
    "total_decisions": 45,
    "makespan": 1234,       // 完成时间
    "throughput": 52,       // 吞吐量
    "avg_agv_utilization": 0.7
  }
}

关键数据点说明：
- true_transport_time: 这是最重要的标签！来自Coordinator的实际执行时间
  * 可以是确定性的（固定时间 + 环境延迟）
  * 也可以是随机的（多次模拟平均）
  * 捕捉了：地图拥堵 + 任务队列影响 + AGV可用性

- job_queue_size + system_busy_ratio: 需求侧和供给侧信号
  * 让模型理解：即使路很短，如果队列长也会等待

- map_state: 供给侧（物理环境）
  * 障碍物分布
  * AGV当前位置
  * 拥堵热力图
"""

# =============================================================================
# 改进的双塔架构
# =============================================================================

"""
输入:
┌─────────────────────────────────────────────────────────────────┐
│ 1. Map Grid (100×100, 3通道): obstacles + AGV positions + congestion
│ 2. All Jobs (Max_Jobs×10): 系统中所有待处理工序特征
│ 3. Candidate Routes (N_Candidates×5): [start_x, start_y, end_x, end_y, priority]
└─────────────────────────────────────────────────────────────────┘

处理:
┌─────────────────────────────────────────────────────────────────┐
│ 右塔 System Tower (CNN ResNet)                                   │
│ ├─ ResidualBlock × 2 (ch: 3→16→32)                              │
│ ├─ MaxPool2d (H/2, W/2)                                         │
│ ├─ ResidualBlock × 2 (ch: 32→64)                                │
│ ├─ MaxPool2d (H/4, W/4)                                         │
│ ├─ ResidualBlock × 2 (ch: 64→128)                               │
│ ├─ AdaptiveAvgPool2d (4×4)                                      │
│ └─ FC: 128×16 → 256 → embed_dim=64 [环境特征embedding]          │
│                                                                  │
│ 左塔 Query Tower (Transformer)                                   │
│ ├─ Linear: job_feat_dim→embed_dim [投影到embedding空间]         │
│ ├─ TransformerEncoder (2层, 4头) [捕捉任务间竞争关系]            │
│ ├─ MultiheadAttention [生成全局上下文向量]                       │
│ └─ Output: embed_dim=64 [结合全局拥堵度和目标任务]               │
│                                                                  │
│ 候选编码器 (Simple MLP)                                          │
│ ├─ Linear: 5 → 32 → embed_dim=64 [路线特征编码]                 │
│                                                                  │
│ 融合层                                                           │
│ ├─ Concat: [env_64 + task_context_64 + candidate_64] → 192     │
│ ├─ FC: 192 → 256 → 128                                          │
│ ├─ Mean Head: 128 → 1 [预测时间均值]                            │
│ └─ LogVar Head: 128 → 1 [预测时间对数方差]                      │
└─────────────────────────────────────────────────────────────────┘

输出:
┌─────────────────────────────────────────────────────────────────┐
│ μ (Batch, N_Candidates): 预测运输时间均值                        │
│ σ (Batch, N_Candidates): 预测运输时间标准差（不确定性）          │
│                                                                  │
│ 用高斯分布表示: T ~ N(μ, σ²)                                    │
│ 损失函数: GaussianNLLLoss = -log(P(t|μ,σ))                      │
└─────────────────────────────────────────────────────────────────┘

关键改进点:
1. System Tower: ResNet残差块 → 更深的网络 → 更强的空间特征学习
2. Query Tower: Transformer → 捕捉任务队列中的"拥堵"（不仅是个数，还有优先级/属性）
3. 融合策略: 同时考虑供给侧(物理环境) + 需求侧(任务竞争) + 路线特征
4. 输出分布: 预测时间的不确定性 → 可用于风险感知决策
"""

# =============================================================================
# 运行整个管道
# =============================================================================

"""
推荐流程:

1. 准备环境
   - 确保GridFactoryEnv, Coordinator可用
   - 确保duel_solver/中的改进模型已更新

2. 数据收集 (5-10分钟)
   python -m dataset.agv_routing_data_collector --n 10 --out ./data/agv_routing

3. 数据验证 (1分钟)
   python -m dataset.routing_to_torch --data_dir ./data/agv_routing

4. 模型训练 (10-30分钟，取决于GPU)
   python -m sky_executor.grid_factory.factory.Component.JobSolver.duel_solver.solver_trainer \\
       --data_dir ./data/agv_routing \\
       --output_dir ./models/duel_solver \\
       --epochs 50

5. 大规模数据收集 (可选，数小时)
   python -m dataset.agv_routing_data_collector --n 1000 --out ./data/agv_routing_prod

6. 重新训练生产模型
   python -m sky_executor.grid_factory.factory.Component.JobSolver.duel_solver.solver_trainer \\
       --data_dir ./data/agv_routing_prod \\
       --output_dir ./models/duel_solver_prod \\
       --epochs 100 \\
       --batch_size 64

7. 评估模型
   - 在测试集上计算MAE, RMSE, 校准误差
   - 与baseline对比（例如：欧几里得距离启发式）
"""

# =============================================================================
# 数据收集中的真实标签获取策略
# =============================================================================

"""
问题: 如何获得"真实"的AGV运输时间?

解决方案（按推荐度排序）:

1. 确定性运输时间 (推荐)
   ├─ 基于Coordinator的实际执行时间
   ├─ 包含: 路径长度 + AGV等待时间 + 机器队列延迟
   ├─ 实现: 在env.step()中追踪AGV从出发到到达的时间
   └─ 优点: 完全真实，可重复

2. 多次运行平均 (提高稳定性)
   ├─ 对同一决策运行3-5次，取平均
   ├─ 减少随机性影响
   └─ 代价: 收集时间翻倍

3. 蒙特卡洛模拟 (高精度)
   ├─ 从当前状态滚动100步，记录完成时间
   ├─ 使用随机AGV行为和机器故障模型
   └─ 代价: 计算量大，但标签质量最高

当前实现 (agv_routing_data_collector.py):
- 使用简单的哈希+高斯噪声作为dummy
- 生产环境需要替换为实际的env.step()追踪
- 关键: 在Coordinator执行action后，追踪AGV的实际运输时间

集成方法:
def get_route_candidates(env, coordinator, op):
    candidates = []
    for machine in env.machines:
        # 模拟该分配的结果
        state_backup = env.get_state()  # 保存当前状态
        
        # 执行该分配
        assignment_action = {op: machine}
        obs, reward, done, info = env.step(assignment_action)
        
        # 追踪运输时间
        start_time = env.t
        while env.t < env.t_end and not done:
            action = coordinator.decide(obs)
            obs, reward, done, info = env.step(action)
        transport_time = env.get_transport_time(op, machine)  # 从env读取
        
        # 恢复状态
        env.set_state(state_backup)
        
        candidates.append({
            'machine': machine,
            'true_transport_time': transport_time,
            ...
        })
    return candidates
"""

print(__doc__)
