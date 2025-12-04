"""
快速参考卡 - AGV路由时间预测系统
Quick Reference Card - AGV Routing Time Prediction
"""

# =============================================================================
# 核心改进概览
# =============================================================================

改进1: 双塔架构升级
├─ System Tower (右塔): 简单CNN → ResNet(残差块) ✅
├─ Query Tower (左塔): MLP → Transformer编码器 ✅
└─ 融合策略: 3路特征(环境+任务+路线) ✅

改进2: 数据收集框架
├─ MapStateEncoder: 地图状态压缩 ✅
├─ RoutingDataRecorder: JSONL管理 ✅
└─ AGVRoutingDataCollector: 完整数据管道 ✅

改进3: 训练框架
├─ RoutingDataset: PyTorch数据集 ✅
├─ RoutingDataCollator: 可变大小处理 ✅
└─ DualTowerTrainer: 完整训练循环 ✅

# =============================================================================
# 文件和命令速查
# =============================================================================

📁 关键文件位置:

数据收集:
  duel_solver/solver.py
    → AgvTimePredictor (改进的双塔)
    
  dataset/agv_routing_data_collector.py
    → MapStateEncoder, RoutingDataRecorder, AGVRoutingDataCollector
    → 运行: python -m dataset.agv_routing_data_collector --n 10 --out ./data/agv_routing

数据转换:
  dataset/routing_to_torch.py
    → RoutingDataset, RoutingDataCollator, create_routing_dataloader()
    → 运行: python -m dataset.routing_to_torch --data_dir ./data/agv_routing

模型训练:
  duel_solver/solver_trainer.py
    → DualTowerTrainer, train_duel_solver()
    → 运行: python -m ...solver_trainer --data_dir ./data/agv_routing --epochs 50

推理集成:
  DUAL_TOWER_INFERENCE_GUIDE.py
    → AGVRoutingPredictor, CoordinatorWithAGVPredictor
    → 使用: predictor = AGVRoutingPredictor("./models/duel_solver/best_model.pt")

文档:
  AGV_ROUTING_PIPELINE.md - 完整流程
  SYSTEM_ARCHITECTURE_OVERVIEW.md - 架构总览
  TASK_BC_COMPLETION_SUMMARY.md - 任务总结

# =============================================================================
# 一句话核心概念
# =============================================================================

System Tower (CNN ResNet)
  └─ 编码物理环境: 地图 + AGV位置 + 拥堵
     → (B, 3, H, W) → ... → (B, 64)
        
Query Tower (Transformer)
  └─ 理解任务竞争: 待处理工序队列
     → (B, Max_Jobs, 10) → Transformer → (B, 64)
        
融合层
  └─ 结合环境 + 任务 + 路线
     → [(64) + (64) + (64)] → FC → (μ, σ)

输出: 高斯分布 N(μ, σ²)
  ├─ μ = 预测运输时间均值
  └─ σ = 不确定性(反映系统繁忙度)

# =============================================================================
# 数据格式 - JSONL结构
# =============================================================================

单个JSONL Episode (routing_agv_routing_0000_*.jsonl):

{
  "episode_id": "agv_routing_0000",
  "seed": 42,
  "decisions": [
    {
      "t": 0,
      "map_state": {
        "map_size": {"h": 100, "w": 100},
        "obstacle_count": 342,
        "agv_positions": [{"id": "A1", "pos": [10, 10]}, ...],
        "congestion_samples": [{"x": 0, "y": 0, "val": 0.1}, ...]
      },
      "all_jobs": [
        {"job_id": "J1", "op_id": "O1", "status": "waiting", ...},
        ...
      ],
      "candidates": [
        {
          "job_id": "J1",
          "start_pos": [10, 10],
          "target_machine": [20, 20],
          "true_transport_time": 5.2,  ← 标签!
          "job_queue_size": 3,          ← 需求侧
          "system_busy_ratio": 0.6      ← 供给侧
        },
        ...
      ]
    },
    ...
  ],
  "episode_stats": {
    "total_decisions": 45,
    "makespan": 1234,
    "throughput": 52
  }
}

# =============================================================================
# 模型输入输出
# =============================================================================

输入 (per batch):
  - map_grid: torch.Tensor (B, 3, H, W)
      3 channels: [obstacles, AGV positions, congestion heatmap]
      
  - all_jobs: torch.Tensor (B, Max_Jobs, job_feat_dim)
      Max_Jobs padding, job_feat_dim=10
      Features: [job_id_hash, op_id, machine, duration, priority, queue_pos, ...]
      
  - candidates: torch.Tensor (B, N_Cands, 5)
      5 features per candidate: [start_x, start_y, end_x, end_y, priority]

输出 (per batch):
  - mu: torch.Tensor (B, N_Cands)
      Predicted mean transport time
      
  - sigma: torch.Tensor (B, N_Cands)
      Predicted standard deviation (uncertainty)

使用:
  model = AGVTimePredictor(map_size=100, embedding_dim=64, job_feat_dim=10)
  mu, sigma = model(map_grid, all_jobs, candidates, target_job_idx=None)

# =============================================================================
# 训练参数
# =============================================================================

默认值:
  embedding_dim: 64
  job_feat_dim: 10
  batch_size: 32
  learning_rate: 1e-3
  weight_decay: 1e-5
  epochs: 50
  optimizer: Adam
  loss: GaussianNLLLoss

调整建议:
  - 小数据集 (< 100 episodes): embedding_dim=32, epochs=30
  - 大数据集 (> 500 episodes): embedding_dim=128, epochs=100, batch_size=64
  - 快速实验: epochs=10, batch_size=16
  - GPU 内存不足: 减小embedding_dim或batch_size

# =============================================================================
# 决策策略
# =============================================================================

给定预测 (μ, σ),选择最佳候选:

1. 最短时间策略 (Greedy):
   best_idx = argmin(μ)
   优点: 期望最快
   缺点: 忽视风险

2. 稳健策略 (Robust) ⭐ 推荐:
   score = μ + 2σ
   best_idx = argmin(score)
   优点: 平衡性能和风险
   缺点: 可能比理想情况稍慢

3. 乐观策略 (Optimistic):
   score = μ + σ
   best_idx = argmin(score)
   优点: 兼顾性能和稳定性
   缺点: 风险介于上两者

4. 风险感知策略 (Risk-Aware):
   score = μ + k*σ (k可调)
   best_idx = argmin(score)
   优点: 灵活的风险/性能权衡

# =============================================================================
# 评估指标
# =============================================================================

在验证集上计算:

MAE (Mean Absolute Error):
  MAE = mean(|pred_μ - true_time|)
  目标: < 2秒

RMSE (Root Mean Squared Error):
  RMSE = sqrt(mean((pred_μ - true_time)²))
  目标: < 3秒

校准度 (Calibration):
  对于每个预测 (μ, σ),检查真实值落在 [μ-2σ, μ+2σ] 的比例
  目标: > 90% (95% CI)

不确定性相关性:
  cor(|error|, σ) > 0.7
  表明 σ 确实反映了预测误差

# =============================================================================
# 常见问题排查
# =============================================================================

Q: 数据收集时环境不可用?
A: agv_routing_data_collector.py 有import guards
   可以修改 _extract_map_state() 等方法适配实际env

Q: 训练损失不下降?
A: 检查学习率 (尝试1e-4到1e-2)
   检查数据质量 (true_transport_time是否合理)
   检查batch size (尝试16, 32, 64)

Q: 验证MAE很高?
A: 增加训练数据量
   调整embedding_dim (尝试128)
   检查数据中的异常值

Q: 推理很慢?
A: 使用GPU而不是CPU
   减小embedding_dim
   批量处理多个样本

Q: 模型过拟合?
A: 增加dropout率 (现在0.1, 尝试0.2-0.3)
   增加weight_decay (现在1e-5, 尝试1e-4)
   收集更多训练数据

# =============================================================================
# 集成到生产的步骤
# =============================================================================

1. 准备 (Preparation):
   □ 确保GridFactoryEnv + Coordinator可用
   □ 验证map_size和job_feat_dim与训练配置一致

2. 收集 (Collection):
   □ 运行agv_routing_data_collector.py (至少100 episodes)
   □ 验证JSONL文件质量

3. 训练 (Training):
   □ 运行solver_trainer.py
   □ 检查训练曲线 (loss should decrease)
   □ 在验证集上评估 (MAE < 2)

4. 集成 (Integration):
   □ 使用AGVRoutingPredictor加载模型
   □ 修改Coordinator或创建CoordinatorWithAGVPredictor
   □ 在决策时调用predictor.predict()
   □ 使用稳健策略选择候选

5. 监控 (Monitoring):
   □ 记录预测 vs 实际时间
   □ 定期重新训练 (每100个新episodes)
   □ 监控性能degradation

# =============================================================================
# 性能优化建议
# =============================================================================

数据收集阶段:
  - 并行运行多个env实例 (for i in range(parallel_workers))
  - 预分配文件buffer减少I/O
  - 使用多进程数据加载

训练阶段:
  - 使用GPU (throughput 30-50倍)
  - 混合精度训练 (torch.cuda.amp)
  - 梯度累积 (if batch size limited)
  - 分布式训练 (多GPU)

推理阶段:
  - 批量处理而不是单个样本
  - 使用模型量化 (int8)
  - 使用ONNX导出以提速
  - 定期model.eval()和torch.no_grad()

# =============================================================================
"""

print(__doc__)
