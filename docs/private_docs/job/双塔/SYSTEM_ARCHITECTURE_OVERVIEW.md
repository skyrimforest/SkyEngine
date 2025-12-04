"""
=============================================================================
完整的AGV路由时间预测系统 - 架构总览
Complete AGV Routing Time Prediction System - Architecture Overview
=============================================================================

┌─────────────────────────────────────────────────────────────────────────┐
│                          系统架构图                                      │
│                                                                         │
│  数据收集 (Collection) → 数据转换 (Transform) → 模型训练 (Training)    │
│      ↓                       ↓                          ↓               │
│  [GridFactoryEnv]      [JSONL Files]        [PyTorch Tensors]          │
│   + Coordinator        [Episodes]           [Train/Val Split]          │
│                        [Decisions]          [DataLoaders]              │
│                        [Candidates]         [Batch Processing]         │
│                        [True Labels]                                   │
│                                                                         │
│                             ↓↓↓                                        │
│                                                                         │
│                    [Trained Model]                                     │
│                                                                         │
│                             ↓↓↓                                        │
│                                                                         │
│               推理与集成 (Inference & Integration)                       │
│               AGVRoutingPredictor + Coordinator                        │
│               ↓                                                        │
│               生产调度系统 (Production Scheduling)                      │
│               SkyGPT / Enhanced Coordinator                           │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘

=============================================================================
                            核心模块详解
=============================================================================

┌───────────────────────────────────────────────────────────────────────┐
│ 1️⃣  改进的双塔模型 (Dual-Tower AGVTimePredictor)                      │
│                                                                       │
│  输入:                                                                │
│    - Map Grid: (B, 3, H, W) [obstacles + AGV pos + congestion]      │
│    - All Jobs: (B, Max_Jobs, 10) [job queue context]                │
│    - Candidates: (B, N_Cands, 5) [route features]                   │
│                                                                       │
│  右塔 (System Tower - CNN ResNet):                                   │
│    3ch → ResidualBlock(3→16→32) → Pool → ResidualBlock(32→64)       │
│    → Pool → ResidualBlock(64→128) → AdaptivePool(4×4)               │
│    → Flatten → FC(128×16 → 256 → 64) = env_features               │
│                                                                       │
│  左塔 (Query Tower - Transformer):                                   │
│    Jobs → Embedding(10→64) → TransformerEncoder(2L, 4H)             │
│    → MultiheadAttention [全局拥堵度] = task_context                  │
│                                                                       │
│  融合与预测:                                                          │
│    [env_feat(64) + task_context(64) + cand_feat(64)] → FC           │
│    → [pred_mean, pred_variance] = (μ, σ)                            │
│                                                                       │
│  输出:                                                                │
│    - μ: (B, N_Cands) 预测运输时间均值                               │
│    - σ: (B, N_Cands) 预测时间标准差(不确定性)                       │
│                                                                       │
│  损失函数:                                                            │
│    GaussianNLLLoss = -log(N(true_time | μ, σ²))                     │
│                                                                       │
└───────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────┐
│ 2️⃣  数据收集框架 (AGV Routing Data Collector)                        │
│                                                                       │
│  MapStateEncoder:                                                     │
│    - 压缩地图到JSONL: obstacles (RLE) + AGV positions + heatmap      │
│                                                                       │
│  RoutingDataRecorder:                                                │
│    - 管理JSONL文件I/O                                                │
│    - 追踪episode metadata和统计信息                                   │
│                                                                       │
│  AGVRoutingDataCollector:                                            │
│    - collect_episode(): 运行完整episode，记录所有决策               │
│    - _extract_map_state(): 当前地图和AGV状态                        │
│    - _extract_pending_jobs(): 系统中所有待处理工序                  │
│    - _get_route_candidates(): 生成候选和获取真实标签                │
│                                                                       │
│  数据记录格式 (JSONL Episode):                                       │
│  {                                                                    │
│    "episode_id": "agv_routing_0000",                                │
│    "decisions": [                                                    │
│      {                                                                │
│        "t": 0,                   # 时间步                            │
│        "map_state": {...},       # 压缩的地图状态                    │
│        "all_jobs": [...],        # 所有待处理工序                    │
│        "candidates": [           # 候选路由                          │
│          {                                                            │
│            "job_id": "J1",                                           │
│            "start_pos": [10, 10],                                    │
│            "target_machine": [20, 20],                               │
│            "true_transport_time": 5.2,  ⭐ 真实标签                 │
│            "job_queue_size": 3,         # 需求侧信号                │
│            "system_busy_ratio": 0.6     # 供给侧信号                │
│          }                                                            │
│        ]                                                              │
│      }                                                                │
│    ]                                                                  │
│  }                                                                    │
│                                                                       │
└───────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────┐
│ 3️⃣  数据转换框架 (Routing to PyTorch)                                │
│                                                                       │
│  RoutingDataset:                                                      │
│    - 加载JSONL，缓存到内存                                            │
│    - __getitem__(): 返回tensors                                       │
│      * map_grid: (1, H, W)                                           │
│      * job_features: (Max_Jobs, 6) - 填充矩阵                        │
│      * candidate_features: (N_Cands, 5)                              │
│      * transport_times: (N_Cands,) - 标签                            │
│                                                                       │
│  RoutingDataCollator:                                                │
│    - 处理variable-sized候选                                          │
│    - Padding到batch内最大值                                          │
│    - 生成mask标记有效候选                                            │
│                                                                       │
│  create_routing_dataloader():                                        │
│    - 自动发现JSONL文件                                               │
│    - Train/val随机分割                                               │
│    - 返回 (train_loader, val_loader) with collator                  │
│                                                                       │
└───────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────┐
│ 4️⃣  模型训练框架 (DualTowerTrainer)                                  │
│                                                                       │
│  DualTowerTrainer:                                                    │
│    - train_epoch(): 标准PyTorch训练循环                              │
│    - validate(): 评估验证集                                          │
│    - save/load_checkpoint(): 模型管理                                │
│                                                                       │
│  Optimizer:                                                           │
│    - Adam (lr=1e-3, weight_decay=1e-5)                               │
│    - Gradient clipping (max_norm=1.0)                                │
│                                                                       │
│  Early Stopping:                                                      │
│    - 监控验证损失                                                     │
│    - 保存最优模型                                                     │
│    - 定期checkpoint保存                                              │
│                                                                       │
│  输出:                                                                │
│    - best_model.pt - 最优模型权重                                    │
│    - training_history.json - 训练曲线和配置                         │
│                                                                       │
└───────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────┐
│ 5️⃣  推理接口 (AGVRoutingPredictor)                                   │
│                                                                       │
│  初始化:                                                              │
│    predictor = AGVRoutingPredictor("./models/duel_solver/best.pt")  │
│                                                                       │
│  预测:                                                                │
│    pred_times, uncertainties = predictor.predict(                   │
│      map_grid, all_jobs, candidates                                 │
│    )                                                                  │
│                                                                       │
│  决策:                                                                │
│    策略1 (最短): argmin(pred_times)                                  │
│    策略2 (稳健): argmin(pred_times + 2*uncertainties)               │
│    策略3 (乐观): argmin(pred_times + uncertainties)                 │
│                                                                       │
│  集成到Coordinator:                                                  │
│    - 获取候选路由                                                     │
│    - 调用predictor.predict()                                        │
│    - 选择最佳候选进行执行                                            │
│                                                                       │
└───────────────────────────────────────────────────────────────────────┘

=============================================================================
                         完整数据流
=============================================================================

步骤1: 数据收集 (collect_agv_routing_dataset)
  ├─ for i in range(n_episodes):
  │  ├─ env = GridFactoryEnv()
  │  ├─ coordinator = Coordinator()
  │  ├─ obs = env.reset()
  │  ├─ while not done:
  │  │  ├─ extract map_state from env
  │  │  ├─ extract all_jobs from env
  │  │  ├─ generate route_candidates
  │  │  ├─ simulate each candidate to get true_transport_time
  │  │  ├─ record decision to JSON
  │  │  ├─ action = coordinator.decide(obs)
  │  │  └─ obs, reward, done, info = env.step(action)
  │  └─ save episode to routing_agv_routing_XXXX.jsonl
  └─ Output: N JSONL files in ./data/agv_routing/

步骤2: 数据转换 (create_routing_dataloader)
  ├─ load all JSONL files
  ├─ create RoutingDataset (train + val)
  ├─ for each sample:
  │  ├─ reconstruct map_grid tensor
  │  ├─ encode job_features matrix
  │  ├─ encode candidate_features + get labels
  │  └─ cache tensors
  └─ create DataLoaders with RoutingDataCollator

步骤3: 模型训练 (train_duel_solver)
  ├─ init AGVTimePredictor(embedding_dim=64, job_feat_dim=10)
  ├─ for epoch in range(n_epochs):
  │  ├─ for batch in train_loader:
  │  │  ├─ forward: mu, sigma = model(map_grid, all_jobs, candidates)
  │  │  ├─ compute loss: GaussianNLLLoss(mu, true_times, sigma)
  │  │  ├─ backward + optimize
  │  │  └─ clip gradients
  │  ├─ validate on val_loader
  │  ├─ if best_loss:
  │  │  └─ save checkpoint
  │  └─ if epoch % 10 == 0:
  │     └─ save periodic checkpoint
  └─ Output: best_model.pt + training_history.json

步骤4: 推理与集成 (AGVRoutingPredictor)
  ├─ load trained model
  ├─ on each scheduling decision:
  │  ├─ prepare map_grid, all_jobs, candidates
  │  ├─ pred_times, uncertainties = predictor.predict(...)
  │  ├─ best_idx = select_best_route(..., strategy='robust')
  │  └─ execute chosen route
  └─ Continuous monitoring of prediction accuracy

=============================================================================
                    关键性能指标 (KPIs)
=============================================================================

训练阶段:
  ✓ 最终验证MAE: 目标 < 2秒
  ✓ 最终验证RMSE: 目标 < 3秒
  ✓ 校准度 (Calibration): 95% 置信区间应包含真实值 > 90%
  ✓ 模型参数量: ~450K参数

推理阶段:
  ✓ 单样本推理延迟: < 50ms (GPU), < 200ms (CPU)
  ✓ 批量推理 (B=32): < 2ms per sample (GPU)
  ✓ 不确定性估计的有效性: σ与实际误差相关性 > 0.7

系统集成:
  ✓ 决策质量提升: 预期降低AGV等待时间 10-20%
  ✓ 模型稳定性: 在不同系统负载下保持性能
  ✓ 在线学习: 可选的持续模型更新

=============================================================================
                    与其他模块的关系
=============================================================================

L2D (Job Shop Scheduling):
  - L2D生成工序顺序策略
  - duel_solver预测AGV路由时间
  - 互补: 宏观(工序) + 微观(路由)

SkyGPT (Unified Large Model):
  - SkyGPT可调用duel_solver进行时间估计
  - 使用预测不确定性进行风险感知决策
  - duel_solver数据可用于SkyGPT训练

Coordinator (Baseline Scheduler):
  - 原始Coordinator: heuristic决策
  - 增强版本: 使用duel_solver预测进行更智能决策
  - 作为数据标签来源 (true_transport_time)

=============================================================================
                    文件清单与使用命令
=============================================================================

核心文件:
  1. solver.py - 改进的双塔模型
  2. agv_routing_data_collector.py - 数据收集
  3. routing_to_torch.py - 数据转换
  4. solver_trainer.py - 模型训练

文档:
  5. AGV_ROUTING_PIPELINE.md - 详细流程说明
  6. DUAL_TOWER_INFERENCE_GUIDE.py - 推理指南
  7. TASK_BC_COMPLETION_SUMMARY.md - 任务总结

快速开始:
  
  # 1. 数据收集 (10个episodes, 各500步)
  python -m dataset.agv_routing_data_collector --n 10 --out ./data/agv_routing
  
  # 2. 数据转换验证
  python -m dataset.routing_to_torch --data_dir ./data/agv_routing
  
  # 3. 模型训练 (50个epochs)
  python -m sky_executor.grid_factory.factory.Component.JobSolver.duel_solver.solver_trainer \\
      --data_dir ./data/agv_routing --output_dir ./models/duel_solver --epochs 50
  
  # 4. 使用预训练模型
  from dataset.agv_routing_data_collector import AGVRoutingPredictor
  predictor = AGVRoutingPredictor("./models/duel_solver/best_model.pt")
  pred_time, uncertainty = predictor.predict(map_grid, all_jobs, candidates)

=============================================================================
"""

print(__doc__)
