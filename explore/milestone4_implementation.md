# Milestone 4: 实现完成记录

**日期**: 2026-05-08

## 已完成的实现

### 1. FJSP 运输感知（核心改动）

**新增文件**:
- `Utils/transfer_estimator.py` — TransferTimeEstimator 类
  - Level 1: BFS 栅格最短路（预计算机器间距离矩阵）
  - Level 2: 历史反馈校正（滑动窗口均值）
  - Level 3: 预留拥堵溢价接口
- `JobSolver/template_solver/job_solver.py` — JobSolver 基类
- `JobSolver/greedy_solver/greedy_job_solver.py` — 本地贪心 JobSolver，支持传入 estimator
- `RouteSolver/template_solver/route_solver.py` — RouteSolver 基类

**修改文件**:
- `Coordinator/coordinator.py` — 新增 `transfer_time_estimator` 参数，自动注入 JobSolver
- `run.py` — 环境初始化时创建 estimator，仿真中更新反馈

**验证结果**:
- BFS 距离矩阵正确计算（含障碍物绕行）
- GreedyJobSolver 正确接收 estimator
- Coordinator 自动传递 estimator 到 JobSolver
- 无 estimator 时（`TRANSPORT_AWARE=0`）保持完全兼容

**环境变量控制**:
- `TRANSPORT_AWARE=1` (默认): 启用运输感知
- `TRANSPORT_AWARE=0`: 关闭运输感知（兼容旧行为）

### 2. 耦合感知 Assigner（已实现）

**新增文件**:
- `Assigner/coupling_hungarian_assigner/assigner.py` — CouplingHungarianAssigner
  - 5维融合: 距离 + 拥塞 + 机器饥饿 + Job紧急度 + 等待时间
  - 归一化后匈牙利算法全局最优匹配
- `Assigner/adaptive_coupling_assigner/assigner.py` — AdaptiveCouplingAssigner
  - 在 CouplingHungarian 基础上增加动态权重调整
  - 根据拥塞/机器空闲/任务积压程度自适应

**注册名**: `coupling_hungarian`, `adaptive_coupling`

### 3. GRPO 学习型 Assigner 训练框架（独立目录）

**位置**: `experiment/grpo_learned/`

**文件**:
- `encoder.py` — ObsEncoder，将 task_observation 编码为 tensor（纯 numpy）
- `model.py` — ScoreNetwork + GRPOAssigner（依赖 PyTorch）
- `grpo_trainer.py` — GRPO 训练循环
- `train_grpo.py` — 训练脚本

**设计决策**:
- GRPO 模块放在 `experiment/` 下，不在主代码中引入 torch 依赖
- Encoder 纯 numpy，可被主代码引用
- 训练时需要单独安装 torch

### 4. 论文资料

**已下载**: `/data1/home/wuhao/project/finalpro/paper/`
- Li2026_JSP_MAPF_Framework.pdf — 三层框架（DQN+PBS）
- MAPF_Survey_2025_Wang.pdf — MAPF 综述 200+ 论文
- DRL_JSP_Survey_2025.pdf — 学习型 MAPF 评估

## 测试状态

| 组件 | 状态 | 说明 |
|------|------|------|
| TransferTimeEstimator | ✅ 通过 | BFS 距离计算正确，反馈更新正常 |
| GreedyJobSolver | ✅ 通过 | 正确接收 estimator，机器选择考虑运输距离 |
| Coordinator 改造 | ✅ 通过 | estimator 自动传递，向后兼容 |
| CouplingHungarianAssigner | ✅ 通过 | 11 种 Assigner 均可创建和运行 |
| AdaptiveCouplingAssigner | ✅ 通过 | 动态权重调整逻辑正确 |
| 完整仿真运行 | ⏳ 需 Docker | 本地无 pogema/A*，需 Docker 环境 |
| GRPO 训练 | ⏳ 需 Docker | 依赖 pogema + torch |

## 下一步

1. 在 Docker 环境中运行完整仿真测试
2. 对比实验：TRANSPORT_AWARE=1 vs 0
3. Assigner 横评实验
4. GRPO 训练（需要 torch）
