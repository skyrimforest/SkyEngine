# Milestone 5: 论文 Backbone 完成 + 进展总结

**日期**: 2026-05-08

## 论文 Backbone

已撰写完整的论文骨干文档: `explore/paper_backbone.md`

包含:
- **7 个章节**: Introduction, Related Work, Problem Formulation, Methodology, Experiments, Discussion, Conclusion
- **12 处图表预留**: 每处均标注了图的逻辑、为什么需要这张图、与哪篇参考文献的关系
- **4 个实验设计**: 运输感知验证、Assigner横评、GRPO训练、消融实验
- **参考文献**: 9 篇核心文献

## 当前已完成的所有工作

### 科研产出
1. 论文调研 → 3篇核心论文下载
2. 论文 backbone → 完整7章结构 + 12处图表预留
3. 4个 milestone 文档

### 代码实现
1. **FJSP 运输感知** — TransferTimeEstimator + GreedyJobSolver + Coordinator改造
2. **2个新 Assigner** — CouplingHungarian + AdaptiveCoupling
3. **GRPO 训练框架** — Encoder + ScoreNetwork + GRPOTrainer (独立目录，不污染主代码)
4. **基类补全** — JobSolver/RouteSolver template_solver (缺失的基类文件)

### 文件清单

```
新增/修改文件:
├── Utils/transfer_estimator.py                          [新建] 核心预估器
├── JobSolver/template_solver/job_solver.py              [新建] 基类
├── JobSolver/greedy_solver/greedy_job_solver.py         [新建] 运输感知Solver
├── RouteSolver/template_solver/route_solver.py          [新建] 基类
├── Assigner/coupling_hungarian_assigner/                [新建] 耦合匈牙利分配器
├── Assigner/adaptive_coupling_assigner/                 [新建] 自适应分配器
├── Coordinator/coordinator.py                           [修改] 支持estimator注入
├── run.py                                               [修改] 运输感知集成
├── experiment/grpo_learned/                             [新建] GRPO训练框架
├── experiment/train_grpo.py                             [新建] 训练脚本
└── explore/paper_backbone.md                            [新建] 论文骨干

论文资料:
└── /data1/home/wuhao/project/finalpro/paper/
    ├── Li2026_JSP_MAPF_Framework.pdf
    ├── MAPF_Survey_2025_Wang.pdf
    └── DRL_JSP_Survey_2025.pdf
```

## 后续目标路线图

### Phase 1: 验证 (优先级最高)
1. 在 Docker 中运行完整仿真，确认运输感知功能正常
2. 对比 TRANSPORT_AWARE=0 vs 1 的单次运行结果
3. 如果一切正常，进入 Phase 2

### Phase 2: 数据采集
1. 实验1: TRANSPORT_AWARE × FJSP × seeds (4×3 = 12组)
2. 实验2: 11 Assigner × 8 FJSP×MAPF × 3 seeds (264组)
3. 数据自动保存到 experiment/ 目录

### Phase 3: GRPO 训练
1. 安装 torch 到 Docker 环境或独立环境
2. 运行 train_grpo.py (50+ episodes)
3. 评估跨场景泛化

### Phase 4: 论文完成
1. 基于实验数据生成 12 张图表
2. 完善 backbone 为完整论文
3. 投稿准备
