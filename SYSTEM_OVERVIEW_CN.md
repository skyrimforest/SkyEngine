# SkyEngine 系统概览与进展总结

## 📋 项目基本信息

**项目名称**: 天工 (TianGong) - 柔性制造仿真调度一体化解决方案  
**核心领域**: 智能制造、工业4.0、数字孪生、生产调度优化  
**技术栈**: Python, FastAPI, PyTorch, OR-Tools, React/Vue, Docker  
**项目规模**: 大型企业级仿真调度系统  

---

## 🎯 系统架构概述

### 整体结构
```
SkyEngine = 虚拟仿真平台 + 智能调度系统 + 多智能体路径规划
```

#### 1. **虚拟仿真平台** (Simulation Layer)
- **数字孪生建模**: 1:1构建工厂物理空间映射
- **动态工艺仿真**: 可视化验证复杂工艺路径，检测产线冲突与瓶颈
- **多场景模拟**: 20+仿真场景（产能评估、换线模拟、异常工况等）
- **数据驱动优化**: 基于历史数据的AI算法自动调优

#### 2. **智能调度系统** (Scheduling Layer)
- **多目标优化**: 交货期、设备负载、能耗等约束下的最优排程
- **动态响应机制**: 实时感知设备状态，自动触发策略调整
- **跨系统集成**: MES/WMS/ERP无缝对接
- **人机协同**: 可视化排程界面 + AI建议

#### 3. **多智能体路径规划** (MAPF Layer)
- **MAPF-GPT**: 基于Transformer的多智能体路径规划模型
- **碰撞检测与避免**: 实时路径冲突解决
- **AGV协调**: N个自主导航AGV的协同

---

## 📂 项目目录结构详解

### 核心模块

```
SkyEngine/
├── backend/                    # 后端服务
│   ├── core/lib/              # 核心库函数
│   └── server/                # FastAPI服务器
│
├── sky_executor/              # 仿真执行引擎（核心）
│   ├── grid_factory/          # 网格工厂环境
│   │   ├── factory/
│   │   │   ├── Agent/MAPF-GPT/gpt/    # MAPF-GPT推理模块
│   │   │   └── grid_factory_env/      # 仿真环境核心
│   │   │       ├── Component/
│   │   │       │   ├── JobSolver/     # 作业调度求解器（关键！）
│   │   │       │   │   ├── priority_solver/  # 贪心优先级求解
│   │   │       │   │   ├── utils/op_priority_greedy.py  # 核心算法
│   │   │       │   │   └── template_solver/  # 求解器基类
│   │   │       │   └── BlockageMonitor/      # 阻塞监测（关键KPI！）
│   │   │       ├── Utils/
│   │   │       │   └── structure.py          # 数据结构定义
│   │   │       └── assign_env.py             # 环境主类
│   │   └── factory_template/                # 环境模板
│   └── packet_factory/                       # 包裹工厂环境
│
├── dataset/                   # 数据集
│   ├── fjsp-instances/        # FJSP基准问题实例
│   │   ├── barnes/, behnke/, brandimarte/, fattahi/, hurink/, kacem/
│   │   └── instances.json
│   ├── agv-instances/         # AGV相关实例
│   └── convert/               # 数据转换工具
│
├── experiment/                # 实验框架（关键！）
│   ├── pre_experiment/        # 前置实验
│   ├── job_solver_test/       # 求解器测试
│   └── run_preexperiment.py   # 实验主程序
│
├── benchmark_results/         # 基准测试结果
│   ├── benchmark_*.csv        # 实验数据
│   ├── benchmark_*.json
│   └── benchmark_report.md    # 实验报告
│
├── docs/                      # 文档（进度记录）
│   ├── best_solver_analysis.md                  # Best求解器性能分析
│   ├── why_greedy_beats_best_with_agv.md       # Greedy优于Best的原因分析
│   ├── METRICS_UNIT_MISMATCH_FIX.md            # 指标单位修复
│   ├── STATE_PERSISTENCE_ANALYSIS.md           # 状态持久化分析
│   ├── HEATMAP_IMPLEMENTATION_NOTES.md         # 热力图实现
│   ├── how_to_fix_best_solver_agv_constraints.md
│   ├── MONITOR_METRICS_USAGE.md
│   └── private_docs/          # 私有文档（设计思路）
│
├── sky_logs/                  # 日志系统
│   ├── logger.py              # 日志框架
│   ├── backend_logs/
│   ├── component_logs/
│   ├── metrics/               # 指标日志
│   └── system_logs/
│
└── test/                      # 测试套件
    ├── job_solver_test/       # 求解器单元测试
    ├── component_test/
    └── learn_test/
```

---

## 🔍 核心问题分析与进展

### 关键发现：**Greedy优于Best Solver的现象**

#### 问题现象
```
纯JSSP问题（无AGV）：
  Best Solver:   55  ✅ 最优解
  Greedy Solver: 108 ❌ 差96%

引入AGV的实际环境：
  Best Solver:   430 ❌ 性能下降
  Greedy Solver: 381 ✅ 反而更优（好13%）

StandardBench-MEDIUM测试：
  Best Solver:   169 ❌
  Greedy Solver: 62  ✅ 好172%！！
```

#### 根本原因分析（已完成）

**1. AGV资源限制未建模** ⚠️
- OR-Tools假设AGV资源无限，但实际只有N个AGV
- 计划时的makespan=380 vs 实际makespan=430（差异50步≈13%）
- Best Solver生成的离线计划过于乐观

**2. AGV路径冲突未建模** ⚠️
- 模型仅使用曼哈顿距离估计，忽视多AGV路径冲突
- 实际转运时间比估计值多60%
- 累积延迟导致后续operation无法按时开始

**3. Greedy的动态适应优势** ✅
- 不做乐观假设，实时感知AGV可用性
- 根据当前真实状态做决策
- 自动适应AGV延迟，调整后续排程
- 虽然单步决策简单，但总体效果更优

**4. 计划-执行鸿沟** 🌉
```
Best Solver工作流：
  t=0: 生成完整离线计划（理想世界）
       → Op0在t=5完成，立即转运到M5
  
  实际执行：
       t=5: Op0完成，请求转运
       t=5-8: 等待AGV（都在忙！）
       t=9: AGV1释放，开始转运
       t=12: 到达M5（路径冲突，绕路了）
       t=13: Op1开始（比计划晚5步！）

Greedy工作流：
  • 每时刻检查就绪operation
  • 只调度当前真正可执行的task
  • 自动融合了AGV实际可用性
  • 避免了乐观假设的失败
```

---

## 📊 关键指标与修复

### 1. Makespan vs Travel Time 单位混淆问题 ✅ 已修复
**原因**: `agv_stats['dist']`是曼哈顿距离（格子数），不是时间步
```
错误计算: Total Travel Time = sum(dist) = 1300+ 格子
         Makespan = 429 时间步
         显然无法比较！

修复方案: 
  Travel Time = loaded + empty  （都是时间步，可比较）
  Makespan = max(job completion times)
```

### 2. 阻塞(Blockage)监测与热力图 ✅ 已实现
```
热力图内容（2×2四面板）：
  ┌─────────────────┬─────────────────┐
  │ 阻塞事件分布    │ 访问频率分布    │
  ├─────────────────┼─────────────────┤
  │ 等待时间分布    │ 冲突强度分布    │
  └─────────────────┴─────────────────┘
  
叠加显示：
  🟦 机器位置（蓝色圆圈）
  ⬜ 障碍物（灰色区域）
  ⭐ AGV位置（绿色星号）
```

### 3. 环境状态持久化 ✅ 已实现
**功能**: 支持完整的环境状态序列化/反序列化
```python
state_dict包含:
  - 基础标量: env_timeline
  - 核心对象: machines, jobs, activated_machines
  - 任务队列: pending_transfers, active_transfers, transfers_to_assign
  - AGV状态: agv_current_task, agv_finished_tasks, agv_stats
  - 网格状态: positions_xy, finishes_xy, is_active
```

---

## 🏗️ 调度求解器设计

### JobSolver架构

```python
class JobSolver(基类):
    def plan(obs: dict) -> dict:
        """
        输入: {
            'jobs': List[Job],
            'machines': List[Machine],
        }
        输出: {
            'transfer_requests': List[RoutingTask],
            'machine_actions': List[MachineAction]
        }
        """
```

### 两种实现方式

#### A. GreedyJobSolver（优先级贪心）✅ 当前最优
```python
# 离线静态调度
优先级规则:
  - SPT (Shortest Processing Time) - 最短处理时间
  - EDD (Earliest Due Date) - 最早截止期
  - FIFO (First In First Out) - 先进先出

算法流程:
  1. 初始化: 维护机器可用时间m_avail
  2. 就绪列表: 追踪所有就绪的operation
  3. 每步选择: 选择就绪operation中优先级最高的
  4. 分配: 在候选机器中选择最早完成时间的机器
  5. 考虑转运: 加入transfer_time_estimator(prev_m, next_m)
  6. 输出: 完整的机器调度表 + transfer_requests列表

关键优势:
  ✅ 简单可靠，不做乐观假设
  ✅ 与AGV实际可用性相容
  ✅ 支持本地搜索优化
```

#### B. BestJobSolver（OR-Tools约束求解）❌ 存在问题
```python
# 基于Google OR-Tools的精确/近似求解
使用约束规划(CP-SAT):
  - 机器无重叠约束(NoOverlap)
  - job内部顺序约束
  - (试图添加AGV约束 - 但建模不完整)

问题:
  ❌ 将AGV延迟作为时间偏移，未建模资源竞争
  ❌ 假设AGV资源无限可用
  ❌ 生成的计划过于乐观，与实际执行有鸿沟
```

### 本地搜索优化 (Local Search Improvement)
```python
def local_search_improve(result, jobs, machines, iters=200):
    """
    基于邻域搜索的启发式改进
    
    操作：随机交换机器序列中的operation位置
    目标：最小化makespan
    
    实现: Swap-based local search with 200 iterations
    """
```

---

## 🧪 实验框架与基准测试

### 实验配置

**基准问题集**:
```
StandardBench-SMALL:   5×3  (5 jobs, 3 machines)
StandardBench-MEDIUM: 10×5  (10 jobs, 5 machines)
StandardBench-LARGE:  20×8  (20 jobs, 8 machines)
```

**测试算法**:
- ✅ Greedy (优先级贪心) - 当前最优
- ❌ Best (OR-Tools) - 性能问题
- 其他启发式算法

**关键指标**:
1. **Makespan**: 所有job完成时间的最大值
2. **Flowtime**: 所有job的完成时间之和
3. **Machine Utilization**: 机器忙碌时间占比
4. **AGV Utilization**: AGV移动/工作时间占比
5. **Blockage Events**: AGV阻塞次数（新增）
6. **Total Wait Time**: AGV总等待时间（新增）

**最新实验结果** (benchmark_20251204_*)
```
StandardBench-SMALL:
  Makespan:  Baseline Coordinator = 154.0 (mean)
  Flowtime:  Baseline Coordinator = 484.5 (mean)
  AGV Util:  Baseline Coordinator = 9.3%

测试覆盖: 100% 成功率
```

---

## 🔧 关键技术模块

### 1. MAPF-GPT (多智能体路径规划)
**位置**: `sky_executor/grid_factory/factory/Agent/MAPF-GPT/gpt/`

**特性**:
```python
class MAPFGPTInferenceConfig:
  - num_agents: 13 (AGV数量)
  - context_size: 256
  - model: "model-6M.pt" (600万参数)
  - device: "cuda" (GPU加速)
  - cost2go模块: 估计到目标距离
  - 目标检测/分类能力
```

**推理流程**:
- Tokenizer: 将环境状态编码为token
- GPT Encoder: 学习全局context
- Action Selection: 生成N个AGV的协调动作
- Cost2Go: 动态规划估计成本

### 2. BlockageMonitor (阻塞监测)
**功能**: 实时监测AGV冲突、等待时间、访问频率

**输出**:
- 阻塞事件计数
- 访问热力图
- 等待时间分布
- 冲突强度指数

### 3. 环境持久化系统
**save_state()**: 序列化环境快照为二进制
**restore_state()**: 从二进制恢复环境状态

**应用场景**:
- 实验重放
- 调试追踪
- 分布式计算检查点

---

## 📈 当前阶段进展总结

### ✅ 已完成
1. **核心算法对比分析** - 彻底理解Greedy vs Best差异
2. **指标单位修复** - Makespan/Travel Time混淆问题
3. **热力图系统** - 可视化AGV阻塞分布
4. **状态持久化** - 环境快照保存/恢复
5. **基准测试框架** - 标准化实验流程
6. **本地搜索优化** - 用于Greedy算法后处理
7. **MAPF-GPT集成** - 深度学习路径规划

### ⚠️ 待改进/开放问题

**1. Best Solver的模型问题**
- [ ] 完整的AGV资源竞争建模（cumulative约束不足）
- [ ] 动态路径规划反馈（无法处理冲突动态）
- [ ] 计划-执行反馈循环

**2. 调度算法扩展**
- [ ] 更多优先级规则（JDD, LPT, etc.)
- [ ] 动态调度（在线new job到达）
- [ ] 多目标优化（Pareto前沿）
- [ ] 强化学习求解器（DDPG, PPO)

**3. 系统性能优化**
- [ ] AGV数量影响分析
- [ ] 机器数量scale-up测试
- [ ] 实时性指标（计算时间等）

**4. 应用场景扩展**
- [ ] 不同工厂布局（L型、U型等）
- [ ] 动态障碍物处理
- [ ] 多产线协同调度

---

## 🚀 启动与运行

### 快速启动
```bash
# 安装依赖
pip install -r requirements.txt

# 启动完整系统（前后端）
python start.py --server_type grid --backend_port 9000 --frontend_port 3000

# 运行前置实验
python experiment/pre_experiment/run_preexperiment.py

# 运行快速演示
python quick_start.py
```

### 主要脚本
- `start.py` - 启动前后端服务
- `quick_start.py` - 快速示例
- `experiment/pre_experiment/run_preexperiment.py` - 完整实验
- `visualize_why_greedy_wins.py` - 可视化分析
- `analyze_constraint_paradox.py` - 约束分析
- `diagnose_best_vs_greedy.py` - 算法对比诊断

---

## 📚 关键文档

| 文档 | 内容 |
|------|------|
| `docs/best_solver_analysis.md` | Best求解器性能劣化原因 |
| `docs/why_greedy_beats_best_with_agv.md` | Greedy优于Best的深度分析（最重要！） |
| `docs/METRICS_UNIT_MISMATCH_FIX.md` | 指标单位修复方案 |
| `docs/STATE_PERSISTENCE_ANALYSIS.md` | 状态持久化设计 |
| `docs/HEATMAP_IMPLEMENTATION_NOTES.md` | 热力图实现细节 |
| `docs/how_to_fix_best_solver_agv_constraints.md` | Best求解器改进建议 |
| `docs/private_docs/job/问题的基本求解.md` | 调度问题理论基础 |

---

## 🎓 关键概念速记

### 术语表
| 术语 | 含义 |
|------|------|
| **JSSP** | Job Shop Scheduling Problem - 作业车间调度问题 |
| **FJSP** | Flexible JSSP - 带机器选择的柔性版本 |
| **MAPF** | Multi-Agent Path Finding - 多智能体路径规划 |
| **Makespan** | 所有工件完成时间的最大值（目标是最小化） |
| **Flowtime** | 所有工件完成时间之和 |
| **AGV** | Automated Guided Vehicle - 自动导引车（物料转运） |
| **Cumulative约束** | 资源竞争约束（总占用量≤容量） |
| **Transfer Request** | AGV转运请求（from机器 to 机器） |
| **Blockage** | AGV阻塞事件（多车占用同位置或路径冲突） |
| **Routing Task** | 具体的路径规划任务 |

### 核心数据结构
```python
# Job = List[Operation]
# Operation = {job_id, op_id, machine_options, proc_time, ...}

# Schedule = {machine_id: [(start, end, job_id, op_id), ...], ...}

# TransferRequest = {
#   job_id, op_id, from_machine, to_machine, ready_time, 
#   deadline, status
# }

# RoutingTask = TransferRequest在AGV侧的表示

# State = 环境快照 = 所有对象 + 队列 + 计时器
```

---

## 💡 后续研究方向

### 短期（1-2周）
1. 改进Best Solver的AGV约束建模
2. 测试Greedy在更大规模问题上的表现
3. 分析AGV数量对性能的影响

### 中期（1个月）
1. 实现强化学习求解器（端到端学习）
2. 多目标优化框架（Pareto优化）
3. 动态调度能力（在线new job）

### 长期（3-6个月）
1. 工业级系统集成（MES对接）
2. 实际产线数据验证
3. 云端分布式仿真平台

---

## 📞 项目信息

**项目代号**: SkyEngine / 天工  
**开发单位**: 南京大学计算机学院 Dislab 团队  
**当前状态**: 活跃开发中  
**最后更新**: 2025-01-11  

---

*本文档适合提交给GPT/Gemini进行深度研究和决策支持。包含了系统的完整概览、核心问题分析、实验进展和技术细节。*
