# PacketFactory - Graph-based Manufacturing Environment

## 🎯 概述

PacketFactory 是一个基于图结构的制造车间仿真环境，完全重构自原有的 packet_factory，采用 grid_factory 的架构模式。

### 主要特点

✅ **Graph-based路径系统** - 使用图（Graph）替代网格（Grid），支持更灵活的拓扑结构
✅ **统一的组件架构** - Node, Machine, AGV, Job, Operation 作为独立组件
✅ **Gym标准接口** - 完整的 reset/step/render 接口，兼容强化学习框架
✅ **可复用框架** - 复用 grid_factory 的 Coordinator/JobSolver/RouteSolver
✅ **完整的Metrics** - 时间指标、AGV统计、机器利用率等

---

## 📊 架构对比

### Grid Factory (网格环境)
```
Environment: GridFactoryEnv
├── Grid (Pogema)           # 网格地图
├── Machines (at grid cells) # 机器在网格上
├── AGVs (move on grid)     # AGV在网格移动
└── Jobs/Operations         # 工件和工序
```

### Packet Factory (图环境)
```
Environment: PacketFactoryEnv  
├── Graph (nodes + edges)   # 图结构
├── Machines (at nodes)     # 机器在节点上
├── AGVs (move on graph)    # AGV在图上移动
└── Jobs/Operations         # 工件和工序
```

---

## 🚀 快速开始

### 1. 基本使用

```python
from sky_executor.packet_factory.factory import PacketFactoryEnv
from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator

# 创建环境
env = PacketFactoryEnv()
obs, info = env.reset(seed=42)

# 创建协调器
coordinator = PacketCoordinator()

# 运行仿真
for step in range(100):
    actions = coordinator.decide(obs)
    obs, rewards, terminated, truncated, info = env.step(actions)
    
    if terminated or truncated:
        break

print(f"Completed {info['completed_jobs']} jobs")
```

### 2. 自定义配置

```python
from sky_executor.packet_factory.factory import (
    PacketFactoryEnv,
    GraphConfig,
    MachineConfig,
    JobConfig,
    AGVConfig,
)

# 图配置
graph_config = GraphConfig(
    num_nodes=16,
    layout="grid",  # grid, random, custom
    width=80.0,
    height=80.0,
    seed=42
)

# 机器配置
machine_config = MachineConfig(
    num_machines=4,
    placement_strategy="random",
    machine_types=["milling", "drilling"],
    seed=42
)

# Job配置
job_config = JobConfig(
    num_jobs=10,
    num_ops_range=(2, 4),
    proc_time_range=(5.0, 15.0),
    seed=42
)

# AGV配置
agv_config = AGVConfig(
    num_agvs=3,
    speed=1.0,
    seed=42
)

# 创建环境
env = PacketFactoryEnv(
    graph_config=graph_config,
    machine_config=machine_config,
    job_config=job_config,
    agv_config=agv_config
)
```

### 3. 使用不同的Solver

```python
from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator

# 方案1：Dijkstra路径规划
coordinator1 = PacketCoordinator(
    job_solver="greedy",
    route_solver="graph_dijkstra",
    assigner="random"
)

# 方案2：A*路径规划
coordinator2 = PacketCoordinator(
    job_solver="greedy",
    route_solver="graph_astar",
    assigner="nearest"
)
```

### 4. 使用Metrics监控

```python
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory

# 创建监控器
time_monitor = MetricsMonitorFactory.create("packet_time", env)
agv_monitor = MetricsMonitorFactory.create("packet_agv", env)
machine_monitor = MetricsMonitorFactory.create("packet_machine", env)

# 包装环境
env = time_monitor
env = agv_monitor
env = machine_monitor

obs, info = env.reset()

# 运行
for step in range(100):
    actions = coordinator.decide(obs)
    obs, rewards, terminated, truncated, info = env.step(actions)
    if terminated:
        break

# 保存指标
time_monitor.save("./metrics")
agv_monitor.save("./metrics")
agv_monitor.plot_trajectory("./metrics")
machine_monitor.save("./metrics")
machine_monitor.plot_utilization("./metrics")
```

---

## 📦 核心组件

### Graph (图结构)
- **Node**: 图中的节点（路径点、机器位置、仓库等）
- **Edge**: 图中的边（AGV可通行路径）
- **Graph**: 完整的图结构，支持邻接表查询

### Machine (机器)
- 位于特定节点
- 维护工序队列
- 记录利用率和处理历史

### AGV (自动导引车)
- 在图上移动（节点到节点）
- 执行运输任务
- 记录运行距离和状态

### Job & Operation
- 与 grid_factory 保持一致
- Operation 可选多个机器
- 支持工序依赖关系

---

## 🔧 可用的Solver

### JobSolver（工件调度）
- `greedy`: 贪心调度
- `optimal_ortools`: OR-Tools优化调度

### RouteSolver（路径规划）
- `graph_dijkstra`: Dijkstra最短路径
- `graph_astar`: A*启发式搜索

### Assigner（任务分配）
- `random`: 随机分配
- `nearest`: 最近距离分配
- `least_congestion`: 避免拥堵分配
- `load_balance`: 负载均衡分配

---

## 📁 项目结构

```
packet_factory/
├── factory/
│   ├── __init__.py
│   ├── packet_factory_env.py          # 主环境
│   ├── Component/
│   │   ├── packet_coordinator.py      # 协调器
│   │   └── RouteSolver/
│   │       └── graph_route_solver.py  # 图路径规划器
│   ├── Metrics/
│   │   └── PacketMetricsMonitor.py    # 指标监控
│   └── Utils/
│       └── structure.py               # 数据结构
└── experiment/
    └── packet_examples/
        └── quickstart_packet_factory.py  # 快速开始示例
```

---

## 🎨 可视化

### AGV轨迹图
```python
agv_monitor.plot_trajectory("./metrics")
# 输出: agv_trajectories.png
```

### 机器利用率图
```python
machine_monitor.plot_utilization("./metrics")
# 输出: machine_utilization.png
```

---

## 📈 性能指标

PacketFactory 记录以下指标：

### 时间指标
- **Makespan**: 所有Job完成时间
- **Job Completion Time**: 每个Job的完成时间
- **Operation Processing Time**: 每个工序的处理时间
- **AGV Transport Time**: AGV运输时间

### AGV指标
- **Total Distance**: 总运行距离
- **Loaded/Empty Distance**: 满载/空载距离
- **Completed Tasks**: 完成的任务数
- **Idle Time**: 空闲时间

### Machine指标
- **Utilization**: 机器利用率
- **Processed Operations**: 处理的工序数
- **Queue Length**: 等待队列长度

---

## 🔄 与Grid Factory的兼容性

PacketFactory 完全兼容 grid_factory 的组件：

| 组件 | Grid Factory | Packet Factory | 兼容性 |
|-----|--------------|----------------|--------|
| Coordinator | ✅ | ✅ | 完全兼容 |
| JobSolver | ✅ | ✅ | 完全兼容 |
| RouteSolver | A*（网格） | Dijkstra/A*（图） | 需要适配 |
| Assigner | ✅ | ✅ | 完全兼容 |
| Metrics | ✅ | ✅ | 格式对齐 |

---

## 📚 相关资源

### 类似的强化学习环境
- **Pogema**: 多智能体网格路径规划
- **PettingZoo**: 多智能体环境标准
- **Gym**: 单智能体环境标准

### 调度问题建模
- **JSSP** (Job Shop Scheduling Problem): 工件车间调度
- **AGV Routing**: AGV路径优化
- **Multi-Robot Task Allocation**: 多机器人任务分配

---

## 📈 可视化（Visualization）

PacketFactory 提供强大的可视化工具，用于监控和分析仿真过程。

### 使用 PacketFactoryVisualizer

```python
from sky_executor.packet_factory.factory import PacketFactoryEnv
from sky_executor.packet_factory.factory.Metrics.PacketFactoryVisualizer import PacketFactoryVisualizer

# 创建环境
env = PacketFactoryEnv()

# 包装可视化器（每50步保存一次状态图）
visualizer = PacketFactoryVisualizer(env, save_interval=50)

# 运行仿真
obs, info = visualizer.reset(seed=42)

for step in range(200):
    actions = {...}  # 你的决策逻辑
    obs, rewards, terminated, truncated, info = visualizer.step(actions)
    
    if all(terminated.values()):
        break

# 保存最终综合报告
visualizer.save_final_report()
```

### 可视化输出

所有可视化图片保存在 `sky_logs/renders/packet_factory/run_XXXX/` 目录下：

1. **factory_layout.png** - 工厂静态布局
   - Graph结构（节点、边）
   - Machine位置（红色）
   - AGV初始位置（绿色）
   - Waypoint/Warehouse标记

2. **state_step_XXXX.png** - 仿真过程快照（每N步）
   - AGV轨迹图
   - 节点拥堵热力图
   - 边流量图
   - 任务完成时间线

3. **final_report.png** - 最终综合报告
   - AGV完整轨迹
   - 节点访问统计
   - 拥堵热力图
   - Top 10 最繁忙的边
   - 详细时间线

4. **statistics.json** - 数值统计数据
   - AGV统计（距离、任务数）
   - Machine利用率
   - 节点访问计数
   - 边流量统计

### 可视化示例

```python
# 示例：大型工厂可视化
from sky_executor.packet_factory.factory import (
    PacketFactoryEnv, GraphConfig, MachineConfig, JobConfig, AGVConfig
)
from sky_executor.packet_factory.factory.Metrics.PacketFactoryVisualizer import PacketFactoryVisualizer

# 大规模配置
graph_config = GraphConfig(layout="grid", grid_width=10, grid_height=8)
machine_config = MachineConfig(num_machines=8)
job_config = JobConfig(num_jobs=15, num_operations_range=(3, 6))
agv_config = AGVConfig(num_agvs=5, speed=3.0)

env = PacketFactoryEnv(
    graph_config=graph_config,
    machine_config=machine_config,
    job_config=job_config,
    agv_config=agv_config
)

# 更频繁地保存（每30步）
visualizer = PacketFactoryVisualizer(env, save_interval=30)

obs, info = visualizer.reset()

for step in range(300):
    actions = {...}
    obs, rewards, terminated, truncated, info = visualizer.step(actions)

visualizer.save_final_report()
```

### 自定义图结构的可视化

```python
# 创建圆形布局的工厂
import numpy as np
from sky_executor.packet_factory.factory.Utils.structure import Node, Edge, GraphConfig

num_nodes = 12
radius = 10.0
custom_nodes = []

# 圆形节点
for i in range(num_nodes):
    angle = 2 * np.pi * i / num_nodes
    x = radius * np.cos(angle)
    y = radius * np.sin(angle)
    node_type = 'machine' if i % 3 == 0 else 'waypoint'
    custom_nodes.append(Node(id=i, x=x, y=y, node_type=node_type))

# 中心节点
custom_nodes.append(Node(id=num_nodes, x=0, y=0, node_type='warehouse'))

# 环形+辐射连接
custom_edges = []
for i in range(num_nodes):
    custom_edges.append(Edge(from_node=i, to_node=(i+1) % num_nodes, bidirectional=True))
    custom_edges.append(Edge(from_node=i, to_node=num_nodes, bidirectional=True))

graph_config = GraphConfig(layout="custom", custom_nodes=custom_nodes, custom_edges=custom_edges)

# 使用自定义图创建环境
env = PacketFactoryEnv(graph_config=graph_config, ...)
visualizer = PacketFactoryVisualizer(env)
```

### 查看可视化结果

运行仿真后，检查输出目录：
```bash
sky_logs/renders/packet_factory/
├── run_0001/
│   ├── factory_layout.png          # 工厂布局
│   ├── state_step_0050.png         # 第50步状态
│   ├── state_step_0100.png         # 第100步状态
│   ├── final_report.png            # 最终报告
│   └── statistics.json             # 统计数据
├── run_0002/
│   └── ...
```

---

## 🛠️ 扩展开发

### 添加新的Graph布局
```python
from sky_executor.packet_factory.factory.Utils.structure import Node, Edge

def create_custom_graph():
    nodes = [
        Node(0, 0.0, 0.0, "warehouse"),
        Node(1, 10.0, 0.0, "machine"),
        Node(2, 10.0, 10.0, "machine"),
        Node(3, 0.0, 10.0, "parking"),
    ]
    
    edges = [
        Edge(0, 0, 1, weight=10.0, bidirectional=True),
        Edge(1, 1, 2, weight=10.0, bidirectional=True),
        Edge(2, 2, 3, weight=14.14, bidirectional=True),
        Edge(3, 3, 0, weight=10.0, bidirectional=True),
    ]
    
    return nodes, edges

# 使用自定义图
from sky_executor.packet_factory.factory.Utils.structure import Graph

nodes, edges = create_custom_graph()
graph = Graph(nodes, edges)
```

### 添加新的RouteSolver
```python
from sky_executor.grid_factory.factory.Component.RouteSolver.template_solver.route_solver import RouteSolver
from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import RouteSolverFactory

@RouteSolverFactory.register("my_solver")
class MyRouteSolver(RouteSolver):
    def plan(self, observation):
        # 实现你的路径规划算法
        return actions
```

---

## 🐛 常见问题

### Q: PacketFactory和GridFactory有什么区别？
A: 主要区别在于底层地图结构：
- GridFactory 使用网格（Grid），适合规则布局
- PacketFactory 使用图（Graph），支持任意拓扑

### Q: 如何选择RouteSolver？
A: 
- 小规模图（<100节点）：Dijkstra和A*性能相近
- 大规模图：A*更快（启发式加速）
- 复杂约束：可能需要自定义Solver

### Q: 能否与grid_factory混合使用？
A: 可以！两者共享相同的Coordinator/JobSolver/Assigner框架，只需要替换环境和RouteSolver。

---

## 📝 更新日志

### v1.0.0 (2025-12-10)
- ✅ 完全重构packet_factory
- ✅ 采用grid_factory架构模式
- ✅ 实现Graph-based路径系统
- ✅ 添加Metrics监控
- ✅ 创建完整示例和文档

---

## 📧 联系方式

如有问题或建议，请联系：
- 项目维护者：Skyrimforest
- 项目地址：SkyEngine/sky_executor/packet_factory

---

## 📄 许可证

本项目遵循SkyEngine项目的许可证。
