# PacketFactory 重构迁移指南

## 📋 概述

本文档帮助您从旧版 packet_factory 迁移到重构后的版本。

---

## 🔄 主要变化

### 1. 架构变化

| 方面 | 旧版 | 新版 |
|------|------|------|
| 环境基类 | 自定义 | PettingZoo ParallelEnv |
| 路径系统 | Graph（简化） | Graph（完整实现） |
| 组件管理 | 分散 | 统一（Utils/structure.py） |
| 决策接口 | action_space() | Coordinator.decide() |
| 时间管理 | time_quant | time_step |

### 2. 文件结构变化

**旧版结构**:
```
packet_factory/
├── packet_factory_env/
│   ├── Job/
│   ├── Machine/
│   ├── Agv/
│   ├── Graph/
│   └── Utils/
└── Agent/
```

**新版结构**:
```
packet_factory/
└── factory/
    ├── packet_factory_env.py     # 主环境
    ├── Component/                 # 可复用组件
    ├── Metrics/                   # 指标监控
    └── Utils/
        └── structure.py          # 统一数据结构
```

---

## 🚀 迁移步骤

### 步骤1：更新导入

**旧版**:
```python
from sky_executor.packet_factory.packet_factory.packet_factory_env import PacketFactoryEnv
from sky_executor.packet_factory.packet_factory.Agent import BaseAgent
```

**新版**:
```python
from sky_executor.packet_factory.factory import PacketFactoryEnv
from sky_executor.packet_factory.factory.Component.packet_coordinator import PacketCoordinator
```

### 步骤2：更新环境初始化

**旧版**:
```python
agent = MyAgent()
env = PacketFactoryEnv(agent=agent)
env.set_callback_manager(callback_manager)
env.refresh_status()
```

**新版**:
```python
from sky_executor.packet_factory.factory import (
    PacketFactoryEnv,
    GraphConfig,
    MachineConfig,
    JobConfig,
    AGVConfig,
)

env = PacketFactoryEnv(
    graph_config=GraphConfig(...),
    machine_config=MachineConfig(...),
    job_config=JobConfig(...),
    agv_config=AGVConfig(...),
)

obs, info = env.reset(seed=42)
```

### 步骤3：更新决策接口

**旧版**:
```python
decisions, step_time = agent.sample(
    env.agvs,
    env.machines,
    env.jobs,
    env.env_timeline
)

env.step_forward(decisions, step_time)
```

**新版**:
```python
coordinator = PacketCoordinator(
    job_solver="greedy",
    route_solver="graph_dijkstra",
    assigner="random"
)

obs, info = env.reset()

for step in range(max_steps):
    actions = coordinator.decide(obs)
    obs, rewards, terminated, truncated, info = env.step(actions)
    
    if terminated or truncated:
        break
```

### 步骤4：更新Graph定义

**旧版**:
```python
from sky_executor.packet_factory.packet_factory.packet_factory_env.Graph.Graph import Point, Link, Graph

points = [Point(i, x, y) for i in range(n)]
links = [Link(i, p1, p2) for i in range(m)]
graph = Graph(points, links)
```

**新版**:
```python
from sky_executor.packet_factory.factory.Utils.structure import Node, Edge, Graph

nodes = [Node(node_id=i, x=x, y=y) for i in range(n)]
edges = [Edge(edge_id=i, from_node=n1, to_node=n2) for i in range(m)]
graph = Graph(nodes, edges)
```

### 步骤5：更新Metrics

**旧版**:
```python
# 手动记录指标
job_completion_times = []
for job in env.jobs:
    if job.is_finished():
        job_completion_times.append(env.env_timeline)
```

**新版**:
```python
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory

time_monitor = MetricsMonitorFactory.create("packet_time", env)
agv_monitor = MetricsMonitorFactory.create("packet_agv", env)

env = time_monitor
env = agv_monitor

obs, info = env.reset()

# 运行仿真...

# 保存指标
time_monitor.save("./metrics")
agv_monitor.save("./metrics")
```

---

## 🔧 API对照表

### 环境方法

| 旧版 | 新版 | 说明 |
|------|------|------|
| `refresh_status()` | `reset()` | 重置环境 |
| `action_space(agent)` | `coordinator.decide(obs)` | 获取动作 |
| `step_forward(decisions, time)` | `step(actions)` | 执行一步 |
| `check_job_finished()` | `all(j.is_completed for j in jobs)` | 检查完成 |

### 组件属性

| 旧版 | 新版 | 说明 |
|------|------|------|
| `env.agvs` | `env.agvs` | AGV列表（保持不变） |
| `env.machines` | `env.machines` | 机器列表（保持不变） |
| `env.jobs` | `env.jobs` | Job列表（保持不变） |
| `env.graph` | `env.graph` | Graph对象（保持不变） |
| `env.env_timeline` | `env.env_timeline` | 环境时间（保持不变） |

### Graph方法

| 旧版 | 新版 | 说明 |
|------|------|------|
| `graph.dijkstra_shortest_path(start)` | `route_solver.plan(obs)` | 路径规划 |
| `graph.get_point_by_id(id)` | `graph.get_node(id)` | 获取节点 |
| `graph.get_weight(link)` | `edge.weight` | 边权重 |

---

## 📝 示例对照

### 示例1：创建环境并运行

**旧版**:
```python
agent = GreedyAgent()
env = PacketFactoryEnv(agent=agent)

callback_manager = CallbackManager()
callback_manager.register('load_graph', lambda: (jobs, machines, agvs, graph))
env.set_callback_manager(callback_manager)
env.refresh_status()

while not env.check_job_finished():
    decisions, step_time = agent.sample(
        env.agvs, env.machines, env.jobs, env.env_timeline
    )
    env.step_forward(decisions, step_time)
```

**新版**:
```python
env = PacketFactoryEnv()
obs, info = env.reset(seed=42)

coordinator = PacketCoordinator()

for step in range(1000):
    actions = coordinator.decide(obs)
    obs, rewards, terminated, truncated, info = env.step(actions)
    
    if terminated or truncated:
        break
```

### 示例2：自定义Graph

**旧版**:
```python
points = [
    Point(0, 0, 0),
    Point(1, 10, 0),
    Point(2, 10, 10),
]

links = [
    Link(0, 0, 1),
    Link(1, 1, 2),
]

graph = Graph(points, links)
```

**新版**:
```python
nodes = [
    Node(0, 0.0, 0.0, "waypoint"),
    Node(1, 10.0, 0.0, "machine"),
    Node(2, 10.0, 10.0, "machine"),
]

edges = [
    Edge(0, 0, 1, weight=10.0, bidirectional=True),
    Edge(1, 1, 2, weight=10.0, bidirectional=True),
]

graph = Graph(nodes, edges)

# 使用自定义graph
graph_config = GraphConfig(
    layout="custom",
    custom_nodes=[n.__dict__ for n in nodes],
    custom_edges=[e.__dict__ for e in edges]
)

env = PacketFactoryEnv(graph_config=graph_config)
```

---

## ⚠️ 注意事项

### 1. 时间管理变化
- 旧版：`step_forward(decisions, step_time)` 手动指定时间步长
- 新版：`step(actions)` 自动递增固定时间步长（`time_step`）

如果需要可变时间步长，可以调整 `env.time_step`。

### 2. Agent概念变化
- 旧版：Agent作为决策器，直接传入环境
- 新版：使用Coordinator框架，解耦决策逻辑

迁移建议：将原Agent的`sample()`方法重构为Coordinator的组合：
```python
# 旧版Agent.sample() → 新版Coordinator组合
coordinator = PacketCoordinator(
    job_solver=CustomJobSolver(),      # 从原Agent逻辑提取
    route_solver="graph_dijkstra",      # 路径规划
    assigner=CustomAssigner()           # 从原Agent逻辑提取
)
```

### 3. Callback机制移除
旧版的 `CallbackManager` 被配置系统取代：
- 原 `load_graph` callback → GraphConfig
- 原 `initialize_visualizer` → Metrics系统
- 原 `event_queue` → 环境内置

### 4. 返回值变化
- 旧版 `step_forward()` 无返回值
- 新版 `step()` 返回标准Gym格式：`(obs, rewards, terminated, truncated, info)`

---

## 🎯 兼容性矩阵

| 功能 | 旧版支持 | 新版支持 | 迁移难度 |
|------|---------|---------|---------|
| 基本仿真 | ✅ | ✅ | 🟢 简单 |
| 自定义Graph | ✅ | ✅ | 🟡 中等 |
| 自定义Agent | ✅ | ⚠️ 需重构 | 🔴 困难 |
| 事件系统 | ✅ | ❌ 未实现 | 🔴 困难 |
| 可视化 | ✅ | ⚠️ 需适配 | 🟡 中等 |
| Metrics | ⚠️ 手动 | ✅ 自动 | 🟢 简单 |
| 强化学习 | ❌ | ✅ | 🟢 简单 |

---

## 📚 进一步阅读

- [PacketFactory README](./README.md)
- [快速开始示例](../../experiment/packet_examples/quickstart_packet_factory.py)
- [测试套件](../../test/packet_test/test_packet_factory_refactor.py)
- [Grid Factory文档](../grid_factory/README.md)

---

## 💬 常见问题

### Q: 旧版代码还能用吗？
A: 可以。旧版代码保留在 `packet_factory/packet_factory/` 目录下，新版在 `packet_factory/factory/` 目录。

### Q: 必须迁移到新版吗？
A: 不是必须的，但强烈推荐：
- 新版架构更清晰
- 与grid_factory兼容
- 支持标准RL框架
- 更好的Metrics和可视化

### Q: 迁移需要多久？
A: 取决于代码复杂度：
- 简单脚本：30分钟
- 中等项目：2-4小时
- 复杂系统（自定义Agent/Event）：1-2天

### Q: 遇到问题怎么办？
A: 
1. 查看测试套件：`test/packet_test/test_packet_factory_refactor.py`
2. 参考示例：`experiment/packet_examples/quickstart_packet_factory.py`
3. 对比README中的API文档

---

## ✅ 迁移检查清单

- [ ] 更新所有 `import` 语句
- [ ] 替换环境初始化代码
- [ ] 更新 `reset()` 和 `step()` 调用
- [ ] 替换Agent为Coordinator
- [ ] 更新Graph定义（如有自定义）
- [ ] 添加Metrics监控（可选）
- [ ] 运行测试验证功能
- [ ] 更新可视化代码（如有）
- [ ] 清理旧版依赖

---

## 📧 反馈

如有问题或建议，请联系项目维护者。
