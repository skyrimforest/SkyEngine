# PacketFactory 可视化器使用指南

## 📊 概述

`PacketFactoryVisualizer` 是一个强大的可视化监控工具，用于实时跟踪和分析 PacketFactory 环境的运行状态。它遵循 `grid_factory` 的 `BaseMetricsMonitor` 模式，提供美观的工厂布局图、AGV轨迹、拥堵热力图等。

## 🎯 主要功能

1. **工厂布局可视化** - 显示图结构、节点、机器、AGV位置
2. **AGV轨迹追踪** - 记录并绘制所有AGV的完整运动路径
3. **拥堵热力图** - 识别瓶颈节点和高流量区域
4. **边流量统计** - 分析路径使用频率
5. **任务完成时间线** - 跟踪Job和Task的完成情况
6. **自动保存** - 定期保存快照和最终报告到 `sky_logs` 目录

## 🚀 快速开始

### 基本使用

```python
from sky_executor.packet_factory.factory import (
    PacketFactoryEnv,
    PacketFactoryVisualizer
)

# 创建环境
env = PacketFactoryEnv()

# 包装可视化器
visualizer = PacketFactoryVisualizer(env, save_interval=50)

# 运行仿真
obs, info = visualizer.reset(seed=42)

for step in range(200):
    actions = {...}  # 你的决策策略
    obs, rewards, terminated, truncated, info = visualizer.step(actions)

# 保存最终报告
visualizer.save_final_report()
```

### 输出目录结构

```
sky_logs/renders/packet_factory/
├── run_0001/
│   ├── factory_layout.png          # 工厂静态布局
│   ├── state_step_0050.png         # 第50步状态快照
│   ├── state_step_0100.png         # 第100步状态快照
│   ├── final_report.png            # 最终综合报告
│   └── statistics.json             # 数值统计数据
├── run_0002/
│   └── ...
```

## 📈 可视化图表说明

### 1. factory_layout.png - 工厂布局

显示内容：
- **节点**：不同颜色表示不同类型
  - 红色：Machine（机器节点）
  - 蓝色：Waypoint（路径点）
  - 橙色：Warehouse（仓库）
  - 紫色：Parking（停车位）
- **边**：灰色线条表示路径连接
  - 实线：双向边
  - 箭头：单向边
- **机器标注**：红色边框的白色标签
- **AGV初始位置**：绿色三角形

### 2. state_step_XXXX.png - 状态快照（4子图）

#### 子图1：AGV轨迹
- 显示所有AGV的历史轨迹
- 不同颜色区分不同AGV
- 三角形标记当前位置

#### 子图2：节点拥堵热力图
- 颜色强度表示平均拥堵度
  - 黄色：低拥堵
  - 橙色：中等拥堵
  - 红色：高拥堵
- 数字显示平均AGV数量

#### 子图3：边流量图
- 线宽表示流量大小
- 蓝色深度表示使用频率

#### 子图4：任务完成时间线
- 柱状图：Task完成分布
- 绿色菱形：Job完成时刻

### 3. final_report.png - 最终报告（5子图）

#### 子图1：完整AGV轨迹
- 所有AGV的完整运动路径
- 图例标注每个AGV

#### 子图2：节点访问次数
- 柱状图显示每个节点被访问的总次数
- 红色：Machine节点
- 蓝色：其他节点

#### 子图3：拥堵热力图
- 与状态快照中的热力图类似
- 但基于整个仿真周期的数据

#### 子图4：Top 10 最繁忙的边
- 水平柱状图
- 显示流量最大的10条边

#### 子图5：详细时间线
- 蓝色曲线：Task累计完成数量
- 绿色星标：Job完成时刻

### 4. statistics.json - 统计数据

JSON格式的数值数据：

```json
{
  "simulation": {
    "total_steps": 200,
    "final_time": 145.3,
    "completed_jobs": 5,
    "total_jobs": 10
  },
  "agv_statistics": {
    "0": {
      "total_distance": 234.5,
      "loaded_distance": 156.2,
      "empty_distance": 78.3,
      "completed_tasks": 8
    }
  },
  "machine_statistics": {
    "0": {
      "utilization": 0.85,
      "processed_ops": 12,
      "node_id": 5
    }
  },
  "node_statistics": {
    "visit_counts": {"0": 23, "1": 45, ...},
    "avg_congestion": {"0": 0.5, "1": 1.2, ...}
  },
  "edge_statistics": {
    "busiest_edges": [
      {"from": 0, "to": 1, "count": 56},
      ...
    ]
  }
}
```

## ⚙️ 配置选项

### save_interval

控制保存状态快照的频率：

```python
# 每50步保存一次（默认）
visualizer = PacketFactoryVisualizer(env, save_interval=50)

# 每10步保存一次（更频繁）
visualizer = PacketFactoryVisualizer(env, save_interval=10)

# 不保存中间状态（只保存最终报告）
visualizer = PacketFactoryVisualizer(env, save_interval=999999)
```

## 📝 完整示例

### 示例1：基础可视化

```python
from sky_executor.packet_factory.factory import (
    PacketFactoryEnv,
    PacketFactoryVisualizer,
    GraphConfig,
    MachineConfig,
    JobConfig,
    AGVConfig,
)

# 配置
graph_config = GraphConfig(layout="grid", grid_width=6, grid_height=5)
machine_config = MachineConfig(num_machines=4)
job_config = JobConfig(num_jobs=8, num_operations_range=(2, 4))
agv_config = AGVConfig(num_agvs=3, speed=2.0)

# 创建环境
env = PacketFactoryEnv(
    graph_config=graph_config,
    machine_config=machine_config,
    job_config=job_config,
    agv_config=agv_config,
    max_steps=300
)

# 包装可视化器
visualizer = PacketFactoryVisualizer(env, save_interval=50)

# 运行
obs, info = visualizer.reset(seed=42)

for step in range(200):
    actions = {...}  # 你的策略
    obs, rewards, terminated, truncated, info = visualizer.step(actions)
    
    if all(terminated.values()):
        break

# 保存报告
visualizer.save_final_report()

print(f"Visualization saved to: {visualizer.run_dir}")
```

### 示例2：自定义圆形布局

```python
import numpy as np
from sky_executor.packet_factory.factory.Utils.structure import Node, Edge

# 创建圆形节点
num_nodes = 12
radius = 10.0
custom_nodes = []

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

# 使用自定义图
graph_config = GraphConfig(layout="custom", custom_nodes=custom_nodes, custom_edges=custom_edges)

env = PacketFactoryEnv(graph_config=graph_config, ...)
visualizer = PacketFactoryVisualizer(env)

# ... 运行仿真 ...
```

### 示例3：只保存最终报告

```python
# 设置很大的save_interval，避免中间保存
visualizer = PacketFactoryVisualizer(env, save_interval=999999)

obs, info = visualizer.reset()

# 运行完整仿真
for step in range(500):
    actions = {...}
    obs, rewards, terminated, truncated, info = visualizer.step(actions)

# 只保存最终报告
visualizer.save_final_report()
```

## 🔧 API 参考

### PacketFactoryVisualizer

```python
class PacketFactoryVisualizer(BaseMetricsMonitor):
    def __init__(self, env, save_interval: int = 50):
        """
        Args:
            env: PacketFactoryEnv 环境实例
            save_interval: 每隔多少步保存一次状态图
        """
    
    def reset(self, seed=None, options=None):
        """重置环境并清空历史数据"""
    
    def step(self, actions):
        """执行一步并记录数据"""
    
    def save_final_report(self):
        """保存最终综合报告（在仿真结束时调用）"""
    
    def get_metrics(self) -> dict:
        """获取当前指标"""
```

### 属性

- `run_id`: 当前运行的ID
- `run_dir`: 输出目录路径（Path对象）
- `step_count`: 当前步数
- `agv_trajectories`: AGV轨迹字典
- `node_visit_count`: 节点访问计数
- `edge_flow_count`: 边流量计数
- `node_congestion`: 节点拥堵历史

## 🎨 可视化样式

可视化器使用 matplotlib 和 seaborn，默认样式：

- **颜色方案**：
  - Machine: `#E74C3C` (红色)
  - Waypoint: `#3498DB` (蓝色)
  - Warehouse: `#F39C12` (橙色)
  - Parking: `#9B59B6` (紫色)
  - AGV: 绿色

- **图表尺寸**：
  - Layout图: 14x12 inches
  - 状态快照: 18x16 inches
  - 最终报告: 20x14 inches

- **分辨率**：
  - Layout图: 300 DPI
  - 状态快照: 200 DPI
  - 最终报告: 300 DPI

## ❓ 常见问题

### Q: 如何禁用可视化？
A: 如果 matplotlib 不可用，可视化器会自动禁用绘图功能，但仍会记录数据。

### Q: 如何调整图表样式？
A: 可以修改 `PacketFactoryVisualizer.py` 中的颜色和尺寸常量。

### Q: 可视化会影响性能吗？
A: 中间保存会略微影响速度。设置大的 `save_interval` 或只保存最终报告可减少开销。

### Q: 如何分析瓶颈？
A: 查看 `final_report.png` 中的：
1. 拥堵热力图 - 识别拥堵节点
2. Top 10边 - 找到过载路径
3. 机器利用率 - 检查负载均衡

### Q: 如何导出动画？
A: 当前版本不支持GIF动画，但可以使用外部工具将状态快照合成视频：
```bash
ffmpeg -framerate 2 -pattern_type glob -i 'state_step_*.png' -c:v libx264 animation.mp4
```

## 📚 更多资源

- **完整示例**: `experiment/packet_examples/visualizer_example.py`
- **快速测试**: `test_visualizer_quick.py`
- **PacketFactory文档**: `sky_executor/packet_factory/README.md`
- **BaseMetricsMonitor**: `sky_executor/grid_factory/factory/Metrics/BaseMetricsMonitor.py`

## 📞 技术支持

如有问题，请参考：
1. PacketFactory README
2. 示例代码
3. BaseMetricsMonitor文档

---

*最后更新：2025-12-10*
