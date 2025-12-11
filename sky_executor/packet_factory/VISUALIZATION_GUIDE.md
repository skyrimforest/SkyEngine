# PacketFactory 可视化系统使用指南

## 📊 已实现的可视化方案

### 1. **Plotly交互式可视化** ⭐推荐⭐
**特点：**
- ✅ 不依赖matplotlib
- ✅ 生成交互式HTML，浏览器查看
- ✅ 支持缩放、平移、悬停查看详情
- ✅ AGV速度用颜色编码（蓝色=慢，红色=快）
- ✅ 支持曲线路径（贝塞尔曲线、圆弧）
- ✅ 动画轨迹回放

**输出位置：** `sky_logs/renders/packet_factory_plotly/run_XXXX/`

**文件说明：**
- `factory_layout_interactive.html` - 主工厂布局（交互式）
- `snapshot_step_XXXX.html` - 仿真过程快照
- `trajectory_animation.html` - AGV轨迹动画
- `statistics.json` - 统计数据

**如何查看：**
```bash
# 方法1：直接双击HTML文件
# 方法2：用浏览器打开
start sky_logs/renders/packet_factory_plotly/run_0003/factory_layout_interactive.html
```

### 2. **高级工厂可视化（matplotlib 3D）**
**特点：**
- ✅ 3D等轴投影机器图标
- ✅ 阴影和立体效果
- ✅ 专业工厂仿真风格
- ✅ 拥堵热力图叠加
- ✅ 机器状态时间线

**输出位置：** `sky_logs/renders/packet_factory_advanced/run_XXXX/`

**文件说明：**
- `factory_layout_advanced.png` - 专业3D布局
- `snapshot_step_XXXX.png` - 状态快照（4子图）
- `statistics.json` - 统计数据

### 3. **基础可视化（matplotlib 2D）**
**特点：**
- ✅ 简单清晰的2D视图
- ✅ AGV轨迹追踪
- ✅ 节点拥堵热力图
- ✅ 边流量分析

**输出位置：** `sky_logs/renders/packet_factory/run_XXXX/`

---

## 🚀 快速开始

### 使用Plotly可视化（推荐）

```python
from sky_executor.packet_factory.factory import (
    PacketFactoryEnv,
    GraphConfig,
    MachineConfig,
    JobConfig,
    AGVConfig,
)
from sky_executor.packet_factory.factory.Metrics.PlotlyFactoryVisualizer import PlotlyFactoryVisualizer

# 创建环境
env = PacketFactoryEnv(
    graph_config=GraphConfig(layout="grid", grid_width=6, grid_height=5),
    machine_config=MachineConfig(num_machines=4),
    job_config=JobConfig(num_jobs=8),
    agv_config=AGVConfig(
        num_agvs=5,
        speed_distribution="uniform",  # 不同速度
        speed_range=(1.0, 3.0)
    )
)

# 创建Plotly可视化器
visualizer = PlotlyFactoryVisualizer(env, save_interval=25)

# 运行仿真
obs, info = visualizer.reset()

for step in range(100):
    actions = {'job_actions': {}, 'assign_actions': {}, 'agent_actions': {}}
    obs, rewards, terminated, truncated, info = visualizer.step(actions)

# 保存报告
visualizer.save_final_report()

# 打开HTML查看
import os
os.system(f"start {visualizer.run_dir}/factory_layout_interactive.html")
```

---

## 🎨 AGV速度配置

### 1. 所有AGV相同速度（默认）
```python
agv_config = AGVConfig(
    num_agvs=3,
    speed=2.0  # 所有AGV速度2.0 m/s
)
```

### 2. 均匀分布速度
```python
agv_config = AGVConfig(
    num_agvs=5,
    speed_distribution="uniform",
    speed_range=(1.0, 3.0)  # 随机分配1.0-3.0之间
)
```

### 3. 高斯分布速度
```python
agv_config = AGVConfig(
    num_agvs=10,
    speed_distribution="gaussian",
    speed_mean=2.0,    # 均值
    speed_std=0.5      # 标准差
)
```

### 4. 自定义每个AGV速度
```python
agv_config = AGVConfig(
    num_agvs=4,
    custom_speeds=[1.5, 2.0, 2.5, 1.0]  # 手动指定每个AGV
)
```

---

## 🛣️ 曲线路径配置

### 创建带曲线的自定义图

```python
from sky_executor.packet_factory.factory import GraphConfig

# 方式1：使用圆弧路径
custom_edges = [
    {
        'edge_id': 0,
        'from_node': 0,
        'to_node': 1,
        'path_type': 'arc',
        'curvature': 0.3  # -1到1，0为直线
    }
]

# 方式2：使用贝塞尔曲线
custom_edges = [
    {
        'edge_id': 1,
        'from_node': 1,
        'to_node': 2,
        'path_type': 'bezier',
        'control_points': [(50.0, 50.0)]  # 控制点坐标
    }
]

graph_config = GraphConfig(
    layout="custom",
    custom_nodes=[...],
    custom_edges=custom_edges
)
```

---

## 📈 可视化功能对比

| 功能 | Plotly | 高级matplotlib | 基础matplotlib |
|-----|--------|--------------|--------------|
| 交互式 | ✅ | ❌ | ❌ |
| 浏览器查看 | ✅ | ❌ | ❌ |
| 3D效果 | ✅ | ✅ | ❌ |
| 速度颜色编码 | ✅ | ❌ | ❌ |
| 曲线路径 | ✅ | ⚠️ | ⚠️ |
| 动画 | ✅ | ❌ | ❌ |
| 悬停查看详情 | ✅ | ❌ | ❌ |
| 缩放/平移 | ✅ | ❌ | ❌ |

---

## 📝 示例脚本

### 运行Plotly可视化测试
```bash
python test_plotly_visualizer.py
```
**输出：** 交互式HTML文件 + 动画

### 运行高级3D可视化测试
```bash
python test_advanced_visualizer.py
```
**输出：** 高分辨率PNG图像

### 运行基础可视化测试
```bash
python test_visualizer_quick.py
```
**输出：** 标准PNG图像

---

## 🌐 在浏览器中查看

1. **Windows:**
   ```powershell
   start sky_logs/renders/packet_factory_plotly/run_0003/factory_layout_interactive.html
   ```

2. **Linux/Mac:**
   ```bash
   open sky_logs/renders/packet_factory_plotly/run_0003/factory_layout_interactive.html
   # 或
   xdg-open sky_logs/renders/packet_factory_plotly/run_0003/factory_layout_interactive.html
   ```

3. **Python:**
   ```python
   import webbrowser
   webbrowser.open('sky_logs/renders/packet_factory_plotly/run_0003/factory_layout_interactive.html')
   ```

---

## 💡 提示

1. **Plotly可视化最适合：**
   - 探索性分析（需要交互）
   - 演示展示（美观、专业）
   - 不同速度AGV的对比

2. **高级matplotlib适合：**
   - 论文配图（高质量PNG）
   - 专业报告
   - 需要3D立体效果

3. **基础matplotlib适合：**
   - 快速验证
   - 调试
   - 简单场景

---

## 🔧 故障排除

### Plotly未安装
```bash
pip install plotly kaleido
```

### 浏览器无法打开HTML
- 检查文件路径是否正确
- 尝试手动双击HTML文件
- 确保浏览器支持JavaScript

### 可视化质量不佳
- 增加图表尺寸：`fig.update_layout(width=1600, height=1200)`
- 调整DPI（matplotlib）：`plt.savefig(..., dpi=300)`
- 使用更大的marker size

---

## 📧 技术支持

- 项目：SkyEngine
- 模块：PacketFactory
- 文档：`sky_executor/packet_factory/README.md`

**最后更新：** 2025-12-10
