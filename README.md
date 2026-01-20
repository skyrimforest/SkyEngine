# TianGong 天工 - 柔性制造仿真调度一体化解决方案

[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](https://github.com/nju-dislab/SkyEngine)
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-orange.svg)](LICENSE)

## 概述

天工系统（SkyEngine）是面向智能制造领域打造的数字化协同平台，深度融合虚拟仿真技术与实际生产调度能力，为柔性制造环境提供**全流程数字化解决方案**。系统通过高精度仿真验证与智能调度编排的闭环协同，帮助制造企业实现从工艺设计到生产执行的全链路优化。

![](/docs/pics/tiangong_logo.png)

## 📦 版本说明

### v1.0.0 - 首个正式发布版

**发布日期**: 2026-01-19

**主要特性**:
- ✅ 完整的Grid Factory仿真环境支持
- ✅ Packet Factory代理架构实现
- ✅ 多种智能调度算法集成（贪心、优先级、双塔模型）
- ✅ 实时监控与可视化系统
- ✅ AGV路径规划与冲突处理
- ✅ JobShop调度问题求解器
- ✅ 模块化组件架构，支持自定义扩展

## 🚀 快速开始

### 环境要求

- Python 3.8+
- Node.js 16+ (用于前端)
- Windows/Linux/macOS

### 安装步骤

1. **克隆仓库**
```bash
git clone https://github.com/nju-dislab/SkyEngine.git
cd SkyEngine
```

2. **安装Python依赖**
```bash
pip install -r requirements.txt
```

3. **安装前端依赖**
```bash
cd frontend
npm install
cd ..
```

### 启动服务

```bash
# 启动完整服务（前端+后端）
python start.py --server_type grid --backend_port 9000 --frontend_port 3000 --dev_mode 0

# 参数说明：
# --server_type: 后端服务类型 [grid, packet]
# --backend_port: 后端端口号，默认 8000
# --frontend_port: 前端端口号，默认 5173
# --dev_mode: 开发模式，1=开发模式，0=生产模式
```

服务启动后，访问 `http://localhost:3000` 即可使用系统。

## 📁 项目结构

```
SkyEngine/
├── application/backend/      # 后端核心模块
│   └── core/                # 核心代理类
│       ├── BaseFactoryProxy.py
│       ├── GridFactoryProxy.py
│       ├── StaticFactoryProxy.py
│       └── PacketFactoryProxy.py
├── sky_executor/            # 执行引擎
│   ├── grid_factory/        # Grid工厂实现
│   │   ├── factory/         # 工厂核心逻辑
│   │   │   ├── Agent/       # 智能体（SKY_GPT, STAR等）
│   │   │   ├── Component/   # 组件（分配器、监控器等）
│   │   │   └── Metrics/     # 指标监控
│   │   └── factory_template/# 工厂模板
│   ├── packet_factory/      # Packet工厂实现
│   ├── utils/               # 工具类
│   │   ├── event/           # 事件系统
│   │   ├── call_back/       # 回调机制
│   │   └── registry/        # 注册机制
│   └── factory_template/    # 工厂模板
├── dataset/                 # 数据集
│   ├── JSPLIB-master/       # JobShop标准测试集
│   └── map_dataset/         # 地图数据集
├── docs/                    # 文档
│   ├── packet_factory_design/  # Packet工厂设计文档
│   ├── private_docs/           # 内部文档
│   └── implement/             # 实现指南
├── test/                    # 测试代码
│   ├── job_solver_test/      # JobShop求解器测试
│   ├── packet_test/          # Packet工厂测试
│   ├── pogema_test/          # POGEMA测试
│   └── learn_test/           # 学习测试
├── config/                  # 配置文件
├── requirements.txt         # Python依赖
└── start.py                # 启动脚本
```

## 🎯 核心组件

### 1. 虚拟仿真平台

#### 功能特性
- **数字孪生**：1:1构建工厂物理空间的虚拟映射，支持设备/产线/物流的数字建模
- **动态工艺仿真**：可视化验证复杂工艺路径，自动检测产线冲突与瓶颈
- **多场景模拟**：支持产能评估、换线模拟、异常工况推演等20+仿真场景
- **数据驱动优化**：基于历史数据与AI算法实现工艺参数自动调优

#### 技术亮点
☁️ 云端高性能计算引擎支持大规模并行仿真  
📊 实时数据看板呈现设备OEE、产能利用率等关键指标  
🔧 模块化组件库支持快速搭建新产线模型  

### 2. 智能调度系统

#### 核心能力
- **多目标优化**：在交货期、设备负载、能耗等约束条件下实现最优排程
- **动态响应机制**：实时感知设备状态变化，自动触发调度策略调整
- **跨系统集成**：与MES/WMS/ERP等系统无缝对接，支持工单自动分解与资源分配
- **人机协同**：提供可视化排程界面与AI建议的双向交互

#### 算法体系
🚀 混合调度引擎 = 深度学习模型 + 强化学习算法 + 规则引擎  
📈 在线负反馈调度循环：持续吸收生产数据优化决策模型  

### 3. Packet Factory 代理架构

Packet Factory 是系统的核心代理架构，提供灵活的工厂模拟能力：

- **事件驱动**：基于事件队列的异步处理机制
- **组件化设计**：可插拔的Agent、Component、Callback系统
- **状态持久化**：支持工厂状态的保存与恢复
- **可视化支持**：内置可视化工具，实时展示仿真过程

详细文档请参考：[Packet Factory 设计文档](docs/packet_factory_design/)

## 📊 支持的数据集

### JSPLIB 数据集
系统内置了完整的JSPLIB标准测试集，包含：
- **abz系列**: abz5-9 (中等规模)
- **ft系列**: ft06, ft10, ft20 (经典测试)
- **la系列**: la01-15, la22, la26, la35-38 (大规模)
- **orb系列**: orb06-09 (开放车间)
- **swv系列**: swv02-18 (超大规模)
- **ta系列**: ta01-02 (测试用例)

### 地图数据集
- **MovingAI**: 经典路径规划测试地图
- **Puzzles**: 迷宫类测试场景

## 🔧 核心功能模块

### 1. 分配器 (Assigner)
- `LoadBalanceAssigner`: 负载均衡分配
- `NearestAssigner`: 最近邻分配
- `RandomAssigner`: 随机分配

### 2. 监控器 (Metrics)
- `CongestionHeatmapMonitor`: 拥堵热力图监控
- `JobDueMonitor`: 工期监控
- `MapHeatMonitor`: 地图热力监控
- `BaseMetricsMonitor`: 基础指标监控

### 3. 智能体 (Agent)
- **SKY_GPT**: 基于GPT的智能调度模型
- **STAR**: 双塔架构调度模型
- **DSSM**: 深度语义匹配模型
- **Starjob**: JobShop专用求解器

### 4. 回调机制 (Callback)
- `EnvVisualizer`: 环境可视化
- `EventQueue`: 事件队列管理
- `Timer`: 计时器
- `EnvMapLoader`: 地图加载器

## 📖 使用示例

### 基础使用

```python
from sky_executor.grid_factory.factory.grid_factory import GridFactory

# 创建工厂实例
factory = GridFactory(
    config_path="config/factory_config.yaml",
    assigner_type="nearest",  # 使用最近邻分配器
    agent_type="greedy"       # 使用贪心智能体
)

# 运行仿真
result = factory.run()
print(f"完成时间: {result.makespan}")
```

### 自定义组件

```python
from sky_executor.utils.registry import Registry

# 注册自定义分配器
@Registry.register_assigner("custom_assigner")
class CustomAssigner:
    def assign(self, jobs, machines):
        # 自定义分配逻辑
        pass
```

### 使用回调

```python
from sky_executor.utils.call_back.base_callback import EnvVisualizer

# 添加可视化回调
factory.add_callback(EnvVisualizer(output_dir="./visualizations"))
```

## 🧪 测试

运行测试套件：

```bash
# 运行所有测试
pytest test/

# 运行特定测试
pytest test/job_solver_test/test_solver.py

# 运行Packet Factory测试
pytest test/packet_test/test_packet_factory_refactor.py
```

## 📚 文档

- [Packet Factory 设计文档](docs/packet_factory_design/)
- [实现指南](docs/implement/)
- [指标监控使用说明](docs/MONITOR_METRICS_USAGE.md)
- [状态持久化分析](docs/STATE_PERSISTENCE_ANALYSIS.md)

## 🤝 贡献指南

欢迎贡献代码、报告问题或提出改进建议！

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 📞 联系我们

**南京大学计算机学院 Dislab 团队**

📧 邮箱: njuskyrim@qq.com  
📞 电话: 025-89682869  
🌐 官网: https://dislab.nju.edu.cn

---

## 🌟 致谢

感谢所有为本项目做出贡献的开发者和研究人员！

## 📜 更新日志

### [1.0.0] - 2026-01-19
#### 新增
- 首个正式版本发布
- 完整的Grid Factory仿真环境
- Packet Factory代理架构
- 多种智能调度算法
- 实时监控与可视化系统
- AGV路径规划功能
- JobShop调度求解器
- 完整的测试套件

#### 修复
- 修复指标单位不匹配问题
- 修复AGV约束处理bug
- 优化状态持久化机制

#### 文档
- 添加完整的设计文档
- 添加使用示例
- 添加API文档
