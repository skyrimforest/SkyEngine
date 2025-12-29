# Monitor 测试框架 - 完整使用指南

## 📋 目录

1. [快速开始](#快速开始)
2. [框架概述](#框架概述)
3. [安装和配置](#安装和配置)
4. [基础使用](#基础使用)
5. [高级用法](#高级用法)
6. [预定义场景](#预定义场景)
7. [结果分析和可视化](#结果分析和可视化)
8. [常见问题](#常见问题)

---

## 🚀 快速开始

### 最简单的方式 - 一行命令

```bash
cd /home/wuhao/project/SkyEngine/experiment/monitor_test
python test_monitor.py
```

### 或使用快速启动脚本

```bash
python quick_test.py
```

然后按菜单提示选择：
- `1` - 完整测试（~2-3分钟）
- `2` - 标准测试（~1-2分钟）
- `3` - 迷你测试（~30秒）

### 或查看使用示例

```bash
python examples.py
```

---

## 📚 框架概述

### 架构图

```
MonitorTestFramework
│
├─ 测试执行层
│  ├─ 环境创建 (GridFactoryEnv)
│  ├─ Monitor应用 (MetricsMonitorFactory)
│  ├─ 数据收集 (步长和总体指标)
│  └─ 异常处理
│
├─ 数据分析层
│  ├─ 统计计算
│  ├─ 数据聚合
│  └─ 趋势分析
│
├─ 可视化层
│  ├─ 时间序列图表
│  ├─ 对比分析图表
│  └─ 热力图和分布图
│
└─ 输出层
   ├─ JSON格式
   ├─ CSV格式
   ├─ 文本报告
   └─ PNG图表
```

### 核心功能

| 功能 | 描述 |
|-----|------|
| **多Monitor支持** | 支持7种不同的Monitor |
| **灵活配置** | 可定制环境和测试参数 |
| **自动分析** | 自动数据收集和统计 |
| **可视化** | 自动生成分析图表 |
| **报告导出** | 生成详细的文本和JSON报告 |
| **场景预设** | 预定义的测试场景 |

---

## 🔧 安装和配置

### 环境要求

```bash
# Python版本
python >= 3.8

# 核心依赖
numpy
pandas
matplotlib (用于可视化)

# SkyEngine依赖
sky_executor
sky_logs
pogema
```

### 检查环境

```python
from experiment.monitor_test.test_monitor import MonitorTestFramework
from experiment.monitor_test.test_config import list_monitors

# 列出所有可用的Monitor
monitors = list_monitors()
print(f"可用Monitor: {len(monitors)}")
for m in monitors:
    print(f"  - {m}")
```

---

## 📖 基础使用

### 1. 创建框架实例

```python
from experiment.monitor_test.test_monitor import MonitorTestFramework

# 创建框架（默认测试所有Monitor）
framework = MonitorTestFramework()
```

### 2. 运行测试

```python
# 运行测试
framework.run_tests(
    num_steps=200,      # 环境运行步数
    grid_size=32,       # 网格大小（32x32）
    num_agents=4        # 代理数量
)
```

### 3. 分析和可视化

```python
# 分析并生成可视化
framework.analyze_and_visualize()
```

### 4. 导出结果

```python
# 导出测试结果
framework.export_results(output_dir="/tmp/monitor_test_results")
```

### 完整示例

```python
from experiment.monitor_test.test_monitor import MonitorTestFramework

# 创建和运行
framework = MonitorTestFramework()
framework.run_tests(num_steps=150, grid_size=32, num_agents=4)
framework.analyze_and_visualize()
framework.export_results()

print("✅ 测试完成！")
```

---

## 🎯 高级用法

### 1. 选择特定Monitor

```python
# 只测试某些Monitor
monitors = [
    "blockage_monitor",
    "performance_monitor",
    "throughput_monitor"
]
framework = MonitorTestFramework(monitors_to_test=monitors)
framework.run_tests(num_steps=200)
```

### 2. 使用预定义场景

```python
from experiment.monitor_test.test_config import get_scenario

# 获取快速测试场景
scenario = get_scenario("quick_test")
config = scenario.config

framework = MonitorTestFramework(monitors_to_test=config['monitors'])
framework.run_tests(
    num_steps=config['num_steps'],
    grid_size=config['grid_size'],
    num_agents=config['num_agents']
)
```

### 3. 使用Monitor分组

```python
from experiment.monitor_test.test_config import get_monitor_group

# 获取性能监视器分组
perf_monitors = get_monitor_group("performance")
framework = MonitorTestFramework(monitors_to_test=perf_monitors)
framework.run_tests(num_steps=200)
```

### 4. 批量测试多个场景

```python
from experiment.monitor_test.test_config import list_scenarios

# 列出所有场景
scenarios = list_scenarios()
for scenario_name, description in scenarios.items():
    print(f"{scenario_name}: {description}")

# 运行多个场景
for scenario_name in ["quick_test", "performance_test"]:
    print(f"\n运行: {scenario_name}")
    scenario = get_scenario(scenario_name)
    config = scenario.config
    
    framework = MonitorTestFramework(monitors_to_test=config['monitors'])
    framework.run_tests(**config)
```

### 5. 自定义分析

```python
# 继承框架并自定义分析逻辑
class CustomAnalyzer(MonitorTestFramework):
    def _analyze_monitor(self, monitor_name, metrics_data):
        # 自定义分析逻辑
        print(f"自定义分析: {monitor_name}")
        super()._analyze_monitor(monitor_name, metrics_data)

# 使用
analyzer = CustomAnalyzer()
analyzer.run_tests(num_steps=100)
```

---

## 📊 预定义场景

### 场景列表

#### 1. smoke_test (冒烟测试)
```yaml
用途: 快速验证基本功能
耗时: ~10秒
配置:
  - Monitor数: 2
  - 步数: 30
  - 网格: 16×16
  - 代理: 2
```

#### 2. quick_test (快速测试) ⭐ 推荐
```yaml
用途: 验证主要功能
耗时: ~1-2分钟
配置:
  - Monitor数: 4
  - 步数: 100
  - 网格: 32×32
  - 代理: 4
```

#### 3. standard_test (标准测试)
```yaml
用途: 完整的功能验证
耗时: ~2-3分钟
配置:
  - Monitor数: 6
  - 步数: 200
  - 网格: 32×32
  - 代理: 4
```

#### 4. full_test (完整测试)
```yaml
用途: 测试所有Monitor
耗时: ~5-8分钟
配置:
  - Monitor数: 7
  - 步数: 300
  - 网格: 48×48
  - 代理: 8
```

#### 5. stress_test (压力测试)
```yaml
用途: 大规模测试
耗时: ~10-15分钟
配置:
  - Monitor数: 4
  - 步数: 500
  - 网格: 64×64
  - 代理: 16
```

### 使用场景

```python
from experiment.monitor_test.test_config import get_scenario

# 快速测试
scenario = get_scenario("quick_test")
```

---

## 📈 结果分析和可视化

### 自动生成的文件

运行测试后，会自动生成：

```
/tmp/monitor_test_results/
├── monitor_test_results.json      # JSON格式的详细结果
├── monitor_test_report.txt        # 文本格式的报告
├── blockage_monitor_timeseries.png         # 时间序列图表
├── performance_monitor_timeseries.png      # 时间序列图表
├── monitor_comparison.png         # Monitor对比图表
└── ... (其他Monitor的图表)
```

### 手动分析结果

```python
# 分析框架的结果
for monitor_name, result in framework.results.items():
    print(f"{monitor_name}:")
    print(f"  - 状态: {result['status']}")
    print(f"  - 执行步数: {result.get('steps_executed')}")
    
    metrics = result.get('metrics', {})
    if metrics:
        print(f"  - 指标数: {len(metrics)}")
        for key in list(metrics.keys())[:3]:
            print(f"    - {key}: {metrics[key]}")
```

### 访问测试数据

```python
# 访问原始指标数据
for monitor_name, data in framework.metrics_data.items():
    step_metrics = data['step_metrics']
    overall_metrics = data['overall_metrics']
    
    print(f"{monitor_name}: {len(step_metrics)} 步指标")
```

---

## ❓ 常见问题

### Q1: 导入错误 - "No module named 'sky_executor'"

**A**: 确保在正确的目录运行：
```bash
cd /home/wuhao/project/SkyEngine
python -m experiment.monitor_test.test_monitor
```

### Q2: 如何加速测试？

**A**: 减少步数和网格大小：
```python
framework.run_tests(
    num_steps=50,      # 从200改为50
    grid_size=16,      # 从32改为16
    num_agents=2       # 从4改为2
)
```

### Q3: Monitor没有输出结果？

**A**: 检查Monitor是否在MetricsMonitorFactory中注册。查看框架返回的错误信息。

### Q4: 图表保存位置？

**A**: 默认在 `/tmp/` 目录。可通过以下方式自定义：
```python
framework.export_results(output_dir="/home/user/my_results")
```

### Q5: 如何只测试一个Monitor？

**A**: 
```python
framework = MonitorTestFramework(monitors_to_test=["blockage_monitor"])
framework.run_tests(num_steps=200)
```

### Q6: 如何保存更详细的日志？

**A**: 修改logging配置或查看详细报告：
```python
framework.export_results()
# 查看生成的 monitor_test_report.txt
```

### Q7: 测试失败如何调试？

**A**: 查看错误信息和详细报告：
```python
for monitor, result in framework.results.items():
    if result['status'] != 'success':
        print(f"❌ {monitor}: {result.get('error')}")
```

---

## 📚 文件说明

| 文件 | 说明 |
|-----|------|
| `test_monitor.py` | 核心测试框架实现 |
| `test_config.py` | 配置和预定义场景 |
| `quick_test.py` | 快速启动脚本 |
| `examples.py` | 10个使用示例 |
| `__init__.py` | 包初始化文件 |
| `README.md` | 简明使用指南（本文档） |

---

## 🔗 相关资源

- 完整框架: [test_monitor.py](test_monitor.py)
- 配置文件: [test_config.py](test_config.py)
- 使用示例: [examples.py](examples.py)
- 快速启动: [quick_test.py](quick_test.py)

---

## 📞 支持

如遇到问题，请：

1. 查看本指南的"常见问题"部分
2. 运行示例代码了解用法
3. 检查详细的测试报告
4. 查看框架输出的错误信息

---

**版本**: 1.0.0  
**最后更新**: 2025-12-29  
**作者**: AI Assistant
