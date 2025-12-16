# 数据可视化模块 - 使用指南

## 📋 概述

`Analysis` 模块提供三个主要的数据分析和可视化函数，用于处理实验结果数据并生成专业级别的图表和统计报告。

---

## 🎯 核心函数

### 1. `generate_makespan_comparison()` - Makespan对比分析

**功能**: 生成调度方法的性能对比图表（包含绝对值和相对改进）

**输入数据格式**:

```python
# DataFrame 结构示例
df = pd.DataFrame({
    'n_jobs': [5, 5, 10, 10, ...],
    'n_machines': [3, 3, 5, 5, ...],
    'method': ['best', 'greedy', 'best', 'greedy', ...],
    'makespan': [150.5, 165.3, 320.2, 340.1, ...],
    'seed': [0, 0, 0, 0, ...]
})

# 方法列表
job_solver_methods = ['best', 'greedy']

# 配置列表
benchmark_configs = [
    {'name': 'Small', 'n_jobs': 5, 'n_machines': 3, ...},
    {'name': 'Medium', 'n_jobs': 10, 'n_machines': 5, ...},
]
```

**调用示例**:

```python
from experiment.pre_experiment.Analysis import generate_makespan_comparison

chart_path = generate_makespan_comparison(
    df=results_df,
    job_solver_methods=['best', 'greedy'],
    benchmark_configs=my_configs,
    output_dir='./results'
)
```

**输出图表说明**:

```
┌─────────────────────────────────────────────────────────────┐
│              Makespan Comparison Across Methods              │
├──────────────────────────┬──────────────────────────────────┤
│   左图: Makespan柱状图   │   右图: 相对改进百分比           │
│                         │                                  │
│  每个问题规模有多个柱子  │  基准: job_solver_methods[0]    │
│  （每个方法一种颜色）    │  公式: ((b-m)/b)*100            │
│  越低越好              │  绿色=改进, 红色=退化           │
└──────────────────────────┴──────────────────────────────────┘
```

**关键指标解读**:
- **Makespan**: 完成时间，越低越好 ⬇️
- **Improvement %**: 相对基准的改进幅度，越高越好 ⬆️

---

### 2. `generate_metrics_timeseries()` - Metrics时间序列分析

**功能**: 生成指标随实验变化的趋势分析图表（4个子图）

**输入数据格式**:

```python
# metrics_data 结构示例
metrics_data = {
    'best': [
        {
            'n_jobs': 5,
            'n_machines': 3,
            'seed': 0,
            'metrics': {
                'JobTimeMonitor': {
                    'makespan': 150.5,
                    'flow_time': 200.3,
                    ...
                },
                'JobLoadMonitor': {
                    'avg_machine_utilization': 0.85,
                    ...
                },
                'AGVMetricsMonitor': {
                    'total_agv_travel_time': 200.0,
                    'avg_waiting_time': 5.2,
                    ...
                }
            }
        },
        # 更多实验数据...
    ],
    'greedy': [...]
}
```

**调用示例**:

```python
from experiment.pre_experiment.Analysis import generate_metrics_timeseries
import json

# 从JSON文件加载
with open('metrics_data.json', 'r') as f:
    metrics_data = json.load(f)

# 生成图表
chart_paths = generate_metrics_timeseries(metrics_data, './results')
print(f"生成 {len(chart_paths)} 个图表")
```

**输出图表说明**:

每个问题规模（如5×3）生成一个图表，包含4个子图：

```
┌──────────────────────────────────────────┐
│  Metrics Trend: 5 Jobs × 3 Machines      │
├──────────────────┬───────────────────────┤
│                  │                       │
│  1. Makespan趋势 │  2. AGV运输时间趋势  │
│                  │                       │
├──────────────────┼───────────────────────┤
│                  │                       │
│ 3. 机器利用率趋势 │  4. AGV等待时间趋势  │
│                  │                       │
└──────────────────┴───────────────────────┘

X轴: 实验索引（对应不同随机种子）
Y轴: 对应的指标值
每种方法: 一条线
```

**关键指标解读**:

| 子图 | 指标 | 含义 | 好的情况 |
|------|------|------|--------|
| 1️⃣  | Makespan | 完成时间 | 低且平稳 |
| 2️⃣  | AGV运输时间 | AGV效率 | 低且稳定 |
| 3️⃣  | 机器利用率 | 负载情况 | 高但不过载 |
| 4️⃣  | AGV等待时间 | 响应延迟 | 低且稳定 |

---

### 3. `generate_summary_statistics()` - 汇总统计

**功能**: 生成所有指标的平均值统计表格

**输入数据格式**:

同 `generate_makespan_comparison()` 的DataFrame

**调用示例**:

```python
from experiment.pre_experiment.Analysis import generate_summary_statistics

summary_df = generate_summary_statistics(
    df=results_df,
    job_solver_methods=['best', 'greedy'],
    benchmark_configs=my_configs,
    output_dir='./results'
)

# 输出摘要
print(summary_df)
```

**输出表格示例**:

```
       Problem Method  Jobs×Machines Makespan (avg) Travel Time (avg) Congestion (avg) Wait Time (avg)
0        Small   best           5×3         150.50           200.10                5             5.20
1        Small greedy           5×3         165.30           215.20                8             7.10
2       Medium   best          10×5         320.20           410.50               12             6.50
3       Medium greedy          10×5         340.10           430.20               15             8.20
```

**关键指标说明**:

- **Makespan (avg)**: 平均完成时间，越低越好
- **Travel Time (avg)**: AGV总运输时间平均值
- **Congestion (avg)**: 拥塞事件平均数，越低越好
- **Wait Time (avg)**: AGV平均等待时间，越低响应越快

---

## 🔄 完整工作流示例

```python
import pandas as pd
import json
from experiment.pre_experiment.Analysis import (
    generate_makespan_comparison,
    generate_metrics_timeseries,
    generate_summary_statistics
)

# 1. 加载实验结果
df = pd.read_csv('full_results.csv')
with open('metrics_data.json', 'r') as f:
    metrics_data = json.load(f)

# 2. 配置信息
methods = ['best', 'greedy']
configs = [
    {'name': 'Small', 'n_jobs': 5, 'n_machines': 3},
    {'name': 'Medium', 'n_jobs': 10, 'n_machines': 5},
    {'name': 'Large', 'n_jobs': 15, 'n_machines': 7},
]

# 3. 生成Makespan对比图
print("生成Makespan对比图...")
makespan_chart = generate_makespan_comparison(df, methods, configs, './results')

# 4. 生成Metrics时间序列图
print("生成Metrics时间序列图...")
timeseries_charts = generate_metrics_timeseries(metrics_data, './results')

# 5. 生成汇总统计表
print("生成汇总统计表...")
summary = generate_summary_statistics(df, methods, configs, './results')

# 6. 打印汇总
print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)
print(summary.to_string(index=False))
print("="*80)

print(f"\n✓ 所有分析完成！")
print(f"  - Makespan对比图: {makespan_chart}")
print(f"  - Metrics趋势图: {len(timeseries_charts)} 个")
print(f"  - 汇总统计表: ./results/summary_statistics.csv")
```

---

## 📊 输出文件清单

运行完整分析后生成的文件：

```
./results/
├── comparison_results.png          # Makespan对比图（2个子图）
├── metrics_timeseries_5x3.png      # 5×3问题规模的Metrics趋势（4个子图）
├── metrics_timeseries_10x5.png     # 10×5问题规模的Metrics趋势（4个子图）
├── metrics_timeseries_15x7.png     # 15×7问题规模的Metrics趋势（4个子图）
├── summary_statistics.csv          # 汇总统计表
└── ...                             # 其他图表
```

---

## 🎓 高级用法

### 自定义配色方案

```python
# 修改plt.cm.Set2为其他配色方案
# 可选: 'Set1', 'Set2', 'Set3', 'Pastel1', 'Pastel2', 'Dark2', etc.
# 在visualization.py第127行修改
colors = plt.cm.Dark2(np.linspace(0, 1, len(job_solver_methods)))
```

### 调整图表大小和DPI

```python
# 在visualization.py中修改以下参数：
plt.rcParams["figure.figsize"] = (16, 6)  # 改变默认大小
plt.savefig(chart_path, dpi=600, bbox_inches='tight')  # 提高分辨率到600
```

### 错误处理

所有函数都包含完整的错误处理机制：

```python
try:
    result = generate_metrics_timeseries(metrics_data, './output')
except Exception as e:
    print(f"[Error] {e}")
```

---

## 📝 输入数据检查清单

使用前请确认：

- [ ] DataFrame包含所有必需列
- [ ] job_solver_methods中的方法名与DataFrame中的method列值匹配
- [ ] benchmark_configs中的(n_jobs, n_machines)与DataFrame中的值匹配
- [ ] metrics_data的键与job_solver_methods一致
- [ ] output_dir目录存在或可被创建

---

## ❓ 常见问题

**Q: 为什么没有生成改进百分比图？**
A: 需要至少2个调度方法。检查 `len(job_solver_methods) > 1`

**Q: metrics数据中缺少某些指标怎么办？**
A: 函数使用 `get()` 方法提供默认值，缺失指标不会导致错误，但会显示0或空值

**Q: 如何改变图表的语言（中英文）？**
A: 在visualization.py中修改各函数的标题和标签字符串

---

## 🔗 相关模块

- `run_preexperiment.py`: 主实验运行脚本
- `benchmark_generator.py`: 基准问题生成器
- 其他工具函数待扩展...
