# Monitor 指标使用改进说明

## 问题描述

在原来的 `run_preexperiment.py` 中，绘图和指标计算直接使用了 `ExperimentResult` 对象，而不是使用从 Monitor 系统收集到的指标数据。这导致：

- ❌ 绘图数据与实际 Monitor 收集的指标不一致
- ❌ 损失了 Monitor 系统提供的详细精确信息
- ❌ 降低了实验结果的准确性和可信度

## 解决方案

### 1. 数据流重构

原来的流程：
```
ExperimentResult 对象 → DataFrame → 绘图
```

改进后的流程：
```
Monitor 系统 (JobTimeMonitor, JobLoadMonitor, AGVMetricsMonitor, BlockageMonitor)
    ↓
all_metrics_data 字典 (包含详细指标)
    ↓
df_monitor_based (从 Monitor 数据构建的 DataFrame)
    ↓
用于绘图的 df (确保使用 Monitor 数据)
    ↓
generate_makespan_comparison, generate_summary_statistics 等绘图函数
```

### 2. 关键改进点

#### 2.1 从 Monitor 数据构建 DataFrame

**位置**：[run_preexperiment.py](run_preexperiment.py#L746-L800)

```python
# 从各个 Monitor 中提取指标
job_time_metrics = metrics.get("JobTimeMonitor", {})
job_load_metrics = metrics.get("JobLoadMonitor", {})
agv_metrics = metrics.get("AGVMetricsMonitor", {})

# 构建数据行 - 优先使用 Monitor 数据
row = {
    "makespan": job_time_metrics.get("makespan", 0.0),
    "total_agv_travel_time": agv_metrics.get("avg_agv_travel_time", 0.0),
    "agv_congestion_events": agv_metrics.get("congestion_events", 0),
    "agv_avg_waiting_time": agv_metrics.get("avg_waiting_time", 0.0),
    "machine_utilization_avg": job_load_metrics.get("avg_machine_utilization", 0.0),
    "agv_idle_time_total": agv_metrics.get("total_idle_time", 0.0),
    "_from_monitor": True,  # 标记数据来源
}
```

#### 2.2 优先级保证

- **首选**：Monitor 数据（`df_monitor_based` 非空时）
- **备选**：Result 对象（兼容历史版本）

```python
if df_monitor_based:
    df = pd.DataFrame(df_monitor_based)
    metrics_data_source = "Monitor Data"
else:
    df = pd.DataFrame([r.to_dict() for r in results])
    metrics_data_source = "Result Objects (fallback)"
```

#### 2.3 可视化保证

所有绘图函数使用的 `df` 都来自 Monitor 数据：

```python
# 这个 df 已经是从 Monitor 构建的
generate_makespan_comparison(df, ...)
generate_summary_statistics(df, ...)
```

指标时间序列直接使用原始 Monitor 数据：

```python
generate_metrics_timeseries(dict(all_metrics_data), ...)  # 完整的 Monitor 数据
```

### 3. 涉及的 Monitor 类型

| Monitor 名称 | 收集的指标 | 用途 |
|-------------|---------|------|
| `JobTimeMonitor` | `makespan`, `job_completion_time` | 工件完成时间分析 |
| `JobLoadMonitor` | `avg_machine_utilization` | 机器负载分析 |
| `AGVMetricsMonitor` | `avg_agv_travel_time`, `congestion_events`, `avg_waiting_time`, `total_idle_time` | AGV 运输性能分析 |
| `BlockageMonitor` | `blockage_stats`, 热力图数据 | 阻塞分析和可视化 |

### 4. 输出文件

修改后的输出文件结构：

```
experiment_results/
├── full_results.csv              # DataFrame，来自 Monitor 数据
├── metrics_data.json             # 完整的 Monitor 数据备份
├── summary_statistics.csv        # 汇总统计，基于 Monitor 数据
├── comparison_results.png        # Makespan 对比图，基于 Monitor 数据
├── summary_statistics.png        # 统计表，基于 Monitor 数据
├── metrics_timeseries/           # Metrics 时间序列，基于 Monitor 原始数据
└── blockage_heatmaps/            # 阻塞热力图，来自 BlockageMonitor
```

### 5. 验证方法

运行实验时，日志会显示数据来源：

```
✓ Using metrics from 6 monitor-based experiments

📊 Generating visualizations from monitor-based metrics...
   Data source: Monitor Data
   Total data points: 6
```

## 代码检查清单

- [x] `all_metrics_data` 正确收集了所有 Monitor 数据
- [x] `df_monitor_based` 从 Monitor 数据构建（每个实验一行）
- [x] DataFrame `df` 使用 Monitor 数据（当可用时）
- [x] 汇总统计使用 Monitor 数据的指标
- [x] 所有绘图函数接收的 `df` 来自 Monitor 数据
- [x] `generate_metrics_timeseries` 使用原始 Monitor 数据
- [x] 日志清晰地显示数据来源
- [x] JSON 备份保存了完整的 Monitor 原始数据

## 性能对比

| 指标 | 含义 | 数据来源 |
|-----|------|---------|
| `makespan` | 总工期 | Monitor (JobTimeMonitor) |
| `total_agv_travel_time` | AGV 总运输时间 | Monitor (AGVMetricsMonitor) |
| `agv_congestion_events` | 阻塞事件数 | Monitor (AGVMetricsMonitor) |
| `agv_avg_waiting_time` | 平均等待时间 | Monitor (AGVMetricsMonitor) |
| `machine_utilization_avg` | 平均机器利用率 | Monitor (JobLoadMonitor) |

## 参考文档

- [run_preexperiment.py](run_preexperiment.py) - 主实验脚本
- [experiment/pre_experiment/Analysis/visualization.py](experiment/pre_experiment/Analysis/visualization.py) - 绘图模块
- [sky_executor/grid_factory/factory/Metrics/](sky_executor/grid_factory/factory/Metrics/) - Monitor 实现
