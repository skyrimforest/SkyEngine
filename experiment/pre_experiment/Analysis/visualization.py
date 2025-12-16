#!/usr/bin/env python
"""
@Project ：SkyEngine
@File    ：visualization.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/17

数据可视化模块 - 实验结果的图表生成和分析
Visualization Module - Experiment Results Charting and Analysis

本模块提供以下功能：
1. 调度方法的Makespan对比图表
2. 不同方法的相对改进百分比对比
3. Metrics时间序列趋势分析
4. 详细的汇总统计表格
"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================================
# 主要可视化函数
# ============================================================================

def generate_makespan_comparison(
    df: pd.DataFrame,
    job_solver_methods: List[str],
    benchmark_configs: List[Dict],
    output_dir: str,
) -> Path:
    """
    生成Makespan对比图表 (柱状图 + 相对改进)
    
    **输入规约 (Input Specification):**
    
    Args:
        df: pandas DataFrame，包含以下必需列：
            - n_jobs: 工件数量 (int)
            - n_machines: 机器数量 (int)
            - method: 调度方法名称 (str) - 必须与 job_solver_methods 中的值匹配
            - makespan: 完成时间 (float)
            示例：
                n_jobs  n_machines  method   makespan
                5       3           best     150.5
                5       3           greedy   165.3
                10      5           best     320.2
                ...
        
        job_solver_methods: List[str]
            - 要对比的调度方法列表，必须与df中的method列值匹配
            - 第一个方法将被用作基准（基线）
            示例: ["best", "greedy"]
        
        benchmark_configs: List[Dict]
            - 包含问题配置信息的列表，每个元素为字典
            - 必需字段: "n_jobs", "n_machines", "name"
            - 用于将df中的(n_jobs, n_machines)映射到配置名称
            示例:
                [
                    {"name": "Small", "n_jobs": 5, "n_machines": 3, ...},
                    {"name": "Medium", "n_jobs": 10, "n_machines": 5, ...},
                ]
        
        output_dir: str
            - 输出图表的目录路径，自动创建不存在的目录
    
    **输出规约 (Output Specification):**
    
    Returns:
        Path: 保存的图表文件路径 ('{output_dir}/comparison_results.png')
    
    **输出图表说明 (Chart Explanation):**
    
    生成的图表包含两个子图：
    
    1️⃣  左图 - Makespan对比柱状图
        - X轴: 问题规模（配置名称）
        - Y轴: Makespan (时间步数)
        - 柱子: 每种方法对应一种颜色
        - 含义: 展示不同调度方法在各问题规模下的完成时间对比
        - 解读: 越低越好（完成时间越短越优）
    
    2️⃣  右图 - 相对改进百分比 (仅当 len(job_solver_methods) > 1 时出现)
        - X轴: 问题规模（配置名称）
        - Y轴: 相对改进百分比 (%)
        - 基准: 第一个方法 (job_solver_methods[0])
        - 公式: ((baseline - method) / baseline) * 100
        - 含义: 其他方法相对于基准方法的改进程度
        - 解读: 正值表示改进，负值表示退化；绿色为改进，红色为退化
    
    **使用示例:**
    
    ```python
    import pandas as pd
    from experiment.pre_experiment.Analysis.visualization import generate_makespan_comparison
    
    # 准备数据
    df = pd.read_csv('full_results.csv')
    methods = ['best', 'greedy']
    configs = [
        {'name': 'Small', 'n_jobs': 5, 'n_machines': 3},
        {'name': 'Medium', 'n_jobs': 10, 'n_machines': 5},
    ]
    
    # 生成图表
    chart_path = generate_makespan_comparison(df, methods, configs, './output')
    print(f"Chart saved to: {chart_path}")
    ```
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 设置美化风格
    sns.set_style("whitegrid")
    plt.rcParams["figure.figsize"] = (14, 5)

    # 获取唯一的问题规模
    problem_labels = df.apply(
        lambda r: f"{int(r['n_jobs'])}×{int(r['n_machines'])}", axis=1
    ).unique()

    # 图1: 不同方法的 Makespan 对比
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # 柱状图: 不同方法的平均 Makespan
    summary_data = []
    for label in problem_labels:
        parts = label.split("×")
        n_jobs, n_machines = int(parts[0]), int(parts[1])
        subset = df[(df["n_jobs"] == n_jobs) & (df["n_machines"] == n_machines)]

        # 获取对应的配置名称
        config_name = None
        for cfg in benchmark_configs:
            if cfg["n_jobs"] == n_jobs and cfg["n_machines"] == n_machines:
                config_name = cfg["name"]
                break

        row_data = {"Problem": config_name or label}
        for method in job_solver_methods:
            method_data = subset[subset["method"] == method]["makespan"].mean()
            row_data[method] = method_data
        summary_data.append(row_data)

    summary_df = pd.DataFrame(summary_data)
    x = np.arange(len(summary_df))
    width = (
        0.35 / max(1, len(job_solver_methods) - 1)
        if len(job_solver_methods) > 1
        else 0.35
    )

    colors = plt.cm.Set2(np.linspace(0, 1, len(job_solver_methods)))
    for i, method in enumerate(job_solver_methods):
        offset = width * (i - len(job_solver_methods) / 2 + 0.5)
        axes[0].bar(
            x + offset,
            summary_df[method],
            width,
            label=method,
            color=colors[i],
            alpha=0.8,
        )

    axes[0].set_xlabel("Problem Size (Jobs × Machines)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Makespan", fontsize=11, fontweight="bold")
    axes[0].set_title(
        "Makespan Comparison Across Methods", fontsize=12, fontweight="bold"
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(summary_df["Problem"], rotation=15, ha="right")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # 图2: 相对改进（以第一个方法为基准）
    if len(job_solver_methods) > 1:
        baseline_method = job_solver_methods[0]
        improvements_data = []
        for idx, row in summary_df.iterrows():
            problem = row["Problem"]
            baseline_value = row[baseline_method]

            # 处理除以零的情况
            if baseline_value == 0 or baseline_value == "0.00":
                improvements = {"Problem": problem}
                for method in job_solver_methods[1:]:
                    improvements[method] = 0.0
            else:
                # 转换为float以处理字符串格式的数值
                try:
                    baseline_float = (
                        float(baseline_value)
                        if isinstance(baseline_value, str)
                        else baseline_value
                    )
                    improvements = {"Problem": problem}
                    for method in job_solver_methods[1:]:
                        method_value = (
                            float(row[method])
                            if isinstance(row[method], str)
                            else row[method]
                        )
                        if baseline_float > 0:
                            improvement = (
                                (baseline_float - method_value) / baseline_float * 100
                            )
                        else:
                            improvement = 0.0
                        improvements[method] = improvement
                except (ValueError, TypeError):
                    improvements = {"Problem": problem}
                    for method in job_solver_methods[1:]:
                        improvements[method] = 0.0

            improvements_data.append(improvements)

        improvements_df = pd.DataFrame(improvements_data)
        x = np.arange(len(improvements_df))
        width = 0.35

        for i, method in enumerate(job_solver_methods[1:]):
            offset = width * (i - len(job_solver_methods[1:]) / 2 + 0.5)
            axes[1].bar(
                x + offset, improvements_df[method], width, label=method, alpha=0.8
            )

        axes[1].set_xlabel(
            "Problem Size (Jobs × Machines)", fontsize=11, fontweight="bold"
        )
        axes[1].set_ylabel(
            f"Improvement vs {baseline_method} (%)", fontsize=11, fontweight="bold"
        )
        axes[1].set_title("Improvement Comparison", fontsize=12, fontweight="bold")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(improvements_df["Problem"], rotation=15, ha="right")
        axes[1].axhline(y=0, color="black", linestyle="-", linewidth=0.8)
        axes[1].legend()
        axes[1].grid(axis="y", alpha=0.3)
    else:
        axes[1].text(
            0.5,
            0.5,
            "Only one method - no comparison available",
            ha="center",
            va="center",
            transform=axes[1].transAxes,
        )
        axes[1].axis("off")

    plt.tight_layout()
    chart_path = output_path / "comparison_results.png"
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    print(f"✓ Makespan comparison chart saved to: {chart_path}")
    plt.close()
    
    return chart_path


def generate_metrics_timeseries(
    metrics_data: Dict, output_dir: str
) -> List[Path]:
    """
    生成Metrics时间序列趋势分析图表
    
    **输入规约 (Input Specification):**
    
    Args:
        metrics_data: Dict[str, List[Dict]]
            - 键(key): 方法名称 (str) - 对应调度方法
            - 值(value): 包含实验数据的列表，每个元素为字典，结构如下：
            
            字典必需字段:
            - "n_jobs": 工件数量 (int)
            - "n_machines": 机器数量 (int)
            - "seed": 随机种子 (int)
            - "metrics": 指标字典 (Dict)，包含:
              - "JobTimeMonitor": {
                  "makespan": float,
                  ...其他时间相关指标
                }
              - "JobLoadMonitor": {
                  "avg_machine_utilization": float,
                  ...其他负载指标
                }
              - "AGVMetricsMonitor": {
                  "total_agv_travel_time": float,
                  "avg_waiting_time": float,
                  ...其他AGV指标
                }
            
            示例结构:
            {
                "best": [
                    {
                        "n_jobs": 5,
                        "n_machines": 3,
                        "seed": 0,
                        "metrics": {
                            "JobTimeMonitor": {"makespan": 150.5},
                            "JobLoadMonitor": {"avg_machine_utilization": 0.85},
                            "AGVMetricsMonitor": {"total_agv_travel_time": 200.0}
                        }
                    },
                    ...
                ],
                "greedy": [...]
            }
        
        output_dir: str
            - 输出图表的目录路径，自动创建不存在的目录
    
    **输出规约 (Output Specification):**
    
    Returns:
        List[Path]: 生成的图表文件路径列表
        - 格式: '{output_dir}/metrics_timeseries_{n_jobs}x{n_machines}.png'
        - 每个问题规模生成一个图表文件
    
    **输出图表说明 (Chart Explanation):**
    
    每个问题规模生成一个包含4个子图的大图：
    
    1️⃣  左上图 - Makespan趋势
        - X轴: 实验索引 (Experiment Index)
        - Y轴: Makespan (时间步数)
        - 线: 每种方法一条线
        - 含义: 展示同一问题规模下，不同方法的Makespan变化趋势（随随机种子变化）
        - 解读: 线越平且越低越好，说明方法稳定性好且性能优
    
    2️⃣  右上图 - AGV运输时间趋势
        - X轴: 实验索引
        - Y轴: AGV运输时间 (时间步数)
        - 线: 每种方法一条线
        - 含义: 展示AGV的总运输时间变化
        - 解读: 反映AGV利用效率和拥塞情况
    
    3️⃣  左下图 - 机器利用率趋势
        - X轴: 实验索引
        - Y轴: 利用率 (%)
        - 线: 每种方法一条线
        - 含义: 展示机器的平均利用率变化
        - 解读: 越高越好（机器越充分利用），但要避免100%（过载）
    
    4️⃣  右下图 - AGV平均等待时间趋势
        - X轴: 实验索引
        - Y轴: 平均等待时间 (时间步数)
        - 线: 每种方法一条线
        - 含义: 展示AGV分配延迟的变化
        - 解读: 越低越好，表示AGV任务分配响应迅速
    
    **使用示例:**
    
    ```python
    import json
    from experiment.pre_experiment.Analysis.visualization import generate_metrics_timeseries
    
    # 加载metrics数据
    with open('metrics_data.json', 'r') as f:
        metrics_data = json.load(f)
    
    # 生成时间序列图表
    chart_paths = generate_metrics_timeseries(metrics_data, './output')
    print(f"Generated {len(chart_paths)} timeseries charts")
    ```
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    generated_charts = []

    try:
        # 检查是否有 metrics_data
        if not metrics_data:
            print("[Warning] No metrics data available for timeseries visualization")
            return generated_charts

        # 提取不同方法的数据
        methods = list(metrics_data.keys())
        if len(methods) < 2:
            print(
                "[Info] Skipping timeseries visualization: need at least 2 methods for comparison"
            )
            return generated_charts

        sns.set_style("whitegrid")

        # 为每对 (问题规模, 指标) 生成对比图
        problem_sizes = set()

        # 收集所有问题规模
        for method, data_list in metrics_data.items():
            for exp_data in data_list:
                problem_size = (exp_data["n_jobs"], exp_data["n_machines"])
                problem_sizes.add(problem_size)

        # 为每个问题规模生成图表
        for n_jobs, n_machines in sorted(problem_sizes):
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle(
                f"Metrics Trend: {n_jobs} Jobs × {n_machines} Machines",
                fontsize=14,
                fontweight="bold",
            )

            # 准备方法比较数据
            makespan_data = {}
            travel_time_data = {}
            utilization_data = {}
            waiting_time_data = {}

            for method in methods:
                makespan_data[method] = []
                travel_time_data[method] = []
                utilization_data[method] = []
                waiting_time_data[method] = []

                method_data = metrics_data[method]
                for exp in method_data:
                    if exp["n_jobs"] == n_jobs and exp["n_machines"] == n_machines:
                        metrics = exp.get("metrics", {})

                        # 提取关键指标（使用最后值）
                        job_time = metrics.get("JobTimeMonitor", {})
                        job_load = metrics.get("JobLoadMonitor", {})
                        agv = metrics.get("AGVMetricsMonitor", {})

                        makespan_data[method].append(job_time.get("makespan", 0))
                        travel_time_data[method].append(
                            agv.get("total_agv_travel_time", 0)
                        )
                        utilization_data[method].append(
                            job_load.get("avg_machine_utilization", 0)
                        )
                        waiting_time_data[method].append(agv.get("avg_waiting_time", 0))

            # 1. Makespan 比较
            ax = axes[0, 0]
            for method in methods:
                if makespan_data[method]:
                    ax.plot(
                        makespan_data[method], marker="o", label=method, linewidth=2
                    )
            ax.set_title("Makespan Trend", fontweight="bold")
            ax.set_xlabel("Experiment Index")
            ax.set_ylabel("Makespan (timesteps)")
            ax.legend()
            ax.grid(True, alpha=0.3)

            # 2. Travel Time 比较
            ax = axes[0, 1]
            for method in methods:
                if travel_time_data[method]:
                    ax.plot(
                        travel_time_data[method], marker="s", label=method, linewidth=2
                    )
            ax.set_title("AGV Travel Time Trend", fontweight="bold")
            ax.set_xlabel("Experiment Index")
            ax.set_ylabel("Travel Time (timesteps)")
            ax.legend()
            ax.grid(True, alpha=0.3)

            # 3. Machine Utilization 比较
            ax = axes[1, 0]
            for method in methods:
                if utilization_data[method]:
                    util_values = [u * 100 for u in utilization_data[method]]
                    ax.plot(util_values, marker="^", label=method, linewidth=2)
            ax.set_title("Machine Utilization Trend", fontweight="bold")
            ax.set_xlabel("Experiment Index")
            ax.set_ylabel("Utilization (%)")
            ax.legend()
            ax.grid(True, alpha=0.3)

            # 4. Average Waiting Time 比较
            ax = axes[1, 1]
            for method in methods:
                if waiting_time_data[method]:
                    ax.plot(
                        waiting_time_data[method], marker="d", label=method, linewidth=2
                    )
            ax.set_title("Average Waiting Time Trend", fontweight="bold")
            ax.set_xlabel("Experiment Index")
            ax.set_ylabel("Avg Waiting Time (timesteps)")
            ax.legend()
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            chart_path = output_path / f"metrics_timeseries_{n_jobs}x{n_machines}.png"
            plt.savefig(chart_path, dpi=300, bbox_inches="tight")
            generated_charts.append(chart_path)
            print(f"✓ Timeseries visualization saved to: {chart_path}")
            plt.close()

    except Exception as e:
        print(f"[Warning] Failed to generate timeseries visualizations: {e}")

    return generated_charts


def generate_summary_statistics(
    df: pd.DataFrame,
    job_solver_methods: List[str],
    benchmark_configs: List[Dict],
    output_dir: str,
) -> pd.DataFrame:
    """
    生成汇总统计表格
    
    **输入规约 (Input Specification):**
    
    Args:
        df: pandas DataFrame
            - 同 generate_makespan_comparison 的输入要求
            - 必需列: n_jobs, n_machines, method, makespan, 
                     total_agv_travel_time, agv_congestion_events, agv_avg_waiting_time
        
        job_solver_methods: List[str]
            - 调度方法列表
        
        benchmark_configs: List[Dict]
            - 问题配置列表
        
        output_dir: str
            - 输出目录路径
    
    **输出规约 (Output Specification):**
    
    Returns:
        pd.DataFrame: 汇总统计表，包含以下列：
        - "Problem": 问题配置名称 (str)
        - "Method": 调度方法 (str)
        - "Jobs×Machines": 问题规模 (str)
        - "Makespan (avg)": 平均完成时间 (float, 2位小数)
        - "Travel Time (avg)": 平均AGV运输时间 (float, 2位小数)
        - "Congestion (avg)": 平均拥塞事件数 (float, 1位小数)
        - "Wait Time (avg)": 平均等待时间 (float, 2位小数)
    
    **输出文件:**
    
    自动保存为: '{output_dir}/summary_statistics.csv'
    
    **表格说明 (Table Explanation):**
    
    表格以问题配置和方法为行，统计指标为列：
    
    - Problem: 问题的配置名称（来自 benchmark_configs）
    - Method: 调度算法名称
    - Jobs×Machines: 问题规模（工件数×机器数）
    - Makespan (avg): 所有随机种子下的平均完成时间（越低越好）
    - Travel Time (avg): AGV总运输时间平均值（反映AGV效率）
    - Congestion (avg): 拥塞事件平均数（AGV任务分配延迟次数，越低越好）
    - Wait Time (avg): AGV平均等待时间（越低越响应越快）
    
    **使用示例:**
    
    ```python
    import pandas as pd
    from experiment.pre_experiment.Analysis.visualization import generate_summary_statistics
    
    df = pd.read_csv('full_results.csv')
    methods = ['best', 'greedy']
    configs = [...]
    
    summary_df = generate_summary_statistics(df, methods, configs, './output')
    print(summary_df)
    ```
    """
    summary_stats = []
    for bench_cfg in benchmark_configs:
        n_jobs = bench_cfg["n_jobs"]
        n_machines = bench_cfg["n_machines"]
        config_name = bench_cfg["name"]
        subset = df[(df["n_jobs"] == n_jobs) & (df["n_machines"] == n_machines)]

        for method in job_solver_methods:
            method_data = subset[subset["method"] == method]

            if len(method_data) > 0:
                makespan_mean = method_data["makespan"].mean()
                travel_time_mean = method_data["total_agv_travel_time"].mean()
                congestion_mean = method_data["agv_congestion_events"].mean()
                waiting_time_mean = method_data["agv_avg_waiting_time"].mean()

                summary_stats.append(
                    {
                        "Problem": config_name,
                        "Method": method,
                        "Jobs×Machines": f"{n_jobs}×{n_machines}",
                        "Makespan (avg)": f"{makespan_mean:.2f}",
                        "Travel Time (avg)": f"{travel_time_mean:.2f}",
                        "Congestion (avg)": f"{congestion_mean:.1f}",
                        "Wait Time (avg)": f"{waiting_time_mean:.2f}",
                    }
                )

    summary_df = pd.DataFrame(summary_stats)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    summary_path = output_path / "summary_statistics.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"✓ Summary statistics saved to: {summary_path}")

    return summary_df
