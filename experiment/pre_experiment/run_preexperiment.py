#!/usr/bin/env python
"""
预实验运行脚本 - 快速验证AGV运输时间预测器的收益
Pre-Experiment Runner: Quick Validation of AGV Travel Time Predictor Benefits

特点：
- 独立运行，不依赖GridFactoryEnv
- 生成可视化报告（图表 + CSV表格）
- 快速执行（3个问题 × 2种调度方案 × 3个随机种子 ≈ 30秒）
- 实现了简化的运输时间估计模型
"""

import sys
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from experiment.file_path import PRE_EXP_RESULTS_BASE
from collections import defaultdict

# Optional: import the real environment and coordinator when available
try:
    from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
    from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
    from sky_executor.grid_factory.factory.Component.JobSolver.job_solver_factory import JobSolverFactory
    from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import RouteSolverFactory
    from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
    from sky_executor.grid_factory.factory.Utils.structure import MachineConfig, JobConfig, Job
    from sky_executor.grid_factory.factory.Utils.job import generate_jobs
    from sky_executor.grid_factory.factory.Utils.machine import generate_machines
    from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory
    from pogema import GridConfig
    from pogema.grid import Grid

    ENV_AVAILABLE = True
except Exception as e:
    GridFactoryEnv = None
    Coordinator = None
    JobSolverFactory = None
    RouteSolverFactory = None
    AssignerFactory = None
    MachineConfig = None
    JobConfig = None
    Job = None
    MetricsMonitorFactory = None
    ENV_AVAILABLE = False
    print(f"[Warning] Env import failed: {e}")


# ============================================================================
# 数据结构定义
# ============================================================================
@dataclass
class ExperimentResult:
    """单个实验的结果"""
    experiment_id: str
    method: str  # 'baseline', 'with_predictor', etc.
    n_jobs: int
    n_machines: int
    seed: int
    makespan: float
    total_agv_travel_time: float
    agv_congestion_events: int
    agv_avg_waiting_time: float
    job_completion_time: float
    machine_utilization_avg: float
    agv_idle_time_total: float

    def to_dict(self) -> Dict:
        return asdict(self)


# ============================================================================
# 实验运行框架
# ============================================================================

def run_integrated_experiment(
        n_jobs: int,
        n_machines: int,
        seed: int,
        job_solver_name: str = "best",  # 可选: "best", "greedy" 等
        route_solver_name: str = "astar",
        assigner_name: str = "random",
        metrics_monitor_names: List[str] = None,
        max_steps: int = 2000
) -> Tuple[ExperimentResult, Optional[Dict]]:
    """
    运行一个集成实验实例，使用 GridFactoryEnv + Coordinator
    
    Args:
        n_jobs: 工件数
        n_machines: 机器数
        seed: 随机种子
        job_solver_name: 任务调度器名称（通过工厂创建）
        route_solver_name: 路由求解器名称
        assigner_name: AGV任务分配器名称
        metrics_monitor_names: 要使用的指标监视器列表
        max_steps: 最大步数
        
    Returns:
        (experiment_result, metrics_dict)
    """
    # 创建环境配置
    machine_cfg = MachineConfig(num_machines=n_machines, grid_spacing=5, seed=seed)
    job_cfg = JobConfig(num_jobs=n_jobs, seed=seed)
    env = GridFactoryEnv(machine_config=machine_cfg, job_config=job_cfg, random_target=False)
    # 通过工厂创建不同的组件（便于切换和对比）
    job_solver = JobSolverFactory.create(job_solver_name)
    route_solver = RouteSolverFactory.create(route_solver_name)
    assigner = AssignerFactory.create(assigner_name)

    # 创建 Coordinator（组合各个求解器）
    coord = Coordinator(
        job_solver=job_solver,
        route_solver=route_solver,
        assigner=assigner
    )

    # 可选：添加指标监视器（从环境已有的框架中选择）
    wrappers = []
    if metrics_monitor_names and MetricsMonitorFactory:
        for monitor_name in metrics_monitor_names:
            try:
                monitor = MetricsMonitorFactory.raw_create(monitor_name)
                wrappers.append(monitor)
            except Exception as e:
                print(f"[Warning] Failed to initialize monitor '{monitor_name}': {e}")

    env.add_metrics_wrapper(wrappers)
    # 重置环境
    obs, info = env.reset(seed=seed)

    # 运行实验
    timeline = 0
    while timeline < max_steps:
        # Coordinator 做决策
        actions = coord.decide(obs)

        # 环境执行动作
        obs, rewards, terminated, truncated, info = env.step(actions)
        timeline += 1

        # 检查是否所有任务完成
        if env.job_all_done():
            break

    # 收集指标
    pogema_env = env.pogema_env if hasattr(env, 'pogema_env') else (env.env.pogema_env if hasattr(env, 'env') else None)

    if not pogema_env:
        raise RuntimeError("Failed to retrieve pogema_env from environment")

    jobs = pogema_env.jobs
    makespan = max((job.completion_time for job in jobs if job.completion_time >= 0), default=timeline)

    # 收集 AGV 统计信息
    agv_stats = getattr(pogema_env, 'agv_stats', {})
    total_agv_travel_time = sum(v.get('dist', 0) for v in agv_stats.values())
    agv_idle_time_total = sum(v.get('idle', 0) for v in agv_stats.values())

    # 收集转移信息
    finished_transfers = []
    for lst in getattr(pogema_env, 'agv_finished_tasks', []):
        finished_transfers.extend(lst)

    waiting_times = [
        t.assign_time - t.create_time
        for t in finished_transfers
        if (t.assign_time is not None and t.create_time is not None and
            t.assign_time >= 0 and t.create_time >= 0)
    ]
    agv_congestion_events = sum(1 for w in waiting_times if w > 0)
    agv_avg_waiting_time = float(sum(waiting_times) / len(waiting_times)) if waiting_times else 0.0

    # 机器利用率
    machines = pogema_env.machines if hasattr(pogema_env, 'machines') else []
    if machines and makespan > 0:
        machine_utilization_avg = float(np.mean(
            [m.total_work_time / makespan for m in machines]
        ))
    else:
        machine_utilization_avg = 0.0

    # 构建结果对象
    result = ExperimentResult(
        experiment_id=f"{job_solver_name}_J{n_jobs}_M{n_machines}_S{seed}",
        method=job_solver_name,
        n_jobs=n_jobs,
        n_machines=n_machines,
        seed=seed,
        makespan=makespan,
        total_agv_travel_time=total_agv_travel_time,
        agv_congestion_events=agv_congestion_events,
        agv_avg_waiting_time=agv_avg_waiting_time,
        job_completion_time=makespan,
        machine_utilization_avg=machine_utilization_avg,
        agv_idle_time_total=agv_idle_time_total,
    )

    # 尝试从监视器中提取额外指标
    metrics_dict = {}
    if MetricsMonitorFactory:
        try:
            # 如果环境中有监视器，尝试获取其指标
            current_env = env
            while hasattr(current_env, 'env'):
                if hasattr(current_env, 'metrics'):
                    metrics_dict.update(current_env.metrics)
                if hasattr(current_env, 'get_congestion_stats'):
                    metrics_dict.update(current_env.get_congestion_stats())
                current_env = current_env.env
        except Exception as e:
            print(f"[Warning] Failed to extract metrics: {e}")

    return result, metrics_dict


def run_full_experiment(
        output_dir: str = PRE_EXP_RESULTS_BASE,
        job_solver_methods: List[str] = None,
        agv_solver_methods: List[str] = None,
        assigner_solver_methods: List[str] = None,
        metrics_monitors: List[str] = None
) -> pd.DataFrame:
    """
    完整的实验：多个问题规模 × 多个随机种子 × 多个调度方法
    
    Args:
        output_dir: 输出目录
        job_solver_methods: 要测试的任务求解器列表（如 ["best", "greedy"]）
        metrics_monitors: 要使用的指标监视器列表
    """
    if job_solver_methods is None:
        job_solver_methods = ["best", "greedy"]

    if metrics_monitors is None:
        metrics_monitors = []

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results = []

    # 实验配置
    problem_configs = [
        (5, 3),  # 5 jobs, 3 machines
        (10, 4),  # 10 jobs, 4 machines
        (15, 5),  # 15 jobs, 5 machines
    ]

    n_seeds = 3
    total_experiments = len(problem_configs) * n_seeds * len(job_solver_methods)

    print("=" * 70)
    print("Pre-Experiment: AGV Scheduling Methods Comparison (Integrated)")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Problem sizes: {problem_configs}")
    print(f"  Seeds per config: {n_seeds}")
    print(f"  Job Solvers: {job_solver_methods}")
    print(f"  AGV Solvers: {agv_solver_methods}")
    print(f"  Metrics Monitors: {metrics_monitors if metrics_monitors else 'None'}")
    print(f"  Total experiments: {total_experiments}\n")

    for n_jobs, n_machines in problem_configs:
        print(f"\n{'─' * 70}")
        print(f"Problem: {n_jobs} jobs × {n_machines} machines")
        print(f"{'─' * 70}")

        for seed in range(n_seeds):
            print(f"  Seed {seed + 1}/{n_seeds}:")

            for method in job_solver_methods:
                print(f"{method}...", flush=True)

                try:
                    result, metrics = run_integrated_experiment(
                        n_jobs=n_jobs,
                        n_machines=n_machines,
                        seed=seed,
                        job_solver_name=method,
                        route_solver_name="astar",
                        assigner_name="random",
                        metrics_monitor_names=metrics_monitors
                    )
                    results.append(result)
                    print("✓")
                except Exception as e:
                    print(f"✗ 运行异常,原因如下:{e}")

            print()

    # =========== 指标计算 ===========

    if not results:
        print("\n[Error] No results collected. All experiments failed. Please check the error messages above.")
        return pd.DataFrame()

    # 创建 DataFrame
    df = pd.DataFrame([r.to_dict() for r in results])

    # 保存完整结果
    csv_path = Path(output_dir) / "full_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Full results saved to: {csv_path}")

    # 生成汇总统计
    summary_stats = []
    for n_jobs, n_machines in problem_configs:
        subset = df[(df['n_jobs'] == n_jobs) & (df['n_machines'] == n_machines)]

        for method in job_solver_methods:
            method_data = subset[subset['method'] == method]

            if len(method_data) > 0:
                makespan_mean = method_data['makespan'].mean()
                travel_time_mean = method_data['total_agv_travel_time'].mean()
                congestion_mean = method_data['agv_congestion_events'].mean()
                waiting_time_mean = method_data['agv_avg_waiting_time'].mean()

                summary_stats.append({
                    'Problem': f"{n_jobs}×{n_machines}",
                    'Method': method,
                    'Makespan (avg)': f"{makespan_mean:.2f}",
                    'Travel Time (avg)': f"{travel_time_mean:.2f}",
                    'Congestion (avg)': f"{congestion_mean:.1f}",
                    'Wait Time (avg)': f"{waiting_time_mean:.2f}"
                })

    summary_df = pd.DataFrame(summary_stats)
    summary_path = Path(output_dir) / "summary_statistics.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"✓ Summary statistics saved to: {summary_path}\n")

    # 打印汇总表格
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print("=" * 70)

    # 生成图表
    generate_visualizations(df, job_solver_methods, output_dir)

    return df


def generate_visualizations(df: pd.DataFrame, job_solver_methods: List[str], output_dir: str):
    """
    生成对比图表（适配多个调度方法）
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 设置美化风格
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (14, 5)

    # 获取唯一的问题规模
    problem_labels = df.apply(lambda r: f"{int(r['n_jobs'])}×{int(r['n_machines'])}", axis=1).unique()

    # 图1: 不同方法的 Makespan 对比
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # 柱状图: 不同方法的平均 Makespan
    summary_data = []
    for label in problem_labels:
        parts = label.split('×')
        n_jobs, n_machines = int(parts[0]), int(parts[1])
        subset = df[(df['n_jobs'] == n_jobs) & (df['n_machines'] == n_machines)]

        row_data = {'Problem': label}
        for method in job_solver_methods:
            method_data = subset[subset['method'] == method]['makespan'].mean()
            row_data[method] = method_data
        summary_data.append(row_data)

    summary_df = pd.DataFrame(summary_data)
    x = np.arange(len(summary_df))
    width = 0.35 / max(1, len(job_solver_methods) - 1) if len(job_solver_methods) > 1 else 0.35

    colors = plt.cm.Set2(np.linspace(0, 1, len(job_solver_methods)))
    for i, method in enumerate(job_solver_methods):
        offset = width * (i - len(job_solver_methods) / 2 + 0.5)
        axes[0].bar(x + offset, summary_df[method], width, label=method, color=colors[i], alpha=0.8)

    axes[0].set_xlabel('Problem Size (Jobs × Machines)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Makespan', fontsize=11, fontweight='bold')
    axes[0].set_title('Makespan Comparison Across Methods', fontsize=12, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(summary_df['Problem'])
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)

    # 图2: 相对改进（以第一个方法为基准）
    if len(job_solver_methods) > 1:
        baseline_method = job_solver_methods[0]
        improvements_data = []
        for idx, row in summary_df.iterrows():
            problem = row['Problem']
            baseline_makespan = row[baseline_method]
            improvements = {'Problem': problem}
            for method in job_solver_methods[1:]:
                improvement = (baseline_makespan - row[method]) / baseline_makespan * 100
                improvements[method] = improvement
            improvements_data.append(improvements)

        improvements_df = pd.DataFrame(improvements_data)
        x = np.arange(len(improvements_df))
        width = 0.35

        for i, method in enumerate(job_solver_methods[1:]):
            offset = width * (i - len(job_solver_methods[1:]) / 2 + 0.5)
            colors_imp = ['#2ECC71' if v > 0 else '#E74C3C' for v in improvements_df[method]]
            axes[1].bar(x + offset, improvements_df[method], width, label=method, alpha=0.8)

        axes[1].set_xlabel('Problem Size (Jobs × Machines)', fontsize=11, fontweight='bold')
        axes[1].set_ylabel(f'Improvement vs {baseline_method} (%)', fontsize=11, fontweight='bold')
        axes[1].set_title('Improvement Comparison', fontsize=12, fontweight='bold')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(improvements_df['Problem'])
        axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, 'Only one method - no comparison available',
                     ha='center', va='center', transform=axes[1].transAxes)
        axes[1].axis('off')

    plt.tight_layout()
    chart_path = output_path / 'comparison_results.png'
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {chart_path}")
    plt.close()


# ============================================================================
# 主程序
# ============================================================================

if __name__ == '__main__':
    print('\n' + '=' * 70)
    print('PRE-EXPERIMENT: INTEGRATED AGV SCHEDULING METHODS COMPARISON')
    print('=' * 70)

    output_dir = f'{PRE_EXP_RESULTS_BASE}/experiment_results'

    if ENV_AVAILABLE:
        print('\n✓ GridFactoryEnv and Coordinator available')
        print('Running integrated experiments with different Job Solvers...\n')
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        job_solver_methods = ["best", "greedy"]  # 可选: "best", "greedy", 等
        agv_solver_methods = ["astar", "greedy", "instance"]  # 可选: "best", "greedy", 等
        assigner_solver_methods = []  # 可选: "best", "greedy", 等
        metrics_monitors = []  # ["job_time_monitor", "job_load_monitor",
                               # "job_due_monitor","congestion_heatmap_monitor"]  # 可选: "congestion_heatmap_monitor", "job_time_monitor", 等

        # 运行完整实验
        results_df = run_full_experiment(
            output_dir=output_dir,
            job_solver_methods=job_solver_methods,
            agv_solver_methods=agv_solver_methods,
            assigner_solver_methods=assigner_solver_methods,
            metrics_monitors=metrics_monitors
        )

    else:
        print('\n✗ GridFactoryEnv not available. Cannot run integrated experiments.')
        print('Please ensure the following packages are properly installed:')
        print('  - sky_executor')
        print('  - pogema')
        sys.exit(1)

    print('\n' + '=' * 70)
    print('EXPERIMENT COMPLETE')
    print('=' * 70 + '\n')
