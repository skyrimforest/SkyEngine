#!/usr/bin/env python
"""
Monitor 指标加载和分析示例脚本

演示如何使用 MetricsMonitorFactory 的静态方法
来加载、分析和可视化实验产生的指标数据
"""

from pathlib import Path
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory

try:
    import matplotlib.pyplot as plt
    import numpy as np
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("[Warning] matplotlib not available, visualization will be skipped")


def example_1_load_single_run():
    """示例1：加载单个运行的指标"""
    print("\n" + "=" * 70)
    print("示例 1: 加载单个运行的指标")
    print("=" * 70)
    
    # 加载第一个运行的指标
    try:
        run_metrics = MetricsMonitorFactory.load_metrics_from_run('./metrics/0001')
        
        print(f"✓ Loaded {len(run_metrics)} steps")
        
        # 显示第一步的数据
        first_step = sorted(run_metrics.keys())[0]
        print(f"\n📋 First step ({first_step}) data:")
        
        for monitor_name, metrics in run_metrics[first_step].items():
            print(f"\n  {monitor_name}:")
            for key, value in list(metrics.items())[:3]:  # 只显示前3个指标
                print(f"    - {key}: {value}")
            if len(metrics) > 3:
                print(f"    ... ({len(metrics) - 3} more metrics)")
    
    except FileNotFoundError as e:
        print(f"⚠️  {e}")
        print("   Run './metrics/0001/' not found. Please run an experiment first.")


def example_2_load_all_runs():
    """示例2：加载所有运行的指标"""
    print("\n" + "=" * 70)
    print("示例 2: 加载所有运行的指标")
    print("=" * 70)
    
    try:
        all_metrics = MetricsMonitorFactory.load_all_metrics('./metrics')
        
        print(f"✓ Loaded {len(all_metrics)} runs\n")
        
        for run_id, run_data in sorted(all_metrics.items()):
            print(f"  Run {run_id}: {len(run_data)} steps recorded")
    
    except FileNotFoundError as e:
        print(f"⚠️  {e}")
        print("   ./metrics/ directory not found.")


def example_3_extract_timeseries():
    """示例3：提取时间序列"""
    print("\n" + "=" * 70)
    print("示例 3: 提取时间序列")
    print("=" * 70)
    
    try:
        run_metrics = MetricsMonitorFactory.load_metrics_from_run('./metrics/0001')
        
        # 提取 Makespan 时间序列
        makespan_series = MetricsMonitorFactory.get_metrics_timeseries(
            run_metrics,
            monitor_name='JobTimeMonitor',
            metric_key='makespan'
        )
        
        print(f"✓ Extracted makespan time series ({len(makespan_series)} points)\n")
        
        print("📈 Makespan trend (first 10 steps):")
        for step, value in makespan_series[:10]:
            print(f"  Step {step:04d}: {value:.2f}")
        
        if len(makespan_series) > 10:
            print(f"  ... ({len(makespan_series) - 10} more points)")
        
        # 计算统计
        if makespan_series:
            values = [v for _, v in makespan_series]
            print(f"\n📊 Statistics:")
            print(f"  Min: {min(values):.2f}")
            print(f"  Max: {max(values):.2f}")
            print(f"  Mean: {np.mean(values):.2f}")
            print(f"  Std: {np.std(values):.2f}")
    
    except FileNotFoundError as e:
        print(f"⚠️  {e}")


def example_4_export_csv():
    """示例4：导出为 CSV"""
    print("\n" + "=" * 70)
    print("示例 4: 导出为 CSV")
    print("=" * 70)
    
    try:
        run_metrics = MetricsMonitorFactory.load_metrics_from_run('./metrics/0001')
        
        # 导出所有指标
        output_path = MetricsMonitorFactory.export_metrics_to_csv(
            run_metrics,
            output_path='./analysis/metrics_export.csv'
        )
        
        print(f"✓ CSV export complete: {output_path}")
        
        # 导出指定的 Monitor
        output_path2 = MetricsMonitorFactory.export_metrics_to_csv(
            run_metrics,
            output_path='./analysis/job_time_metrics.csv',
            include_monitors=['JobTimeMonitor']
        )
        
        print(f"✓ Selective export: {output_path2}")
    
    except (FileNotFoundError, ImportError) as e:
        print(f"⚠️  {e}")


def example_5_print_summary():
    """示例5：打印汇总统计"""
    print("\n" + "=" * 70)
    print("示例 5: 打印汇总统计")
    print("=" * 70)
    
    try:
        run_metrics = MetricsMonitorFactory.load_metrics_from_run('./metrics/0001')
        MetricsMonitorFactory.print_metrics_summary(run_metrics)
    
    except FileNotFoundError as e:
        print(f"⚠️  {e}")


def example_6_visualize_timeseries():
    """示例6：可视化时间序列"""
    print("\n" + "=" * 70)
    print("示例 6: 可视化时间序列")
    print("=" * 70)
    
    if not MATPLOTLIB_AVAILABLE:
        print("⚠️  matplotlib not available, skipping visualization")
        return
    
    try:
        run_metrics = MetricsMonitorFactory.load_metrics_from_run('./metrics/0001')
        
        # 提取多个时间序列
        makespan_series = MetricsMonitorFactory.get_metrics_timeseries(
            run_metrics, 'JobTimeMonitor', 'makespan'
        )
        utilization_series = MetricsMonitorFactory.get_metrics_timeseries(
            run_metrics, 'JobLoadMonitor', 'avg_machine_utilization'
        )
        travel_time_series = MetricsMonitorFactory.get_metrics_timeseries(
            run_metrics, 'AGVMetricsMonitor', 'avg_agv_travel_time'
        )
        
        # 创建图表
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # 图1：Makespan
        if makespan_series:
            steps = [s[0] for s in makespan_series]
            values = [s[1] for s in makespan_series]
            axes[0].plot(steps, values, 'b-', linewidth=2, marker='o', markersize=3)
            axes[0].set_title('Makespan Over Time')
            axes[0].set_xlabel('Step')
            axes[0].set_ylabel('Makespan')
            axes[0].grid(True, alpha=0.3)
        
        # 图2：Machine Utilization
        if utilization_series:
            steps = [s[0] for s in utilization_series]
            values = [s[1] for s in utilization_series]
            axes[1].plot(steps, values, 'g-', linewidth=2, marker='s', markersize=3)
            axes[1].set_title('Machine Utilization Over Time')
            axes[1].set_xlabel('Step')
            axes[1].set_ylabel('Utilization Rate')
            axes[1].grid(True, alpha=0.3)
            axes[1].set_ylim([0, 1])
        
        # 图3：AGV Travel Time
        if travel_time_series:
            steps = [s[0] for s in travel_time_series]
            values = [s[1] for s in travel_time_series]
            axes[2].plot(steps, values, 'r-', linewidth=2, marker='^', markersize=3)
            axes[2].set_title('AGV Travel Time Over Time')
            axes[2].set_xlabel('Step')
            axes[2].set_ylabel('Travel Time (Avg per AGV)')
            axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存
        output_dir = Path('./analysis')
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / 'metrics_timeseries.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        
        print(f"✓ Visualization saved: {output_path}")
        plt.close()
    
    except FileNotFoundError as e:
        print(f"⚠️  {e}")


def example_7_compare_runs():
    """示例7：对比多个运行"""
    print("\n" + "=" * 70)
    print("示例 7: 对比多个运行")
    print("=" * 70)
    
    if not MATPLOTLIB_AVAILABLE:
        print("⚠️  matplotlib not available, skipping visualization")
        return
    
    try:
        all_metrics = MetricsMonitorFactory.load_all_metrics('./metrics')
        
        if len(all_metrics) < 2:
            print("⚠️  需要至少 2 个运行来进行对比")
            return
        
        # 对比不同运行的 Makespan
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for run_id in sorted(all_metrics.keys())[:3]:  # 对比前 3 个运行
            run_data = all_metrics[run_id]
            makespan_series = MetricsMonitorFactory.get_metrics_timeseries(
                run_data, 'JobTimeMonitor', 'makespan'
            )
            
            if makespan_series:
                steps = [s[0] for s in makespan_series]
                values = [s[1] for s in makespan_series]
                ax.plot(steps, values, linewidth=2, label=f'Run {run_id}', marker='o', markersize=3)
        
        ax.set_title('Makespan Comparison Across Runs')
        ax.set_xlabel('Step')
        ax.set_ylabel('Makespan')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        output_path = Path('./analysis/runs_comparison.png')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        
        print(f"✓ Comparison chart saved: {output_path}")
        plt.close()
    
    except FileNotFoundError as e:
        print(f"⚠️  {e}")


# ============================================================================
# 主函数
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Monitor 指标分析示例脚本")
    print("=" * 70)
    print("""
本脚本演示如何使用 MetricsMonitorFactory 的静态方法来：
  1. 加载单个运行的指标
  2. 加载所有运行的指标
  3. 提取时间序列
  4. 导出为 CSV
  5. 打印汇总统计
  6. 可视化时间序列
  7. 对比多个运行

前提条件：
  • 需要先运行实验生成指标数据到 ./metrics/ 目录
  • 使用 MetricsMonitorFactory 注册的 Monitor 并启用 enable_metrics=True

推荐用法：
  $ python example_metrics_analysis.py
    """)
    
    # 运行所有示例
    example_1_load_single_run()
    example_2_load_all_runs()
    example_3_extract_timeseries()
    example_4_export_csv()
    example_5_print_summary()
    example_6_visualize_timeseries()
    example_7_compare_runs()
    
    print("\n" + "=" * 70)
    print("所有示例执行完毕！")
    print("=" * 70 + "\n")
