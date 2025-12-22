"""
快速测试脚本：在实验中打印阻塞热力图
Quick test: Print blockage heatmap during experiment
"""

import os
import sys

# 设置UTF-8编码
os.environ['PYTHONIOENCODING'] = 'utf-8'

# 设置matplotlib使用非交互式后端
import matplotlib
matplotlib.use('Agg')

# 运行实验
if __name__ == "__main__":
    from experiment.pre_experiment.run_preexperiment import run_full_experiment
    from experiment.file_path import PRE_EXP_RESULTS_BASE
    from pathlib import Path
    
    # 输出目录
    output_dir = f"{PRE_EXP_RESULTS_BASE}/experiment_with_heatmaps"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 80)
    print("EXPERIMENT WITH BLOCKAGE HEATMAP VISUALIZATION")
    print("=" * 80)
    print("\n启用以下Metrics Monitors:")
    print("  1. job_time_monitor_new - 工件时间指标")
    print("  2. job_load_monitor_new - 机器负载指标")
    print("  3. agv_metrics_monitor - AGV运输指标")
    print("  4. blockage_monitor - 阻塞热力图 (NEW!)")
    print("\n")
    
    # 运行实验，启用blockage_monitor
    job_solver_methods = ["best", "greedy"]
    
    results_df = run_full_experiment(
        output_dir=output_dir,
        job_solver_methods=job_solver_methods,
        agv_solver_methods=["astar"],
        assigner_solver_methods=["greedy"],
        metrics_monitors=[
            "job_time_monitor_new",
            "job_load_monitor_new",
            "agv_metrics_monitor",
            "blockage_monitor",  # 新增！
        ],
        enable_metrics=True,
    )
    
    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETE WITH HEATMAPS!")
    print("=" * 80)
    print(f"\n输出目录: {output_dir}")
    print(f"热力图文件: {output_dir}/blockage_heatmaps/")
    print("\n")
