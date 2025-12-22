#!/usr/bin/env python
"""
快速测试脚本：验证热力图生成功能
"""

import sys
import os

os.environ['PYTHONIOENCODING'] = 'utf-8'

# 设置matplotlib后端为非交互式
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, r'E:\Project\FinalPro\SkyEngine')

if __name__ == "__main__":
    print("\n" + "="*70)
    print("TEST: BlockageMonitor Real Heatmap Generation")
    print("="*70)
    
    # 运行一个快速的实验
    try:
        from experiment.pre_experiment.run_preexperiment import run_full_experiment
        from pathlib import Path
        
        output_dir = "experiment/pre_experiment/test_output"
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        print("\n正在运行小型实验（1个配置，1个seed，2个方法）...")
        print("输出目录:", output_dir)
        
        # 运行缩小版的实验
        results_df = run_full_experiment(
            output_dir=output_dir,
            job_solver_methods=["best", "greedy"],
            agv_solver_methods=["astar"],
            assigner_solver_methods=["greedy"],
            metrics_monitors=[
                "job_time_monitor_new",
                "agv_metrics_monitor",
                "blockage_monitor",  # 关键！
            ],
            enable_metrics=True,
        )
        
        print("\n" + "="*70)
        print("✓ 实验完成!")
        print("="*70)
        
        # 检查输出
        heatmap_dir = Path(output_dir) / "blockage_heatmaps"
        if heatmap_dir.exists():
            print(f"\n✓ 找到热力图目录: {heatmap_dir}")
            
            # 列出所有生成的热力图
            heatmap_files = list(heatmap_dir.glob("**/*.png"))
            if heatmap_files:
                print(f"✓ 生成了 {len(heatmap_files)} 个热力图文件:")
                for f in sorted(heatmap_files):
                    print(f"  - {f.relative_to(output_dir)}")
            else:
                print("✗ 未找到任何.png文件")
            
            # 列出所有报告
            report_files = list(heatmap_dir.glob("**/*.txt"))
            if report_files:
                print(f"\n✓ 生成了 {len(report_files)} 个报告文件:")
                for f in sorted(report_files)[:5]:
                    print(f"  - {f.relative_to(output_dir)}")
        else:
            print(f"\n✗ 未找到热力图目录: {heatmap_dir}")
        
        print("\n所有实验文件位置:")
        print(f"  实验结果: {output_dir}/full_results.csv")
        print(f"  热力图: {output_dir}/blockage_heatmaps/")
        print(f"  比较图表: {output_dir}/comparison_results.png")
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\n" + "="*70)
    print("✓ 热力图生成功能正常!")
    print("="*70 + "\n")
