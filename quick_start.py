#!/usr/bin/env python3
"""
SkyEngine Benchmark Platform - Quick Start Script

这个脚本演示如何快速开始使用评测平台。
运行方式：python quick_start.py
"""

import sys
from pathlib import Path

# 确保能导入 SkyEngine 模块
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

def main():
    print("=" * 70)
    print("🚀 SkyEngine Algorithm Benchmark Platform - Quick Start")
    print("=" * 70)
    
    # 步骤 1: 导入必要的模块
    print("\n[Step 1] Importing modules...")
    try:
        from sky_executor.grid_factory.factory.Benchmark import (
            BenchmarkManager,
            AlgorithmConfig,
            ScenarioBuilder,
            ProblemScale,
            MetricsAnalyzer,
            BenchmarkReporter,
        )
        from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
        from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
        print("  ✓ All modules imported successfully")
    except ImportError as e:
        print(f"  ✗ Import error: {e}")
        print("\n  Please make sure you're running from the correct directory:")
        print(f"  cd {project_root}")
        return 1

    # 步骤 2: 创建算法配置
    print("\n[Step 2] Creating algorithm configurations...")
    
    # 基线算法
    baseline_algo = AlgorithmConfig(
        name="Baseline Coordinator",
        solver_factory=Coordinator,
        description="Default greedy coordinator (FIFO scheduling)",
    )
    
    # 示例：使用 coordinator 组件策略字符串创建算法配置（新功能）
    try:
        compiled_algo = AlgorithmConfig.from_coordinator(
            name="CompiledCoordinator",
            job_strategy="greedy",
            route_strategy="astar",
            assigner_strategy="random",
            description="Coordinator constructed from component strategies",
        )
        algorithms = [baseline_algo, compiled_algo]
    except Exception:
        # 回退到只使用 baseline
        algorithms = [baseline_algo]
    print(f"  ✓ Created {len(algorithms)} algorithm configuration(s)")
    for algo in algorithms:
        print(f"    - {algo.name}: {algo.description}")

    # 步骤 3: 创建测试场景
    print("\n[Step 3] Creating benchmark scenarios...")
    
    # 为了快速演示，使用最小规模
    scales = [ProblemScale.SMALL]
    seeds = [42, 123]  # 两个种子，确保有多个样本
    
    scenarios = ScenarioBuilder.create_suite(scales, seeds)
    
    print(f"  ✓ Created {len(scenarios)} test scenario(s)")
    for scenario in scenarios:
        print(
            f"    - {scenario.name}: "
            f"{scenario.grid_size}×{scenario.grid_size} grid, "
            f"{scenario.num_machines} machines, "
            f"{scenario.num_jobs} jobs, "
            f"{scenario.num_agvs} AGVs"
        )

    # 步骤 4: 运行 benchmark
    print("\n[Step 4] Running benchmark...")
    print("  (This may take 30-60 seconds depending on your system...)\n")
    
    try:
        manager = BenchmarkManager(
            env_factory=GridFactoryEnv,
            results_dir="./benchmark_results",
        )
        
        results_by_algo = manager.run_benchmark(
            algorithms,
            scenarios,
            export_format="both",  # CSV + JSON
        )
        
        print(f"\n  ✓ Benchmark completed successfully!")
        print(f"  Results saved to: {manager.results_dir}")
        
    except Exception as e:
        print(f"\n  ✗ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # 步骤 5: 分析结果
    print("\n[Step 5] Analyzing results...")
    
    try:
        analyzer = MetricsAnalyzer(manager.all_results)
        
        print("\n" + "=" * 70)
        print("BENCHMARK SUMMARY")
        print("=" * 70)
        analyzer.print_summary()
        
    except Exception as e:
        print(f"  ✗ Analysis failed: {e}")
        return 1

    # 步骤 6: 生成报告
    print("\n[Step 6] Generating reports...")
    
    try:
        reporter = BenchmarkReporter(str(manager.results_dir))
        
        # 生成 Markdown 报告
        reporter.generate_report(results_by_algo, output_name="benchmark_report")
        print(f"  ✓ Markdown report: {manager.results_dir}/benchmark_report.md")
        
        # 尝试生成图表
        try:
            reporter.plot_comparison(results_by_algo, output_name="comparison")
            print(f"  ✓ Comparison plots: {manager.results_dir}/comparison_*.png")
        except ImportError:
            print("  ⚠ Matplotlib not installed, skipping plot generation")
            print("    Install with: pip install matplotlib")
        
        # 尝试 Excel 导出
        try:
            from sky_executor.grid_factory.factory.Benchmark import ExcelExporter
            ExcelExporter.export(
                results_by_algo,
                str(manager.results_dir / "benchmark_results.xlsx"),
            )
            print(f"  ✓ Excel export: {manager.results_dir}/benchmark_results.xlsx")
        except ImportError:
            print("  ⚠ openpyxl not installed, skipping Excel export")
            print("    Install with: pip install openpyxl")
            
    except Exception as e:
        print(f"  ⚠ Report generation warning: {e}")

    # 完成
    print("\n" + "=" * 70)
    print("✅ Quick start completed successfully!")
    print("=" * 70)
    
    print("\n📚 Next Steps:")
    print("  1. Read the detailed guide:")
    print("     sky_executor/grid_factory/factory/Benchmark/README.md")
    print()
    print("  2. Check the API reference:")
    print("     sky_executor/grid_factory/factory/Benchmark/QUICKSTART.md")
    print()
    print("  3. Integrate your own algorithm:")
    print("     sky_executor/grid_factory/factory/Benchmark/integration_guide.py")
    print()
    print("  4. View your results:")
    print(f"     cat benchmark_results/benchmark_report.md")
    print()
    print("💡 Tips:")
    print("  - To compare multiple algorithms, create AlgorithmConfig for each")
    print("  - To test larger problems, use ProblemScale.MEDIUM or LARGE")
    print("  - To add custom metrics, modify EvaluationRunner._extract_metrics()")
    print()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
