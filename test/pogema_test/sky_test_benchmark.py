"""
Upgraded test with benchmark integration.

This extends sky_test_new_env.py to demonstrate:
1. Single run evaluation (like before)
2. Quick comparison of multiple solvers
3. Metrics export and analysis
"""

from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
from sky_executor.grid_factory.factory.Utils.pic_drawer import (
    draw_svg_with_machines_and_targets,
)
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory
from sky_executor.grid_factory.factory.Benchmark import (
    AlgorithmConfig,
    EvaluationRunner,
    BenchmarkScenario,
    MetricsAnalyzer,
)
import logging

logger = logging.getLogger(__name__)


def sky_test_new_env():
    """原始的单次环境测试（向后兼容）"""
    print("=== 测试新的环境交互方式 ===")
    env = GridFactoryEnv()
    obs, info = env.reset()

    res = draw_svg_with_machines_and_targets(env.pogema_env, env.env_timeline)
    print(f"机器位置: {env.pogema_env.grid_config.possible_targets_xy}")

    # 添加指标收集
    job_time_wrapper = MetricsMonitorFactory.raw_create("job_time_monitor")
    job_load_wrapper = MetricsMonitorFactory.raw_create("job_load_monitor")
    job_due_wrapper = MetricsMonitorFactory.raw_create("job_due_monitor")
    stats_save_wrapper = MetricsMonitorFactory.raw_create("stats_save_monitor")
    env.add_metrics_wrapper(
        [job_time_wrapper, job_load_wrapper, job_due_wrapper, stats_save_wrapper]
    )

    env.show_jobs()

    coordinator = Coordinator()
    for i in range(30):
        actions = coordinator.decide(obs)
        obs, rewards, terminations, truncations, infos = env.step(actions)
        res = draw_svg_with_machines_and_targets(env.pogema_env, env.env_timeline)
        with open(f"temp{env.env_timeline}.svg", "w") as f:
            f.write(res)

    print("=== 测试完成 ===")
    env.show_jobs()
    return True


def quick_eval():
    """快速对单个算法进行评估（包括指标计算）"""
    print("\n=== 快速算法评估 ===")

    # 定义场景
    scenario = BenchmarkScenario(
        name="quick_test",
        grid_size=16,
        num_machines=4,
        num_jobs=3,
        num_agvs=4,
        max_episode_steps=100,
        seed=42,
    )

    # 定义算法
    algo = AlgorithmConfig(
        name="Greedy Coordinator",
        solver_factory=Coordinator,
        description="Simple greedy baseline",
    )

    # 运行评估
    runner = EvaluationRunner(env_factory=GridFactoryEnv)
    metrics = runner.run(scenario, algo, verbose=True)

    # 打印结果
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Algorithm: {metrics.algorithm_name}")
    print(f"Scenario: {metrics.scenario_name}")
    print(f"Success: {metrics.success}")
    if metrics.success:
        print(f"\nJob Shop Metrics:")
        print(f"  Total Makespan: {metrics.total_makespan:.1f}")
        print(f"  Total Flowtime: {metrics.total_flowtime:.1f}")
        print(f"  Avg Job Flowtime: {metrics.avg_job_flowtime:.1f}")
        print(f"\nAGV Metrics:")
        print(f"  Avg Distance: {metrics.agv_avg_distance:.1f}")
        print(f"  Utilization: {metrics.agv_utilization:.1%}")
        print(f"  Avg Idle Time: {metrics.agv_avg_idle_time:.1f}")
        print(f"\nMachine Metrics:")
        print(f"  Utilization: {metrics.machine_utilization:.1%}")
        print(f"\nComputation:")
        print(f"  Solution Time: {metrics.solution_time:.2f}s")
        print(f"  Episode Length: {metrics.episode_length}")
    else:
        print(f"Error: {metrics.error_msg}")
    print("="*60)

    return metrics


def multi_algo_comparison():
    """对比多个算法（这里用相同的Coordinator但可扩展）"""
    print("\n=== 多算法对比评估 ===")

    # 定义对比的算法配置
    algorithms = [
        AlgorithmConfig(
            name="Baseline_v1",
            solver_factory=Coordinator,
            description="Default Coordinator",
        ),
        # 可以在此处添加更多算法
        # AlgorithmConfig(
        #     name="Optimized_v2",
        #     solver_factory=lambda: OptimizedCoordinator(...),
        #     description="Optimized variant",
        # ),
    ]

    # 定义多个测试场景
    scenarios = [
        BenchmarkScenario(
            name="small_scenario",
            grid_size=12,
            num_machines=3,
            num_jobs=2,
            num_agvs=3,
            max_episode_steps=50,
            seed=42,
        ),
        BenchmarkScenario(
            name="medium_scenario",
            grid_size=16,
            num_machines=6,
            num_jobs=4,
            num_agvs=5,
            max_episode_steps=100,
            seed=42,
        ),
    ]

    # 运行对比
    runner = EvaluationRunner(env_factory=GridFactoryEnv)
    all_results = []

    for algo in algorithms:
        print(f"\n评估算法: {algo.name}")
        for scenario in scenarios:
            metrics = runner.run(scenario, algo, verbose=False)
            all_results.append(metrics)
            status = "✓" if metrics.success else "✗"
            print(f"  {status} {scenario.name}: makespan={metrics.total_makespan:.1f}")

    # 分析结果
    analyzer = MetricsAnalyzer(all_results)
    print("\n" + analyzer.comparison_table())

    return all_results


if __name__ == "__main__":
    try:
        # 运行原始测试
        print("\n" + "="*80)
        print("1. ORIGINAL ENV TEST")
        print("="*80)
        sky_test_new_env()

        # 快速单算法评估
        print("\n" + "="*80)
        print("2. QUICK ALGORITHM EVALUATION")
        print("="*80)
        quick_eval()

        # 多算法对比
        print("\n" + "="*80)
        print("3. MULTI-ALGORITHM COMPARISON")
        print("="*80)
        multi_algo_comparison()

        print("\n" + "="*80)
        print("🎉 所有测试通过！")
        print("="*80)

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
