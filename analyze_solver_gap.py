#!/usr/bin/env python
"""
分析best solver计划与实际执行的差距
Analyze the gap between best solver's plan and actual execution
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
from sky_executor.grid_factory.factory.Component.JobSolver.job_solver_factory import JobSolverFactory
from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import RouteSolverFactory
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Benchmark.benchmark_generator import create_benchmark_problem


def analyze_solver_execution(consider_agv_delay=False):
    """
    运行一个小规模问题，分析best solver的计划质量
    
    Args:
        consider_agv_delay: 是否在OR-Tools模型中考虑AGV延迟
    """
    print(f"\n{'='*80}")
    print(f"分析 Best Solver (consider_agv_delay={consider_agv_delay})")
    print(f"{'='*80}\n")
    
    # 创建小规模测试问题
    problem_config = {
        "n_jobs": 5,
        "n_machines": 3,
        "n_agvs": 2,  # 注意：只有2个AGV
        "seed": 42
    }
    
    problem = create_benchmark_problem(
        name="TestProblem",
        n_jobs=problem_config["n_jobs"],
        n_machines=problem_config["n_machines"],
        n_agvs=problem_config["n_agvs"],
        seed=problem_config["seed"]
    )
    
    # 创建环境
    env = GridFactoryEnv(
        machine_configs=problem.machine_configs,
        job_configs=problem.job_configs,
        n_agvs=problem.n_agvs,
        seed=problem_config["seed"]
    )
    
    # 创建求解器（带AGV延迟参数）
    job_solver = JobSolverFactory.create("best", consider_agv_delay=consider_agv_delay)
    route_solver = RouteSolverFactory.create("prioritized_planning")
    assigner = AssignerFactory.create("distance")
    
    coord = Coordinator(
        job_solver=job_solver,
        route_solver=route_solver,
        assigner=assigner
    )
    
    # 重置环境并获取初始观察
    obs, info = env.reset(seed=problem_config["seed"])
    
    # 第一步：best solver会生成完整计划
    print("\n[第一步] Best solver生成计划...")
    actions = coord.decide(obs)
    
    # 获取solver的计划信息
    if hasattr(job_solver, 'fixed_plan') and job_solver.fixed_plan:
        plan = job_solver.fixed_plan
        print(f"\n计划的makespan: {plan.stats.get('makespan', 'N/A')}")
        print(f"计划的transfer请求数: {len(plan.transfer_requests)}")
        print(f"OR-Tools模型考虑AGV延迟: {plan.stats.get('consider_agv_delay', False)}")
        
        # 分析计划中的AGV延迟
        print("\n分析计划中的转运任务:")
        total_planned_delay = 0
        for i, tr in enumerate(plan.transfer_requests[:10]):
            from_m = tr['from_machine']
            to_m = tr['to_machine']
            ready_time = tr['ready_time']
            
            # 如果有延迟估计器，计算预期延迟
            if hasattr(job_solver.solver, 'agv_delay_estimator'):
                estimated_delay = job_solver.solver.agv_delay_estimator(from_m, to_m)
                total_planned_delay += estimated_delay
                print(f"  Transfer {i}: M{from_m}→M{to_m} at t={ready_time}, "
                      f"estimated_delay={estimated_delay:.1f}")
        
        print(f"\n前10个转运任务的总预计延迟: {total_planned_delay:.1f}")
        print(f"平均每个转运任务延迟: {total_planned_delay/min(10, len(plan.transfer_requests)):.1f}")
    
    # 执行环境模拟
    print("\n[执行模拟] 运行环境直到完成...")
    obs, rewards, terminated, truncated, info = env.step(actions)
    
    timeline = 1
    max_steps = 1000
    actual_transfer_times = []  # 记录实际转运时间
    
    while timeline < max_steps:
        actions = coord.decide(obs)
        obs, rewards, terminated, truncated, info = env.step(actions)
        
        # 检查是否所有job完成
        jobs = obs.get("jobs", [])
        all_completed = all(job.is_completed for job in jobs)
        
        if all_completed:
            print(f"\n所有任务完成于时间步: {timeline}")
            break
        
        timeline += 1
    
    # 分析实际执行结果
    print(f"\n{'='*80}")
    print("实际执行结果分析")
    print(f"{'='*80}")
    print(f"实际makespan: {timeline}")
    
    if hasattr(job_solver, 'fixed_plan') and job_solver.fixed_plan:
        planned_makespan = plan.stats.get('makespan', 0)
        gap = timeline - planned_makespan
        gap_pct = (gap / planned_makespan * 100) if planned_makespan > 0 else 0
        
        print(f"计划makespan: {planned_makespan}")
        print(f"差距: {gap} 步 ({gap_pct:.1f}%)")
        
        if gap > 0:
            print("\n可能的差距原因:")
            print(f"  1. AGV数量限制 (只有{problem_config['n_agvs']}个AGV)")
            print("  2. AGV路径冲突和等待时间")
            print("  3. 路径规划失败或延迟")
            print("  4. 曼哈顿距离低估了实际路径长度")
    
    print(f"\n{'='*80}\n")
    return timeline


def main():
    """主函数：对比考虑和不考虑AGV延迟的差异"""
    
    print("\n" + "="*80)
    print("Best Solver 性能分析")
    print("="*80)
    
    # 测试1: 不考虑AGV延迟（原始best solver）
    makespan_without_delay = analyze_solver_execution(consider_agv_delay=False)
    
    # 测试2: 考虑AGV延迟（改进的best solver）
    makespan_with_delay = analyze_solver_execution(consider_agv_delay=True)
    
    # 对比
    print("\n" + "="*80)
    print("对比结果")
    print("="*80)
    print(f"不考虑AGV延迟的makespan: {makespan_without_delay}")
    print(f"考虑AGV延迟的makespan: {makespan_with_delay}")
    print(f"差异: {makespan_with_delay - makespan_without_delay}")
    
    if makespan_with_delay < makespan_without_delay:
        improvement = (makespan_without_delay - makespan_with_delay) / makespan_without_delay * 100
        print(f"改进: {improvement:.1f}%")
        print("✅ 考虑AGV延迟后性能提升")
    elif makespan_with_delay == makespan_without_delay:
        print("⚠️  两种方法性能相同")
    else:
        degradation = (makespan_with_delay - makespan_without_delay) / makespan_without_delay * 100
        print(f"退化: {degradation:.1f}%")
        print("❌ 考虑AGV延迟反而性能下降")
    
    print("\n关键问题:")
    print("为什么best solver的makespan会大于greedy?")
    print("1. OR-Tools假设无限AGV，实际只有有限AGV")
    print("2. OR-Tools不考虑AGV之间的路径冲突")
    print("3. 即使加入曼哈顿距离延迟，仍然低估实际路径时间")
    print("4. Greedy在实际执行中能动态适应AGV可用性")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
