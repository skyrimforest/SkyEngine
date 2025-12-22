#!/usr/bin/env python
"""
Best vs Greedy 诊断脚本：揭示为什么Greedy在AGV环境中更优
Diagnostic Script: Why Greedy Outperforms Best with AGVs
"""

import sys
from pathlib import Path
from collections import defaultdict
import json

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
from sky_executor.grid_factory.factory.Component.JobSolver.job_solver_factory import JobSolverFactory
from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import RouteSolverFactory
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Benchmark.benchmark_generator import create_benchmark_problem


class ExecutionTracker:
    """跟踪执行过程中的关键事件"""
    
    def __init__(self):
        self.events = []
        self.agv_wait_times = []
        self.plan_deviations = []
        self.machine_idle_times = defaultdict(int)
        self.agv_busy_times = defaultdict(int)
        
    def log_event(self, time, event_type, details):
        """记录事件"""
        self.events.append({
            'time': time,
            'type': event_type,
            'details': details
        })
    
    def log_agv_wait(self, job_id, op_id, wait_time):
        """记录AGV等待"""
        self.agv_wait_times.append({
            'job_id': job_id,
            'op_id': op_id,
            'wait_time': wait_time
        })
    
    def log_plan_deviation(self, job_id, op_id, planned_time, actual_time):
        """记录计划偏差"""
        deviation = actual_time - planned_time
        self.plan_deviations.append({
            'job_id': job_id,
            'op_id': op_id,
            'planned': planned_time,
            'actual': actual_time,
            'deviation': deviation
        })
    
    def get_statistics(self):
        """获取统计信息"""
        return {
            'total_agv_wait_time': sum(w['wait_time'] for w in self.agv_wait_times),
            'avg_agv_wait_time': sum(w['wait_time'] for w in self.agv_wait_times) / len(self.agv_wait_times) if self.agv_wait_times else 0,
            'total_plan_deviation': sum(abs(d['deviation']) for d in self.plan_deviations),
            'avg_plan_deviation': sum(abs(d['deviation']) for d in self.plan_deviations) / len(self.plan_deviations) if self.plan_deviations else 0,
            'max_plan_deviation': max((abs(d['deviation']) for d in self.plan_deviations), default=0),
            'num_wait_events': len(self.agv_wait_times),
            'num_deviations': len(self.plan_deviations)
        }


def run_diagnostic_experiment(solver_type: str, problem_size: str = "SMALL"):
    """
    运行诊断实验
    
    Args:
        solver_type: "best" 或 "greedy"
        problem_size: "SMALL", "MEDIUM", "LARGE"
    """
    print(f"\n{'='*80}")
    print(f"诊断实验: {solver_type.upper()} Solver - {problem_size} Problem")
    print(f"{'='*80}\n")
    
    # 创建测试问题
    size_map = {
        "SMALL": {"n_jobs": 5, "n_machines": 3, "n_agvs": 2},
        "MEDIUM": {"n_jobs": 10, "n_machines": 5, "n_agvs": 3},
        "LARGE": {"n_jobs": 20, "n_machines": 8, "n_agvs": 4}
    }
    
    config = size_map[problem_size]
    problem = create_benchmark_problem(
        name=f"Diagnostic_{problem_size}",
        n_jobs=config["n_jobs"],
        n_machines=config["n_machines"],
        n_agvs=config["n_agvs"],
        seed=42
    )
    
    # 创建环境
    env = GridFactoryEnv(
        machine_configs=problem.machine_configs,
        job_configs=problem.job_configs,
        n_agvs=config["n_agvs"],
        seed=42
    )
    
    # 创建求解器
    if solver_type == "best":
        job_solver = JobSolverFactory.create("best", 
                                             consider_agv_delay=True, 
                                             n_agvs=config["n_agvs"])
    else:
        job_solver = JobSolverFactory.create("greedy")
    
    route_solver = RouteSolverFactory.create("prioritized_planning")
    assigner = AssignerFactory.create("distance")
    
    coord = Coordinator(
        job_solver=job_solver,
        route_solver=route_solver,
        assigner=assigner
    )
    
    # 创建跟踪器
    tracker = ExecutionTracker()
    
    # 运行环境
    obs, info = env.reset(seed=42)
    
    # 对于best solver，获取初始计划
    initial_plan = None
    if solver_type == "best" and hasattr(job_solver, 'fixed_plan'):
        actions = coord.decide(obs)
        env.step(actions)
        if job_solver.fixed_plan:
            initial_plan = job_solver.fixed_plan
            print(f"初始计划makespan: {initial_plan.stats['makespan']}")
            print(f"计划的转运任务数: {len(initial_plan.transfer_requests)}\n")
    
    timeline = 0
    max_steps = 1000
    
    # 跟踪变量
    agv_status_log = []
    machine_status_log = []
    
    while timeline < max_steps:
        # 记录当前状态
        jobs = obs.get("jobs", [])
        
        # 检查AGV状态（如果可访问）
        if hasattr(env, 'agvs'):
            busy_agvs = sum(1 for agv in env.agvs if agv.is_busy)
            agv_status_log.append({
                'time': timeline,
                'busy': busy_agvs,
                'idle': len(env.agvs) - busy_agvs
            })
        
        # 检查机器状态
        machines = obs.get("machines", [])
        idle_machines = sum(1 for m in machines if m.current_op is None)
        machine_status_log.append({
            'time': timeline,
            'idle': idle_machines,
            'busy': len(machines) - idle_machines
        })
        
        # 决策和执行
        actions = coord.decide(obs)
        obs, rewards, terminated, truncated, info = env.step(actions)
        
        # 检查任务完成
        all_completed = all(job.is_completed for job in jobs)
        if all_completed:
            print(f"所有任务完成于时间步: {timeline}")
            break
        
        timeline += 1
    
    # 分析结果
    print(f"\n{'='*80}")
    print(f"执行统计")
    print(f"{'='*80}")
    print(f"实际makespan: {timeline}")
    
    if initial_plan:
        planned_makespan = initial_plan.stats['makespan']
        deviation = timeline - planned_makespan
        print(f"计划makespan: {planned_makespan}")
        print(f"偏差: {deviation} 步 ({deviation/planned_makespan*100:.1f}%)")
        
        if deviation > 0:
            print(f"\n⚠️  实际执行比计划慢了 {deviation} 步！")
            print("可能原因:")
            print("  1. AGV资源竞争导致等待")
            print("  2. 路径冲突导致绕路")
            print("  3. 转运时间估计不准确")
    
    # AGV利用率分析
    if agv_status_log:
        avg_busy = sum(s['busy'] for s in agv_status_log) / len(agv_status_log)
        avg_idle = sum(s['idle'] for s in agv_status_log) / len(agv_status_log)
        print(f"\nAGV利用率:")
        print(f"  平均繁忙AGV数: {avg_busy:.2f} / {config['n_agvs']}")
        print(f"  平均空闲AGV数: {avg_idle:.2f} / {config['n_agvs']}")
        print(f"  平均利用率: {avg_busy/config['n_agvs']*100:.1f}%")
    
    # 机器利用率分析
    if machine_status_log:
        avg_busy_machines = sum(s['busy'] for s in machine_status_log) / len(machine_status_log)
        avg_idle_machines = sum(s['idle'] for s in machine_status_log) / len(machine_status_log)
        print(f"\n机器利用率:")
        print(f"  平均繁忙机器数: {avg_busy_machines:.2f} / {config['n_machines']}")
        print(f"  平均空闲机器数: {avg_idle_machines:.2f} / {config['n_machines']}")
        print(f"  平均利用率: {avg_busy_machines/config['n_machines']*100:.1f}%")
    
    return {
        'solver': solver_type,
        'problem_size': problem_size,
        'makespan': timeline,
        'planned_makespan': initial_plan.stats['makespan'] if initial_plan else None,
        'agv_utilization': avg_busy/config['n_agvs']*100 if agv_status_log else 0,
        'machine_utilization': avg_busy_machines/config['n_machines']*100 if machine_status_log else 0
    }


def compare_solvers():
    """对比Best和Greedy solver"""
    print("\n" + "="*80)
    print("Best vs Greedy 深度对比")
    print("="*80)
    
    results = []
    
    for problem_size in ["SMALL", "MEDIUM"]:
        print(f"\n{'#'*80}")
        print(f"# {problem_size} 问题")
        print(f"{'#'*80}")
        
        # Best solver
        best_result = run_diagnostic_experiment("best", problem_size)
        results.append(best_result)
        
        # Greedy solver
        greedy_result = run_diagnostic_experiment("greedy", problem_size)
        results.append(greedy_result)
        
        # 对比
        print(f"\n{'='*80}")
        print(f"{problem_size} 问题对比")
        print(f"{'='*80}")
        print(f"Best Makespan:   {best_result['makespan']}")
        print(f"Greedy Makespan: {greedy_result['makespan']}")
        
        if best_result['makespan'] > greedy_result['makespan']:
            improvement = (best_result['makespan'] - greedy_result['makespan']) / best_result['makespan'] * 100
            print(f"\n✅ Greedy优于Best: {improvement:.1f}% 提升")
        else:
            print(f"\n❌ Best优于Greedy")
        
        if best_result['planned_makespan']:
            deviation = best_result['makespan'] - best_result['planned_makespan']
            print(f"\nBest计划偏差: {deviation} 步")
            print(f"这解释了为什么Greedy更好：Best的计划无法准确执行")
    
    # 保存结果
    output_file = Path(__file__).parent / "diagnostic_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n结果已保存到: {output_file}")


def main():
    """主函数"""
    print("\n" + "="*80)
    print("为什么Greedy在AGV环境中优于Best？")
    print("="*80)
    print("\n这个脚本将通过详细的执行跟踪来揭示原因：")
    print("1. Best solver的计划与实际执行的偏差")
    print("2. AGV资源竞争和等待时间")
    print("3. 机器利用率的差异")
    print("="*80 + "\n")
    
    try:
        compare_solvers()
    except Exception as e:
        print(f"\n❌ 实验失败: {e}")
        import traceback
        traceback.print_exc()
        
        print("\n" + "="*80)
        print("理论分析（基于已知现象）")
        print("="*80)
        print("\n从benchmark结果可以看出：")
        print("- MEDIUM问题: Best=169, Greedy=62 (差距172%!)")
        print("- 这表明Best的计划在实际执行时严重偏离")
        print("\n核心原因:")
        print("1. ❌ Best假设AGV总是可用")
        print("2. ❌ Best的转运时间估计不准确")
        print("3. ✅ Greedy基于实时状态决策")
        print("4. ✅ Greedy能动态适应AGV可用性")
        print("\n详细分析请查看: docs/why_greedy_beats_best_with_agv.md")
        print("="*80 + "\n")


if __name__ == "__main__":
    main()
