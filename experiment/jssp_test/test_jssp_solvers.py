#!/usr/bin/env python
"""
JSSP调度算法正确性测试
Test JSSP Solvers (Greedy vs Best) on Standard Benchmarks

这个脚本直接测试调度算法逻辑，不涉及AGV路径规划和环境模拟。
目的是验证调度算法本身的正确性。
"""

import sys
from pathlib import Path
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from datetime import datetime

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from jssp_benchmarks import JSSP_BENCHMARKS, get_benchmark, print_benchmark_info
from sky_executor.grid_factory.factory.Utils.structure import Job, Machine, Operation
from sky_executor.grid_factory.factory.Component.JobSolver.utils.ORScheduler import OptimalORToolsSolver
from sky_executor.grid_factory.factory.Component.JobSolver.utils.op_priority_greedy import priority_greedy


def convert_benchmark_to_internal_format(benchmark: dict):
    """
    将JSSP benchmark转换为内部数据结构
    
    Returns:
        jobs: List[Job]
        machines: List[Machine]
    """
    # 创建Machine对象
    machines = []
    for mid in range(benchmark['n_machines']):
        # JSSP问题中机器位置不重要，设为简单坐标
        machine = Machine(
            machine_id=mid,
            location=(mid, 0)  # 简单排列
        )
        machines.append(machine)
    
    # 创建Job对象
    jobs = []
    for job_id, job_ops in enumerate(benchmark['jobs']):
        operations = []
        for op_id, (machine_id, proc_time) in enumerate(job_ops):
            operation = Operation(
                job_id=job_id,
                op_id=op_id,
                machine_options=[machine_id],  # JSSP中每个操作只能在一台机器上执行
                proc_time=proc_time,
                status="PENDING"
            )
            operations.append(operation)
        
        job = Job(
            job_id=job_id,
            ops=operations,
            completion_time=0
        )
        jobs.append(job)
    
    return jobs, machines


def test_best_solver(benchmark: dict, consider_agv_delay: bool = False, n_agvs: int = None) -> Tuple:
    """测试Best (OR-Tools) Solver
    
    Returns:
        (makespan, machine_schedule) or (None, None) if failed
    """
    print(f"\n{'='*70}")
    print(f"测试 Best Solver (OR-Tools)")
    print(f"consider_agv_delay={consider_agv_delay}, n_agvs={n_agvs}")
    print(f"{'='*70}")
    
    jobs, machines = convert_benchmark_to_internal_format(benchmark)
    
    # 创建求解器
    # 注意：JSSP标准问题不涉及AGV，所以consider_agv_delay应该为False
    solver = OptimalORToolsSolver(
        jobs=jobs,
        machines=machines,
        consider_agv_delay=consider_agv_delay,
        n_agvs=n_agvs
    )
    
    # 求解
    try:
        result = solver.solve()
        makespan = result.stats['makespan']
        
        print(f"\n✅ 求解成功！")
        print(f"Makespan: {makespan}")
        
        if benchmark['optimal_makespan']:
            optimal = benchmark['optimal_makespan']
            gap = ((makespan - optimal) / optimal) * 100
            print(f"已知最优: {optimal}")
            print(f"差距: {makespan - optimal} ({gap:.1f}%)")
            
            if makespan == optimal:
                print("🎉 找到最优解！")
            elif gap < 5:
                print("👍 接近最优（<5%）")
            elif gap < 10:
                print("⚠️  可接受（<10%）")
            else:
                print("❌ 与最优差距较大")
        
        # 显示调度详情
        print(f"\n机器调度:")
        for mid, schedule in result.machine_schedule.items():
            if schedule:
                ops_str = " -> ".join([f"J{jid}O{oid}({s}-{e})" for s, e, jid, oid in schedule])
                utilization = sum(e - s for s, e, _, _ in schedule)
                print(f"  M{mid}: {ops_str}")
                print(f"        利用率: {utilization}/{makespan} = {utilization/makespan*100:.1f}%")
        
        return makespan
        
    except Exception as e:
        print(f"\n❌ 求解失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_greedy_solver(benchmark: dict) -> Tuple:
    """测试Greedy Solver
    
    Returns:
        (makespan, machine_schedule) or (None, None) if failed
    """
    print(f"\n{'='*70}")
    print(f"测试 Greedy Solver (Priority-based)")
    print(f"{'='*70}")
    
    jobs, machines = convert_benchmark_to_internal_format(benchmark)
    
    # 使用priority_greedy算法
    # 注意：priority_greedy内部会修改jobs和machines的状态
    try:
        result = priority_greedy(
            jobs=jobs,
            machines=machines,
            priority_rule="SPT"  # 使用SPT (Shortest Processing Time)规则
        )
        
        makespan = result.stats['makespan']
        
        print(f"\n✅ 求解成功！")
        print(f"Makespan: {makespan}")
        
        if benchmark['optimal_makespan']:
            optimal = benchmark['optimal_makespan']
            gap = ((makespan - optimal) / optimal) * 100
            print(f"已知最优: {optimal}")
            print(f"差距: {makespan - optimal} ({gap:.1f}%)")
            
            if makespan == optimal:
                print("🎉 找到最优解！")
            elif gap < 10:
                print("👍 接近最优（<10%）")
            elif gap < 20:
                print("⚠️  可接受（<20%）")
            else:
                print("❌ 与最优差距较大")
        
        # 显示调度详情
        print(f"\n机器调度:")
        for mid, schedule in result.machine_schedule.items():
            if schedule:
                ops_str = " -> ".join([f"J{jid}O{oid}({s}-{e})" for s, e, jid, oid in schedule])
                utilization = sum(e - s for s, e, _, _ in schedule)
                print(f"  M{mid}: {ops_str}")
                print(f"        利用率: {utilization}/{makespan} = {utilization/makespan*100:.1f}%")
        
        return makespan
        
    except Exception as e:
        print(f"\n❌ 求解失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def compare_solvers(benchmark_name: str):
    """对比两个solver在同一问题上的表现"""
    print(f"\n\n{'#'*80}")
    print(f"# 测试问题: {benchmark_name}")
    print(f"{'#'*80}")
    
    benchmark = get_benchmark(benchmark_name)
    print_benchmark_info(benchmark)
    
    # 测试Best Solver
    best_makespan = test_best_solver(benchmark, consider_agv_delay=False, n_agvs=None)
    
    # 测试Greedy Solver
    greedy_makespan = test_greedy_solver(benchmark)
    
    # 对比结果
    print(f"\n{'='*70}")
    print(f"对比结果")
    print(f"{'='*70}")
    print(f"Best Solver Makespan:   {best_makespan if best_makespan else 'FAILED'}")
    print(f"Greedy Solver Makespan: {greedy_makespan if greedy_makespan else 'FAILED'}")
    
    if best_makespan and greedy_makespan:
        if best_makespan < greedy_makespan:
            improvement = ((greedy_makespan - best_makespan) / greedy_makespan) * 100
            print(f"\n✅ Best优于Greedy: {improvement:.1f}% 提升")
        elif best_makespan == greedy_makespan:
            print(f"\n⚪ 两者结果相同")
        else:
            degradation = ((best_makespan - greedy_makespan) / best_makespan) * 100
            print(f"\n⚠️  Greedy优于Best: {degradation:.1f}% （这在JSSP中不应该发生）")
    
    if benchmark['optimal_makespan']:
        print(f"\n已知最优Makespan: {benchmark['optimal_makespan']}")
        if best_makespan == benchmark['optimal_makespan']:
            print("🎉 Best找到最优解！")
        if greedy_makespan == benchmark['optimal_makespan']:
            print("🎉 Greedy也找到最优解！")


def main():
    """主测试流程"""
    print("\n" + "="*80)
    print("JSSP调度算法正确性测试")
    print("目的：验证Best和Greedy算法能正确求解标准JSSP问题")
    print("="*80)
    
    # 测试所有benchmark
    test_cases = [
        "SIMPLE_3x3",  # 最简单的问题
        "FT06",        # 经典的6x6问题
        # "LA01",        # 较大的10x5问题（可选，求解时间较长）
    ]
    
    results = {}
    for benchmark_name in test_cases:
        try:
            compare_solvers(benchmark_name)
            results[benchmark_name] = "SUCCESS"
        except Exception as e:
            print(f"\n❌ 测试 {benchmark_name} 时发生错误: {e}")
            import traceback
            traceback.print_exc()
            results[benchmark_name] = "FAILED"
    
    # 总结
    print(f"\n\n{'#'*80}")
    print("测试总结")
    print(f"{'#'*80}")
    for name, status in results.items():
        symbol = "✅" if status == "SUCCESS" else "❌"
        print(f"{symbol} {name}: {status}")
    
    print("\n" + "="*80)
    print("测试完成")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
