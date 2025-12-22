#!/usr/bin/env python
"""
JSSP算法对比可视化
Visualize JSSP Solver Comparison Results
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from datetime import datetime

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from jssp_benchmarks import get_benchmark
from sky_executor.grid_factory.factory.Utils.structure import Job, Machine, Operation
from sky_executor.grid_factory.factory.Component.JobSolver.utils.ORScheduler import OptimalORToolsSolver
from sky_executor.grid_factory.factory.Component.JobSolver.utils.op_priority_greedy import priority_greedy


def convert_benchmark_to_internal_format(benchmark: dict):
    """将JSSP benchmark转换为内部数据结构"""
    machines = []
    for mid in range(benchmark['n_machines']):
        machine = Machine(machine_id=mid, location=(mid, 0))
        machines.append(machine)
    
    jobs = []
    for job_id, job_ops in enumerate(benchmark['jobs']):
        operations = []
        for op_id, (machine_id, proc_time) in enumerate(job_ops):
            operation = Operation(
                job_id=job_id,
                op_id=op_id,
                machine_options=[machine_id],
                proc_time=proc_time,
                status="PENDING"
            )
            operations.append(operation)
        job = Job(job_id=job_id, ops=operations, completion_time=0)
        jobs.append(job)
    
    return jobs, machines


def solve_with_best(benchmark: dict):
    """使用Best solver求解"""
    jobs, machines = convert_benchmark_to_internal_format(benchmark)
    solver = OptimalORToolsSolver(jobs=jobs, machines=machines, 
                                   consider_agv_delay=False, n_agvs=None)
    result = solver.solve()
    return result.stats['makespan'], result.machine_schedule


def solve_with_greedy(benchmark: dict):
    """使用Greedy solver求解"""
    jobs, machines = convert_benchmark_to_internal_format(benchmark)
    result = priority_greedy(jobs=jobs, machines=machines, priority_rule="SPT")
    return result.stats['makespan'], result.machine_schedule


def plot_gantt_chart(machine_schedule: Dict, makespan: float, title: str, ax):
    """绘制甘特图"""
    # 颜色映射 - 每个job一个颜色
    job_ids = set()
    for schedule in machine_schedule.values():
        for _, _, jid, _ in schedule:
            job_ids.add(jid)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(job_ids)))
    job_colors = {jid: colors[i] for i, jid in enumerate(sorted(job_ids))}
    
    # 绘制
    machine_ids = sorted(machine_schedule.keys())
    for i, mid in enumerate(machine_ids):
        schedule = machine_schedule[mid]
        for start, end, jid, oid in schedule:
            duration = end - start
            ax.barh(i, duration, left=start, height=0.8,
                   color=job_colors[jid], edgecolor='black', linewidth=0.5)
            # 添加文本标签
            ax.text(start + duration/2, i, f'J{jid}O{oid}',
                   ha='center', va='center', fontsize=8, color='white', fontweight='bold')
    
    # 设置坐标轴
    ax.set_yticks(range(len(machine_ids)))
    ax.set_yticklabels([f'M{mid}' for mid in machine_ids])
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Machine', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.set_xlim(0, makespan * 1.02)
    
    # 添加图例
    legend_elements = [mpatches.Patch(color=job_colors[jid], label=f'Job {jid}')
                       for jid in sorted(job_ids)]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8, ncol=2)


def plot_makespan_comparison(results: Dict, output_dir: Path):
    """绘制Makespan对比图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    problems = list(results.keys())
    best_makespans = [results[p]['best_makespan'] for p in problems]
    greedy_makespans = [results[p]['greedy_makespan'] for p in problems]
    optimal_makespans = [results[p]['optimal'] for p in problems]
    
    x = np.arange(len(problems))
    width = 0.25
    
    # 左图：绝对makespan对比
    bars1 = ax1.bar(x - width, best_makespans, width, label='Best (OR-Tools)', 
                    color='#2ecc71', edgecolor='black', linewidth=1.5)
    bars2 = ax1.bar(x, greedy_makespans, width, label='Greedy (SPT)', 
                    color='#e74c3c', edgecolor='black', linewidth=1.5)
    bars3 = ax1.bar(x + width, optimal_makespans, width, label='Known Optimal', 
                    color='#3498db', edgecolor='black', linewidth=1.5, alpha=0.7)
    
    # 添加数值标签
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}',
                        ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax1.set_xlabel('Problem Instance', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Makespan', fontsize=12, fontweight='bold')
    ax1.set_title('Makespan Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(problems, fontsize=11)
    ax1.legend(fontsize=11)
    ax1.grid(axis='y', alpha=0.3)
    
    # 右图：与最优解的差距百分比
    best_gaps = [(results[p]['best_makespan'] - results[p]['optimal']) / results[p]['optimal'] * 100 
                 if results[p]['optimal'] > 0 else 0 for p in problems]
    greedy_gaps = [(results[p]['greedy_makespan'] - results[p]['optimal']) / results[p]['optimal'] * 100 
                   if results[p]['optimal'] > 0 else 0 for p in problems]
    
    bars1 = ax2.bar(x - width/2, best_gaps, width, label='Best Solver', 
                    color='#2ecc71', edgecolor='black', linewidth=1.5)
    bars2 = ax2.bar(x + width/2, greedy_gaps, width, label='Greedy Solver', 
                    color='#e74c3c', edgecolor='black', linewidth=1.5)
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax2.set_xlabel('Problem Instance', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Gap from Optimal (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Optimality Gap Analysis', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(problems, fontsize=11)
    ax2.legend(fontsize=11)
    ax2.grid(axis='y', alpha=0.3)
    ax2.axhline(y=0, color='black', linestyle='--', linewidth=1)
    
    plt.tight_layout()
    output_file = output_dir / f'jssp_makespan_comparison_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n✅ Makespan对比图已保存: {output_file}")
    plt.close()


def plot_gantt_comparison(benchmark_name: str, best_schedule: Dict, best_makespan: float,
                          greedy_schedule: Dict, greedy_makespan: float, output_dir: Path):
    """绘制甘特图对比"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    
    plot_gantt_chart(best_schedule, best_makespan, 
                     f'{benchmark_name} - Best Solver (Makespan={int(best_makespan)})', ax1)
    plot_gantt_chart(greedy_schedule, greedy_makespan, 
                     f'{benchmark_name} - Greedy Solver (Makespan={int(greedy_makespan)})', ax2)
    
    plt.tight_layout()
    output_file = output_dir / f'jssp_gantt_{benchmark_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ 甘特图已保存: {output_file}")
    plt.close()


def main():
    """主函数"""
    print("\n" + "="*80)
    print("JSSP算法对比可视化")
    print("="*80 + "\n")
    
    # 创建输出目录
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    
    # 测试问题
    test_problems = ["SIMPLE_3x3", "FT06"]
    
    results = {}
    
    for problem_name in test_problems:
        print(f"\n{'='*70}")
        print(f"处理问题: {problem_name}")
        print(f"{'='*70}")
        
        benchmark = get_benchmark(problem_name)
        
        # Best solver
        print("  求解: Best Solver...")
        best_makespan, best_schedule = solve_with_best(benchmark)
        print(f"    Makespan: {best_makespan}")
        
        # Greedy solver
        print("  求解: Greedy Solver...")
        greedy_makespan, greedy_schedule = solve_with_greedy(benchmark)
        print(f"    Makespan: {greedy_makespan}")
        
        # 保存结果
        results[problem_name] = {
            'best_makespan': best_makespan,
            'greedy_makespan': greedy_makespan,
            'optimal': benchmark['optimal_makespan'] if benchmark['optimal_makespan'] else best_makespan,
            'best_schedule': best_schedule,
            'greedy_schedule': greedy_schedule
        }
        
        # 绘制甘特图对比
        print("  生成甘特图...")
        plot_gantt_comparison(problem_name, best_schedule, best_makespan,
                             greedy_schedule, greedy_makespan, output_dir)
    
    # 绘制总体对比图
    print(f"\n{'='*70}")
    print("生成总体对比图...")
    print(f"{'='*70}")
    plot_makespan_comparison(results, output_dir)
    
    # 生成统计表格
    print(f"\n{'='*70}")
    print("实验结果统计")
    print(f"{'='*70}")
    print(f"{'Problem':<15} {'Best':>10} {'Greedy':>10} {'Optimal':>10} {'Best Gap':>12} {'Greedy Gap':>12}")
    print("-" * 70)
    for problem_name, data in results.items():
        best_gap = ((data['best_makespan'] - data['optimal']) / data['optimal'] * 100) if data['optimal'] > 0 else 0
        greedy_gap = ((data['greedy_makespan'] - data['optimal']) / data['optimal'] * 100) if data['optimal'] > 0 else 0
        print(f"{problem_name:<15} {int(data['best_makespan']):>10} {int(data['greedy_makespan']):>10} "
              f"{int(data['optimal']):>10} {best_gap:>11.1f}% {greedy_gap:>11.1f}%")
    print("="*70)
    
    print(f"\n✅ 所有可视化结果已保存到: {output_dir.absolute()}")
    print("\n" + "="*80)
    print("可视化完成！")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
