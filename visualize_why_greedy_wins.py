#!/usr/bin/env python
"""
创建图解：为什么Greedy在AGV环境中优于Best
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def create_comparison_diagram():
    """创建对比图解"""
    fig = plt.figure(figsize=(16, 10))
    
    # ============ 图1: Best Solver的计划vs实际 ============
    ax1 = plt.subplot(2, 2, 1)
    ax1.set_title('Best Solver: 计划 vs 实际执行', fontsize=14, fontweight='bold')
    ax1.set_xlim(0, 20)
    ax1.set_ylim(0, 5)
    ax1.set_xlabel('时间步', fontsize=12)
    ax1.set_yticks([1, 2, 3, 4])
    ax1.set_yticklabels(['AGV状态', 'Job0', 'Job1', 'Job2'])
    
    # 计划（虚线）
    ax1.barh(2, 3, left=0, height=0.3, color='lightblue', alpha=0.5, 
             edgecolor='blue', linestyle='--', linewidth=2, label='计划')
    ax1.barh(2, 2, left=5, height=0.3, color='lightblue', alpha=0.5,
             edgecolor='blue', linestyle='--', linewidth=2)
    
    ax1.barh(3, 2, left=2, height=0.3, color='lightgreen', alpha=0.5,
             edgecolor='green', linestyle='--', linewidth=2)
    ax1.barh(3, 3, left=6, height=0.3, color='lightgreen', alpha=0.5,
             edgecolor='green', linestyle='--', linewidth=2)
    
    # 实际（实线）
    ax1.barh(2, 3, left=0, height=0.3, color='blue', alpha=0.7, 
             edgecolor='black', linewidth=1.5, label='实际执行')
    ax1.barh(2, 2, left=8, height=0.3, color='blue', alpha=0.7,
             edgecolor='black', linewidth=1.5)
    
    ax1.barh(3, 2, left=2, height=0.3, color='green', alpha=0.7,
             edgecolor='black', linewidth=1.5)
    ax1.barh(3, 3, left=11, height=0.3, color='green', alpha=0.7,
             edgecolor='black', linewidth=1.5)
    
    # AGV等待标记
    ax1.barh(1, 3, left=3, height=0.3, color='red', alpha=0.7, label='AGV等待')
    ax1.barh(1, 3, left=4, height=0.3, color='red', alpha=0.7)
    ax1.barh(1, 2, left=9, height=0.3, color='red', alpha=0.7)
    
    # 添加延迟箭头
    ax1.annotate('', xy=(8, 2.15), xytext=(5, 2.15),
                arrowprops=dict(arrowstyle='<->', color='red', lw=2))
    ax1.text(6.5, 2.5, '延迟+3步', fontsize=10, color='red', fontweight='bold')
    
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(axis='x', alpha=0.3)
    
    # ============ 图2: Greedy Solver的动态决策 ============
    ax2 = plt.subplot(2, 2, 2)
    ax2.set_title('Greedy Solver: 实时动态决策', fontsize=14, fontweight='bold')
    ax2.set_xlim(0, 15)
    ax2.set_ylim(0, 5)
    ax2.set_xlabel('时间步', fontsize=12)
    ax2.set_yticks([1, 2, 3, 4])
    ax2.set_yticklabels(['AGV状态', 'Job0', 'Job1', 'Job2'])
    
    # 实际执行（紧凑）
    ax2.barh(2, 3, left=0, height=0.3, color='blue', alpha=0.7, 
             edgecolor='black', linewidth=1.5, label='Job0')
    ax2.barh(2, 2, left=4, height=0.3, color='blue', alpha=0.7,
             edgecolor='black', linewidth=1.5)
    
    ax2.barh(3, 2, left=1, height=0.3, color='green', alpha=0.7,
             edgecolor='black', linewidth=1.5, label='Job1')
    ax2.barh(3, 3, left=4, height=0.3, color='green', alpha=0.7,
             edgecolor='black', linewidth=1.5)
    
    ax2.barh(4, 2, left=3, height=0.3, color='orange', alpha=0.7,
             edgecolor='black', linewidth=1.5, label='Job2')
    ax2.barh(4, 2, left=7, height=0.3, color='orange', alpha=0.7,
             edgecolor='black', linewidth=1.5)
    
    # AGV高效利用
    ax2.barh(1, 1, left=0, height=0.3, color='green', alpha=0.7, label='AGV工作')
    ax2.barh(1, 1, left=3, height=0.3, color='green', alpha=0.7)
    ax2.barh(1, 1, left=4, height=0.3, color='green', alpha=0.7)
    ax2.barh(1, 1, left=7, height=0.3, color='green', alpha=0.7)
    
    ax2.text(10, 2, '✓ 无等待\n✓ 紧凑调度', fontsize=11, 
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5),
             fontweight='bold')
    
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(axis='x', alpha=0.3)
    
    # ============ 图3: Makespan对比 ============
    ax3 = plt.subplot(2, 2, 3)
    ax3.set_title('Makespan对比（实际Benchmark数据）', fontsize=14, fontweight='bold')
    
    problems = ['SMALL\n5×3', 'MEDIUM\n10×5', 'LARGE\n20×8']
    best_makespans = [430, 169, 64]
    greedy_makespans = [381, 62, 51]
    
    x = np.arange(len(problems))
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, best_makespans, width, label='Best Solver',
                    color='#e74c3c', edgecolor='black', linewidth=1.5)
    bars2 = ax3.bar(x + width/2, greedy_makespans, width, label='Greedy Solver',
                    color='#2ecc71', edgecolor='black', linewidth=1.5)
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax3.set_ylabel('Makespan', fontsize=12, fontweight='bold')
    ax3.set_xlabel('问题规模', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(problems, fontsize=11)
    ax3.legend(fontsize=11)
    ax3.grid(axis='y', alpha=0.3)
    
    # ============ 图4: 原因分析 ============
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')
    ax4.set_xlim(0, 10)
    ax4.set_ylim(0, 10)
    ax4.set_title('为什么Greedy更优？', fontsize=14, fontweight='bold')
    
    # 原因列表
    reasons = [
        ('❌ Best问题1', 'AGV资源竞争未建模', 'red'),
        ('❌ Best问题2', '路径冲突估计不准', 'red'),
        ('❌ Best问题3', '计划无法适应变化', 'red'),
        ('', '', 'white'),
        ('✅ Greedy优势1', '实时感知AGV状态', 'green'),
        ('✅ Greedy优势2', '动态适应路径情况', 'green'),
        ('✅ Greedy优势3', '利用实时机会窗口', 'green'),
    ]
    
    y_pos = 9
    for title, desc, color in reasons:
        if title:
            # 标题
            ax4.text(0.5, y_pos, title, fontsize=12, fontweight='bold',
                    color=color, va='top')
            # 描述
            ax4.text(3, y_pos, desc, fontsize=11, va='top',
                    bbox=dict(boxstyle='round,pad=0.5', 
                             facecolor='lightyellow' if color=='red' else 'lightgreen',
                             alpha=0.3))
        y_pos -= 1.3
    
    # 结论框
    conclusion = ("核心洞察：\n\n"
                 "Best求解的是理想化的JSSP\n"
                 "（假设AGV无限、无冲突）\n\n"
                 "Greedy求解的是实际的JSSP\n"
                 "（基于真实AGV状态决策）")
    ax4.text(5, 1.5, conclusion, fontsize=11,
            bbox=dict(boxstyle='round,pad=0.8', facecolor='lightblue', 
                     edgecolor='blue', linewidth=2, alpha=0.7),
            ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    # 保存
    from pathlib import Path
    output_file = Path(__file__).parent / 'experiment' / 'jssp_test' / 'results' / 'why_greedy_wins.png'
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✅ 对比图已保存: {output_file}\n")
    plt.close()


def create_timeline_comparison():
    """创建时间线对比图"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8))
    
    # ============ Best Solver 时间线 ============
    ax1.set_title('Best Solver执行时间线：计划失效的累积', 
                  fontsize=14, fontweight='bold', color='red')
    ax1.set_xlim(0, 50)
    ax1.set_ylim(0, 3)
    ax1.set_xlabel('时间步', fontsize=12)
    ax1.set_yticks([0.5, 1.5, 2.5])
    ax1.set_yticklabels(['问题累积', 'AGV', '机器'])
    
    # 机器时间线
    ax1.barh(2.5, 8, left=0, height=0.4, color='blue', label='M1工作')
    ax1.barh(2.5, 5, left=15, height=0.4, color='blue')
    ax1.barh(2.5, 3, left=8, height=0.4, color='gray', alpha=0.3, label='空闲等待')
    ax1.barh(2.5, 5, left=20, height=0.4, color='gray', alpha=0.3)
    
    # AGV时间线
    ax1.barh(1.5, 5, left=3, height=0.4, color='red', label='AGV等待')
    ax1.barh(1.5, 6, left=12, height=0.4, color='red')
    ax1.barh(1.5, 4, left=25, height=0.4, color='red')
    ax1.barh(1.5, 3, left=0, height=0.4, color='green', label='AGV运输')
    
    # 问题累积
    cumulative = [0, 2, 2, 4, 4, 7, 7, 10, 10, 15]
    times = list(range(0, 50, 5))
    ax1.plot(times, [cumulative[i % len(cumulative)] * 0.15 + 0.5 
                     for i in range(len(times))], 
            'r-', linewidth=3, label='延迟累积')
    ax1.fill_between(times, 0.5, [cumulative[i % len(cumulative)] * 0.15 + 0.5 
                                   for i in range(len(times))],
                        alpha=0.2, color='red')
    
    ax1.legend(loc='upper left', fontsize=10, ncol=2)
    ax1.grid(axis='x', alpha=0.3)
    
    # ============ Greedy Solver 时间线 ============
    ax2.set_title('Greedy Solver执行时间线：高效紧凑', 
                  fontsize=14, fontweight='bold', color='green')
    ax2.set_xlim(0, 30)
    ax2.set_ylim(0, 3)
    ax2.set_xlabel('时间步', fontsize=12)
    ax2.set_yticks([0.5, 1.5, 2.5])
    ax2.set_yticklabels(['问题累积', 'AGV', '机器'])
    
    # 机器时间线（紧凑）
    ax2.barh(2.5, 8, left=0, height=0.4, color='blue', label='M1工作')
    ax2.barh(2.5, 6, left=9, height=0.4, color='blue')
    ax2.barh(2.5, 1, left=8, height=0.4, color='gray', alpha=0.3, label='空闲（最小）')
    
    # AGV时间线（高效）
    ax2.barh(1.5, 3, left=0, height=0.4, color='green', label='AGV运输')
    ax2.barh(1.5, 2, left=4, height=0.4, color='green')
    ax2.barh(1.5, 3, left=7, height=0.4, color='green')
    ax2.barh(1.5, 2, left=11, height=0.4, color='green')
    ax2.barh(1.5, 1, left=3, height=0.4, color='orange', alpha=0.3, label='等待（少）')
    
    # 问题累积（最小）
    ax2.axhline(y=0.5, color='green', linestyle='--', linewidth=2, 
                label='延迟=0')
    
    ax2.legend(loc='upper left', fontsize=10, ncol=2)
    ax2.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    # 保存
    from pathlib import Path
    output_file = Path(__file__).parent / 'experiment' / 'jssp_test' / 'results' / 'timeline_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ 时间线对比图已保存: {output_file}\n")
    plt.close()


if __name__ == "__main__":
    print("\n" + "="*80)
    print("生成 Best vs Greedy 可视化对比图")
    print("="*80 + "\n")
    
    create_comparison_diagram()
    create_timeline_comparison()
    
    print("="*80)
    print("可视化完成！")
    print("="*80 + "\n")
