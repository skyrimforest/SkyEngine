"""
Assigner 耦合损失分析可视化
从 results_assigner.csv 读取数据，生成对比图表
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['figure.dpi'] = 150

df = pd.read_csv('/data1/home/wuhao/project/finalpro/SkyEngine/results_assigner.csv')

# ============================================================
# Figure: Assigner Coupling Analysis (2x2)
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(18, 14))
fig.suptitle('Assigner 耦合损失分析\n(FJSP×Assigner 组合对调度性能的影响)', fontsize=16, fontweight='bold')

colors = {
    'random': '#e74c3c', 'fifo': '#e67e22', 'nearest': '#2ecc71',
    'sjt': '#3498db', 'load_balance': '#9b59b6', 'urgency': '#1abc9c',
    'greedy': '#f39c12', 'least_congestion': '#34495e', 'hungarian': '#e91e63',
}
assigner_order = ['random', 'fifo', 'nearest', 'sjt', 'load_balance',
                  'urgency', 'greedy', 'least_congestion', 'hungarian']

# --- Panel 1: Completed Makespan by Assigner (BEST only, shows coupling) ---
ax = axes[0][0]
best_df = df[df.run_id.str.contains('fjsp-best')].copy()
grouped = best_df.groupby('solver_assign')['completed_makespan'].agg(['mean', 'std']).reindex(assigner_order)
bars = ax.bar(range(len(assigner_order)), grouped['mean'],
              yerr=grouped['std'], capsize=4,
              color=[colors[a] for a in assigner_order], edgecolor='white', linewidth=0.5)
ax.set_xticks(range(len(assigner_order)))
ax.set_xticklabels(assigner_order, rotation=45, ha='right', fontsize=9)
ax.set_ylabel('Completed Makespan (steps)')
ax.set_title('图1: BEST+Assigner 对 Makespan 的影响\n(Assigner 耦合效应)', fontsize=12, fontweight='bold')
ax.axhline(y=grouped['mean'].mean(), color='gray', linestyle='--', alpha=0.5, label=f'均值={grouped["mean"].mean():.0f}')
ax.legend(fontsize=9)
ax.grid(axis='y', alpha=0.3)

# --- Panel 2: Job Completion Rate heatmap (FJSP × Assigner) ---
ax = axes[0][1]
fjsp_col = df.run_id.str.extract(r'fjsp-(\w+)_assign')[0]
pivot = df.pivot_table(values='job_completion_rate', index='solver_assign',
                       columns=fjsp_col, aggfunc='mean')
pivot = pivot.reindex(assigner_order)[['pso', 'best', 'de', 'drl']]
im = ax.imshow(pivot.values, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
ax.set_xticks(range(4))
ax.set_xticklabels(['PSO', 'BEST', 'DE', 'DRL'])
ax.set_yticks(range(len(assigner_order)))
ax.set_yticklabels(assigner_order, fontsize=9)
for i in range(len(assigner_order)):
    for j in range(4):
        val = pivot.values[i, j]
        ax.text(j, i, f'{val:.0%}', ha='center', va='center', fontsize=9,
                color='white' if val < 0.4 else 'black')
ax.set_title('图2: 作业完成率热力图 (FJSP × Assigner)\n(越绿越好)', fontsize=12, fontweight='bold')
fig.colorbar(im, ax=ax, shrink=0.8)

# --- Panel 3: Transport Delay Ratio (coupling indicator) ---
ax = axes[1][0]
pivot_delay = df.pivot_table(values='transport_delay_ratio', index='solver_assign',
                             columns=fjsp_col, aggfunc='mean')
pivot_delay = pivot_delay.reindex(assigner_order)[['pso', 'best', 'de', 'drl']]
x = np.arange(len(assigner_order))
width = 0.18
for i, fjsp in enumerate(['pso', 'best', 'de', 'drl']):
    offset = (i - 1.5) * width
    vals = pivot_delay[fjsp].values
    ax.barh(x + offset, vals, width, label=fjsp.upper(), alpha=0.85)
ax.set_yticks(x)
ax.set_yticklabels(assigner_order, fontsize=9)
ax.set_xlabel('Transport Delay Ratio (运输延迟比)')
ax.set_title('图3: 运输延迟比对比\n(Assigner 对搬运效率的影响)', fontsize=12, fontweight='bold')
ax.legend(title='FJSP', fontsize=9)
ax.grid(axis='x', alpha=0.3)

# --- Panel 4: AGV Loaded Utilization + Machine Waiting ---
ax = axes[1][1]
best_grouped = best_df.groupby('solver_assign').agg(
    agv_loaded=('agv_loaded_utilization', 'mean'),
    agv_busy=('agv_busy_utilization', 'mean'),
    machine_wait=('machine_waiting_for_inbound_transfer_ratio', 'mean'),
    blocking=('transport_blocking_delay_mean', 'mean'),
).reindex(assigner_order)

x = np.arange(len(assigner_order))
width = 0.35
b1 = ax.bar(x - width/2, best_grouped['agv_loaded'], width, label='AGV 载荷利用率', color='#3498db', alpha=0.8)
b2 = ax.bar(x + width/2, best_grouped['machine_wait'], width, label='机器等待入站比', color='#e74c3c', alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(assigner_order, rotation=45, ha='right', fontsize=9)
ax.set_ylabel('比率')
ax.set_title('图4: BEST+Assigner 资源利用与等待\n(耦合效率指标)', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.95])
out = '/data1/home/wuhao/project/finalpro/SkyEngine/assigner_coupling_analysis.png'
plt.savefig(out, bbox_inches='tight')
print(f'Saved to {out}')
plt.close()

# ============================================================
# Figure 2: Coupling Loss Diagram (schematic)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(20, 7))
fig.suptitle('图B: 耦合损失示意图 — Assigner 不同策略的典型问题', fontsize=15, fontweight='bold')

# --- Left: Long-distance transport ---
ax = axes[0]
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.set_aspect('equal')
ax.set_title('远距离搬运\n(Nearest / Random)', fontsize=12, fontweight='bold', color='#e74c3c')
# Draw machines
for i, (x, y, label) in enumerate([(2, 8, 'M1'), (8, 8, 'M2'), (2, 2, 'M3'), (8, 2, 'M4')]):
    circle = plt.Circle((x, y), 0.6, color='#3498db', alpha=0.7)
    ax.add_patch(circle)
    ax.text(x, y, label, ha='center', va='center', fontsize=11, fontweight='bold', color='white')
# AGVs
for x, y, label in [(5, 5, 'AGV1'), (3, 5, 'AGV2')]:
    ax.plot(x, y, 's', color='#e67e22', markersize=14)
    ax.text(x, y-0.7, label, ha='center', fontsize=9)
# Bad assignment - long distance arrow
ax.annotate('', xy=(8, 2), xytext=(5, 5),
            arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=3, linestyle='--'))
ax.text(7.5, 3.5, '远距离\n搬运!', fontsize=10, color='#e74c3c', fontweight='bold')
# Better choice arrow
ax.annotate('', xy=(2, 2), xytext=(5, 5),
            arrowprops=dict(arrowstyle='->', color='#2ecc71', lw=2, linestyle='dotted'))
ax.text(2.5, 3.5, '更优选择', fontsize=9, color='#2ecc71')
ax.axis('off')

# --- Middle: Machine waiting ---
ax = axes[1]
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.set_aspect('equal')
ax.set_title('机器等待\n(FIFO / SJT)', fontsize=12, fontweight='bold', color='#f39c12')
# Machines
for i, (x, y, label, status) in enumerate([(2, 7, 'M1', 'busy'), (5, 7, 'M2', 'idle'),
                                             (8, 7, 'M3', 'busy'), (3.5, 3, 'M4', 'idle')]):
    color = '#2ecc71' if status == 'idle' else '#e74c3c'
    circle = plt.Circle((x, y), 0.6, color=color, alpha=0.7)
    ax.add_patch(circle)
    ax.text(x, y, label, ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    ax.text(x, y-1, f'({status})', ha='center', fontsize=8, color='gray')
# AGV going to busy machine
ax.plot(3, 5.5, 's', color='#e67e22', markersize=14)
ax.annotate('', xy=(2, 7), xytext=(3, 5.5),
            arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=3))
ax.text(1.5, 6, '排队等待', fontsize=10, color='#e74c3c', fontweight='bold')
# Better choice
ax.annotate('', xy=(5, 7), xytext=(3, 5.5),
            arrowprops=dict(arrowstyle='->', color='#2ecc71', lw=2, linestyle='dotted'))
ax.text(4.5, 6, '空闲机器', fontsize=9, color='#2ecc71')
ax.axis('off')

# --- Right: Narrow corridor congestion ---
ax = axes[2]
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.set_aspect('equal')
ax.set_title('窄通道拥堵\n(Greedy / Hungarian)', fontsize=12, fontweight='bold', color='#9b59b6')
# Draw corridor
ax.fill_between([4, 6], [1, 1], [9, 9], color='#ecf0f1', alpha=0.5)
ax.text(5, 9.3, '窄通道', ha='center', fontsize=10, color='gray')
# AGVs in corridor (congestion)
positions = [(5, 7.5), (5, 6), (5, 4.5), (5, 3)]
directions = [(7.5, '→M2'), (6, '←M1'), (4.5, '→M3'), (3, '←M4')]
for (x, y), (yy, target) in zip(positions, directions):
    ax.plot(x, y, 's', color='#e74c3c', markersize=14)
    ax.text(x+1.2, y, target, fontsize=9)
ax.text(5, 1.5, '4台AGV挤在同一通道!', ha='center', fontsize=10, color='#e74c3c', fontweight='bold')
# Machines at ends
for x, y, label in [(2, 7.5, 'M1'), (8, 7.5, 'M2'), (2, 3, 'M3'), (8, 3, 'M4')]:
    circle = plt.Circle((x, y), 0.5, color='#3498db', alpha=0.7)
    ax.add_patch(circle)
    ax.text(x, y, label, ha='center', va='center', fontsize=10, fontweight='bold', color='white')
ax.axis('off')

plt.tight_layout(rect=[0, 0, 1, 0.92])
out2 = '/data1/home/wuhao/project/finalpro/SkyEngine/assigner_coupling_loss_diagram.png'
plt.savefig(out2, bbox_inches='tight')
print(f'Saved to {out2}')
plt.close()
print('Done')
