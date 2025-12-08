#!/usr/bin/env python
"""
单位混淆问题的可视化演示

演示：为什么 dist（曼哈顿距离）≠ Travel Time（运动时间）
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import rcParams

# 设置中文字体
rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

# 创建对比图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# ========== 左侧：错误的理解 ==========
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 10)
ax1.set_aspect('equal')
ax1.axis('off')
ax1.set_title('❌ WRONG: Confusing Distance with Time', fontsize=14, fontweight='bold', color='red')

# 错误的计算
y_pos = 8
ax1.text(5, y_pos, 'Using: dist (Manhattan Distance)', ha='center', fontsize=12, 
         bbox=dict(boxstyle='round', facecolor='#FFE0E0', edgecolor='red', linewidth=2))

y_pos -= 1.5
ax1.arrow(5, y_pos + 0.3, 0, -0.5, head_width=0.3, head_length=0.2, fc='red', ec='red')

y_pos -= 1
ax1.text(5, y_pos, 'dist = |Δx| + |Δy| = 890 grid cells', ha='center', fontsize=11, 
         family='monospace', bbox=dict(boxstyle='round', facecolor='#FFCCCC', edgecolor='red'))

y_pos -= 1.5
ax1.text(5, y_pos, 'Travel Time = 890 ??? (Wrong Unit!)', ha='center', fontsize=11,
         bbox=dict(boxstyle='round', facecolor='#FF9999', edgecolor='red', linewidth=2), fontweight='bold')

y_pos -= 1.5
ax1.text(5, y_pos, 'Makespan = 429 time steps', ha='center', fontsize=11,
         family='monospace', bbox=dict(boxstyle='round', facecolor='#E0E0FF', edgecolor='blue'))

y_pos -= 1.5
ax1.text(5, y_pos, 'Result: 890 > 429 ❌ ILLOGICAL!', ha='center', fontsize=12, fontweight='bold',
         bbox=dict(boxstyle='round', facecolor='#FFAAAA', edgecolor='red', linewidth=2), color='red')

# ========== 右侧：正确的理解 ==========
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 10)
ax2.set_aspect('equal')
ax2.axis('off')
ax2.set_title('✓ CORRECT: Using Time Steps', fontsize=14, fontweight='bold', color='green')

# 正确的计算
y_pos = 8
ax2.text(5, y_pos, 'Using: loaded + empty (Time Steps)', ha='center', fontsize=12,
         bbox=dict(boxstyle='round', facecolor='#E0FFE0', edgecolor='green', linewidth=2))

y_pos -= 1.5
ax2.arrow(5, y_pos + 0.3, 0, -0.5, head_width=0.3, head_length=0.2, fc='green', ec='green')

y_pos -= 1
ax2.text(5, y_pos, 'loaded = 280 + empty = 150', ha='center', fontsize=11,
         family='monospace', bbox=dict(boxstyle='round', facecolor='#CCFFCC', edgecolor='green'))

y_pos -= 1.5
ax2.text(5, y_pos, 'Travel Time = 430 time steps ✓', ha='center', fontsize=11,
         bbox=dict(boxstyle='round', facecolor='#99FF99', edgecolor='green', linewidth=2), fontweight='bold')

y_pos -= 1.5
ax2.text(5, y_pos, 'Makespan = 429 time steps', ha='center', fontsize=11,
         family='monospace', bbox=dict(boxstyle='round', facecolor='#E0E0FF', edgecolor='blue'))

y_pos -= 1.5
ax2.text(5, y_pos, 'Result: 430 ≈ 429 ✓ LOGICAL!', ha='center', fontsize=12, fontweight='bold',
         bbox=dict(boxstyle='round', facecolor='#AAFFAA', edgecolor='green', linewidth=2), color='green')

plt.tight_layout()
plt.savefig('/home/wuhao/project/SkyEngine/docs/metrics_unit_mismatch_comparison.png', dpi=150, bbox_inches='tight')
print("✓ Saved: metrics_unit_mismatch_comparison.png")

# ========== 创建第二个图：agv_stats 的字段含义 ==========
fig, ax = plt.subplots(figsize=(12, 8))
ax.axis('off')

# 标题
title_text = 'AGV Statistics Fields Explanation'
ax.text(0.5, 0.95, title_text, ha='center', fontsize=16, fontweight='bold', transform=ax.transAxes)

# 表格内容
fields = [
    ('Field', 'Type', 'Unit', 'Meaning', 'Typical Range'),
    ('loaded', 'Counter', 'time steps', 'AGV carrying load & moving', '0 ~ 2000'),
    ('empty', 'Counter', 'time steps', 'AGV empty & moving', '0 ~ 2000'),
    ('idle', 'Counter', 'time steps', 'AGV stopped (not moving)', '0 ~ 2000'),
    ('dist', 'Counter', 'grid cells', 'Manhattan distance (Σ|Δx|+|Δy|)', '0 ~ 50000+'),
]

# 绘制表格
y_start = 0.85
row_height = 0.12
col_widths = [0.15, 0.12, 0.12, 0.35, 0.18]
x_positions = [0.02, 0.17, 0.29, 0.41, 0.76]

# 表头
for col_idx, (col_name, col_width) in enumerate(zip(fields[0], col_widths)):
    ax.text(x_positions[col_idx] + col_width/2, y_start, col_name, ha='center', fontsize=11,
            fontweight='bold', transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='#CCCCCC', edgecolor='black', linewidth=1.5))

# 表格数据行
colors = ['#E0FFE0', '#E0E0FF', '#FFFFE0', '#FFE0E0']  # 绿蓝黄红
for row_idx, row_data in enumerate(fields[1:]):
    y_pos = y_start - (row_idx + 1) * row_height
    
    # 选择背景颜色
    if row_idx < 3:
        bg_color = '#E0FFE0'  # 时间步：绿色
    else:
        bg_color = '#FFE0E0'  # 距离：红色
    
    for col_idx, (text, col_width) in enumerate(zip(row_data, col_widths)):
        ax.text(x_positions[col_idx] + col_width/2, y_pos, text, ha='center', fontsize=10,
                transform=ax.transAxes, family='monospace' if col_idx > 1 else None,
                bbox=dict(boxstyle='round', facecolor=bg_color, edgecolor='black', linewidth=0.5))

# 关键提示
note_y = y_start - len(fields) * row_height - 0.1
ax.text(0.5, note_y, '⚠️  KEY: loaded, empty, idle are TIME STEPS | dist is GRID CELLS', 
        ha='center', fontsize=12, fontweight='bold', transform=ax.transAxes,
        bbox=dict(boxstyle='round', facecolor='#FFFFAA', edgecolor='orange', linewidth=2))

# 正确的计算公式
formula_y = note_y - 0.12
ax.text(0.5, formula_y, 'Correct Formula: Travel Time = loaded + empty  (both in time steps)', 
        ha='center', fontsize=11, transform=ax.transAxes, family='monospace',
        bbox=dict(boxstyle='round', facecolor='#AAFFAA', edgecolor='green', linewidth=2))

formula_y -= 0.08
ax.text(0.5, formula_y, '❌ WRONG: Travel Time = dist  (this is in grid cells, not time!)', 
        ha='center', fontsize=11, transform=ax.transAxes, family='monospace',
        bbox=dict(boxstyle='round', facecolor='#FFAAAA', edgecolor='red', linewidth=2), color='red')

plt.tight_layout()
plt.savefig('/home/wuhao/project/SkyEngine/docs/agv_stats_fields_explanation.png', dpi=150, bbox_inches='tight')
print("✓ Saved: agv_stats_fields_explanation.png")

print("\n" + "="*70)
print("✓ Both visualization images created successfully!")
print("="*70)
