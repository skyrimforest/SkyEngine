"""
@Project ：SkyEngine 
@File    ：BlockageMonitor.py
@IDE     ：PyCharm
@Author  ：AI Assistant
@Date    ：2025/12/23

阻塞分析监视器：
- 记录网格上每个位置的AGV阻塞情况
- 统计阻塞事件、等待时间、拥堵程度
- 生成热力图可视化，显示机器、障碍物和阻塞区域
"""

import numpy as np
import json
import os
from collections import defaultdict
from pathlib import Path
from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory
import config

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.colors import LinearSegmentedColormap
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


@MetricsMonitorFactory.register_solver("blockage_monitor")
class BlockageMonitor(BaseMetricsMonitor):
    """
    详细的阻塞监视器：
    - blockage_count: 每个位置发生阻塞的次数（多个AGV占用）
    - visit_count: 每个位置被访问的次数
    - wait_time: 每个位置AGV累计等待时间
    - agv_wait_history: 每个AGV的等待时间历史
    - conflict_pairs: AGV间的冲突次数
    """

    def __init__(self, env):
        super().__init__(env)
        self.monitor_name = "BlockageMonitor"

        # 获取网格大小
        grid_config = None
        temp_env = env
        while hasattr(temp_env, 'env'):
            if hasattr(temp_env, 'grid_config'):
                grid_config = temp_env.grid_config
                break
            temp_env = temp_env.env
        
        if grid_config is None and hasattr(env, 'grid_config'):
            grid_config = env.grid_config
            
        if grid_config:
            self.width = grid_config.size
            self.height = grid_config.size
        else:
            self.width = 32
            self.height = 32

        # 热力图数据
        self.blockage_count = np.zeros((self.height, self.width), dtype=np.int32)
        self.visit_count = np.zeros((self.height, self.width), dtype=np.int32)
        self.wait_time = np.zeros((self.height, self.width), dtype=np.int32)
        self.conflict_intensity = np.zeros((self.height, self.width), dtype=np.float32)

        # AGV追踪
        self.agv_prev_positions = {}
        self.agv_wait_time = defaultdict(int)
        self.agv_positions_history = defaultdict(list)
        self.agv_blockage_count = defaultdict(int)

        # 冲突追踪
        self.conflict_events = defaultdict(int)  # (pos) -> count
        self.conflict_pairs = defaultdict(int)   # (agv1, agv2) -> count

        # 统计指标
        self.metrics = {
            "total_blockages": 0,           # 总阻塞事件数
            "total_visits": 0,              # 总访问次数
            "total_wait_time": 0,           # 总等待步数
            "avg_wait_time": 0.0,           # 平均等待时间
            "max_wait_time": 0,             # 最大等待时间
            "max_occupancy": 0,             # 单个位置最多同时AGV数
            "blockage_positions": [],       # 阻塞热点位置
            "num_agvs": 0,
        }

        self._step_count = 0

    def reset(self, **kwargs):
        """重置环境和所有数据"""
        obs = self.env.reset(**kwargs)
        self._step_count = 0

        # 清空热力图
        self.blockage_count = np.zeros((self.height, self.width), dtype=np.int32)
        self.visit_count = np.zeros((self.height, self.width), dtype=np.int32)
        self.wait_time = np.zeros((self.height, self.width), dtype=np.int32)
        self.conflict_intensity = np.zeros((self.height, self.width), dtype=np.float32)

        # 清空追踪数据
        self.agv_prev_positions = {}
        self.agv_wait_time = defaultdict(int)
        self.agv_positions_history = defaultdict(list)
        self.agv_blockage_count = defaultdict(int)
        self.conflict_events = defaultdict(int)
        self.conflict_pairs = defaultdict(int)

        # 重置指标
        self.metrics = {
            "total_blockages": 0,
            "total_visits": 0,
            "total_wait_time": 0,
            "avg_wait_time": 0.0,
            "max_wait_time": 0,
            "max_occupancy": 0,
            "blockage_positions": [],
            "num_agvs": 0,
        }
        
        print(f"[BlockageMonitor] 重置监视器 - 开始新的热力图统计")
        return obs

    def step(self, action):
        """执行一步并更新阻塞指标"""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1

        # 获取pogema_env
        pogema_env = None
        temp_env = self.env
        while hasattr(temp_env, 'env'):
            if hasattr(temp_env, 'pogema_env'):
                pogema_env = temp_env.pogema_env
                break
            temp_env = temp_env.env
        
        if pogema_env is None and hasattr(self.env, 'pogema_env'):
            pogema_env = self.env.pogema_env

        if not pogema_env or not hasattr(pogema_env, 'grid'):
            return obs, reward, terminated, truncated, info

        grid = pogema_env.grid
        agv_positions = grid.positions_xy
        num_agvs = len(agv_positions)
        self.metrics["num_agvs"] = num_agvs
        
        # 调试：检查AGV位置是否被正确获取
        if self._step_count == 0:
            print(f"[BlockageMonitor.step] 开始追踪 - AGV数量: {num_agvs}")
            if len(agv_positions) > 0:
                print(f"  示例位置: {agv_positions[0:min(3, len(agv_positions))]}")

        # 1. 记录访问
        valid_count = 0
        for idx, pos in enumerate(agv_positions):
            if self._is_valid_pos(pos):
                self.visit_count[pos[1]][pos[0]] += 1
                self.metrics["total_visits"] += 1
                self.agv_positions_history[idx].append(pos)
                valid_count += 1
        
        # 调试：每100步输出一次
        if self._step_count == 0:
            print(f"[BlockageMonitor.step] 检查数据收集 - 有效位置: {valid_count}/{len(agv_positions)}")
        if self._step_count == 99:  # 步数 100
            max_visit = np.max(self.visit_count)
            total_visit = np.sum(self.visit_count)
            print(f"[BlockageMonitor.step] Step {self._step_count+1}: 热力图统计... total_visits={total_visit}, max_visit={max_visit}, non_zero_cells={np.count_nonzero(self.visit_count)}")

        # 2. 检测停留和等待
        for idx, curr_pos in enumerate(agv_positions):
            if not self._is_valid_pos(curr_pos):
                continue

            prev_pos = self.agv_prev_positions.get(idx)
            
            if prev_pos is not None and prev_pos == curr_pos:
                # AGV停留在同一位置
                self.agv_wait_time[idx] += 1
                self.wait_time[curr_pos[1]][curr_pos[0]] += 1
                self.metrics["total_wait_time"] += 1
            elif prev_pos is not None and prev_pos != curr_pos:
                # AGV移动到新位置，重置等待计时器
                if self.agv_wait_time[idx] > 0:
                    # 记录等待的最后一个位置
                    if self._is_valid_pos(prev_pos):
                        wait_duration = self.agv_wait_time[idx]
                        self.metrics["max_wait_time"] = max(
                            self.metrics["max_wait_time"], 
                            wait_duration
                        )
                    self.agv_wait_time[idx] = 0

            self.agv_prev_positions[idx] = curr_pos

        # 3. 检测阻塞（多个AGV占用同一位置）
        position_counts = defaultdict(int)
        for pos in agv_positions:
            if self._is_valid_pos(pos):
                position_counts[pos] += 1

        for pos, count in position_counts.items():
            self.metrics["max_occupancy"] = max(self.metrics["max_occupancy"], count)
            if count > 1:
                # 发生阻塞
                blockage = count - 1
                self.blockage_count[pos[1]][pos[0]] += blockage
                self.conflict_intensity[pos[1]][pos[0]] += blockage * 0.1
                self.conflict_events[pos] += 1
                self.metrics["total_blockages"] += blockage

        # 4. 在episode结束时，计算最终统计
        try:
            is_done = all(terminated) or all(truncated)
        except TypeError:
            # terminated/truncated 可能不是可迭代对象
            is_done = terminated or truncated
        
        if is_done:
            self._finalize_metrics()

        # 💾 按步保存指标到文件夹 0000/0001/0002...
        self.save_step_metrics(step_num=self._step_count)

        return obs, reward, terminated, truncated, info

    def _finalize_metrics(self):
        """计算最终的聚合统计"""
        if self.metrics["total_visits"] > 0:
            self.metrics["avg_wait_time"] = (
                self.metrics["total_wait_time"] / self.metrics["total_visits"]
            )

        # 找出阻塞热点
        blockage_positions = []
        for y in range(self.height):
            for x in range(self.width):
                if self.blockage_count[y][x] > 0:
                    blockage_positions.append({
                        'position': (x, y),
                        'blockages': int(self.blockage_count[y][x]),
                        'visits': int(self.visit_count[y][x]),
                        'wait_time': int(self.wait_time[y][x]),
                    })

        # 按阻塞数排序，取前10个
        blockage_positions.sort(key=lambda x: x['blockages'], reverse=True)
        self.metrics["blockage_positions"] = blockage_positions[:10]

    def get_heatmaps(self) -> dict:
        """获取所有热力图数据"""
        return {
            'blockage': self.blockage_count.copy(),
            'visit': self.visit_count.copy(),
            'wait_time': self.wait_time.copy(),
            'conflict_intensity': self.conflict_intensity.copy(),
        }

    def get_blockage_report(self) -> str:
        """生成阻塞分析报告"""
        report = f"""
╔══════════════════════════════════════════════════════════════╗
║          AGV BLOCKAGE ANALYSIS REPORT                        ║
╚══════════════════════════════════════════════════════════════╝

【总体统计】
  • Total Blockage Events: {self.metrics['total_blockages']}
  • Total Grid Visits: {self.metrics['total_visits']}
  • Total Wait Time: {self.metrics['total_wait_time']} steps
  • Average Wait Time: {self.metrics['avg_wait_time']:.2f} steps/visit
  • Maximum Wait Time: {self.metrics['max_wait_time']} steps
  • Maximum Occupancy: {self.metrics['max_occupancy']} AGVs/position

【阻塞热点 (Top 10)】
"""
        for i, blockage_info in enumerate(self.metrics['blockage_positions'], 1):
            pos = blockage_info['position']
            report += f"""  {i}. Position {pos}:
      - Blockage Events: {blockage_info['blockages']}
      - Total Visits: {blockage_info['visits']}
      - Wait Time: {blockage_info['wait_time']} steps
"""

        report += """
【分析说明】
  • Blockage Events: 多个AGV同时占用一个位置的次数
  • Visit Frequency: AGV经过某位置的总次数
  • Wait Time: AGV在某位置停留的总时间
  • 高阻塞位置通常是路径交叉点或资源竞争点

【优化建议】
  1. 为阻塞热点增加替代路径
  2. 优化机器布局，减少路径交叉
  3. 调整调度策略，错开AGV到达时间
  4. 使用更智能的路径规划算法

"""
        return report

    def visualize_blockage_heatmap(self, output_dir: str = None):
        """绘制阻塞热力图"""
        if not MATPLOTLIB_AVAILABLE:
            print("[Warning] Matplotlib not available, skipping visualization")
            return

        if output_dir is None:
            output_dir = os.path.join(config.METRICS_DIR, "blockage_heatmap")
        
        os.makedirs(output_dir, exist_ok=True)

        # 📊 诊断输出：显示热力图数据统计
        print("\n" + "="*80)
        print("🔍 热力图数据收集诊断报告")
        print("="*80)
        
        # 分析visit_count
        visit_sum = np.sum(self.visit_count)
        visit_max = np.max(self.visit_count)
        visit_min = np.min(self.visit_count)
        visit_nonzero_count = np.count_nonzero(self.visit_count)
        
        print(f"\n📍 AGV访问频率分析 (visit_count):")
        print(f"  总访问次数: {visit_sum:,}")
        print(f"  最大访问: {visit_max}")
        print(f"  最小访问: {visit_min}")
        print(f"  平均访问: {np.mean(self.visit_count):.2f}")
        print(f"  网格覆盖率: {visit_nonzero_count}/{self.height * self.width} ({100*visit_nonzero_count/(self.height*self.width):.1f}%)")
        
        if visit_nonzero_count > 0:
            visit_nonzero = self.visit_count[self.visit_count > 0]
            print(f"  非零网格平均访问: {np.mean(visit_nonzero):.2f}")
            print(f"  非零网格中位数: {np.median(visit_nonzero):.2f}")
            print(f"  非零网格最大值: {np.max(visit_nonzero)}")
            print(f"  ✅ 访问数据被正确收集！")
        else:
            print(f"  ❌ 访问数据全为零！step()方法可能未被调用或AGV位置未正确传递")
        
        # 分析blockage_count
        blockage_sum = np.sum(self.blockage_count)
        blockage_max = np.max(self.blockage_count)
        blockage_nonzero_count = np.count_nonzero(self.blockage_count)
        
        print(f"\n🚧 阻塞事件分析 (blockage_count):")
        print(f"  总阻塞事件: {blockage_sum}")
        print(f"  最大阻塞: {blockage_max}")
        print(f"  阻塞网格数: {blockage_nonzero_count}/{self.height * self.width}")
        
        if blockage_sum > 0:
            blockage_nonzero = self.blockage_count[self.blockage_count > 0]
            print(f"  阻塞网格平均: {np.mean(blockage_nonzero):.2f}")
            print(f"  ✅ 检测到阻塞事件")
        elif visit_sum > 0:
            print(f"  ℹ️  无阻塞（求解器成功避免AGV碰撞）- 这是正常现象")
        else:
            print(f"  ⚠️  无数据")
        
        # 分析wait_time
        wait_sum = np.sum(self.wait_time)
        wait_max = np.max(self.wait_time)
        wait_nonzero_count = np.count_nonzero(self.wait_time)
        
        print(f"\n⏳ 等待时间分析 (wait_time):")
        print(f"  总等待步数: {wait_sum}")
        print(f"  最大等待: {wait_max}")
        print(f"  有等待的网格数: {wait_nonzero_count}/{self.height * self.width}")
        
        if wait_sum > 0:
            wait_nonzero = self.wait_time[self.wait_time > 0]
            print(f"  有等待的网格平均等待: {np.mean(wait_nonzero):.2f} steps")
            print(f"  ✅ 检测到等待事件")
        elif visit_sum > 0:
            print(f"  ℹ️  无等待（AGV流畅通过）- 这是正常现象")
        else:
            print(f"  ⚠️  无数据")
        
        # 分析conflict_intensity
        conflict_sum = np.sum(self.conflict_intensity)
        
        print(f"\n⚡ 冲突强度分析 (conflict_intensity):")
        print(f"  总冲突强度: {conflict_sum:.2f}")
        print(f"  最大冲突: {np.max(self.conflict_intensity):.2f}")
        
        if conflict_sum > 0:
            print(f"  ✅ 检测到冲突")
        else:
            print(f"  ℹ️  无冲突（或求解器避免了冲突）")
        
        # 找出访问最频繁的网格
        if visit_sum > 0:
            top_k = 10
            top_visits_indices = np.argsort(self.visit_count, axis=None)[-top_k:][::-1]
            top_visits_coords = np.unravel_index(top_visits_indices, self.visit_count.shape)
            
            print(f"\n🔥 最频繁访问的 {top_k} 个网格:")
            print(f"  {'Rank':<6} {'Position':<15} {'Visits':<10} {'Blockages':<12}")
            print(f"  {'-'*50}")
            for i, (y, x) in enumerate(zip(top_visits_coords[0], top_visits_coords[1]), 1):
                print(f"  {i:<6} ({x:>2}, {y:>2}){' '*7} {self.visit_count[y, x]:<10} {self.blockage_count[y, x]:<12}")
        else:
            print(f"\n❌ 无访问数据可分析")
        
        print("="*80 + "\n")

        # 获取环境信息
        obstacles = self._get_obstacles()
        machines = self._get_machines()
        agent_positions = self._get_agent_positions()

        # 根据网格大小动态计算figure大小
        # 每个网格单元大约20像素，加上标签、colorbar等额外空间
        pixels_per_cell = 20  # 每个网格单元的像素数
        base_width = max(self.width * pixels_per_cell / 100, 10)  # 最小10英寸
        base_height = max(self.height * pixels_per_cell / 100, 10)  # 最小10英寸
        
        # 对于2x2的子图排列
        fig_width = base_width * 2 + 3  # 两列 + 额外空间用于colorbar和间距
        fig_height = base_height * 2 + 2  # 两行 + 标题和间距
        
        print(f"📐 热力图大小: {fig_width:.1f}\" x {fig_height:.1f}\" (网格: {self.width}x{self.height})")
        
        # 创建4个子图
        fig, axes = plt.subplots(2, 2, figsize=(fig_width, fig_height))
        fig.suptitle('AGV Blockage Analysis Heatmaps', fontsize=16, fontweight='bold')

        heatmaps = [
            (self.blockage_count, 'Blockage Events', axes[0, 0]),
            (self.visit_count, 'Visit Frequency', axes[0, 1]),
            (self.wait_time, 'Wait Time (steps)', axes[1, 0]),
            (self.conflict_intensity, 'Conflict Intensity', axes[1, 1]),
        ]

        for heatmap, title, ax in heatmaps:
            self._plot_heatmap(ax, heatmap, title, obstacles, machines, agent_positions)

        plt.tight_layout(pad=1.5)
        output_file = os.path.join(output_dir, "blockage_heatmap.png")
        # 使用更高的DPI确保大图清晰度（特别是当网格较大时）
        dpi = 150 if self.width <= 32 else 200
        plt.savefig(output_file, dpi=dpi, bbox_inches='tight', pad_inches=0.2, facecolor='white')
        print(f"✅ Blockage heatmap saved to: {output_file} (DPI: {dpi})")
        plt.close()

    def _plot_heatmap(self, ax, heatmap, title, obstacles, machines, agent_positions):
        """在给定的axes上绘制热力图"""
        # 创建colormap
        colors = ['white', 'lightyellow', 'orange', 'red', 'darkred']
        cmap = LinearSegmentedColormap.from_list('blockage', colors, N=100)

        # 归一化热力图
        heatmap_norm = np.copy(heatmap.astype(np.float32))
        max_val = np.max(heatmap_norm)
        total_val = np.sum(heatmap_norm)
        nonzero_count = np.count_nonzero(heatmap_norm)
        
        # 计算统计信息
        if max_val > 0:
            heatmap_norm = heatmap_norm / max_val
            mean_val = np.mean(heatmap[heatmap > 0])
        else:
            mean_val = 0.0

        im = ax.imshow(heatmap_norm, cmap=cmap, origin='lower', alpha=0.7)
        cbar = plt.colorbar(im, ax=ax, label='Intensity')

        # 绘制障碍物
        if obstacles is not None:
            try:
                obstacle_overlay = np.ma.masked_where(obstacles == 0, obstacles)
                ax.imshow(obstacle_overlay, cmap='Greys', origin='lower', alpha=0.5)
            except:
                pass

        # 绘制机器 (蓝色圆形)
        if machines is not None:
            for i, machine in enumerate(machines):
                try:
                    if hasattr(machine, 'location'):
                        pos = machine.location
                    elif isinstance(machine, dict) and 'location' in machine:
                        pos = machine['location']
                    else:
                        pos = machine
                    
                    x, y = float(pos[0]), float(pos[1])
                    circle = patches.Circle((x, y), radius=0.3, color='blue', fill=True, alpha=0.8, label='Machine' if i == 0 else '')
                    ax.add_patch(circle)
                except:
                    pass

        # 绘制AGV (绿色星形)
        if agent_positions is not None:
            agv_plotted = False
            for i, pos in enumerate(agent_positions):
                if pos is not None and len(pos) >= 2:
                    x, y = float(pos[0]), float(pos[1])
                    label = 'AGV' if not agv_plotted else ''
                    ax.plot(x, y, marker='*', markersize=12, color='lime', markeredgecolor='darkgreen', label=label)
                    agv_plotted = True

        # 设置轴限以确保完整显示热力图
        ax.set_xlim(-0.5, self.width - 0.5)
        ax.set_ylim(-0.5, self.height - 0.5)
        ax.invert_yaxis()  # 倒转Y轴使其与网格坐标系统对齐
        ax.set_xlabel('X (Grid Column)')
        ax.set_ylabel('Y (Grid Row)')
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.margins(0)
        
        # 创建包含统计信息的标题
        if max_val > 0:
            title_text = f"{title}\nMax: {max_val:.0f} | Mean: {mean_val:.1f} | Total: {total_val:.0f} | Non-zero: {nonzero_count}"
        else:
            title_text = f"{title}\n(No Data)"
        
        ax.set_title(title_text, fontweight='bold', fontsize=9)
        
        # 添加图例（如果有机器或AGV）
        if machines is not None or agent_positions is not None:
            ax.legend(loc='upper right', fontsize=8)

    def _get_obstacles(self):
        """获取障碍物矩阵"""
        try:
            temp_env = self.env
            while hasattr(temp_env, 'env'):
                if hasattr(temp_env, 'pogema_env'):
                    return temp_env.pogema_env.grid.get_obstacles()
                temp_env = temp_env.env
            
            if hasattr(self.env, 'pogema_env'):
                return self.env.pogema_env.grid.get_obstacles()
        except:
            pass
        return None

    def _get_machines(self):
        """获取机器列表"""
        try:
            temp_env = self.env
            while hasattr(temp_env, 'env'):
                if hasattr(temp_env, 'get_machines'):
                    return temp_env.get_machines()
                temp_env = temp_env.env
            
            if hasattr(self.env, 'get_machines'):
                return self.env.get_machines()
        except:
            pass
        return None

    def _get_agent_positions(self):
        """获取当前AGV位置"""
        try:
            temp_env = self.env
            while hasattr(temp_env, 'env'):
                if hasattr(temp_env, 'get_agent_positions'):
                    return temp_env.get_agent_positions()
                temp_env = temp_env.env
            
            if hasattr(self.env, 'get_agent_positions'):
                return self.env.get_agent_positions()
        except:
            pass
        return None

    def _is_valid_pos(self, pos):
        """检查位置是否有效"""
        if not isinstance(pos, (tuple, list)) or len(pos) < 2:
            return False
        x, y = int(pos[0]), int(pos[1])
        return 0 <= x < self.width and 0 <= y < self.height
