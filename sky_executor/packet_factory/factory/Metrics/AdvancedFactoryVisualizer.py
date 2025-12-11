"""
@Project ：SkyEngine
@File    ：AdvancedFactoryVisualizer.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/10

高级工厂可视化器 - 专业的工厂仿真可视化
- 3D等轴视图
- 真实的机器和AGV图标
- 动画轨迹和状态指示
- 热力叠加和拥堵分析
- 类似Flexsim/AnyLogic的专业风格
"""

import numpy as np
import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon, FancyArrowPatch
    from matplotlib.collections import LineCollection
    from matplotlib import cm
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("[Warning] matplotlib not available. Advanced visualization disabled.")


@dataclass
class VisualizationConfig:
    """可视化配置"""
    style: str = "industrial"  # industrial, modern, minimal
    show_shadows: bool = True
    show_grid: bool = True
    show_labels: bool = True
    show_heatmap: bool = True
    show_trajectories: bool = True
    use_3d_effect: bool = True
    color_scheme: str = "factory"  # factory, tech, pastel
    
    # 颜色配置
    background_color: str = "#F5F5F5"
    grid_color: str = "#E0E0E0"
    
    # 机器颜色
    machine_idle_color: str = "#4CAF50"      # 绿色 - 空闲
    machine_busy_color: str = "#FF9800"      # 橙色 - 工作中
    machine_waiting_color: str = "#FFC107"   # 黄色 - 等待
    machine_blocked_color: str = "#F44336"   # 红色 - 阻塞
    
    # AGV颜色
    agv_idle_color: str = "#2196F3"          # 蓝色 - 空闲
    agv_loaded_color: str = "#9C27B0"        # 紫色 - 负载
    agv_moving_color: str = "#00BCD4"        # 青色 - 移动中
    
    # 路径颜色
    path_color: str = "#BDBDBD"
    path_width: float = 2.0
    
    # 热力图颜色
    heatmap_cmap: str = "YlOrRd"
    heatmap_alpha: float = 0.4


@MetricsMonitorFactory.register_solver("advanced_factory_visualizer")
class AdvancedFactoryVisualizer(BaseMetricsMonitor):
    """
    高级工厂可视化器
    
    特性：
    1. 等轴3D视图，展现立体感
    2. 真实的机器和AGV图标
    3. 动态轨迹和状态指示
    4. 热力叠加显示拥堵
    5. 专业的图表样式
    """
    
    def __init__(self, env, config: Optional[VisualizationConfig] = None, save_interval: int = 50):
        """
        Args:
            env: PacketFactoryEnv 环境
            config: 可视化配置
            save_interval: 保存间隔
        """
        super().__init__(env)
        
        self.config = config or VisualizationConfig()
        self.save_interval = save_interval
        self.step_count = 0
        
        # 数据收集
        self.agv_trajectories: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        self.node_visit_count: Dict[int, int] = defaultdict(int)
        self.edge_flow_count: Dict[Tuple[int, int], int] = defaultdict(int)
        self.node_congestion: Dict[int, List[int]] = defaultdict(list)
        
        # 机器状态历史
        self.machine_state_history: Dict[int, List[str]] = defaultdict(list)
        
        # 任务记录
        self.completed_tasks_timeline: List[Tuple[float, int]] = []
        self.job_completion_timeline: List[Tuple[float, int]] = []
        
        # 输出目录
        self.base_dir = Path("sky_logs/renders/packet_factory_advanced")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        self.run_id = self._get_next_run_id()
        self.run_dir = self.base_dir / f"run_{self.run_id:04d}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"[AdvancedFactoryVisualizer] Saving to: {self.run_dir}")
    
    def _get_next_run_id(self) -> int:
        """获取下一个运行ID"""
        existing_runs = [int(d.name.split('_')[1]) for d in self.base_dir.iterdir() 
                        if d.is_dir() and d.name.startswith('run_')]
        return max(existing_runs, default=0) + 1
    
    def reset(self, seed=None, options=None):
        """重置监控器"""
        obs, info = self.env.reset(seed=seed, options=options)
        
        self.step_count = 0
        self.agv_trajectories.clear()
        self.node_visit_count.clear()
        self.edge_flow_count.clear()
        self.node_congestion.clear()
        self.machine_state_history.clear()
        self.completed_tasks_timeline.clear()
        self.job_completion_timeline.clear()
        
        # 初始化数据
        for agv in self.env.agvs:
            self.agv_trajectories[agv.id] = [(agv.current_node, 0.0)]
            self.node_visit_count[agv.current_node] += 1
        
        # 保存初始布局
        if MATPLOTLIB_AVAILABLE:
            self._save_professional_layout()
        
        return obs, info
    
    def step(self, actions):
        """执行一步并记录"""
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        
        self.step_count += 1
        current_time = self.env.env_timeline
        
        # 记录AGV轨迹
        node_agv_count = defaultdict(int)
        for agv in self.env.agvs:
            prev_positions = self.agv_trajectories[agv.id]
            if not prev_positions or prev_positions[-1][0] != agv.current_node:
                self.agv_trajectories[agv.id].append((agv.current_node, current_time))
                self.node_visit_count[agv.current_node] += 1
                
                if prev_positions:
                    prev_node = prev_positions[-1][0]
                    self.edge_flow_count[(prev_node, agv.current_node)] += 1
            
            node_agv_count[agv.current_node] += 1
        
        # 记录节点拥堵
        for node_id in self.env.graph.nodes:
            self.node_congestion[node_id].append(node_agv_count.get(node_id, 0))
        
        # 记录机器状态
        for machine in self.env.machines:
            if machine.current_op:
                state = "BUSY"
            elif len(machine.queue) > 0:
                state = "WAITING"
            else:
                state = "IDLE"
            self.machine_state_history[machine.id].append(state)
        
        # 记录任务完成
        for task in self.env.completed_transfers:
            if (current_time, task.task_id) not in self.completed_tasks_timeline:
                self.completed_tasks_timeline.append((current_time, task.task_id))
        
        for job in self.env.jobs:
            if job.is_completed and (current_time, job.job_id) not in self.job_completion_timeline:
                self.job_completion_timeline.append((job.completion_time, job.job_id))
        
        # 定期保存可视化
        if MATPLOTLIB_AVAILABLE and self.step_count % self.save_interval == 0:
            self._save_professional_snapshot()
        
        return obs, rewards, terminated, truncated, info
    
    def _save_professional_layout(self):
        """保存专业的工厂布局图"""
        if not MATPLOTLIB_AVAILABLE:
            return
        
        fig, ax = plt.subplots(figsize=(16, 14), facecolor=self.config.background_color)
        ax.set_facecolor(self.config.background_color)
        
        graph = self.env.graph
        
        # 计算布局边界
        xs = [node.x for node in graph.nodes.values()]
        ys = [node.y for node in graph.nodes.values()]
        margin = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.1
        
        # 绘制网格
        if self.config.show_grid:
            self._draw_factory_grid(ax, min(xs) - margin, max(xs) + margin,
                                   min(ys) - margin, max(ys) + margin)
        
        # 绘制路径（边）
        self._draw_paths(ax, graph)
        
        # 绘制节点
        self._draw_nodes(ax, graph)
        
        # 绘制机器
        self._draw_machines_advanced(ax, graph)
        
        # 绘制AGV
        self._draw_agvs_advanced(ax, graph)
        
        # 添加图例
        self._add_professional_legend(ax)
        
        # 标题和标签
        ax.set_title('Factory Layout - Advanced Visualization', 
                    fontsize=20, fontweight='bold', pad=20,
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                            edgecolor='#333', linewidth=2))
        ax.set_xlabel('X Coordinate (m)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Y Coordinate (m)', fontsize=14, fontweight='bold')
        
        ax.set_xlim(min(xs) - margin, max(xs) + margin)
        ax.set_ylim(min(ys) - margin, max(ys) + margin)
        ax.set_aspect('equal')
        ax.grid(False)
        
        # 添加时间戳
        self._add_timestamp(ax, 0.0)
        
        plt.tight_layout()
        plt.savefig(self.run_dir / 'factory_layout_advanced.png', dpi=300, 
                   bbox_inches='tight', facecolor=self.config.background_color)
        plt.close()
        
        print(f"[AdvancedVisualizer] Professional layout saved")
    
    def _draw_factory_grid(self, ax, xmin, xmax, ymin, ymax):
        """绘制工厂网格"""
        grid_spacing = (xmax - xmin) / 20
        
        for x in np.arange(xmin, xmax, grid_spacing):
            ax.axvline(x, color=self.config.grid_color, linewidth=0.5, alpha=0.3, zorder=1)
        
        for y in np.arange(ymin, ymax, grid_spacing):
            ax.axhline(y, color=self.config.grid_color, linewidth=0.5, alpha=0.3, zorder=1)
    
    def _draw_paths(self, ax, graph):
        """绘制路径（带3D效果）"""
        for edge in graph.edges:
            n1 = graph.get_node(edge.from_node)
            n2 = graph.get_node(edge.to_node)
            
            if not (n1 and n2):
                continue
            
            # 主路径
            ax.plot([n1.x, n2.x], [n1.y, n2.y], 
                   color=self.config.path_color, linewidth=self.config.path_width,
                   alpha=0.6, zorder=2, solid_capstyle='round')
            
            # 阴影效果
            if self.config.show_shadows:
                shadow_offset = 0.5
                ax.plot([n1.x + shadow_offset, n2.x + shadow_offset], 
                       [n1.y - shadow_offset, n2.y - shadow_offset],
                       color='black', linewidth=self.config.path_width, 
                       alpha=0.1, zorder=1)
            
            # 箭头指示方向（单向边）
            if not edge.bidirectional:
                mid_x = (n1.x + n2.x) / 2
                mid_y = (n1.y + n2.y) / 2
                dx = n2.x - n1.x
                dy = n2.y - n1.y
                
                arrow = FancyArrowPatch((mid_x - dx*0.1, mid_y - dy*0.1),
                                       (mid_x + dx*0.1, mid_y + dy*0.1),
                                       arrowstyle='->', mutation_scale=15,
                                       color=self.config.path_color, linewidth=1.5,
                                       zorder=3)
                ax.add_patch(arrow)
    
    def _draw_nodes(self, ax, graph):
        """绘制节点（不同类型不同样式）"""
        node_styles = {
            'waypoint': {'marker': 'o', 'size': 80, 'color': '#E0E0E0', 'edge': '#999'},
            'warehouse': {'marker': 's', 'size': 200, 'color': '#FFD54F', 'edge': '#F57C00'},
            'parking': {'marker': 'D', 'size': 150, 'color': '#81C784', 'edge': '#388E3C'},
        }
        
        for node_id, node in graph.nodes.items():
            if node.node_type == 'machine':
                continue  # 机器单独绘制
            
            style = node_styles.get(node.node_type, node_styles['waypoint'])
            
            # 阴影
            if self.config.show_shadows:
                ax.scatter(node.x + 0.3, node.y - 0.3, 
                          s=style['size'], c='black', alpha=0.2, 
                          marker=style['marker'], zorder=3)
            
            # 主节点
            ax.scatter(node.x, node.y, s=style['size'], c=style['color'],
                      edgecolors=style['edge'], linewidths=2,
                      marker=style['marker'], zorder=4, alpha=0.9)
            
            # 标签
            if self.config.show_labels and node.node_type != 'waypoint':
                ax.text(node.x, node.y - 2, node.node_type.upper(),
                       ha='center', va='top', fontsize=8,
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                               edgecolor=style['edge'], alpha=0.8))
    
    def _draw_machines_advanced(self, ax, graph):
        """绘制高级机器图标"""
        for machine in self.env.machines:
            node = graph.get_node(machine.node_id)
            if not node:
                continue
            
            # 确定机器状态颜色
            if machine.current_op:
                color = self.config.machine_busy_color
                status = "BUSY"
            elif len(machine.queue) > 0:
                color = self.config.machine_waiting_color
                status = "WAIT"
            else:
                color = self.config.machine_idle_color
                status = "IDLE"
            
            # 绘制机器主体（3D立方体效果）
            if self.config.use_3d_effect:
                self._draw_3d_machine(ax, node.x, node.y, color, status, machine.id)
            else:
                # 简单矩形
                rect = FancyBboxPatch((node.x - 2, node.y - 2), 4, 4,
                                     boxstyle="round,pad=0.3",
                                     facecolor=color, edgecolor='#333',
                                     linewidth=2, zorder=5, alpha=0.9)
                ax.add_patch(rect)
            
            # 机器标签
            if self.config.show_labels:
                ax.text(node.x, node.y, f"M{machine.id}",
                       ha='center', va='center', fontsize=10,
                       fontweight='bold', color='white', zorder=6)
                
                # 状态标签
                ax.text(node.x, node.y - 3, status,
                       ha='center', va='top', fontsize=7,
                       bbox=dict(boxstyle='round,pad=0.2', facecolor=color,
                               edgecolor='#333', alpha=0.9))
    
    def _draw_3d_machine(self, ax, x, y, color, status, machine_id):
        """绘制3D效果的机器"""
        # 等轴投影参数
        iso_x = 0.866  # cos(30°)
        iso_y = 0.5    # sin(30°)
        
        size = 2.5
        height = 2.0
        
        # 顶面（菱形）
        top_points = np.array([
            [x, y + height],
            [x + size * iso_x, y + height + size * iso_y],
            [x, y + height + size],
            [x - size * iso_x, y + height + size * iso_y]
        ])
        top_poly = Polygon(top_points, facecolor=color, edgecolor='#333',
                          linewidth=1.5, zorder=6, alpha=0.95)
        ax.add_patch(top_poly)
        
        # 右侧面
        right_points = np.array([
            [x, y + height],
            [x + size * iso_x, y + height + size * iso_y],
            [x + size * iso_x, y + size * iso_y],
            [x, y]
        ])
        right_color = self._darken_color(color, 0.7)
        right_poly = Polygon(right_points, facecolor=right_color, edgecolor='#333',
                            linewidth=1.5, zorder=5, alpha=0.95)
        ax.add_patch(right_poly)
        
        # 左侧面
        left_points = np.array([
            [x, y + height],
            [x - size * iso_x, y + height + size * iso_y],
            [x - size * iso_x, y + size * iso_y],
            [x, y]
        ])
        left_color = self._darken_color(color, 0.85)
        left_poly = Polygon(left_points, facecolor=left_color, edgecolor='#333',
                           linewidth=1.5, zorder=5, alpha=0.95)
        ax.add_patch(left_poly)
    
    def _draw_agvs_advanced(self, ax, graph):
        """绘制高级AGV图标"""
        for agv in self.env.agvs:
            node = graph.get_node(agv.current_node)
            if not node:
                continue
            
            # 确定AGV颜色
            if agv.status == "MOVING":
                color = self.config.agv_moving_color
            elif agv.carrying_job:
                color = self.config.agv_loaded_color
            else:
                color = self.config.agv_idle_color
            
            # AGV主体（圆形+方向指示）
            if self.config.show_shadows:
                ax.scatter(node.x + 0.3, node.y - 0.3, s=300, c='black',
                          alpha=0.15, marker='o', zorder=7)
            
            circle = Circle((node.x, node.y), radius=1.2, facecolor=color,
                          edgecolor='#333', linewidth=2, zorder=8, alpha=0.9)
            ax.add_patch(circle)
            
            # AGV标签
            ax.text(node.x, node.y, f"A{agv.id}",
                   ha='center', va='center', fontsize=9,
                   fontweight='bold', color='white', zorder=9)
            
            # 方向箭头
            if agv.target_node is not None:
                target = graph.get_node(agv.target_node)
                if target:
                    dx = target.x - node.x
                    dy = target.y - node.y
                    length = np.sqrt(dx**2 + dy**2)
                    if length > 0:
                        dx, dy = dx / length * 2, dy / length * 2
                        arrow = FancyArrowPatch((node.x, node.y),
                                               (node.x + dx, node.y + dy),
                                               arrowstyle='->', mutation_scale=20,
                                               color=color, linewidth=2, zorder=10)
                        ax.add_patch(arrow)
    
    def _draw_heatmap_overlay(self, ax, graph):
        """绘制热力图叠加"""
        if not self.config.show_heatmap or not self.node_congestion:
            return
        
        # 计算平均拥堵度
        avg_congestion = {nid: np.mean(counts) if counts else 0
                         for nid, counts in self.node_congestion.items()}
        
        max_cong = max(avg_congestion.values()) if avg_congestion else 1
        
        for node_id, node in graph.nodes.items():
            cong = avg_congestion.get(node_id, 0)
            if cong > 0:
                intensity = cong / max_cong
                circle = Circle((node.x, node.y), radius=3,
                              facecolor='red', alpha=self.config.heatmap_alpha * intensity,
                              zorder=3)
                ax.add_patch(circle)
    
    def _add_professional_legend(self, ax):
        """添加专业图例"""
        legend_elements = [
            mpatches.Patch(facecolor=self.config.machine_idle_color, edgecolor='#333',
                          label='Machine (Idle)'),
            mpatches.Patch(facecolor=self.config.machine_busy_color, edgecolor='#333',
                          label='Machine (Busy)'),
            mpatches.Patch(facecolor=self.config.agv_idle_color, edgecolor='#333',
                          label='AGV (Idle)'),
            mpatches.Patch(facecolor=self.config.agv_loaded_color, edgecolor='#333',
                          label='AGV (Loaded)'),
            mpatches.Patch(facecolor='#FFD54F', edgecolor='#F57C00',
                          label='Warehouse'),
        ]
        
        ax.legend(handles=legend_elements, loc='upper right',
                 fontsize=11, framealpha=0.95, edgecolor='#333', 
                 fancybox=True, shadow=True)
    
    def _add_timestamp(self, ax, time):
        """添加时间戳"""
        ax.text(0.02, 0.98, f"Time: {time:.1f}s\nStep: {self.step_count}",
               transform=ax.transAxes, fontsize=12, verticalalignment='top',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                       edgecolor='#333', linewidth=1.5, alpha=0.9))
    
    def _save_professional_snapshot(self):
        """保存专业快照"""
        if not MATPLOTLIB_AVAILABLE:
            return
        
        fig = plt.figure(figsize=(20, 16), facecolor=self.config.background_color)
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25)
        
        # 主视图 - 工厂全景（带热力图）
        ax_main = fig.add_subplot(gs[0, :])
        ax_main.set_facecolor(self.config.background_color)
        self._draw_factory_snapshot_main(ax_main)
        
        # 子图1 - 机器状态时间线
        ax_machines = fig.add_subplot(gs[1, 0])
        self._draw_machine_timeline(ax_machines)
        
        # 子图2 - AGV轨迹
        ax_agv = fig.add_subplot(gs[1, 1])
        self._draw_agv_trajectories_chart(ax_agv)
        
        fig.suptitle(f'Factory Status - Step {self.step_count}, Time {self.env.env_timeline:.1f}s',
                    fontsize=18, fontweight='bold', y=0.995)
        
        plt.savefig(self.run_dir / f'snapshot_step_{self.step_count:04d}.png',
                   dpi=200, bbox_inches='tight', facecolor=self.config.background_color)
        plt.close()
        
        print(f"[AdvancedVisualizer] Snapshot saved: step {self.step_count}")
    
    def _draw_factory_snapshot_main(self, ax):
        """绘制主快照视图"""
        graph = self.env.graph
        
        # 绘制所有元素
        xs = [node.x for node in graph.nodes.values()]
        ys = [node.y for node in graph.nodes.values()]
        margin = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.1
        
        if self.config.show_grid:
            self._draw_factory_grid(ax, min(xs) - margin, max(xs) + margin,
                                   min(ys) - margin, max(ys) + margin)
        
        # 热力图
        self._draw_heatmap_overlay(ax, graph)
        
        # AGV轨迹
        if self.config.show_trajectories:
            self._draw_trajectories_on_main(ax, graph)
        
        self._draw_paths(ax, graph)
        self._draw_nodes(ax, graph)
        self._draw_machines_advanced(ax, graph)
        self._draw_agvs_advanced(ax, graph)
        
        ax.set_title('Factory Real-time View', fontsize=14, fontweight='bold', pad=10)
        ax.set_xlabel('X (m)', fontsize=11)
        ax.set_ylabel('Y (m)', fontsize=11)
        ax.set_xlim(min(xs) - margin, max(xs) + margin)
        ax.set_ylim(min(ys) - margin, max(ys) + margin)
        ax.set_aspect('equal')
        ax.grid(False)
        
        self._add_timestamp(ax, self.env.env_timeline)
    
    def _draw_trajectories_on_main(self, ax, graph):
        """在主视图绘制轨迹"""
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.agv_trajectories)))
        
        for i, (agv_id, trajectory) in enumerate(self.agv_trajectories.items()):
            if len(trajectory) < 2:
                continue
            
            xs = []
            ys = []
            for node_id, _ in trajectory:
                node = graph.get_node(node_id)
                if node:
                    xs.append(node.x)
                    ys.append(node.y)
            
            if xs and ys:
                ax.plot(xs, ys, color=colors[i], linewidth=2, alpha=0.5,
                       linestyle='--', zorder=2)
    
    def _draw_machine_timeline(self, ax):
        """绘制机器状态时间线"""
        if not self.machine_state_history:
            ax.text(0.5, 0.5, 'No machine data', ha='center', va='center',
                   transform=ax.transAxes)
            return
        
        state_colors = {
            'IDLE': self.config.machine_idle_color,
            'BUSY': self.config.machine_busy_color,
            'WAITING': self.config.machine_waiting_color
        }
        
        for machine_id, states in self.machine_state_history.items():
            if len(states) == 0:
                continue
            
            y_pos = machine_id
            for i, state in enumerate(states[-50:]):  # 最近50步
                color = state_colors.get(state, 'gray')
                ax.barh(y_pos, 1, left=i, height=0.8, color=color, alpha=0.8)
        
        ax.set_title('Machine Status Timeline', fontsize=12, fontweight='bold')
        ax.set_xlabel('Time Steps', fontsize=10)
        ax.set_ylabel('Machine ID', fontsize=10)
        ax.grid(True, alpha=0.3)
    
    def _draw_agv_trajectories_chart(self, ax):
        """绘制AGV轨迹统计"""
        if not self.agv_trajectories:
            ax.text(0.5, 0.5, 'No AGV data', ha='center', va='center',
                   transform=ax.transAxes)
            return
        
        distances = []
        labels = []
        
        for agv_id, trajectory in self.agv_trajectories.items():
            # 计算总距离
            total_dist = 0
            for i in range(len(trajectory) - 1):
                node1 = self.env.graph.get_node(trajectory[i][0])
                node2 = self.env.graph.get_node(trajectory[i+1][0])
                if node1 and node2:
                    dist = np.sqrt((node2.x - node1.x)**2 + (node2.y - node1.y)**2)
                    total_dist += dist
            
            distances.append(total_dist)
            labels.append(f"AGV {agv_id}")
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(distances)))
        ax.barh(labels, distances, color=colors, alpha=0.8, edgecolor='#333')
        
        ax.set_title('AGV Travel Distance', fontsize=12, fontweight='bold')
        ax.set_xlabel('Distance (m)', fontsize=10)
        ax.grid(True, alpha=0.3, axis='x')
    
    def _darken_color(self, color, factor):
        """使颜色变暗"""
        import matplotlib.colors as mcolors
        c = mcolors.to_rgb(color)
        return tuple(factor * x for x in c)
    
    def save_final_report(self):
        """保存最终报告"""
        if not MATPLOTLIB_AVAILABLE:
            return
        
        # 生成最终综合报告（超大图）
        self._save_professional_snapshot()
        
        # 保存统计数据
        self._save_statistics()
        
        print(f"\n[AdvancedFactoryVisualizer] Final report saved to: {self.run_dir}")
    
    def _save_statistics(self):
        """保存统计数据"""
        stats = {
            'simulation': {
                'total_steps': self.step_count,
                'final_time': self.env.env_timeline,
                'completed_jobs': sum(1 for j in self.env.jobs if j.is_completed),
                'total_jobs': len(self.env.jobs),
                'completed_tasks': len(self.env.completed_transfers),
            },
            'agv_statistics': {
                agv.id: {
                    'total_distance': agv.total_distance,
                    'status': agv.status,
                    'completed_tasks': len(agv.finished_tasks),
                }
                for agv in self.env.agvs
            },
            'machine_statistics': {
                m.id: {
                    'utilization': m.total_work_time / self.env.env_timeline if self.env.env_timeline > 0 else 0,
                    'processed_ops': m.processed_ops_count,
                }
                for m in self.env.machines
            },
        }
        
        with open(self.run_dir / 'statistics.json', 'w') as f:
            json.dump(stats, f, indent=2)
    
    def get_metrics(self) -> dict:
        """获取指标"""
        return {
            'step_count': self.step_count,
            'node_visits': dict(self.node_visit_count),
            'edge_flows': {f"{k[0]}->{k[1]}": v for k, v in self.edge_flow_count.items()},
        }
