"""
@Project ：SkyEngine
@File    ：PacketFactoryVisualizer.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/10

PacketFactory 可视化监控器
- 绘制工厂布局图（Graph结构）
- 显示Machine、AGV位置和运动轨迹
- 显示拥堵热力图和流量统计
- 保存到 sky_logs 目录
"""

import numpy as np
import json
import os
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import time

from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.collections import LineCollection
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("[Warning] matplotlib not available. Visualization disabled.")


@MetricsMonitorFactory.register_solver("packet_factory_visualizer")
class PacketFactoryVisualizer(BaseMetricsMonitor):
    """
    PacketFactory 工厂可视化监控器
    
    功能：
    1. 实时记录 AGV 轨迹
    2. 统计节点拥堵度
    3. 统计边流量
    4. 生成美观的工厂布局图
    5. 保存到 sky_logs/renders 目录
    """
    
    def __init__(self, env, save_interval: int = 50):
        """
        Args:
            env: PacketFactoryEnv 环境
            save_interval: 每隔多少步保存一次可视化图
        """
        super().__init__(env)
        
        self.save_interval = save_interval
        self.step_count = 0
        
        # 数据收集
        self.agv_trajectories: Dict[int, List[Tuple[int, float]]] = defaultdict(list)  # agv_id -> [(node_id, time)]
        self.node_visit_count: Dict[int, int] = defaultdict(int)  # node_id -> visit count
        self.edge_flow_count: Dict[Tuple[int, int], int] = defaultdict(int)  # (from, to) -> flow count
        self.node_congestion: Dict[int, List[int]] = defaultdict(list)  # node_id -> [agv_count_per_step]
        
        # 任务完成记录
        self.completed_tasks_timeline: List[Tuple[float, int]] = []  # (time, task_id)
        self.job_completion_timeline: List[Tuple[float, int]] = []  # (time, job_id)
        
        # 快照（用于动画）
        self.snapshots: List[Dict] = []
        
        # 输出目录
        self.base_dir = Path("sky_logs/renders/packet_factory")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        # 运行ID
        self.run_id = self._get_next_run_id()
        self.run_dir = self.base_dir / f"run_{self.run_id:04d}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"[PacketFactoryVisualizer] Saving to: {self.run_dir}")
    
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
        self.completed_tasks_timeline.clear()
        self.job_completion_timeline.clear()
        self.snapshots.clear()
        
        # 初始化轨迹
        for agv in self.env.agvs:
            self.agv_trajectories[agv.id] = [(agv.current_node, 0.0)]
            self.node_visit_count[agv.current_node] += 1
        
        # 保存初始状态图
        if MATPLOTLIB_AVAILABLE:
            self._save_factory_layout()
        
        return obs, info
    
    def step(self, actions):
        """执行一步并记录数据"""
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        
        self.step_count += 1
        current_time = self.env.env_timeline
        
        # 记录 AGV 位置和移动
        node_agv_count = defaultdict(int)
        
        for agv in self.env.agvs:
            # 记录轨迹
            prev_positions = self.agv_trajectories[agv.id]
            if not prev_positions or prev_positions[-1][0] != agv.current_node:
                self.agv_trajectories[agv.id].append((agv.current_node, current_time))
                self.node_visit_count[agv.current_node] += 1
                
                # 记录边流量
                if prev_positions:
                    prev_node = prev_positions[-1][0]
                    self.edge_flow_count[(prev_node, agv.current_node)] += 1
            
            # 统计当前节点拥堵
            node_agv_count[agv.current_node] += 1
        
        # 记录每个节点的拥堵情况
        for node_id in self.env.graph.nodes:
            self.node_congestion[node_id].append(node_agv_count.get(node_id, 0))
        
        # 记录任务完成
        for task in self.env.completed_transfers:
            if (current_time, task.task_id) not in self.completed_tasks_timeline:
                self.completed_tasks_timeline.append((current_time, task.task_id))
        
        # 记录Job完成
        for job in self.env.jobs:
            if job.is_completed and (current_time, job.job_id) not in self.job_completion_timeline:
                self.job_completion_timeline.append((job.completion_time, job.job_id))
        
        # 保存快照
        if self.step_count % 10 == 0:
            self.snapshots.append({
                'time': current_time,
                'step': self.step_count,
                'agv_positions': {agv.id: agv.current_node for agv in self.env.agvs},
                'active_tasks': len(self.env.active_transfers),
                'completed_jobs': sum(1 for j in self.env.jobs if j.is_completed),
            })
        
        # 定期保存可视化
        if MATPLOTLIB_AVAILABLE and self.step_count % self.save_interval == 0:
            self._save_current_state(suffix=f"step_{self.step_count:04d}")
        
        return obs, rewards, terminated, truncated, info
    
    def _save_factory_layout(self):
        """保存工厂静态布局图"""
        fig, ax = plt.subplots(figsize=(14, 12))
        
        graph = self.env.graph
        
        # 1. 绘制边（路径）
        for edge in graph.edges:
            n1 = graph.get_node(edge.from_node)
            n2 = graph.get_node(edge.to_node)
            
            if n1 and n2:
                ax.plot([n1.x, n2.x], [n1.y, n2.y], 
                       color='lightgray', linewidth=2, alpha=0.6, zorder=1)
                
                # 如果是单向边，添加箭头
                if not edge.bidirectional:
                    dx = n2.x - n1.x
                    dy = n2.y - n1.y
                    ax.arrow(n1.x, n1.y, dx*0.8, dy*0.8, 
                            head_width=2, head_length=1.5, 
                            fc='gray', ec='gray', alpha=0.5, zorder=1)
        
        # 2. 绘制节点
        node_colors = {
            'machine': '#E74C3C',      # 红色 - 机器
            'waypoint': '#3498DB',     # 蓝色 - 路径点
            'warehouse': '#F39C12',    # 橙色 - 仓库
            'parking': '#9B59B6',      # 紫色 - 停车位
        }
        
        for node_id, node in graph.nodes.items():
            color = node_colors.get(node.node_type, '#95A5A6')
            size = 400 if node.node_type == 'machine' else 200
            
            ax.scatter(node.x, node.y, c=color, s=size, 
                      edgecolors='white', linewidths=2, zorder=3, alpha=0.9)
            
            # 节点标签
            label = f"M{node_id}" if node.node_type == 'machine' else str(node_id)
            ax.text(node.x, node.y, label, 
                   ha='center', va='center', fontsize=9, 
                   fontweight='bold', color='white', zorder=4)
        
        # 3. 标注机器信息
        for machine in self.env.machines:
            node = graph.get_node(machine.node_id)
            if node:
                ax.text(node.x, node.y - 3, f"Machine {machine.id}",
                       ha='center', va='top', fontsize=8, 
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                               edgecolor='red', alpha=0.8))
        
        # 4. 标注AGV初始位置
        for agv in self.env.agvs:
            node = graph.get_node(agv.current_node)
            if node:
                ax.scatter(node.x, node.y, c='green', s=150, 
                          marker='v', edgecolors='darkgreen', 
                          linewidths=2, zorder=5, label=f'AGV {agv.id}' if agv.id == 0 else '')
        
        # 图例
        legend_elements = [
            patches.Patch(facecolor='#E74C3C', edgecolor='white', label='Machine'),
            patches.Patch(facecolor='#3498DB', edgecolor='white', label='Waypoint'),
            patches.Patch(facecolor='#F39C12', edgecolor='white', label='Warehouse'),
            patches.Patch(facecolor='green', edgecolor='white', label='AGV'),
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        ax.set_xlabel('X Coordinate', fontsize=12, fontweight='bold')
        ax.set_ylabel('Y Coordinate', fontsize=12, fontweight='bold')
        ax.set_title('Packet Factory Layout', fontsize=16, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_aspect('equal')
        
        plt.tight_layout()
        plt.savefig(self.run_dir / 'factory_layout.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"[Visualizer] Factory layout saved to: {self.run_dir / 'factory_layout.png'}")
    
    def _save_current_state(self, suffix: str = ""):
        """保存当前状态的可视化"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 16))
        
        # 子图1：AGV轨迹图
        self._plot_agv_trajectories(ax1)
        
        # 子图2：节点拥堵热力图
        self._plot_node_congestion(ax2)
        
        # 子图3：边流量图
        self._plot_edge_flow(ax3)
        
        # 子图4：任务完成时间线
        self._plot_completion_timeline(ax4)
        
        fig.suptitle(f'Packet Factory State - Step {self.step_count}, Time {self.env.env_timeline:.1f}',
                    fontsize=18, fontweight='bold', y=0.995)
        
        plt.tight_layout()
        filename = f'state_{suffix}.png' if suffix else f'state_step_{self.step_count:04d}.png'
        plt.savefig(self.run_dir / filename, dpi=200, bbox_inches='tight')
        plt.close()
        
        print(f"[Visualizer] Current state saved: {filename}")
    
    def _plot_agv_trajectories(self, ax):
        """绘制AGV轨迹"""
        graph = self.env.graph
        
        # 绘制边（背景）
        for edge in graph.edges:
            n1 = graph.get_node(edge.from_node)
            n2 = graph.get_node(edge.to_node)
            if n1 and n2:
                ax.plot([n1.x, n2.x], [n1.y, n2.y], 
                       'lightgray', linewidth=1, alpha=0.3, zorder=1)
        
        # 绘制节点
        for node_id, node in graph.nodes.items():
            color = 'red' if node.node_type == 'machine' else 'lightblue'
            ax.scatter(node.x, node.y, c=color, s=100, zorder=2, alpha=0.6)
        
        # 绘制AGV轨迹
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.agv_trajectories)))
        
        for i, (agv_id, trajectory) in enumerate(self.agv_trajectories.items()):
            if len(trajectory) < 2:
                continue
            
            xs = [graph.get_node(node_id).x for node_id, _ in trajectory if graph.get_node(node_id)]
            ys = [graph.get_node(node_id).y for node_id, _ in trajectory if graph.get_node(node_id)]
            
            if xs and ys:
                ax.plot(xs, ys, color=colors[i], linewidth=2.5, 
                       alpha=0.7, label=f'AGV {agv_id}', zorder=3)
                
                # 当前位置
                ax.scatter(xs[-1], ys[-1], c=colors[i], s=200, 
                          marker='v', edgecolors='black', linewidths=2, zorder=4)
        
        ax.set_title('AGV Trajectories', fontsize=14, fontweight='bold')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    def _plot_node_congestion(self, ax):
        """绘制节点拥堵热力图"""
        graph = self.env.graph
        
        # 计算平均拥堵度
        avg_congestion = {node_id: np.mean(counts) if counts else 0 
                         for node_id, counts in self.node_congestion.items()}
        
        max_congestion = max(avg_congestion.values()) if avg_congestion else 1
        
        # 绘制边
        for edge in graph.edges:
            n1 = graph.get_node(edge.from_node)
            n2 = graph.get_node(edge.to_node)
            if n1 and n2:
                ax.plot([n1.x, n2.x], [n1.y, n2.y], 
                       'lightgray', linewidth=1, alpha=0.3, zorder=1)
        
        # 绘制节点（颜色表示拥堵度）
        for node_id, node in graph.nodes.items():
            congestion = avg_congestion.get(node_id, 0)
            color_intensity = congestion / max_congestion if max_congestion > 0 else 0
            color = plt.cm.YlOrRd(color_intensity)
            
            size = 300 if node.node_type == 'machine' else 200
            ax.scatter(node.x, node.y, c=[color], s=size, 
                      edgecolors='white', linewidths=2, zorder=2)
            
            # 标注拥堵值
            if congestion > 0.1:
                ax.text(node.x, node.y, f'{congestion:.1f}',
                       ha='center', va='center', fontsize=8, 
                       color='white', fontweight='bold')
        
        # 颜色条
        sm = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd, 
                                   norm=plt.Normalize(vmin=0, vmax=max_congestion))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label('Avg AGV Count', fontsize=10)
        
        ax.set_title('Node Congestion Heatmap', fontsize=14, fontweight='bold')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    def _plot_edge_flow(self, ax):
        """绘制边流量图"""
        graph = self.env.graph
        
        max_flow = max(self.edge_flow_count.values()) if self.edge_flow_count else 1
        
        # 绘制节点
        for node_id, node in graph.nodes.items():
            color = 'red' if node.node_type == 'machine' else 'lightblue'
            ax.scatter(node.x, node.y, c=color, s=100, zorder=2, alpha=0.6)
        
        # 绘制边（宽度表示流量）
        for edge in graph.edges:
            n1 = graph.get_node(edge.from_node)
            n2 = graph.get_node(edge.to_node)
            if not (n1 and n2):
                continue
            
            flow = self.edge_flow_count.get((edge.from_node, edge.to_node), 0)
            if edge.bidirectional:
                flow += self.edge_flow_count.get((edge.to_node, edge.from_node), 0)
            
            if flow > 0:
                linewidth = 1 + 5 * (flow / max_flow)
                color_intensity = flow / max_flow
                color = plt.cm.Blues(0.3 + 0.7 * color_intensity)
                
                ax.plot([n1.x, n2.x], [n1.y, n2.y], 
                       color=color, linewidth=linewidth, alpha=0.8, zorder=1)
        
        ax.set_title('Edge Flow (Thickness = Traffic)', fontsize=14, fontweight='bold')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    def _plot_completion_timeline(self, ax):
        """绘制任务和Job完成时间线"""
        if self.completed_tasks_timeline:
            times, _ = zip(*self.completed_tasks_timeline)
            ax.hist(times, bins=20, alpha=0.6, color='skyblue', 
                   edgecolor='black', label='Tasks Completed')
        
        if self.job_completion_timeline:
            times, _ = zip(*self.job_completion_timeline)
            ax.scatter(times, [0.5] * len(times), c='green', s=100, 
                      marker='D', edgecolors='darkgreen', linewidths=2,
                      label='Jobs Completed', zorder=3)
        
        ax.set_title('Completion Timeline', fontsize=14, fontweight='bold')
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Task Count', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    def save_final_report(self):
        """保存最终报告（在仿真结束时调用）"""
        if not MATPLOTLIB_AVAILABLE:
            print("[Warning] matplotlib not available. Cannot generate final report.")
            return
        
        # 生成综合报告图
        fig = plt.figure(figsize=(20, 14))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        ax1 = fig.add_subplot(gs[0, :2])  # AGV轨迹
        ax2 = fig.add_subplot(gs[0, 2])   # 节点访问次数
        ax3 = fig.add_subplot(gs[1, :2])  # 拥堵热力图
        ax4 = fig.add_subplot(gs[1, 2])   # 边流量排行
        ax5 = fig.add_subplot(gs[2, :])   # 时间线统计
        
        self._plot_agv_trajectories(ax1)
        self._plot_node_visits(ax2)
        self._plot_node_congestion(ax3)
        self._plot_top_edges(ax4)
        self._plot_detailed_timeline(ax5)
        
        fig.suptitle(f'Packet Factory Final Report - {self.step_count} steps, '
                    f'{sum(1 for j in self.env.jobs if j.is_completed)}/{len(self.env.jobs)} jobs completed',
                    fontsize=20, fontweight='bold', y=0.995)
        
        plt.savefig(self.run_dir / 'final_report.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 保存统计数据
        self._save_statistics()
        
        print(f"\n[PacketFactoryVisualizer] Final report saved to: {self.run_dir}")
        print(f"  - factory_layout.png: Factory structure")
        print(f"  - final_report.png: Comprehensive analysis")
        print(f"  - statistics.json: Numerical data")
    
    def _plot_node_visits(self, ax):
        """节点访问次数柱状图"""
        node_ids = sorted(self.node_visit_count.keys())
        visit_counts = [self.node_visit_count[nid] for nid in node_ids]
        
        colors = ['red' if self.env.graph.get_node(nid).node_type == 'machine' else 'skyblue'
                 for nid in node_ids]
        
        ax.bar(range(len(node_ids)), visit_counts, color=colors, alpha=0.7, edgecolor='black')
        ax.set_title('Node Visit Count', fontsize=12, fontweight='bold')
        ax.set_xlabel('Node ID', fontsize=10)
        ax.set_ylabel('Visits', fontsize=10)
        ax.grid(True, axis='y', alpha=0.3)
    
    def _plot_top_edges(self, ax):
        """最繁忙边排行"""
        top_edges = sorted(self.edge_flow_count.items(), key=lambda x: x[1], reverse=True)[:10]
        
        if top_edges:
            labels = [f"{e[0][0]}→{e[0][1]}" for e in top_edges]
            values = [e[1] for e in top_edges]
            
            ax.barh(range(len(labels)), values, color='orange', alpha=0.7, edgecolor='black')
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels, fontsize=9)
            ax.set_title('Top 10 Busiest Edges', fontsize=12, fontweight='bold')
            ax.set_xlabel('Flow Count', fontsize=10)
            ax.grid(True, axis='x', alpha=0.3)
    
    def _plot_detailed_timeline(self, ax):
        """详细时间线"""
        # 任务完成曲线
        if self.completed_tasks_timeline:
            times = [t for t, _ in self.completed_tasks_timeline]
            cumulative = list(range(1, len(times) + 1))
            ax.plot(times, cumulative, 'b-', linewidth=2, label='Tasks Completed (Cumulative)')
        
        # Job完成标记
        if self.job_completion_timeline:
            times = [t for t, _ in self.job_completion_timeline]
            ax.scatter(times, [len(self.completed_tasks_timeline)] * len(times),
                      c='green', s=150, marker='*', edgecolors='darkgreen',
                      linewidths=2, label='Jobs Completed', zorder=3)
        
        ax.set_title('Completion Timeline (Detailed)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Time', fontsize=10)
        ax.set_ylabel('Cumulative Tasks', fontsize=10)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    def _save_statistics(self):
        """保存统计数据到JSON"""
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
                    'loaded_distance': agv.loaded_distance,
                    'empty_distance': agv.empty_distance,
                    'completed_tasks': len(agv.finished_tasks),
                    'trajectory_length': len(self.agv_trajectories[agv.id]),
                }
                for agv in self.env.agvs
            },
            'machine_statistics': {
                m.id: {
                    'utilization': m.total_work_time / self.env.env_timeline if self.env.env_timeline > 0 else 0,
                    'processed_ops': m.processed_ops_count,
                    'node_id': m.node_id,
                }
                for m in self.env.machines
            },
            'node_statistics': {
                'visit_counts': dict(self.node_visit_count),
                'avg_congestion': {nid: np.mean(counts) if counts else 0 
                                  for nid, counts in self.node_congestion.items()},
                'max_congestion': {nid: max(counts) if counts else 0
                                  for nid, counts in self.node_congestion.items()},
            },
            'edge_statistics': {
                'flow_counts': {f"{k[0]}->{k[1]}": v for k, v in self.edge_flow_count.items()},
                'busiest_edges': [
                    {'from': e[0][0], 'to': e[0][1], 'count': e[1]}
                    for e in sorted(self.edge_flow_count.items(), key=lambda x: x[1], reverse=True)[:10]
                ],
            },
        }
        
        with open(self.run_dir / 'statistics.json', 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"[Visualizer] Statistics saved to: {self.run_dir / 'statistics.json'}")
    
    def get_metrics(self) -> dict:
        """获取当前指标"""
        return {
            'step_count': self.step_count,
            'node_visit_count': dict(self.node_visit_count),
            'edge_flow_count': {f"{k[0]}->{k[1]}": v for k, v in self.edge_flow_count.items()},
            'completed_tasks': len(self.completed_tasks_timeline),
            'completed_jobs': len(self.job_completion_timeline),
        }
