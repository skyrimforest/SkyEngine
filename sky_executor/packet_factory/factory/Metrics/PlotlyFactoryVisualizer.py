"""
@Project ：SkyEngine
@File    ：PlotlyFactoryVisualizer.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/10

基于Plotly的交互式工厂可视化器
- 不使用matplotlib
- 生成交互式HTML，可在浏览器中查看
- 支持3D视图、缩放、旋转
- 支持曲线路径和不同速度的AGV
"""

import numpy as np
import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import colorsys

from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("[Warning] plotly not available. Install with: pip install plotly")


@MetricsMonitorFactory.register_solver("plotly_factory_visualizer")
class PlotlyFactoryVisualizer(BaseMetricsMonitor):
    """
    基于Plotly的交互式工厂可视化器
    
    特性：
    1. 交互式3D/2D视图（可缩放、旋转、悬停查看）
    2. 支持贝塞尔曲线路径
    3. AGV速度用颜色区分
    4. 动画轨迹回放
    5. 导出HTML文件，浏览器查看
    """
    
    def __init__(self, env, save_interval: int = 50):
        """
        Args:
            env: PacketFactoryEnv 环境
            save_interval: 保存间隔
        """
        super().__init__(env)
        
        self.save_interval = save_interval
        self.step_count = 0
        
        # 数据收集
        self.agv_trajectories: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        self.agv_positions_history: Dict[int, List[Tuple[float, float, float]]] = defaultdict(list)  # (x, y, time)
        self.node_visit_count: Dict[int, int] = defaultdict(int)
        self.edge_flow_count: Dict[Tuple[int, int], int] = defaultdict(int)
        self.node_congestion: Dict[int, List[int]] = defaultdict(list)
        
        # 机器状态
        self.machine_states: Dict[int, List[Tuple[float, str]]] = defaultdict(list)  # (time, state)
        
        # 任务
        self.completed_tasks_timeline: List[Tuple[float, int]] = []
        self.job_completion_timeline: List[Tuple[float, int]] = []
        
        # 输出目录
        self.base_dir = Path("sky_logs/renders/packet_factory_plotly")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        self.run_id = self._get_next_run_id()
        self.run_dir = self.base_dir / f"run_{self.run_id:04d}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"[PlotlyVisualizer] Saving to: {self.run_dir}")
    
    def _get_next_run_id(self) -> int:
        """获取下一个运行ID"""
        existing_runs = [int(d.name.split('_')[1]) for d in self.base_dir.iterdir() 
                        if d.is_dir() and d.name.startswith('run_')]
        return max(existing_runs, default=0) + 1
    
    def reset(self, seed=None, options=None):
        """重置"""
        obs, info = self.env.reset(seed=seed, options=options)
        
        self.step_count = 0
        self.agv_trajectories.clear()
        self.agv_positions_history.clear()
        self.node_visit_count.clear()
        self.edge_flow_count.clear()
        self.node_congestion.clear()
        self.machine_states.clear()
        self.completed_tasks_timeline.clear()
        self.job_completion_timeline.clear()
        
        # 初始化
        for agv in self.env.agvs:
            self.agv_trajectories[agv.id] = [(agv.current_node, 0.0)]
            node = self.env.graph.get_node(agv.current_node)
            if node:
                self.agv_positions_history[agv.id] = [(node.x, node.y, 0.0)]
            self.node_visit_count[agv.current_node] += 1
        
        # 保存初始布局
        if PLOTLY_AVAILABLE:
            self._save_interactive_layout()
        
        return obs, info
    
    def step(self, actions):
        """执行一步"""
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        
        self.step_count += 1
        current_time = self.env.env_timeline
        
        # 记录AGV
        node_agv_count = defaultdict(int)
        for agv in self.env.agvs:
            prev_positions = self.agv_trajectories[agv.id]
            if not prev_positions or prev_positions[-1][0] != agv.current_node:
                self.agv_trajectories[agv.id].append((agv.current_node, current_time))
                node = self.env.graph.get_node(agv.current_node)
                if node:
                    self.agv_positions_history[agv.id].append((node.x, node.y, current_time))
                self.node_visit_count[agv.current_node] += 1
                
                if prev_positions:
                    prev_node = prev_positions[-1][0]
                    self.edge_flow_count[(prev_node, agv.current_node)] += 1
            
            node_agv_count[agv.current_node] += 1
        
        # 记录拥堵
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
            
            # 只在状态变化时记录
            if not self.machine_states[machine.id] or self.machine_states[machine.id][-1][1] != state:
                self.machine_states[machine.id].append((current_time, state))
        
        # 记录任务
        for task in self.env.completed_transfers:
            if (current_time, task.task_id) not in self.completed_tasks_timeline:
                self.completed_tasks_timeline.append((current_time, task.task_id))
        
        for job in self.env.jobs:
            if job.is_completed and (current_time, job.job_id) not in self.job_completion_timeline:
                self.job_completion_timeline.append((job.completion_time, job.job_id))
        
        # 定期保存
        if PLOTLY_AVAILABLE and self.step_count % self.save_interval == 0:
            self._save_current_snapshot()
        
        return obs, rewards, terminated, truncated, info
    
    def _save_interactive_layout(self):
        """保存交互式工厂布局"""
        if not PLOTLY_AVAILABLE:
            return
        
        fig = go.Figure()
        
        graph = self.env.graph
        
        # 绘制路径（边）- 支持曲线
        self._add_paths_to_figure(fig, graph)
        
        # 绘制节点
        self._add_nodes_to_figure(fig, graph)
        
        # 绘制机器
        self._add_machines_to_figure(fig, graph)
        
        # 绘制AGV（带速度标注）
        self._add_agvs_to_figure(fig, graph)
        
        # 布局配置
        fig.update_layout(
            title=dict(
                text="<b>Interactive Factory Layout</b><br><sub>Hover over elements for details | Drag to pan | Scroll to zoom</sub>",
                x=0.5,
                xanchor='center',
                font=dict(size=20)
            ),
            xaxis=dict(
                title="X Coordinate (m)",
                gridcolor='lightgray',
                showgrid=True,
                zeroline=False
            ),
            yaxis=dict(
                title="Y Coordinate (m)",
                gridcolor='lightgray',
                showgrid=True,
                zeroline=False,
                scaleanchor="x",
                scaleratio=1
            ),
            plot_bgcolor='#F8F9FA',
            hovermode='closest',
            showlegend=True,
            legend=dict(
                x=1.02,
                y=1,
                bgcolor='rgba(255,255,255,0.9)',
                bordercolor='gray',
                borderwidth=1
            ),
            width=1400,
            height=1000
        )
        
        # 保存HTML
        output_file = self.run_dir / 'factory_layout_interactive.html'
        fig.write_html(str(output_file))
        print(f"[PlotlyVisualizer] Interactive layout saved: {output_file}")
    
    def _add_paths_to_figure(self, fig, graph):
        """添加路径（支持曲线）"""
        for edge in graph.edges:
            n1 = graph.get_node(edge.from_node)
            n2 = graph.get_node(edge.to_node)
            
            if not (n1 and n2):
                continue
            
            # 生成路径点
            if edge.path_type == "bezier" and edge.control_points:
                # 贝塞尔曲线
                path_x, path_y = self._generate_bezier_curve(
                    (n1.x, n1.y), (n2.x, n2.y), edge.control_points
                )
            elif edge.path_type == "arc" and edge.curvature != 0:
                # 圆弧
                path_x, path_y = self._generate_arc_curve(
                    (n1.x, n1.y), (n2.x, n2.y), edge.curvature
                )
            else:
                # 直线
                path_x, path_y = [n1.x, n2.x], [n1.y, n2.y]
            
            # 绘制路径
            fig.add_trace(go.Scatter(
                x=path_x,
                y=path_y,
                mode='lines',
                line=dict(color='#BDBDBD', width=3),
                hoverinfo='skip',
                showlegend=False,
                name='Path'
            ))
            
            # 箭头（单向边）
            if not edge.bidirectional:
                mid_idx = len(path_x) // 2
                mid_x, mid_y = path_x[mid_idx], path_y[mid_idx]
                next_x, next_y = path_x[min(mid_idx+1, len(path_x)-1)], path_y[min(mid_idx+1, len(path_y)-1)]
                
                fig.add_annotation(
                    x=next_x, y=next_y,
                    ax=mid_x, ay=mid_y,
                    xref='x', yref='y',
                    axref='x', ayref='y',
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowwidth=2,
                    arrowcolor='#BDBDBD'
                )
    
    def _generate_bezier_curve(self, start, end, control_points, num_points=50):
        """生成贝塞尔曲线"""
        # 简化：使用二次贝塞尔曲线
        if len(control_points) == 0:
            return [start[0], end[0]], [start[1], end[1]]
        
        ctrl = control_points[0]
        t = np.linspace(0, 1, num_points)
        x = (1-t)**2 * start[0] + 2*(1-t)*t * ctrl[0] + t**2 * end[0]
        y = (1-t)**2 * start[1] + 2*(1-t)*t * ctrl[1] + t**2 * end[1]
        
        return x.tolist(), y.tolist()
    
    def _generate_arc_curve(self, start, end, curvature, num_points=50):
        """生成圆弧"""
        # 计算弯曲点
        mid_x = (start[0] + end[0]) / 2
        mid_y = (start[1] + end[1]) / 2
        
        # 垂直方向偏移
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = np.sqrt(dx**2 + dy**2)
        
        if length < 0.1:
            return [start[0], end[0]], [start[1], end[1]]
        
        # 法向量
        nx = -dy / length
        ny = dx / length
        
        offset = curvature * length * 0.3
        ctrl_x = mid_x + nx * offset
        ctrl_y = mid_y + ny * offset
        
        return self._generate_bezier_curve(start, end, [(ctrl_x, ctrl_y)], num_points)
    
    def _add_nodes_to_figure(self, fig, graph):
        """添加节点"""
        node_types = defaultdict(list)
        
        for node_id, node in graph.nodes.items():
            if node.node_type == 'machine':
                continue  # 机器单独绘制
            node_types[node.node_type].append(node)
        
        colors = {
            'waypoint': '#E0E0E0',
            'warehouse': '#FFD54F',
            'parking': '#81C784'
        }
        
        symbols = {
            'waypoint': 'circle',
            'warehouse': 'square',
            'parking': 'diamond'
        }
        
        for node_type, nodes in node_types.items():
            xs = [n.x for n in nodes]
            ys = [n.y for n in nodes]
            texts = [f"Node {n.node_id}<br>Type: {n.node_type}" for n in nodes]
            
            fig.add_trace(go.Scatter(
                x=xs,
                y=ys,
                mode='markers',
                marker=dict(
                    size=12,
                    color=colors.get(node_type, '#E0E0E0'),
                    symbol=symbols.get(node_type, 'circle'),
                    line=dict(color='#333', width=1)
                ),
                text=texts,
                hoverinfo='text',
                name=node_type.capitalize(),
                showlegend=True
            ))
    
    def _add_machines_to_figure(self, fig, graph):
        """添加机器"""
        xs, ys, texts, colors = [], [], [], []
        
        for machine in self.env.machines:
            node = graph.get_node(machine.node_id)
            if not node:
                continue
            
            xs.append(node.x)
            ys.append(node.y)
            
            # 确定颜色
            if machine.current_op:
                color = '#FF9800'  # 橙色-忙碌
                status = "BUSY"
            elif len(machine.queue) > 0:
                color = '#FFC107'  # 黄色-等待
                status = "WAITING"
            else:
                color = '#4CAF50'  # 绿色-空闲
                status = "IDLE"
            
            colors.append(color)
            texts.append(
                f"<b>Machine {machine.id}</b><br>"
                f"Status: {status}<br>"
                f"Type: {machine.machine_type}<br>"
                f"Queue: {len(machine.queue)}<br>"
                f"Processed: {machine.processed_ops_count}"
            )
        
        fig.add_trace(go.Scatter(
            x=xs,
            y=ys,
            mode='markers+text',
            marker=dict(
                size=25,
                color=colors,
                symbol='square',
                line=dict(color='#333', width=2)
            ),
            text=[f"M{m.id}" for m in self.env.machines],
            textposition='middle center',
            textfont=dict(color='white', size=10, family='Arial Black'),
            hovertext=texts,
            hoverinfo='text',
            name='Machines',
            showlegend=True
        ))
    
    def _add_agvs_to_figure(self, fig, graph):
        """添加AGV（速度用颜色表示）"""
        xs, ys, texts, colors, sizes = [], [], [], [], []
        
        # 根据速度生成颜色
        speeds = [agv.speed for agv in self.env.agvs]
        min_speed, max_speed = min(speeds), max(speeds)
        
        for agv in self.env.agvs:
            node = graph.get_node(agv.current_node)
            if not node:
                continue
            
            xs.append(node.x)
            ys.append(node.y)
            
            # 速度映射到颜色（蓝色慢 -> 红色快）
            if max_speed > min_speed:
                speed_ratio = (agv.speed - min_speed) / (max_speed - min_speed)
            else:
                speed_ratio = 0.5
            
            color = self._speed_to_color(speed_ratio)
            colors.append(color)
            
            # 根据速度调整大小
            size = 15 + speed_ratio * 10
            sizes.append(size)
            
            # 悬停信息
            texts.append(
                f"<b>AGV {agv.id}</b><br>"
                f"Speed: {agv.speed:.2f} m/s<br>"
                f"Status: {agv.status}<br>"
                f"Current Node: {agv.current_node}<br>"
                f"Total Distance: {agv.total_distance:.1f}m<br>"
                f"Tasks: {len(agv.finished_tasks)}"
            )
        
        fig.add_trace(go.Scatter(
            x=xs,
            y=ys,
            mode='markers+text',
            marker=dict(
                size=sizes,
                color=colors,
                symbol='circle',
                line=dict(color='white', width=2)
            ),
            text=[f"A{agv.id}" for agv in self.env.agvs],
            textposition='middle center',
            textfont=dict(color='white', size=9, family='Arial Black'),
            hovertext=texts,
            hoverinfo='text',
            name='AGVs (color=speed)',
            showlegend=True
        ))
    
    def _speed_to_color(self, ratio):
        """速度比例转颜色（蓝->绿->黄->红）"""
        # 使用HSV颜色空间，从蓝色(240°)到红色(0°)
        hue = (1 - ratio) * 240 / 360  # 0-240度
        rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
        return f'rgb({int(rgb[0]*255)},{int(rgb[1]*255)},{int(rgb[2]*255)})'
    
    def _save_current_snapshot(self):
        """保存当前快照"""
        if not PLOTLY_AVAILABLE:
            return
        
        # 创建多子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Factory Status', 'AGV Trajectories', 
                          'Machine Utilization', 'Congestion Heatmap'),
            specs=[[{'type': 'scatter'}, {'type': 'scatter'}],
                   [{'type': 'bar'}, {'type': 'scatter'}]],
            vertical_spacing=0.12,
            horizontal_spacing=0.1
        )
        
        # 子图1：工厂状态
        self._add_factory_status_subplot(fig, row=1, col=1)
        
        # 子图2：AGV轨迹
        self._add_trajectories_subplot(fig, row=1, col=2)
        
        # 子图3：机器利用率
        self._add_machine_utilization_subplot(fig, row=2, col=1)
        
        # 子图4：拥堵热力图
        self._add_congestion_heatmap_subplot(fig, row=2, col=2)
        
        fig.update_layout(
            title=f"Factory Snapshot - Step {self.step_count}, Time {self.env.env_timeline:.1f}s",
            height=1000,
            showlegend=False
        )
        
        output_file = self.run_dir / f'snapshot_step_{self.step_count:04d}.html'
        fig.write_html(str(output_file))
        print(f"[PlotlyVisualizer] Snapshot saved: step {self.step_count}")
    
    def _add_factory_status_subplot(self, fig, row, col):
        """工厂状态子图"""
        graph = self.env.graph
        
        # 简化版：只绘制节点和AGV
        for node in graph.nodes.values():
            fig.add_trace(go.Scatter(
                x=[node.x], y=[node.y],
                mode='markers',
                marker=dict(size=8, color='lightgray'),
                showlegend=False,
                hoverinfo='skip'
            ), row=row, col=col)
        
        # AGV
        for agv in self.env.agvs:
            node = graph.get_node(agv.current_node)
            if node:
                fig.add_trace(go.Scatter(
                    x=[node.x], y=[node.y],
                    mode='markers',
                    marker=dict(size=15, color='blue'),
                    showlegend=False,
                    hoverinfo='skip'
                ), row=row, col=col)
    
    def _add_trajectories_subplot(self, fig, row, col):
        """轨迹子图"""
        graph = self.env.graph
        colors = px.colors.qualitative.Plotly
        
        for i, (agv_id, trajectory) in enumerate(self.agv_trajectories.items()):
            xs, ys = [], []
            for node_id, _ in trajectory:
                node = graph.get_node(node_id)
                if node:
                    xs.append(node.x)
                    ys.append(node.y)
            
            if xs:
                fig.add_trace(go.Scatter(
                    x=xs, y=ys,
                    mode='lines+markers',
                    line=dict(color=colors[i % len(colors)], width=2),
                    marker=dict(size=4),
                    name=f'AGV {agv_id}',
                    showlegend=False
                ), row=row, col=col)
    
    def _add_machine_utilization_subplot(self, fig, row, col):
        """机器利用率"""
        machine_ids = [m.id for m in self.env.machines]
        utilizations = [
            m.total_work_time / self.env.env_timeline if self.env.env_timeline > 0 else 0
            for m in self.env.machines
        ]
        
        fig.add_trace(go.Bar(
            x=machine_ids,
            y=utilizations,
            marker=dict(color=utilizations, colorscale='RdYlGn', showscale=False),
            showlegend=False
        ), row=row, col=col)
        
        fig.update_xaxes(title_text="Machine ID", row=row, col=col)
        fig.update_yaxes(title_text="Utilization", row=row, col=col)
    
    def _add_congestion_heatmap_subplot(self, fig, row, col):
        """拥堵热力图"""
        graph = self.env.graph
        
        avg_congestion = {nid: np.mean(counts) if counts else 0
                         for nid, counts in self.node_congestion.items()}
        
        xs = [graph.get_node(nid).x for nid in avg_congestion.keys() if graph.get_node(nid)]
        ys = [graph.get_node(nid).y for nid in avg_congestion.keys() if graph.get_node(nid)]
        vals = [avg_congestion[nid] for nid in avg_congestion.keys() if graph.get_node(nid)]
        
        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode='markers',
            marker=dict(
                size=20,
                color=vals,
                colorscale='YlOrRd',
                showscale=True,
                colorbar=dict(title="AGV Count")
            ),
            showlegend=False
        ), row=row, col=col)
    
    def save_final_report(self):
        """保存最终报告"""
        if not PLOTLY_AVAILABLE:
            return
        
        # 最后一次快照
        self._save_current_snapshot()
        
        # 生成动画
        self._generate_trajectory_animation()
        
        # 保存统计
        self._save_statistics()
        
        print(f"\n[PlotlyVisualizer] Final report saved to: {self.run_dir}")
        print(f"  Open 'factory_layout_interactive.html' in browser to view!")
    
    def _generate_trajectory_animation(self):
        """生成轨迹动画"""
        if not PLOTLY_AVAILABLE or not self.agv_positions_history:
            return
        
        # 准备动画数据
        max_steps = max(len(positions) for positions in self.agv_positions_history.values())
        
        frames = []
        for step in range(max_steps):
            frame_data = []
            
            for agv_id, positions in self.agv_positions_history.items():
                if step < len(positions):
                    x, y, t = positions[step]
                    agv = self.env.agvs[agv_id]
                    
                    frame_data.append(go.Scatter(
                        x=[x], y=[y],
                        mode='markers+text',
                        marker=dict(size=20, color='blue'),
                        text=[f'A{agv_id}'],
                        textposition='middle center',
                        name=f'AGV {agv_id}'
                    ))
            
            frames.append(go.Frame(data=frame_data, name=str(step)))
        
        # 创建图
        fig = go.Figure(
            data=frames[0].data if frames else [],
            frames=frames,
            layout=go.Layout(
                title="AGV Trajectory Animation",
                xaxis=dict(title="X (m)", range=[0, 100]),
                yaxis=dict(title="Y (m)", range=[0, 100]),
                updatemenus=[dict(
                    type="buttons",
                    buttons=[
                        dict(label="Play", method="animate", args=[None, {"frame": {"duration": 100}}]),
                        dict(label="Pause", method="animate", args=[[None], {"mode": "immediate"}])
                    ]
                )]
            )
        )
        
        output_file = self.run_dir / 'trajectory_animation.html'
        fig.write_html(str(output_file))
        print(f"[PlotlyVisualizer] Animation saved: {output_file}")
    
    def _save_statistics(self):
        """保存统计"""
        stats = {
            'simulation': {
                'total_steps': self.step_count,
                'final_time': self.env.env_timeline,
                'completed_jobs': sum(1 for j in self.env.jobs if j.is_completed),
                'total_jobs': len(self.env.jobs),
            },
            'agvs': [
                {
                    'id': agv.id,
                    'speed': agv.speed,
                    'total_distance': agv.total_distance,
                    'tasks_completed': len(agv.finished_tasks),
                    'status': agv.status
                }
                for agv in self.env.agvs
            ],
            'machines': [
                {
                    'id': m.id,
                    'utilization': m.total_work_time / self.env.env_timeline if self.env.env_timeline > 0 else 0,
                    'processed_ops': m.processed_ops_count
                }
                for m in self.env.machines
            ]
        }
        
        with open(self.run_dir / 'statistics.json', 'w') as f:
            json.dump(stats, f, indent=2)
    
    def get_metrics(self) -> dict:
        return {
            'step_count': self.step_count,
            'node_visits': dict(self.node_visit_count),
        }
