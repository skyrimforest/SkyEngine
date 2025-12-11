"""
@Project ：SkyEngine
@File    ：PacketMetricsMonitor.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/10

Packet Factory Metrics Monitor
对齐grid_factory的Metrics格式，用于PacketFactory环境
"""

from typing import Dict, List, Optional
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory


@MetricsMonitorFactory.register("packet_time")
class PacketTimeMonitor(BaseMetricsMonitor):
    """
    PacketFactory时间指标监控
    
    记录：
    - Job完成时间
    - Operation处理时间
    - AGV运输时间
    - Makespan
    """
    
    def __init__(self, env):
        super().__init__(env)
        self.job_completion_times: Dict[int, float] = {}
        self.operation_times: List[Dict] = []
        self.agv_transport_times: List[Dict] = []
        self.makespan: float = 0.0
    
    def step(self, actions):
        """每步更新"""
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        
        # 记录完成的Job
        for job in self.env.jobs:
            if job.is_completed and job.job_id not in self.job_completion_times:
                self.job_completion_times[job.job_id] = job.completion_time
        
        # 记录完成的Operation
        for (job_id, op_id), op in self.env.hash_operations.items():
            if op.status == "FINISHED" and op.finish_process_at > 0:
                # 检查是否已记录
                if not any(record['job_id'] == job_id and record['op_id'] == op_id 
                          for record in self.operation_times):
                    self.operation_times.append({
                        'job_id': job_id,
                        'op_id': op_id,
                        'machine_id': op.assigned_machine,
                        'start_time': op.start_process_at,
                        'finish_time': op.finish_process_at,
                        'proc_time': op.proc_time,
                        'wait_time': op.wait_for_machine_time,
                    })
        
        # 记录AGV运输
        for task in self.env.completed_transfers:
            if not any(record['task_id'] == task.task_id for record in self.agv_transport_times):
                self.agv_transport_times.append({
                    'task_id': task.task_id,
                    'agv_id': task.assigned_agv,
                    'job_id': task.job_id,
                    'op_id': task.op_id,
                    'create_time': task.create_time,
                    'assign_time': task.assign_time,
                    'delivery_time': task.delivery_time,
                    'transport_time': task.delivery_time - task.assign_time if task.delivery_time > 0 and task.assign_time > 0 else 0,
                })
        
        # 更新Makespan
        self.makespan = self.env.env_timeline
        
        return obs, rewards, terminated, truncated, info
    
    def get_metrics(self) -> Dict:
        """获取指标"""
        return {
            'makespan': self.makespan,
            'avg_job_completion_time': np.mean(list(self.job_completion_times.values())) if self.job_completion_times else 0,
            'num_completed_jobs': len(self.job_completion_times),
            'num_completed_ops': len(self.operation_times),
            'num_completed_transports': len(self.agv_transport_times),
            'avg_op_proc_time': np.mean([op['proc_time'] for op in self.operation_times]) if self.operation_times else 0,
            'avg_op_wait_time': np.mean([op['wait_time'] for op in self.operation_times]) if self.operation_times else 0,
            'avg_transport_time': np.mean([t['transport_time'] for t in self.agv_transport_times]) if self.agv_transport_times else 0,
        }
    
    def save(self, save_dir: str):
        """保存指标到文件"""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        metrics = {
            'makespan': self.makespan,
            'job_completion_times': self.job_completion_times,
            'operation_times': self.operation_times,
            'agv_transport_times': self.agv_transport_times,
            'summary': self.get_metrics(),
        }
        
        with open(save_path / 'packet_time_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)


@MetricsMonitorFactory.register("packet_agv")
class PacketAGVMonitor(BaseMetricsMonitor):
    """
    AGV性能监控
    
    记录：
    - 每个AGV的运行距离
    - 空载/满载距离
    - 任务完成数量
    - 空闲时间
    """
    
    def __init__(self, env):
        super().__init__(env)
        self.agv_stats: Dict[int, Dict] = {}
    
    def reset(self, seed=None, options=None):
        """重置"""
        obs, info = self.env.reset(seed=seed, options=options)
        
        # 初始化AGV统计
        self.agv_stats = {
            agv.id: {
                'total_distance': 0.0,
                'loaded_distance': 0.0,
                'empty_distance': 0.0,
                'idle_time': 0.0,
                'completed_tasks': 0,
                'trajectory': [(agv.current_node, 0.0)],  # (node, time)
            }
            for agv in self.env.agvs
        }
        
        return obs, info
    
    def step(self, actions):
        """每步更新AGV统计"""
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        
        for agv in self.env.agvs:
            if agv.id not in self.agv_stats:
                self.agv_stats[agv.id] = {
                    'total_distance': 0.0,
                    'loaded_distance': 0.0,
                    'empty_distance': 0.0,
                    'idle_time': 0.0,
                    'completed_tasks': 0,
                    'trajectory': [],
                }
            
            stats = self.agv_stats[agv.id]
            
            # 更新距离
            stats['total_distance'] = agv.total_distance
            stats['loaded_distance'] = agv.loaded_distance
            stats['empty_distance'] = agv.empty_distance
            stats['idle_time'] = agv.idle_time
            stats['completed_tasks'] = len(agv.finished_tasks)
            
            # 记录轨迹
            stats['trajectory'].append((agv.current_node, self.env.env_timeline))
        
        return obs, rewards, terminated, truncated, info
    
    def get_metrics(self) -> Dict:
        """获取AGV指标"""
        return {
            'agv_stats': self.agv_stats,
            'total_distance': sum(stats['total_distance'] for stats in self.agv_stats.values()),
            'avg_distance_per_agv': np.mean([stats['total_distance'] for stats in self.agv_stats.values()]) if self.agv_stats else 0,
            'total_completed_tasks': sum(stats['completed_tasks'] for stats in self.agv_stats.values()),
        }
    
    def save(self, save_dir: str):
        """保存AGV指标"""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        with open(save_path / 'packet_agv_metrics.json', 'w') as f:
            json.dump(self.get_metrics(), f, indent=2)
    
    def plot_trajectory(self, save_dir: str):
        """绘制AGV轨迹图"""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # 绘制图结构
        for node_id, node in self.env.graph.nodes.items():
            color = 'red' if node.node_type == 'machine' else 'lightblue'
            ax.scatter(node.x, node.y, c=color, s=100, zorder=2)
            ax.text(node.x, node.y, str(node_id), ha='center', va='center', fontsize=8)
        
        # 绘制边
        for edge in self.env.graph.edges:
            n1 = self.env.graph.nodes[edge.from_node]
            n2 = self.env.graph.nodes[edge.to_node]
            ax.plot([n1.x, n2.x], [n1.y, n2.y], 'gray', alpha=0.3, zorder=1)
        
        # 绘制AGV轨迹
        colors = ['blue', 'green', 'purple', 'orange', 'brown']
        for agv_id, stats in self.agv_stats.items():
            trajectory = stats['trajectory']
            if len(trajectory) > 1:
                xs = [self.env.graph.nodes[node_id].x for node_id, _ in trajectory]
                ys = [self.env.graph.nodes[node_id].y for node_id, _ in trajectory]
                color = colors[agv_id % len(colors)]
                ax.plot(xs, ys, color=color, alpha=0.6, linewidth=2, label=f'AGV {agv_id}')
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title('AGV Trajectories')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.savefig(save_path / 'agv_trajectories.png', dpi=300, bbox_inches='tight')
        plt.close()


@MetricsMonitorFactory.register("packet_machine")
class PacketMachineMonitor(BaseMetricsMonitor):
    """
    Machine性能监控
    
    记录：
    - 机器利用率
    - 处理的工序数量
    - 等待队列长度
    """
    
    def __init__(self, env):
        super().__init__(env)
        self.machine_utilization: Dict[int, List[float]] = {}
        self.machine_queue_length: Dict[int, List[int]] = {}
    
    def reset(self, seed=None, options=None):
        """重置"""
        obs, info = self.env.reset(seed=seed, options=options)
        
        self.machine_utilization = {m.id: [] for m in self.env.machines}
        self.machine_queue_length = {m.id: [] for m in self.env.machines}
        
        return obs, info
    
    def step(self, actions):
        """记录机器状态"""
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        
        for machine in self.env.machines:
            # 利用率
            if self.env.env_timeline > 0:
                util = machine.total_work_time / self.env.env_timeline
                self.machine_utilization[machine.id].append(util)
            
            # 队列长度
            self.machine_queue_length[machine.id].append(len(machine.queue))
        
        return obs, rewards, terminated, truncated, info
    
    def get_metrics(self) -> Dict:
        """获取机器指标"""
        return {
            'avg_utilization': {
                mid: np.mean(utils) if utils else 0 
                for mid, utils in self.machine_utilization.items()
            },
            'avg_queue_length': {
                mid: np.mean(queues) if queues else 0
                for mid, queues in self.machine_queue_length.items()
            },
            'total_processed_ops': sum(m.processed_ops_count for m in self.env.machines),
        }
    
    def save(self, save_dir: str):
        """保存机器指标"""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        with open(save_path / 'packet_machine_metrics.json', 'w') as f:
            json.dump(self.get_metrics(), f, indent=2)
    
    def plot_utilization(self, save_dir: str):
        """绘制机器利用率图"""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for mid, utils in self.machine_utilization.items():
            if utils:
                ax.plot(utils, label=f'Machine {mid}', alpha=0.7)
        
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Utilization')
        ax.set_title('Machine Utilization Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.savefig(save_path / 'machine_utilization.png', dpi=300, bbox_inches='tight')
        plt.close()
