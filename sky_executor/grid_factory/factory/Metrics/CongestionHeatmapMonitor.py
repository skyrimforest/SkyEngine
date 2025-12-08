"""
@Project ：SkyEngine 
@File    ：CongestionHeatmapMonitor.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/06

拥堵热力图监视器：
- 记录网格上每个位置在整个运行过程中的 AGV 拥堵情况
- 包括：AGV 停留次数、冲突次数、等待任务的次数等
- 运行结束后生成热力图可视化
"""

import numpy as np
import json
import os
from pathlib import Path
from collections import defaultdict
from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory
import config

try:
    import matplotlib.pyplot as plt
    import seaborn as sns

    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


@MetricsMonitorFactory.register_solver("congestion_heatmap_monitor")
class CongestionHeatmapMonitor(BaseMetricsMonitor):
    """
    记录 AGV 在网格上的拥堵分布情况：
    - idle_count: 每个位置 AGV 停留（空闲）的次数
    - wait_count: 每个位置 AGV 等待任务分配的次数
    - conflict_count: 每个位置发生 AGV 冲突的次数
    - transition_count: 每条边经过的次数（用于检测高流量区域）
    """

    def __init__(self, env):
        super().__init__(env)

        # 获取网格大小（处理包装环境）
        grid_config = None
        temp_env = env
        
        # 递归查找原始环境的 grid_config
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
            # 默认大小
            self.width = 32
            self.height = 32

        # 初始化热力图数据结构
        self.heatmap_idle = np.zeros((self.height, self.width), dtype=int)
        self.heatmap_wait = np.zeros((self.height, self.width), dtype=int)
        self.heatmap_conflict = np.zeros((self.height, self.width), dtype=int)
        self.heatmap_transition = np.zeros((self.height, self.width), dtype=int)

        # 记录每个 AGV 的前一个位置，用于检测移动
        self.agv_prev_positions = {}

        # 统计信息
        self.metrics = {
            "total_idle_time": 0,
            "total_wait_time": 0,
            "total_conflicts": 0,
            "max_congestion": 0.0,
            "mean_congestion": 0.0,
            "num_agvs": 0,
        }

        self._step_count = 0

    def reset(self, **kwargs):
        """重置环境和热力图"""
        obs = self.env.reset(**kwargs)
        self._step_count = 0

        # 清空热力图
        self.heatmap_idle = np.zeros((self.height, self.width), dtype=int)
        self.heatmap_wait = np.zeros((self.height, self.width), dtype=int)
        self.heatmap_conflict = np.zeros((self.height, self.width), dtype=int)
        self.heatmap_transition = np.zeros((self.height, self.width), dtype=int)

        self.agv_prev_positions = {}
        self.metrics = {
            "total_idle_time": 0,
            "total_wait_time": 0,
            "total_conflicts": 0,
            "max_congestion": 0.0,
            "mean_congestion": 0.0,
            "num_agvs": 0,
        }

        return obs

    def step(self, action):
        """
        执行一步，记录拥堵信息
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1

        # 获取环境中的 pogema_env（处理包装的环境）
        pogema_env = None
        temp_env = self.env
        
        while hasattr(temp_env, 'env'):
            if hasattr(temp_env, 'pogema_env'):
                pogema_env = temp_env.pogema_env
                break
            temp_env = temp_env.env
        
        if pogema_env is None and hasattr(self.env, 'pogema_env'):
            pogema_env = self.env.pogema_env
            
        if not pogema_env:
            return obs, reward, terminated, truncated, info

        # 获取 grid 和 agv 相关信息
        grid = getattr(pogema_env, 'grid', None)
        if not grid:
            return obs, reward, terminated, truncated, info

        # 获取当前 AGV 位置和状态
        agv_positions = grid.positions_xy
        agv_tasks = getattr(pogema_env, 'agv_current_task', [None] * len(agv_positions))

        # 获取已完成任务的 AGV
        agv_finished_tasks = getattr(pogema_env, 'agv_finished_tasks', [[]] * len(agv_positions))

        num_agvs = len(agv_positions)
        self.metrics["num_agvs"] = num_agvs

        # 记录转移（用于检测路线热点）
        for idx, curr_pos in enumerate(agv_positions):
            prev_pos = self.agv_prev_positions.get(idx, curr_pos)
            if curr_pos != prev_pos and self._is_valid_pos(prev_pos):
                # 记录从前一个位置到当前位置的过渡
                self.heatmap_transition[prev_pos[1]][prev_pos[0]] += 1
            self.agv_prev_positions[idx] = curr_pos        # 记录拥堵情况
        for idx, pos in enumerate(agv_positions):
            if not self._is_valid_pos(pos):
                continue

            # 检查该 AGV 是否有任务
            has_task = idx < len(agv_tasks) and agv_tasks[idx] is not None

            # 判断 AGV 状态并更新热力图
            if not has_task:
                # 没有任务 → 空闲
                self.heatmap_idle[pos[1]][pos[0]] += 1
                self.metrics["total_idle_time"] += 1

        # 检测冲突（多个 AGV 在同一位置）
        position_counts = defaultdict(int)
        for pos in agv_positions:
            if self._is_valid_pos(pos):
                position_counts[pos] += 1

        for pos, count in position_counts.items():
            if count > 1:
                # 多个 AGV 在同一位置 → 冲突
                conflict_val = count - 1
                self.heatmap_conflict[pos[1]][pos[0]] += conflict_val
                self.metrics["total_conflicts"] += conflict_val

        # 计算统计信息
        total_congestion = (
                self.heatmap_idle.sum() +
                self.heatmap_wait.sum() +
                self.heatmap_conflict.sum()
        )
        if total_congestion > 0:
            self.metrics["max_congestion"] = float(np.max(
                self.heatmap_idle + self.heatmap_wait + self.heatmap_conflict
            ))
            self.metrics["mean_congestion"] = float(
                total_congestion / (self.height * self.width)
            )

        return obs, reward, terminated, truncated, info

    def _is_valid_pos(self, pos):
        """检查位置是否有效"""
        return (isinstance(pos, (tuple, list)) and
                len(pos) >= 2 and
                0 <= pos[0] < self.width and
                0 <= pos[1] < self.height)

    def generate_heatmap(self, base_dir: str = config.METRICS_DIR, width=4):
        """
        生成并保存热力图可视化
        """
        if not MATPLOTLIB_AVAILABLE:
            print("⚠ Matplotlib not available, skipping heatmap generation")
            return

        os.makedirs(base_dir, exist_ok=True)
        run_folders = [int(x) for x in os.listdir(base_dir) if x.isdigit()]
        run_id = max(run_folders) if run_folders else 0
        metrics_name = f"{self.monitor_name}_metrics"
        output_dir = os.path.join(os.path.join(base_dir, f"{run_id:0{width}d}"), metrics_name)
        os.makedirs(output_dir, exist_ok=True)

        # 合并所有拥堵指标
        combined_heatmap = (
                self.heatmap_idle.astype(float) +
                self.heatmap_wait.astype(float) * 2 +  # 加权：等待更严重
                self.heatmap_conflict.astype(float) * 3  # 加权：冲突最严重
        )

        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # 1. 总体拥堵热力图
        sns.heatmap(
            combined_heatmap,
            cmap='YlOrRd',
            ax=axes[0, 0],
            cbar_kws={'label': 'Congestion Level'}
        )
        axes[0, 0].set_title('Overall Congestion Heatmap', fontweight='bold', fontsize=12)
        axes[0, 0].set_xlabel('X')
        axes[0, 0].set_ylabel('Y')

        # 2. 空闲热力图
        sns.heatmap(
            self.heatmap_idle,
            cmap='Blues',
            ax=axes[0, 1],
            cbar_kws={'label': 'Idle Count'}
        )
        axes[0, 1].set_title('AGV Idle Locations', fontweight='bold', fontsize=12)
        axes[0, 1].set_xlabel('X')
        axes[0, 1].set_ylabel('Y')

        # 3. 等待热力图
        sns.heatmap(
            self.heatmap_wait,
            cmap='Greens',
            ax=axes[1, 0],
            cbar_kws={'label': 'Wait Count'}
        )
        axes[1, 0].set_title('AGV Waiting Locations', fontweight='bold', fontsize=12)
        axes[1, 0].set_xlabel('X')
        axes[1, 0].set_ylabel('Y')

        # 4. 冲突热力图
        sns.heatmap(
            self.heatmap_conflict,
            cmap='Reds',
            ax=axes[1, 1],
            cbar_kws={'label': 'Conflict Count'}
        )
        axes[1, 1].set_title('AGV Conflict Locations', fontweight='bold', fontsize=12)
        axes[1, 1].set_xlabel('X')
        axes[1, 1].set_ylabel('Y')

        plt.tight_layout()

        # 保存图表
        heatmap_path = Path(output_dir) / 'congestion_heatmap.png'
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        print(f"✓ Heatmap saved to: {heatmap_path}")
        plt.close()

        # 保存数据为 JSON
        data_to_save = {
            "metrics": self.metrics,
            "heatmap_data": {
                "idle": self.heatmap_idle.tolist(),
                "wait": self.heatmap_wait.tolist(),
                "conflict": self.heatmap_conflict.tolist(),
                "transition": self.heatmap_transition.tolist(),
            }
        }

        json_path = Path(output_dir) / 'congestion_data.json'
        with open(json_path, 'w') as f:
            json.dump(data_to_save, f, indent=2)
        print(f"✓ Congestion data saved to: {json_path}")

    def get_congestion_stats(self) -> dict:
        """获取拥堵统计信息"""
        return self.metrics.copy()
