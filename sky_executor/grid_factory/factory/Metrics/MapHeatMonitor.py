"""
@Project ：SkyEngine
@File    ：BlockageMonitor.py
@IDE     ：PyCharm
@Author  ：AI Assistant
@Date    ：2025/12/23

改进版阻塞分析监视器：
- 核心改进：通过“等待时间”而非“重叠”来识别瓶颈。
- 记录网格的“流量热力图”和“拥堵热力图”。
- 自动递归查找环境接口，增强兼容性。
"""

import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from collections import defaultdict
from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import (
    BaseMetricsMonitor,
)
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import (
    MetricsMonitorFactory,
)


@MetricsMonitorFactory.register_solver("map_heat_monitor")
class BlockageMonitor(BaseMetricsMonitor):
    """
    地图热力图与瓶颈分析器

    监控指标：
    1. Visit Heatmap (流量图): 每个格子被Agent占据的总步数 (识别主要干道)
    2. Wait Heatmap (拥堵图): Agent在某个格子停留等待的总步数 (识别瓶颈)
    3. Congestion Ratio (拥堵率): Wait / Visit，表示通过该点的困难程度
    """

    def __init__(self, env):
        super().__init__(env)
        self.monitor_name = "BlockageMonitor"

        # 1. 初始化网格尺寸
        self.width = 32
        self.height = 32
        self._init_grid_size()

        # 2. 初始化数据容器
        self._reset_data()

    def _init_grid_size(self):
        """递归查找环境配置以获取正确的网格大小"""
        grid_config = self._recursive_getattr(self.env, "grid_config")
        if grid_config:
            self.width = getattr(grid_config, "size", 32)
            self.height = getattr(grid_config, "size", 32)
            # 有些配置可能是 (w, h)
            if hasattr(grid_config, "width") and hasattr(grid_config, "height"):
                self.width = grid_config.width
                self.height = grid_config.height
        else:
            # 尝试从grid本身获取
            grid = self._recursive_getattr(self.env, "grid")
            if grid:
                self.width = len(grid.obstacles[0]) if len(grid.obstacles) > 0 else 32
                self.height = len(grid.obstacles)

    def _reset_data(self):
        """重置统计数据"""
        # [y, x] 矩阵
        self.visit_map = np.zeros((self.height, self.width), dtype=np.int32)
        self.wait_map = np.zeros((self.height, self.width), dtype=np.int32)

        # 追踪每个Agent上一时刻的位置，用于判断是否移动
        self.last_positions = {}  # agent_idx -> (x, y)
        self.step_count = 0

        self.metrics = {"total_visits": 0, "total_waits": 0, "max_congestion_pos": None}

    def reset(self, **kwargs):
        self._reset_data()
        self.step_count = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.step_count += 1

        # 1. 获取当前所有Agent的位置列表 [(x, y), ...]
        current_positions = self._get_agent_positions()

        if not current_positions:
            return obs, reward, terminated, truncated, info

        # 2. 更新热力图
        for agent_idx, pos in enumerate(current_positions):
            if not self._is_valid_pos(pos):
                continue

            x, y = int(pos[0]), int(pos[1])

            # (A) 更新流量图 (Visit)
            self.visit_map[y, x] += 1
            self.metrics["total_visits"] += 1

            # (B) 更新拥堵图 (Wait)
            # 如果这一步的位置 == 上一步的位置，说明Agent在等待/阻塞
            prev_pos = self.last_positions.get(agent_idx)
            if prev_pos == (x, y):
                self.wait_map[y, x] += 1
                self.metrics["total_waits"] += 1

            # 更新历史位置
            self.last_positions[agent_idx] = (x, y)

        # 3. 每一步都保存（可选，视性能要求而定）
        self.save_step_metrics(step_num=self.step_count)

        return obs, reward, terminated, truncated, info

    def visualize_blockage_heatmap(self, output_dir: str):
        """生成并保存热力图分析报告"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 获取地图障碍物用于背景绘制
        obstacles = self._recursive_getattr(self.env, "get_obstacles")
        if callable(obstacles):
            obstacles = obstacles()
        # 如果找不到方法，尝试找属性
        if obstacles is None:
            grid_obj = self._recursive_getattr(self.env, "grid")
            if grid_obj and hasattr(grid_obj, "get_obstacles"):
                obstacles = grid_obj.get_obstacles()

        # 开始绘图
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        fig.suptitle(f"Map Bottleneck Analysis (Steps: {self.step_count})", fontsize=16)

        # --- 子图 1: 流量热力图 (Visit Heatmap) ---
        # 显示哪些路段最忙
        ax1 = axes[0]
        self._plot_single_heatmap(
            ax1, self.visit_map, "Traffic Flow (Visits)", obstacles, cmap="Blues"
        )

        # --- 子图 2: 拥堵热力图 (Wait Heatmap) ---
        # 显示哪些路段造成了最多的等待
        ax2 = axes[1]
        self._plot_single_heatmap(
            ax2,
            self.wait_map,
            "Congestion Hotspots (Wait Time)",
            obstacles,
            cmap="Reds",
        )  # 使用红色强调拥堵

        plt.tight_layout()
        save_path = os.path.join(output_dir, "bottleneck_analysis.png")
        plt.savefig(save_path, dpi=150)
        plt.close()

        print(f"[BlockageMonitor] Heatmap saved to: {save_path}")
        self._print_analysis_report()

    def _plot_single_heatmap(self, ax, data_map, title, obstacles, cmap):
        """绘制单个热力图的通用方法"""
        # 1. 绘制障碍物底图 (黑色)
        if obstacles is not None:
            # 假设障碍物矩阵中 1 为障碍，0 为空地
            # 我们用 Masked Array 只显示障碍物部分
            obs_map = np.array(obstacles)
            # 确保尺寸匹配 (有些环境可能会由padding)
            if obs_map.shape == data_map.shape:
                ax.imshow(
                    obs_map, cmap="Greys", vmin=0, vmax=1, alpha=0.3, origin="upper"
                )

        # 2. 绘制数据热力图
        # 使用 Masked Array 隐藏 0 值，使底图可见
        masked_data = np.ma.masked_where(data_map == 0, data_map)

        im = ax.imshow(masked_data, cmap=cmap, interpolation="nearest", origin="upper")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_title(title)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")

        # 标记 Top 3 热点
        if np.max(data_map) > 0:
            flat_indices = np.argsort(data_map.ravel())[-3:]  # 取前3大
            for idx in flat_indices:
                y, x = np.unravel_index(idx, data_map.shape)
                val = data_map[y, x]
                if val > 0:
                    ax.text(
                        x,
                        y,
                        str(val),
                        color="black",
                        ha="center",
                        va="center",
                        fontsize=8,
                        fontweight="bold",
                    )

    def _print_analysis_report(self):
        """在控制台打印简单的分析报告"""
        total = self.metrics["total_visits"]
        waits = self.metrics["total_waits"]
        efficiency = (1 - waits / total) * 100 if total > 0 else 100

        print(f"\n{'='*40}")
        print(f"📊 Map Bottleneck Report")
        print(f"{'='*40}")
        print(f"Total Traffic Volume: {total} steps")
        print(f"Total Congestion Cost: {waits} steps (waiting)")
        print(f"Flow Efficiency: {efficiency:.2f}%")

        # 找出最拥堵的坐标
        if np.max(self.wait_map) > 0:
            y, x = np.unravel_index(np.argmax(self.wait_map), self.wait_map.shape)
            print(
                f"🔥 Critical Bottleneck at: ({x}, {y}) - Wait Steps: {self.wait_map[y, x]}"
            )

            # 判断拥堵类型
            visits = self.visit_map[y, x]
            ratio = self.wait_map[y, x] / visits if visits > 0 else 0
            if ratio > 0.8:
                print(f"   Diagnosis: Deadlock prone area (Ratio: {ratio:.2f})")
            else:
                print(f"   Diagnosis: High traffic intersection (Ratio: {ratio:.2f})")
        print(f"{'='*40}\n")

    # --- 工具方法 ---

    def _recursive_getattr(self, obj, attr_name):
        """递归查找属性 (处理 Wrapper 嵌套)"""
        if hasattr(obj, attr_name):
            return getattr(obj, attr_name)
        if hasattr(obj, "env"):
            return self._recursive_getattr(obj.env, attr_name)
        return None

    def _get_agent_positions(self):
        """健壮的获取 Agent 位置方法"""
        # 尝试方法 1: get_agent_positions()
        func = self._recursive_getattr(self.env, "get_agent_positions")
        if func and callable(func):
            return func()

        # 尝试方法 2: get_agents_xy (Pogema specific)
        func = self._recursive_getattr(self.env, "get_agents_xy")
        if func and callable(func):
            return func()

        # 尝试方法 3: 从 pogema_env.grid 获取
        pogema_env = self._recursive_getattr(self.env, "pogema_env")
        if pogema_env and hasattr(pogema_env, "grid"):
            if hasattr(pogema_env.grid, "positions_xy"):
                return pogema_env.grid.positions_xy

        return []

    def _is_valid_pos(self, pos):
        if not pos or len(pos) < 2:
            return False
        x, y = int(pos[0]), int(pos[1])
        return 0 <= x < self.width and 0 <= y < self.height
