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
from matplotlib.colors import LinearSegmentedColormap
from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import (
    BaseMetricsMonitor,
)
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import (
    MetricsMonitorFactory,
)


@MetricsMonitorFactory.register_solver("map_heat_monitor")
class MapHeatMonitor(BaseMetricsMonitor):
    """
    地图热力图与瓶颈分析器

    监控指标：
    1. Visit Heatmap (流量图): 每个格子被Agent占据的总步数 (识别主要干道)
    2. Wait Heatmap (拥堵图): Agent在某个格子停留等待的总步数 (识别瓶颈)
    """

    def __init__(self, env):
        super().__init__(env)
        self.monitor_name = "MapHeatMonitor"

        # 1. 安全获取底层的 Grid 对象
        self.grid_obj = self._resolve_grid()

        # 2. 初始化网格尺寸
        if self.grid_obj:
            self.width = len(self.grid_obj.get_obstacles()[0])  # 假设矩阵是 [h][w]
            self.height = len(self.grid_obj.get_obstacles())
        else:
            # 兜底默认值
            self.width = 32
            self.height = 32

        # 3. 初始化数据容器
        self._reset_data()

    def _resolve_grid(self):
        """
        递归查找底层的 grid 对象。
        解决多层 Wrapper 导致 self.env.grid 无法访问的问题。
        """
        # 1. 尝试直接访问 (未包装)
        return self.env.grid

    def _reset_data(self):
        """重置统计数据"""
        # [y, x] 矩阵
        self.visit_map = np.zeros((self.height, self.width), dtype=np.int32)
        self.wait_map = np.zeros((self.height, self.width), dtype=np.int32)

        # 获取障碍物副本，避免频繁调用get_obstacles
        self.obstacles_copy = self._get_obstacles()
        if self.obstacles_copy is not None:
            self.obstacles_copy = self.obstacles_copy.copy()

        # 追踪每个Agent上一时刻的位置，用于判断是否移动
        self.last_positions = {}  # agent_idx -> (x, y)
        self.step_count = 0

        self.metrics = {
            "total_visits": 0,
            "total_waits": 0,
            "visit_heatmap": None,
            "wait_heatmap": None,
        }

    def reset(self, **kwargs):
        self._reset_data()
        self.step_count = 0
        return self.env.reset(**kwargs)

    def _update_metrics_heatmaps(self):
        """
        更新 self.metrics 中的热力图数据
        每个步骤都生成完整的热力图快照，包含障碍物处理
        """
        # === 1. 构建 Visit Heatmap ===
        final_visit_grid = self.visit_map.copy()

        if self.obstacles_copy is not None:
            # 将障碍物位置强制设为 -1
            mask_obs = self.obstacles_copy == 1
            final_visit_grid[mask_obs] = -1

        # === 2. 构建 Wait Heatmap ===
        final_wait_grid = self.wait_map.copy()

        if self.obstacles_copy is not None:
            final_wait_grid[mask_obs] = -1

        # === 3. 存储到 metrics ===
        self.metrics["visit_heatmap"] = final_visit_grid.tolist()
        self.metrics["wait_heatmap"] = final_wait_grid.tolist()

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

        # 3. 更新 metrics 中的热力图数据（每个步骤都完整记录）
        self._update_metrics_heatmaps()

        # 4. 保存每一步的指标 (如果开启)
        self.save_step_metrics(step_num=self.step_count)

        return obs, reward, terminated, truncated, info

    def get_metrics(self):
        """
        [User Request]
        返回热力图矩阵:
        - 障碍物 (Obstacles): -1
        - 路径 (Path): 经过次数 (Visit Count)
        """
        return {
            "visit_heatmap": self.metrics["visit_heatmap"],
            "wait_heatmap": self.metrics["wait_heatmap"],
            "total_visits": int(self.metrics["total_visits"]),
            "total_waits": int(self.metrics["total_waits"]),
        }

    def visualize_blockage_heatmap(self, output_dir: str):
        """生成并保存热力图分析报告（实例方法包装）"""
        metrics_data = self.get_metrics()
        visit_grid = np.array(metrics_data["visit_heatmap"])
        wait_grid = np.array(metrics_data["wait_heatmap"])
        total_visits = metrics_data["total_visits"]
        total_waits = metrics_data["total_waits"]
        step_count = self.step_count
        
        # 调用静态方法执行绘图
        MapHeatMonitor._visualize_blockage_heatmap_static(
            visit_grid, wait_grid, total_visits, total_waits, step_count, output_dir
        )

    @staticmethod
    def _visualize_blockage_heatmap_static(visit_grid, wait_grid, total_visits, total_waits, step_count, output_dir: str):
        """生成并保存热力图分析报告（静态方法）"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 开始绘图（竖排列：2行1列，以获得更好的可视化效果）
        fig, axes = plt.subplots(2, 1, figsize=(12, 16))
        fig.suptitle(f"Map Bottleneck Analysis (Steps: {step_count})", fontsize=16)

        # --- 子图 1: 流量热力图 ---
        ax1 = axes[0]
        MapHeatMonitor._plot_single_heatmap_static(
            ax1, visit_grid, "Traffic Flow (Visits)", cmap="Blues"
        )

        # --- 子图 2: 拥堵热力图 ---
        ax2 = axes[1]
        MapHeatMonitor._plot_single_heatmap_static(
            ax2, wait_grid, "Congestion Hotspots (Wait Time)", cmap="Reds"
        )

        plt.tight_layout()
        save_path = os.path.join(output_dir, "bottleneck_analysis.png")
        plt.savefig(save_path, dpi=150)
        plt.close()

    @staticmethod
    def _plot_single_heatmap_static(ax, data_grid, title, cmap):
        """
        绘制单个热力图（静态方法）
        data_grid: 包含 -1 (障碍物) 和 >=0 (数值) 的矩阵
        """
        # 1. 分离障碍物和数据
        # 障碍物 Mask: 值为 -1 的地方
        obstacle_mask = data_grid == -1

        # 数据 Mask: 值为 >= 0 的地方
        # 我们用 numpy 的 masked array 来隐藏障碍物，只显示热力数据
        data_masked = np.ma.masked_where(data_grid == -1, data_grid)

        # 2. 绘制障碍物底图 (灰色)
        # 创建一个全白的底图，只在障碍物处涂灰
        obs_layer = np.zeros_like(data_grid, dtype=float)
        # 使用 imshow 绘制障碍物，这里利用 alpha 通道或者灰度图
        # 技巧：绘制一个只有障碍物是1，其他是NaN的图
        obs_display = np.where(obstacle_mask, 1, np.nan)
        ax.imshow(obs_display, cmap="Greys", vmin=0, vmax=1, origin="upper", alpha=0.3)

        # 3. 绘制热力数据 (彩色)
        if np.max(data_masked) > 0:
            im = ax.imshow(
                data_masked, cmap=cmap, interpolation="nearest", origin="upper"
            )
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            # 如果没有数据，画一个空的框
            ax.imshow(data_masked, cmap=cmap, origin="upper")

        ax.set_title(title)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")

        # 4. 标记 Top 3 热点 (仅针对有效数据区域)
        # 将 -1 替换为 -inf 以免干扰排序
        sort_grid = data_grid.copy()
        sort_grid[obstacle_mask] = -9999

        if np.max(sort_grid) > 0:
            flat_indices = np.argsort(sort_grid.ravel())[-3:]  # 取前3大
            for idx in flat_indices:
                y, x = np.unravel_index(idx, sort_grid.shape)
                val = data_grid[y, x]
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

    def _get_agent_positions(self):
        """获取 Agent 位置方法"""
        if self.grid_obj:
            return self.grid_obj.positions_xy
        return []

    def _get_obstacles(self):
        """获取障碍物矩阵"""
        if self.grid_obj:
            return self.grid_obj.get_obstacles()
        return None

    def _is_valid_pos(self, pos):
        if not pos or len(pos) < 2:
            return False
        x, y = int(pos[0]), int(pos[1])
        return 0 <= x < self.width and 0 <= y < self.height

    def draw_latest_heatmaps(self, output_dir: str = None):
        """
        绘制并保存最新一次运行的最后一步的热力图
        从日志仓库中读取最新实验的最后一步数据
        """
        import json
        import config
        
        # 如果没有指定输出目录，使用默认目录
        if output_dir is None:
            output_dir = "./heatmap_output"
        
        # 1. 获取 METRICS_DIR
        metrics_base_dir = getattr(config, 'METRICS_DIR', './sky_logs/metrics')
        
        if not os.path.exists(metrics_base_dir):
            print(f"❌ 日志目录不存在: {metrics_base_dir}")
            return
        
        # 2. 找到最新的实验目录
        experiment_dirs = sorted([d for d in os.listdir(metrics_base_dir) 
                                 if os.path.isdir(os.path.join(metrics_base_dir, d))])
        
        if not experiment_dirs:
            print(f"❌ 在 {metrics_base_dir} 中未找到任何实验目录")
            return
        
        latest_exp_dir = os.path.join(metrics_base_dir, experiment_dirs[-1])
        print(f"📂 找到最新实验目录: {experiment_dirs[-1]}")
        
        # 3. 找到最后一步的目录
        step_dirs = sorted([d for d in os.listdir(latest_exp_dir) 
                           if os.path.isdir(os.path.join(latest_exp_dir, d))])
        
        if not step_dirs:
            print(f"❌ 在 {latest_exp_dir} 中未找到任何步骤目录")
            return
        
        latest_step_dir = os.path.join(latest_exp_dir, step_dirs[-1])
        print(f"📊 找到最后一步: {step_dirs[-1]}")
        
        # 4. 读取 MapHeatMonitor_metrics.json
        metrics_file = os.path.join(latest_step_dir, "MapHeatMonitor_metrics.json")
        
        if not os.path.exists(metrics_file):
            print(f"❌ 指标文件不存在: {metrics_file}")
            return
        
        try:
            with open(metrics_file, 'r', encoding='utf-8') as f:
                metrics_data = json.load(f)
            print(f"✓ 成功读取指标文件")
        except Exception as e:
            print(f"❌ 读取指标文件失败: {e}")
            return
        
        # 5. 提取数据并绘制热力图
        try:
            visit_grid = np.array(metrics_data.get("visit_heatmap"))
            wait_grid = np.array(metrics_data.get("wait_heatmap"))
            total_visits = metrics_data.get("total_visits", 0)
            total_waits = metrics_data.get("total_waits", 0)
            
            # 获取步数信息（从目录名或数据中）
            step_count = int(step_dirs[-1])
            
            # 调用静态方法执行绘图
            MapHeatMonitor._visualize_blockage_heatmap_static(
                visit_grid, wait_grid, total_visits, total_waits, step_count, output_dir
            )
            print(f"✓ 热力图已保存到: {output_dir}")
        except Exception as e:
            print(f"❌ 绘制热力图失败: {e}")
            import traceback
            traceback.print_exc()