"""
@Project ：SkyEngine 
@File    ：AGVMetricsMonitor.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/08

AGV 运输指标监视器：
- 记录 AGV 运行过程中的关键性能指标
- 包括：运输时间、空驶时间、等待时间、运输距离等
"""

from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory


@MetricsMonitorFactory.register_solver("agv_metrics_monitor")
class AGVMetricsMonitor(BaseMetricsMonitor):
    """
    记录 AGV 的运输性能指标：
    - loaded_time: AGV 承载货物的移动时间（步数）
    - empty_time: AGV 空驶的移动时间（步数）
    - idle_time: AGV 等待/空闲的时间（步数）
    - total_distance: AGV 运行的总曼哈顿距离（格子数）
    - congestion_events: AGV 拥堵事件数量
    - avg_waiting_time: 平均任务等待分配的时间
    """

    def __init__(self, env):
        super().__init__(env)
        self.monitor_name = "AGVMetricsMonitor"  # 确保 monitor_name 正确设置

        # 初始化指标
        self.metrics = {
            "total_loaded_time": 0,      # 承载货物的时间（总和）
            "total_empty_time": 0,       # 空驶的时间（总和）
            "total_idle_time": 0,        # 等待/空闲的时间（总和）
            "total_agv_travel_time": 0,  # 实际运输时间总和 (loaded + empty)
            "avg_agv_travel_time": 0.0,  # 平均每个AGV的运输时间（总和 / num_agvs）
            "total_distance": 0,         # 总曼哈顿距离
            "num_agvs": 0,               # AGV 数量
            "congestion_events": 0,      # 拥堵事件数
            "avg_waiting_time": 0.0,     # 平均等待时间
            "max_waiting_time": 0.0,     # 最大等待时间
        }

        self._step_count = 0

    def reset(self, **kwargs):
        """重置环境和指标"""
        obs = self.env.reset(**kwargs)
        self._step_count = 0

        self.metrics = {
            "total_loaded_time": 0,
            "total_empty_time": 0,
            "total_idle_time": 0,
            "total_agv_travel_time": 0,
            "avg_agv_travel_time": 0.0,
            "total_distance": 0,
            "num_agvs": 0,
            "congestion_events": 0,
            "avg_waiting_time": 0.0,
            "max_waiting_time": 0.0,
        }
        return obs

    def step(self, action):
        """执行一步并更新 AGV 指标"""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1

        # 获取 Pogema 环境
        pogema_env = None
        if hasattr(self.env, 'pogema_env'):
            pogema_env = self.env.pogema_env
        elif hasattr(self.env, 'env') and hasattr(self.env.env, 'pogema_env'):
            pogema_env = self.env.env.pogema_env

        if pogema_env is None:
            return obs, reward, terminated, truncated, info

        # 收集 AGV 统计信息
        agv_stats = getattr(pogema_env, 'agv_stats', {})
        
        # 更新 AGV 指标
        if agv_stats:
            self.metrics["num_agvs"] = len(agv_stats)
            self.metrics["total_loaded_time"] = sum(v.get('loaded', 0) for v in agv_stats.values())
            self.metrics["total_empty_time"] = sum(v.get('empty', 0) for v in agv_stats.values())
            self.metrics["total_idle_time"] = sum(v.get('idle', 0) for v in agv_stats.values())
            self.metrics["total_distance"] = sum(v.get('dist', 0) for v in agv_stats.values())
            
            # 实际运输时间（总和）= 承载时间 + 空驶时间
            total_travel = self.metrics["total_loaded_time"] + self.metrics["total_empty_time"]
            self.metrics["total_agv_travel_time"] = total_travel
            
            # 平均每个AGV的运输时间 = 总和 / AGV数量
            if self.metrics["num_agvs"] > 0:
                self.metrics["avg_agv_travel_time"] = total_travel / self.metrics["num_agvs"]
            else:
                self.metrics["avg_agv_travel_time"] = 0.0

        # 收集转移等待信息
        finished_transfers = []
        for lst in getattr(pogema_env, 'agv_finished_tasks', []):
            finished_transfers.extend(lst)

        waiting_times = [
            t.assign_time - t.create_time
            for t in finished_transfers
            if (t.assign_time is not None and t.create_time is not None and
                t.assign_time >= 0 and t.create_time >= 0)
        ]

        if waiting_times:
            self.metrics["congestion_events"] = sum(1 for w in waiting_times if w > 0)
            self.metrics["avg_waiting_time"] = sum(waiting_times) / len(waiting_times)
            self.metrics["max_waiting_time"] = max(waiting_times)
        else:
            self.metrics["congestion_events"] = 0
            self.metrics["avg_waiting_time"] = 0.0
            self.metrics["max_waiting_time"] = 0.0

        # 💾 按步保存指标到文件夹 0000/0001/0002...
        self.save_step_metrics(step_num=self._step_count)

        return obs, reward, terminated, truncated, info
