"""
@Project ：SkyEngine 
@File    ：JobLoadMonitor_New.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/08

机器负载指标监视器：
- 记录机器的利用率、负载分布等指标
- 用于评估调度的负载平衡性
"""

from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory


@MetricsMonitorFactory.register_solver("job_load_monitor_new")
class JobLoadMonitor(BaseMetricsMonitor):
    """
    记录机器的负载相关指标：
    
    * $W$：所有机器的总工作时长
    * $m$：机器数量
    * $C_{max}$：最大完工时间（Makespan）
    
    关键指标：
    - Total Load: $W = \sum p_{ij}$ - 所有工序的加工时间总和
    - Utilization: $U = W / (m \times C_{max})$ - 平均机器利用率
    - Idle Time: $I = (m \times C_{max}) - W$ - 机器总空闲时间
    """

    def __init__(self, env):
        super().__init__(env)
        self.monitor_name = "JobLoadMonitor"  # 确保 monitor_name 正确设置

        self.metrics = {
            "total_machine_load": 0.0,          # 所有机器的总工作时长
            "avg_machine_utilization": 0.0,     # 平均机器利用率
            "total_idle_time": 0.0,             # 所有机器的总空闲时间
            "num_machines": 0,                  # 机器数量
            "max_machine_load": 0.0,            # 单台机器最大负载
            "min_machine_load": 0.0,            # 单台机器最小负载
            "load_imbalance_ratio": 0.0,        # 负载不均衡度
        }

        self._step_count = 0

    def reset(self, **kwargs):
        """重置环境和指标"""
        obs = self.env.reset(**kwargs)
        self._step_count = 0
        
        machines = getattr(self.env, "machines", [])
        self.metrics = {
            "total_machine_load": 0.0,
            "avg_machine_utilization": 0.0,
            "total_idle_time": 0.0,
            "num_machines": len(machines),
            "max_machine_load": 0.0,
            "min_machine_load": 0.0,
            "load_imbalance_ratio": 0.0,
        }
        return obs

    def step(self, action):
        """执行一步并更新机器负载指标"""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1

        # 获取机器列表
        machines = getattr(self.env, "machines", [])
        
        # 获取当前时间（使用 timeline 或 _step_count）
        current_time = getattr(self.env, "env_timeline", self._step_count)
        
        num_machines = len(machines)

        if num_machines > 0 and current_time > 0:
            # 统计每台机器的工作时间
            machine_loads = [m.total_work_time for m in machines]
            total_load = sum(machine_loads)
            
            # 理论最大总容量
            total_capacity = num_machines * current_time
            
            # 机器利用率
            avg_utilization = total_load / total_capacity if total_capacity > 0 else 0.0
            
            # 机器空闲时间
            total_idle = total_capacity - total_load
            
            # 负载分析
            max_load = max(machine_loads) if machine_loads else 0.0
            min_load = min(machine_loads) if machine_loads else 0.0
            
            # 负载不均衡度 (Load Imbalance Ratio)
            # 定义为：(最大负载 - 最小负载) / 平均负载
            avg_load = total_load / num_machines if num_machines > 0 else 1e-6
            load_imbalance = (max_load - min_load) / avg_load if avg_load > 0 else 0.0
            
            self.metrics = {
                "total_machine_load": total_load,
                "avg_machine_utilization": avg_utilization,
                "total_idle_time": total_idle,
                "num_machines": num_machines,
                "max_machine_load": max_load,
                "min_machine_load": min_load,
                "load_imbalance_ratio": load_imbalance,
            }
        else:
            self.metrics = {
                "total_machine_load": 0.0,
                "avg_machine_utilization": 0.0,
                "total_idle_time": 0.0,
                "num_machines": num_machines,
                "max_machine_load": 0.0,
                "min_machine_load": 0.0,
                "load_imbalance_ratio": 0.0,
            }

        # 💾 按步保存指标到文件夹 0000/0001/0002...
        self.save_step_metrics(step_num=self._step_count)

        return obs, reward, terminated, truncated, info
