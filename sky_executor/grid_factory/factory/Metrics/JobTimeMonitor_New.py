"""
@Project ：SkyEngine 
@File    ：JobTimeMonitor.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/08

作业时间指标监视器：
- 记录作业完工时间、流程时间、延迟等关键指标
- 用于评估调度方案的时间性能
"""

from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory


@MetricsMonitorFactory.register_solver("job_time_monitor_new")
class JobTimeMonitor(BaseMetricsMonitor):
    """
    记录作业的时间相关指标：
    
    * $C_j$：作业 $j$ 的完工时间 (Completion Time)
    * $r_j$：作业 $j$ 的发布时间 (Release Time)
    * $d_j$：作业 $j$ 的交货期 (Due Date)
    
    关键指标：
    - Makespan: $C_{max} = \max(C_1, ..., C_n)$ - 最大完工时间
    - Flow Time: $F_j = C_j - r_j$ - 作业流程时间
    - Lateness: $L_j = C_j - d_j$ - 作业延迟时间
    """

    def __init__(self, env):
        super().__init__(env)
        self.monitor_name = "JobTimeMonitor"  # 确保 monitor_name 正确设置

        self.metrics = {
            "makespan": 0.0,                    # 最大完工时间
            "total_flow_time": 0.0,             # 所有任务流程时间总和
            "mean_flow_time": 0.0,              # 平均流程时间
            "completed_jobs_count": 0,          # 已完成任务数
            "total_jobs_count": 0,              # 总任务数
            "job_completion_rate": 0.0,         # 任务完成率
            "max_lateness": 0.0,                # 最大延迟
            "avg_lateness": 0.0,                # 平均延迟
        }

        self._step_count = 0

    def reset(self, **kwargs):
        """重置环境和指标"""
        obs = self.env.reset(**kwargs)
        self._step_count = 0
        
        jobs = getattr(self.env, "jobs", [])
        self.metrics = {
            "makespan": 0.0,
            "total_flow_time": 0.0,
            "mean_flow_time": 0.0,
            "completed_jobs_count": 0,
            "total_jobs_count": len(jobs),
            "job_completion_rate": 0.0,
            "max_lateness": 0.0,
            "avg_lateness": 0.0,
        }
        return obs

    def step(self, action):
        """执行一步并更新作业时间指标"""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1

        # 获取当前环境中的 Jobs 列表
        current_jobs = getattr(self.env, "jobs", [])

        # 筛选出已完成的任务
        finished_jobs = [
            j for j in current_jobs
            if getattr(j, "is_completed", False) and getattr(j, "completion_time", -1) >= 0
        ]
        
        num_finished = len(finished_jobs)
        total_jobs = len(current_jobs)

        if num_finished > 0:
            # 统计 Makespan
            c_vals = [j.completion_time for j in finished_jobs]
            makespan = max(c_vals)

            # 统计流程时间 (Flow Time = Completion Time - Release Time)
            flow_times = [
                j.completion_time - getattr(j, 'release', 0)
                for j in finished_jobs
            ]
            total_flow_time = sum(flow_times)
            mean_flow_time = total_flow_time / num_finished

            # 统计延迟时间 (Lateness = Completion Time - Due Date)
            lateness_values = [
                max(0, j.completion_time - getattr(j, 'due_date', float('inf')))
                for j in finished_jobs
            ]
            
            max_lateness = max(lateness_values) if lateness_values else 0.0
            avg_lateness = sum(lateness_values) / len(lateness_values) if lateness_values else 0.0
        else:
            makespan = 0.0
            total_flow_time = 0.0
            mean_flow_time = 0.0
            max_lateness = 0.0
            avg_lateness = 0.0

        # 任务完成率
        completion_rate = num_finished / total_jobs if total_jobs > 0 else 0.0

        # 更新指标
        self.metrics = {
            "makespan": makespan,
            "total_flow_time": total_flow_time,
            "mean_flow_time": mean_flow_time,
            "completed_jobs_count": num_finished,
            "total_jobs_count": total_jobs,
            "job_completion_rate": completion_rate,
            "max_lateness": max_lateness,
            "avg_lateness": avg_lateness,
        }

        return obs, reward, terminated, truncated, info
