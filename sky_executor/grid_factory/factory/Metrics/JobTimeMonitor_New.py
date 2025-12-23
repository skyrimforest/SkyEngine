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
        
        # 从 pogema_env 中获取 jobs
        pogema_env = self._get_pogema_env()
        jobs = getattr(pogema_env, "jobs", []) if pogema_env else []
        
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
    
    def _get_pogema_env(self):
        """获取底层的 pogema 环境"""
        if hasattr(self.env, "pogema_env"):
            return self.env.pogema_env
        elif hasattr(self.env, "env") and hasattr(self.env.env, "pogema_env"):
            return self.env.env.pogema_env
        else:
            return None

    def step(self, action):
        """执行一步并更新作业时间指标"""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1

        # 从 pogema_env 中获取 jobs
        pogema_env = self._get_pogema_env()
        if not pogema_env:
            return obs, reward, terminated, truncated, info
            
        current_jobs = getattr(pogema_env, "jobs", [])

        # 筛选出已完成的任务
        # 关键改进：不只检查 completion_time >= 0，也检查 is_completed 和 Operation 状态
        finished_jobs = [
            j for j in current_jobs
            if getattr(j, "is_completed", False)  # 所有 operation 都完成
        ]
        
        num_finished = len(finished_jobs)
        total_jobs = len(current_jobs)

        if num_finished > 0:
            # 统计 Makespan：从每个 Job 的最后一个 Operation 的完成时间
            c_vals = []
            for j in finished_jobs:
                job_finish_time = max(
                    (op.finish_process_at for op in j.ops if op.finish_process_at >= 0),
                    default=0
                )
                if job_finish_time > 0:
                    c_vals.append(job_finish_time)
                    j.completion_time = job_finish_time  # 更新 job.completion_time
            
            makespan = max(c_vals) if c_vals else 0.0

            # 统计流程时间 (Flow Time = Completion Time - Release Time)
            flow_times = []
            for j in finished_jobs:
                if j.completion_time is not None and j.completion_time >= 0:
                    release_time = getattr(j, 'release', 0) or 0
                    flow_times.append(j.completion_time - release_time)
            
            total_flow_time = sum(flow_times)
            mean_flow_time = total_flow_time / num_finished if num_finished > 0 else 0.0

            # 统计延迟时间 (Lateness = Completion Time - Due Date)
            lateness_values = []
            for j in finished_jobs:
                if j.completion_time is not None and j.completion_time >= 0:
                    due_time = getattr(j, 'due', None)
                    if due_time is None:
                        due_time = float('inf')
                    if due_time != float('inf'):
                        lateness_values.append(max(0, j.completion_time - due_time))
            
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

        # 💾 按步保存指标到文件夹 0000/0001/0002...
        self.save_step_metrics(step_num=self._step_count)

        return obs, reward, terminated, truncated, info
    
    def get_metrics(self):
        """返回收集的指标 - 关键方法！"""
        return self.metrics
