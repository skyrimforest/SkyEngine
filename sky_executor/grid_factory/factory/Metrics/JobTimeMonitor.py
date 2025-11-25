from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory

"""
* $n$：作业（Job）的数量。
* $m$：机器（Machine）的数量。
* $C_j$：作业 $j$ 的**完工时间** (Completion Time)，即该作业最后一道工序完成的时间。
* $r_j$：作业 $j$ 的**发布时间** (Release Time/Arrival Time)，通常默认为 0。
* $d_j$：作业 $j$ 的**交货期** (Due Date)，即客户期望的完成时间，可以用来判断是否延迟或者过早。
* $p_{ij}$：作业 $j$ 在机器 $i$ 上的加工时间。
"""


@MetricsMonitorFactory.register_solver("job_time_monitor")
class MetricsTimeMonitor(BaseMetricsMonitor):

    def __init__(self, env):
        super().__init__(env)

        # --- 所有要记录的指标 ---
        """
        make_span: 最大完工时间 (基于已完成的任务)
        total_flow_time: 所有任务完成所需要的时间总和
        mean_flow_time: 平均每个任务完成所需要的时间
        completed_jobs_count: 当前已完成的任务数量 (辅助指标)
        """
        self.metrics = {
            "make_span": 0.0,
            "total_flow_time": 0.0,
            "mean_flow_time": 0.0,
            "completed_jobs_count": 0
        }

        self._step_count = 0

    # ----------------------------------------------------------------------
    # 拦截 reset()
    # ----------------------------------------------------------------------
    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._step_count = 0
        # 清理指标
        self.metrics = {
            "make_span": 0.0,
            "total_flow_time": 0.0,
            "mean_flow_time": 0.0,
            "completed_jobs_count": 0
        }
        return obs

    # ----------------------------------------------------------------------
    # 拦截 step()
    # ----------------------------------------------------------------------
    def step(self, action):
        """
        **1. 最大完工时间 (Makespan, $C_{\max}$)**
        $$C_{\max} = \max(C_1, C_2, ..., C_n)$$
        注意：在运行过程中，这里指的是“当前已完成的所有任务中，最晚结束的那个时间点”。
        当所有任务完成后，它就是整个调度的 Makespan。

        **2. 总流程时间 (Total Flow Time, $TFT$)**
        $$TFT = \sum_{j=1}^{n} (C_j - r_j)$$
        即：(完成时间 - 发布时间) 的总和。

        **3. 平均流程时间 (Mean Flow Time, $MFT$)**
        $$MFT = \frac{\sum_{j=1}^{n} (C_j - r_j)}{n}$$
        """

        print("-----------------------------------------")
        # 1. 先执行环境的一步演进
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1

        # 2. 获取当前环境中的 Jobs 列表
        current_jobs = getattr(self.env, "jobs", [])
        print(f"Current Jobs: {len(current_jobs)}")

        # 3. 筛选出“已完成”的任务
        # 依据 structure.py 中的定义，is_completed 属性判断是否所有工序都 FINISHED
        # 并且 completion_time 应该已经被更新为大于 0 的值
        finished_jobs = [
            j for j in current_jobs
            if getattr(j, "is_completed", False) and getattr(j, "completion_time", -1) >= 0
        ]
        
        num_finished = len(finished_jobs)
        print(f"Finished Jobs: {num_finished}")

        
        if num_finished > 0:
            # --- 统计 Make Span ---
            # 取所有已完成任务的 completion_time 的最大值
            # 如果是静态调度，这就是当前的 C_max
            c_vals = [j.completion_time for j in finished_jobs]
            make_span = max(c_vals)

            # --- 统计 总流程时间 (TFT) ---
            # Flow Time = Completion Time - Release Time
            flow_times = [(j.completion_time - j.release) for j in finished_jobs]
            total_flow_time = sum(flow_times)

            # --- 统计 平均流程时间 (MFT) ---
            mean_flow_time = total_flow_time / num_finished
        else:
            # 如果没有任何任务完成，指标保持为 0
            make_span = 0.0
            total_flow_time = 0.0
            mean_flow_time = 0.0

        # 4. 更新 metrics 字典
        self.metrics = {
            "make_span": make_span,
            "total_flow_time": total_flow_time,
            "mean_flow_time": mean_flow_time,
            "completed_jobs_count": num_finished
        }

        self.metrics_save()
        
        print("-----------------------------------------")

        return obs, reward, terminated, truncated, info