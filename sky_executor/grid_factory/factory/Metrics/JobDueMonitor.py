from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
import numpy as np

from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory

@MetricsMonitorFactory.register_solver("job_due_monitor")
class MetricsDueMonitor(BaseMetricsMonitor):

    def __init__(self, env):
        super().__init__(env)

        # --- 所有要记录的指标 ---
        self.metrics = {
            "max_lateness": 0.0,
            "mean_lateness": 0.0,
            "max_tardiness": 0.0,  # T_max
            "total_tardiness": 0.0,  # TT
            "mean_tardiness": 0.0,
            "number_of_tardy_jobs": 0,  # U_j 总和
            "number_of_early_jobs": 0,  # 提前完成数
        }
        self._step_count = 0

    # ----------------------------------------------------------------------
    # 拦截 reset()
    # ----------------------------------------------------------------------
    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._step_count = 0
        self.metrics = {
            "max_lateness": 0.0,
            "mean_lateness": 0.0,
            "max_tardiness": 0.0,
            "total_tardiness": 0.0,
            "mean_tardiness": 0.0,
            "number_of_tardy_jobs": 0,
            "number_of_early_jobs": 0,
        }
        return obs

    # ----------------------------------------------------------------------
    # 拦截 step()
    # ----------------------------------------------------------------------
    def step(self, action):
        # --- step ---
        obs, reward, terminated, truncated, info = self.env.step(action)

        self._step_count += 1
        print("====================")
        """
        **首先定义两个概念：**

          * **Lateness ($L_j$):** 完工时间与交货期的差值。可以是负数（提前完成）。
            $$L_j = C_j - d_j$$
          * **Tardiness ($T_j$):** 拖期时间。如果提前完成，拖期为 0。**这是最常用的惩罚指标。**
            $$T_j = \max(0, C_j - d_j)$$

        **1. 最大拖期 (Max Tardiness, $T_{\max}$)**
        衡量最糟糕的那个订单拖了多久。
        $$T_{\max} = \max(T_1, T_2, ..., T_n)$$

        **2. 总拖期 (Total Tardiness)**
        $$TT = \sum_{j=1}^{n} T_j$$

        **3. 拖期作业数 (Number of Tardy Jobs, $U_j$)**
        有多少个订单延误了。
        $$U_j = \begin{cases} 1 & \text{if } C_j > d_j \\ 0 & \text{otherwise} \end{cases}$$
        $$\text{Total Tardy Jobs} = \sum_{j=1}^{n} U_j$$

        **4. Earliness (提前期, $E_j$)**
        JIT (Just-In-Time) 生产中常用，提前完成也是库存浪费。
        $$E_j = \max(0, d_j - C_j)$$
        """

        # 1. 获取真实环境引用 (解包 wrapper)
        env_unwrapped = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env

        # 2. 获取当前已完成的任务
        # 依赖 structure.py 中定义的 Job.is_completed 和 Job.completion_time
        current_jobs = getattr(env_unwrapped, "jobs", [])
        finished_jobs = [
            j for j in current_jobs
            if getattr(j, "is_completed", False) and getattr(j, "completion_time", -1) >= 0
        ]

        # 3. 如果有已完成的任务，开始计算指标
        if finished_jobs:
            lateness_list = []
            tardiness_list = []
            tardy_count = 0
            early_count = 0

            for job in finished_jobs:
                C_j = job.completion_time
                d_j = job.due

                # 如果没有设定 due，默认为无穷大(不延期)或者0(根据具体业务)，这里假设 d_j 必须存在
                if d_j is None:
                    L_j = 0
                    T_j = 0
                else:
                    # **Lateness ($L_j$):** 完工时间 - 交货期 (可正可负)
                    L_j = C_j - d_j

                    # **Tardiness ($T_j$):** 拖期时间 (max(0, L_j))
                    T_j = max(0, L_j)

                lateness_list.append(L_j)
                tardiness_list.append(T_j)

                # **拖期作业数 ($U_j$)**
                if T_j > 0:
                    tardy_count += 1

                # **Earliness 判断**: 提前完成 (L_j < 0)
                if L_j < 0:
                    early_count += 1

            # 汇总计算
            self.metrics["max_lateness"] = max(lateness_list) if lateness_list else 0.0
            self.metrics["mean_lateness"] = float(np.mean(lateness_list)) if lateness_list else 0.0

            self.metrics["max_tardiness"] = max(tardiness_list) if tardiness_list else 0.0
            self.metrics["total_tardiness"] = sum(tardiness_list)
            self.metrics["mean_tardiness"] = float(np.mean(tardiness_list)) if tardiness_list else 0.0

            self.metrics["number_of_tardy_jobs"] = tardy_count
            self.metrics["number_of_early_jobs"] = early_count

        self.metrics_save()
        print(self.metrics)
        print("====================")
        return obs, reward, terminated, truncated, info
