
from sky_executor.grid_factory.factory.grid_factory_env.Metrics.BaseMetricsMonitor import BaseMetricsMonitor

class MetricsLoadMonitor(BaseMetricsMonitor):
    def __init__(self, env):
        super().__init__(env)

        # --- 所有要记录的指标 ---
        self.metrics = {
            "lateness": [],
            "tardiness": [],
            "max_tardiness": 0,
            "total_tardiness":0,
            "number_of_tardy_jobs":0,
            "number_of_early_jobs":0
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
            "lateness": [],
            "tardiness": [],
            "max_tardiness": 0,
            "total_tardiness":0,
            "number_of_tardy_jobs":0,
            "number_of_early_jobs":0
        }
        return obs

    # ----------------------------------------------------------------------
    # 拦截 step()
    # ----------------------------------------------------------------------
    def step(self, action):
        # --- step ---
        obs, reward, terminated, truncated, info = self.env.step(action)

        self._step_count += 1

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

        # 假设 info 包含 job 完成信息
        # info = {"job_done": bool, "completion_time": C_j, "due_time": d_j}
        if info.get("job_done", False):  # 一个作业完成时统计指标

            Cj = info["completion_time"]
            dj = info["due_time"]

            # lateness (可能为负)
            L_j = Cj - dj
            self.metrics["lateness"].append(L_j)

            # tardiness = max(0, L_j)
            T_j = max(0, L_j)
            self.metrics["tardiness"].append(T_j)

            # 更新最大拖期
            self.metrics["max_tardiness"] = max(self.metrics["max_tardiness"], T_j)

            # 总拖期
            self.metrics["total_tardiness"] += T_j

            # 拖期作业数
            if T_j > 0:
                self.metrics["number_of_tardy_jobs"] += 1
            else:
                self.metrics["number_of_early_jobs"] += 1

        return obs, reward, terminated, truncated, info


