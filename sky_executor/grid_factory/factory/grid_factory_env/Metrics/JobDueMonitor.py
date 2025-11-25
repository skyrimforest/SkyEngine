from sky_executor.grid_factory.factory.grid_factory_env.Metrics.BaseMetricsMonitor import BaseMetricsMonitor


class MetricsDueMonitor(BaseMetricsMonitor):

    def __init__(self, env):
        super().__init__(env)

        # --- 所有要记录的指标 ---
        self.metrics = {
            "total_machine_load": 0,  # 机器总负荷
            "machine_utilization": 0,  # 平均利用率
            "total_idle_time": 0  # 空转/等待时间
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

        return obs

    # ----------------------------------------------------------------------
    # 拦截 step()
    # ----------------------------------------------------------------------
    def step(self, action):
        # --- step ---
        obs, reward, terminated, truncated, info = self.env.step(action)

        self._step_count += 1

        # **1. 机器总负荷 (Total Machine Load)**
        # 所有机器必须工作的总时长。
        # $$\text{Total Load} = \sum_{j=1}^{n} \sum_{i=1}^{m} p_{ij}$$
        #
        # **2. 机器利用率 (Machine Utilization)**
        # 这是衡量资源是否浪费的关键指标。通常计算所有机器的平均利用率。
        # $$\text{Utilization} = \frac{\text{Total Machine Load}}{m \times C_{\max}}$$
        #
        #   * *解释：* 分子是实际干活的时间，分母是（机器数量 $\times$ 整个车间开启的时长）。
        #
        # **3. 等待时间 (Idle Time)**
        # 机器处于空闲状态的总时间。
        # $$\text{Total Idle Time} = (m \times C_{\max}) - \text{Total Machine Load}$$

        obs, reward, terminated, truncated, info = self.env.step(action)

        self._step_count += 1

        # 例如 info["machine_processing_times"] = [1,0,1,1] 表示4台机器，其中3台在工作
        if "machine_processing_times" in info:
            step_load = sum(info["machine_processing_times"])
            self.metrics["total_machine_load"] += step_load

        if terminated or truncated:
            # 获取机器总数
            if "machine_processing_times" in info:
                m = len(info["machine_processing_times"])  # 机器数量
            else:
                raise ValueError("info must contain 'machine_processing_times' to compute utilization metrics")

            # 获取 makespan（最大完工时间 Cmax）
            C_max = info.get("makespan", self._step_count)  # 如果未提供，则使用 step count 代替

            # 机器利用率
            # Utilization = TotalLoad / (m * Cmax)
            self.metrics["machine_utilization"] = (
                    self.metrics["total_machine_load"] / (m * C_max)
            )

            # 空闲时间
            # IdleTime = (m * Cmax) - TotalLoad
            self.metrics["total_idle_time"] = (
                    (m * C_max) - self.metrics["total_machine_load"]
            )

        return obs, reward, terminated, truncated, info
