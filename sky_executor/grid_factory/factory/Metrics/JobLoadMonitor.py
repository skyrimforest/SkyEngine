
from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory
import config

@MetricsMonitorFactory.register_solver("job_load_monitor")
class MetricsLoadMonitor(BaseMetricsMonitor):
    def __init__(self, env):
        super().__init__(env)

        # --- 所有要记录的指标 ---
        self.metrics = {
            "total_machine_load": 0,   # 所有机器累计工作时长
            "avg_machine_utilization": 0.0, # 平均利用率
            "total_idle_time": 0       # 所有机器累计空闲时长
        }

        self._step_count = 0

    # ----------------------------------------------------------------------
    # 拦截 reset()
    # ----------------------------------------------------------------------
    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._step_count = 0
        self.metrics = {
            "total_machine_load": 0,
            "avg_machine_utilization": 0.0,
            "total_idle_time": 0
        }
        return obs

    # ----------------------------------------------------------------------
    # 拦截 step()
    # ----------------------------------------------------------------------
    def step(self, action):
        # --- step ---
        obs, reward, terminated, truncated, info = self.env.step(action)

        self._step_count += 1
        # print("====================")
        # print("当前load metrics启动...")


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

        # 2. 获取机器列表和当前时间
        machines = getattr(self.env, "machines", [])
        current_time=getattr(self.env, "env_timeline", self._step_count)

        num_machines = len(machines)

        if num_machines > 0 and current_time > 0:
            # **1. 机器总负荷 (Total Machine Load)**
            # 直接累加每台机器记录的 total_work_time
            # 这个字段在 PogemaLifeLongWithAssign.machine_process 中被维护
            total_load = sum(m.total_work_time for m in machines)
            self.metrics["total_machine_load"] = total_load

            # **2. 理论最大总容量 (Total Capacity)**
            # 所有机器一直工作到现在的总时长
            total_capacity = num_machines * current_time

            # **3. 机器利用率 (Machine Utilization)**
            # Utilization = Total Load / (m * CurrentTime)
            self.metrics["avg_machine_utilization"] = total_load / total_capacity

            # **4. 等待时间 (Idle Time)**
            # Idle = (m * CurrentTime) - Total Load
            self.metrics["total_idle_time"] = total_capacity - total_load

        else:
            self.metrics["total_machine_load"] = 0
            self.metrics["avg_machine_utilization"] = 0.0
            self.metrics["total_idle_time"] = 0

        self.metrics_save()
        # print(self.metrics)
        # print("====================")
        return obs, reward, terminated, truncated, info
    
    def metrics_save(self, base_dir=config.METRICS_DIR, width=4):
        return super().metrics_save(base_dir, width)

