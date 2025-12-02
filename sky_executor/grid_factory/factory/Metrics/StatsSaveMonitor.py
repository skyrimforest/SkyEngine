

# 记录历史信息
import config,os,json
from sky_executor.grid_factory.factory.Metrics.BaseMetricsMonitor import BaseMetricsMonitor
from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import MetricsMonitorFactory

@MetricsMonitorFactory.register_solver("stats_save_monitor")
class StatsSaveMonitor(BaseMetricsMonitor):
    def __init__(self, env):
        super().__init__(env)

        # --- 所有要记录的状态 ---
        self.stats={}
        self._step_count = 0

    # ----------------------------------------------------------------------
    # 拦截 reset()
    # ----------------------------------------------------------------------
    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._step_count = 0
        self.stats={}
        return obs

    # ----------------------------------------------------------------------
    # 拦截 step()
    # ----------------------------------------------------------------------
    def step(self, action):
        # --- step ---
        obs, reward, terminated, truncated, info = self.env.step(action)

        self._step_count += 1
        
        # 收集全局信息
        self.stats=self.env.get_state()
        # 保存状态
        self.stats_save()
        return obs, reward, terminated, truncated, info
    
    def stats_save(self, base_dir=config.METRICS_DIR, width=4):
        
        # create base folder
        os.makedirs(base_dir, exist_ok=True)
        run_folders = [int(x) for x in os.listdir(base_dir) if x.isdigit()]
        run_id = max(run_folders) if run_folders else 0
        run_dir = os.path.join(base_dir, f"{run_id:0{width}d}")
        os.makedirs(run_dir, exist_ok=True)
        metrics_name=f"{self.monitor_name}_stats"
        # file path
        file_path = os.path.join(run_dir, f"{metrics_name}/{metrics_name}_{self._step_count}.json")
        # save json
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, ensure_ascii=False, indent=2)
        
    