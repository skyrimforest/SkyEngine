'''
@Project ：SkyEngine 
@File    ：BaseMetricsMonitor.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/24 21:38
'''

from gymnasium import Wrapper
import json, os
import config

class BaseMetricsMonitor(Wrapper):

    def __init__(self, env):
        super().__init__(env)

        # --- 所有要记录的指标 ---
        self.metrics = {}
        self._step_count = 0
        self.monitor_name = self.__class__.__name__

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._step_count = 0
        # 清理指标
        pass
        return obs

    def step(self, action):
        # --- step ---
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1
        return obs, reward, terminated, truncated, info

    def get_metrics(self) -> dict:
        """获取当前收集的所有指标"""
        return self.metrics.copy()

    def metrics_save(self, base_dir=None, width=4):
        """保存指标到文件，支持自定义输出目录"""
        if base_dir is None:
            base_dir = getattr(config, 'METRICS_DIR', './metrics')
        
        os.makedirs(base_dir, exist_ok=True)
        
        # 创建递增的运行ID
        run_folders = []
        if os.path.exists(base_dir):
            run_folders = [int(x) for x in os.listdir(base_dir) if x.isdigit()]
        
        run_id = max(run_folders) + 1 if run_folders else 1
        run_dir = os.path.join(base_dir, f"{run_id:0{width}d}")
        os.makedirs(run_dir, exist_ok=True)
        
        # 保存指标为 JSON
        metrics_name = f"{self.monitor_name}_metrics"
        metrics_dir = os.path.join(run_dir, metrics_name)
        os.makedirs(metrics_dir, exist_ok=True)
        
        file_path = os.path.join(metrics_dir, f"{metrics_name}.json")
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(self.metrics, f, ensure_ascii=False, indent=2)
            return file_path
        except Exception as e:
            print(f"[Warning] Failed to save metrics: {e}")
            return None
