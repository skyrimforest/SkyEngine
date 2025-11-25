'''
@Project ：SkyEngine 
@File    ：BaseMetricsMonitor.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/24 21:38
'''

from gymnasium import Wrapper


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

    import config
    def metrics_save(self, base_dir=config.METRICS_DIR, width=4):
        import json, os

        # create base folder
        os.makedirs(base_dir, exist_ok=True)

        run_folders = [int(x) for x in os.listdir(base_dir) if x.isdigit()]
        run_id = max(run_folders) if run_folders else 0
        run_dir = os.path.join(base_dir, f"{run_id:0{width}d}")
        os.makedirs(run_dir, exist_ok=True)

        # count existing files in folder
        existing_files = [
            f for f in os.listdir(run_dir)
            if f.endswith("_metrics.json")
        ]
        next_idx = len(existing_files)

        # file path
        file_path = os.path.join(run_dir, f"{self.monitor_name}_metrics.json")

        # save json
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, ensure_ascii=False, indent=2)

        # print(f"[Metrics] Saved: {file_path}")
