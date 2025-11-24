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
        for k in self.metrics:
            self.metrics[k] = 0
        return obs


    def step(self, action):
        # --- step ---
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1
        return obs, reward, terminated, truncated, info


    def metrics_save(self,file_path):
        import json
        file_name=f"{file_path}/{self.monitor_name}_metrics.json"
        with open(file_path, "w") as f:
            json.dump(self.metrics, f)


