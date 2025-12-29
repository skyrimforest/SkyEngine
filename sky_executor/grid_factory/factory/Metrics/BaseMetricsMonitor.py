'''
@Project ：SkyEngine 
@File    ：BaseMetricsMonitor.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/24 21:38
'''

from gymnasium import Wrapper
import json, os
from pathlib import Path
from datetime import datetime
import config

class BaseMetricsMonitor(Wrapper):

    def __init__(self, env):
        super().__init__(env)

        # --- 所有要记录的指标 ---
        self.metrics = {}
        self._step_count = 0
        self.monitor_name = self.__class__.__name__
        
        # --- 用于按步保存的配置 ---
        self._experiment_dir = None  # 当前实验的根目录（带日期）
        self._step_metrics_history = []  # 保存每一步的指标快照

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._step_count = 0
        # 清理指标和历史
        self._step_metrics_history = []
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

    def set_experiment_dir(self, experiment_dir: str):
        """设置实验目录（由第一个 Monitor 调用）"""
        self._experiment_dir = experiment_dir

    def save_step_metrics(self, step_num: int = None, base_dir: str = None):
        """
        在每个 step 中调用此方法，按步保存指标
        
        关键：所有 Monitor 的同一步指标保存到同一个目录！
        
        Args:
            step_num: 步数（如果为 None，则使用 _step_count）
            base_dir: 基础目录（如果为 None，则使用配置的 METRICS_DIR）
        
        Returns:
            保存文件的路径
        """
        if base_dir is None:
            base_dir = getattr(config, 'METRICS_DIR', './sky_logs/metrics')
        
        if step_num is None:
            step_num = self._step_count
        
        # 初始化实验目录（仅第一次，使用日期时间作为目录名）
        if self._experiment_dir is None:
            os.makedirs(base_dir, exist_ok=True)
            
            # 使用日期时间创建实验目录名（格式：YYYYMMDD_HHMMSS）
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._experiment_dir = os.path.join(base_dir, timestamp)
            os.makedirs(self._experiment_dir, exist_ok=True)
        
        # 创建该步的目录（0000, 0001, 0002...）
        step_dir = os.path.join(self._experiment_dir, f"{step_num:04d}")
        os.makedirs(step_dir, exist_ok=True)
        
        # 保存该步的指标为 JSON
        # 注意：所有 Monitor 都保存在同一个步目录中！
        metrics_filename = f"{self.monitor_name}_metrics.json"
        file_path = os.path.join(step_dir, metrics_filename)
        
        try:
            # 记录 self.get_metrics() 的返回值而不是直接记录 self.metrics
            metrics_to_save = self.get_metrics()
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(metrics_to_save, f, ensure_ascii=False, indent=2)
            
            # 记录到历史（用于最终保存）
            self._step_metrics_history.append({
                "step": step_num,
                "metrics": metrics_to_save
            })
            
            return file_path
        except Exception as e:
            print(f"[Warning] Failed to save step metrics at step {step_num}: {e}")
            return None

    def metrics_save(self, base_dir=None, width=4):
        """
        保存指标到文件（最终汇总），支持自定义输出目录
        
        注意：此方法保存累积的指标，而 save_step_metrics 保存每一步的指标
        """
        if base_dir is None:
            base_dir = getattr(config, 'METRICS_DIR', './sky_logs/metrics')
        
        os.makedirs(base_dir, exist_ok=True)
        
        # 创建时间戳目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(base_dir, timestamp)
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

    def share_experiment_dir(self, other_monitor):
        """
        与其他 Monitor 共享实验目录
        （确保多个 Monitor 的同一步指标保存到同一个目录）
        """
        if other_monitor._experiment_dir is not None:
            self._experiment_dir = other_monitor._experiment_dir
