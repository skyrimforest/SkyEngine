"""
TrainingLogger — 统一训练日志与指标管理

功能:
1. TensorBoard 实时可视化 (可选，无 tensorboard 时自动降级)
2. JSON 文件持久化 (每 episode flush)
3. 滚动平均 (last-N mean ± std)
4. 标准指标命名: train/ episode/ eval/ domain/

用法:
    logger = TrainingLogger("./logs/grpo_tower")
    logger.log_train(0, {"loss": 1.23, "grad_norm": 0.45})
    logger.log_episode(0, {"reward": 10.5, "makespan": 256})
    logger.log_eval(0, {"reward": 12.0, "makespan": 240})
    print(logger.summary())  # 滚动平均
    logger.close()
"""

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Tuple


class RollingStat:
    """滑动窗口统计量"""

    def __init__(self, window: int = 100):
        self.window = window
        self._values = []

    def update(self, v: float):
        self._values.append(v)
        if len(self._values) > self.window:
            self._values.pop(0)

    def get(self) -> Tuple[float, float]:
        if not self._values:
            return 0.0, 0.0
        n = len(self._values)
        mean = sum(self._values) / n
        if n < 2:
            return mean, 0.0
        var = sum((x - mean) ** 2 for x in self._values) / (n - 1)
        return mean, var ** 0.5

    @property
    def count(self):
        return len(self._values)


class TrainingLogger:
    """
    统一训练日志器。

    三类日志通道:
        log_train(step, metrics)  — 每次参数更新
        log_episode(ep, metrics)  — 每 episode 结束
        log_eval(ep, metrics)     — 定期评估
    """

    def __init__(
        self,
        log_dir: str,
        window: int = 100,
        json_flush_interval: int = 1,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.window = window
        self.json_flush_interval = json_flush_interval

        # TensorBoard (可选)
        self._writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self._writer = SummaryWriter(str(self.log_dir / "tb"))
        except ImportError:
            pass

        # 滚动统计
        self._rolling = defaultdict(lambda: RollingStat(window))

        # JSON 日志
        self._json_path = self.log_dir / "training_log.json"
        self._json_records = []

        # 性能计时
        self._start_time = time.time()
        self._total_steps = 0

    # ── 日志写入 ──

    def log_train(self, step: int, metrics: Dict[str, float]):
        """记录训练指标 (每次参数更新)"""
        self._total_steps = step
        for k, v in metrics.items():
            if v is not None:
                self._rolling[f"train/{k}"].update(float(v))
        if self._writer:
            for k, v in metrics.items():
                if v is not None:
                    self._writer.add_scalar(f"train/{k}", v, step)

    def log_episode(self, episode: int, metrics: Dict[str, float]):
        """记录 episode 指标 (每 episode 结束)"""
        for k, v in metrics.items():
            if v is not None:
                self._rolling[f"episode/{k}"].update(float(v))
        if self._writer:
            for k, v in metrics.items():
                if v is not None:
                    self._writer.add_scalar(f"episode/{k}", v, episode)
        self._json_records.append({"episode": episode, **metrics})
        if len(self._json_records) % self.json_flush_interval == 0:
            self._flush_json()

    def log_eval(self, episode: int, metrics: Dict[str, float]):
        """记录评估指标"""
        for k, v in metrics.items():
            if v is not None:
                self._rolling[f"eval/{k}"].update(float(v))
        if self._writer:
            for k, v in metrics.items():
                if v is not None:
                    self._writer.add_scalar(f"eval/{k}", v, episode)

    # ── 查询 ──

    def rolling(self, key: str) -> Tuple[float, float]:
        """返回 (mean, std) 滚动统计"""
        stat = self._rolling.get(key)
        if stat is None:
            return 0.0, 0.0
        return stat.get()

    def summary(self) -> Dict[str, str]:
        """返回所有指标的滚动平均摘要 (用于打印)"""
        result = {}
        for key in sorted(self._rolling.keys()):
            mean, std = self._rolling[key].get()
            result[key] = f"{mean:.4f} ± {std:.4f}"
        return result

    def elapsed(self) -> float:
        """已训练时间 (秒)"""
        return time.time() - self._start_time

    @property
    def fps(self) -> float:
        """每秒 training steps"""
        elapsed = self.elapsed()
        return self._total_steps / max(elapsed, 1)

    # ── 持久化 ──

    def _flush_json(self):
        with open(self._json_path, "w") as f:
            json.dump(self._json_records, f, indent=2)

    def close(self):
        self._flush_json()
        if self._writer:
            self._writer.close()
            self._writer = None
