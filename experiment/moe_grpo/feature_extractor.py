"""
统一特征提取器 — 为 MoE-GRPO 提取每对 (AGV, Task) 的5维特征

特征维度:
  0. distance:     AGV 到任务目的地的曼哈顿距离 (归一化)
  1. congestion:   目的地附近的 AGV 密度 (归一化)
  2. starvation:   目的地机器的饥饿程度 (归一化)
  3. urgency:      所属 Job 的剩余任务数 MWKR (归一化)
  4. wait_time:    任务等待时间 (归一化)

与 CouplingHungarianAssigner 的特征提取逻辑一致，但输出为 numpy 数组供专家网络使用。
"""

import numpy as np
from collections import Counter
from typing import Dict, Any, List, Tuple


def _manhattan(p1, p2):
    if p1 is None or p2 is None:
        return float('inf')
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


class FeatureExtractor:
    """
    从 task_observation 提取统一的5维特征矩阵。

    输出:
      pair_features: [n_agv, n_task, 5]  每对(AGV, Task)的5维特征，归一化到 [0,1]
      env_stats:     [5] 全局环境统计量
      idle_indices:  空闲 AGV 在原 agents 列表中的索引
      task_indices:  有效 Task 的索引 (始终全部有效)
    """

    FEATURE_DIM = 5
    CONGESTION_RADIUS = 5

    def extract(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        提取特征矩阵。

        Args:
            obs: task_observation dict, 包含 agents, machines, pending_transfers, env_timeline

        Returns:
            {
                "pair_features": np.ndarray [n_agv, n_task, 5],
                "env_stats": np.ndarray [5],
                "idle_indices": List[int],
                "agents": List,
                "transfers": List,
                "machines": List,
            }
        """
        agents: List = obs.get("agents", [])
        machines: List = obs.get("machines", [])
        transfers: List = obs.get("pending_transfers", [])
        env_timeline = obs.get("env_timeline", 0)

        n_agv = len(agents)
        n_task = len(transfers)

        if n_agv == 0 or n_task == 0:
            return {
                "pair_features": np.zeros((0, 0, self.FEATURE_DIM), dtype=np.float32),
                "env_stats": np.zeros(self.FEATURE_DIM, dtype=np.float32),
                "idle_indices": [],
                "agents": agents,
                "transfers": transfers,
                "machines": machines,
            }

        # 空闲 AGV 索引
        idle_indices = [i for i, a in enumerate(agents) if a.current_task is None]

        # 预计算
        all_agv_positions = [(a.id, a.pos) for a in agents]
        machine_at = {m.location: m for m in machines}
        job_pending_count = Counter(t.job_id for t in transfers)

        # 收集原始值 (n_agv * n_task 个)
        raw = np.zeros((n_agv, n_task, self.FEATURE_DIM), dtype=np.float32)

        for i, agent in enumerate(agents):
            for j, task in enumerate(transfers):
                # 0. distance
                raw[i, j, 0] = _manhattan(agent.pos, task.destination)

                # 1. congestion
                congestion = 0
                for other_id, other_pos in all_agv_positions:
                    if other_id != agent.id and _manhattan(other_pos, task.destination) < self.CONGESTION_RADIUS:
                        congestion += 1
                raw[i, j, 1] = float(congestion)

                # 2. starvation
                starvation_score = 0.0
                dest_machine = machine_at.get(task.destination)
                if dest_machine is not None:
                    if dest_machine.current_op is None:
                        starvation_score += 1.0
                        if not dest_machine.history_ops:
                            starvation_score += 0.5
                raw[i, j, 2] = starvation_score

                # 3. urgency (MWKR)
                raw[i, j, 3] = float(job_pending_count.get(task.job_id, 0))

                # 4. wait_time
                wait_time = max(0, env_timeline - (task.create_time if task.create_time >= 0 else task.ready_time))
                raw[i, j, 4] = float(wait_time)

        # 逐维度归一化到 [0, 1]
        pair_features = self._normalize(raw)

        # 全局环境统计量 (供门控网络使用)
        env_stats = self._compute_env_stats(agents, machines, transfers, env_timeline)

        return {
            "pair_features": pair_features,
            "env_stats": env_stats,
            "idle_indices": idle_indices,
            "agents": agents,
            "transfers": transfers,
            "machines": machines,
        }

    @staticmethod
    def _normalize(raw: np.ndarray) -> np.ndarray:
        """逐维度 min-max 归一化到 [0, 1]"""
        result = raw.copy()
        for d in range(raw.shape[2]):
            col = raw[:, :, d]
            vmin, vmax = col.min(), col.max()
            if vmax > vmin:
                result[:, :, d] = (col - vmin) / (vmax - vmin)
        return result

    @staticmethod
    def _compute_env_stats(agents, machines, transfers, env_timeline) -> np.ndarray:
        """
        计算全局环境统计量 [5]:
          0. avg_congestion:      平均每 AGV 附近的 AGV 数 (归一化)
          1. starvation_ratio:    空闲机器占比
          2. avg_wait:            平均任务等待时间 (归一化)
          3. pending_ratio:       待分配任务 / AGV 数量
          4. loaded_utilization:  AGV 载重利用率
        """
        n_agv = len(agents)
        n_machines = len(machines)
        n_tasks = len(transfers)

        # avg_congestion
        if n_agv > 1:
            total_cong = 0.0
            positions = [a.pos for a in agents if a.pos is not None]
            for p in positions:
                for q in positions:
                    if p is not q:
                        total_cong += _manhattan(p, q) < 5
            avg_cong = total_cong / (n_agv * (n_agv - 1))
        else:
            avg_cong = 0.0

        # starvation_ratio
        if n_machines > 0:
            idle_machines = sum(1 for m in machines if m.current_op is None)
            starvation_ratio = idle_machines / n_machines
        else:
            starvation_ratio = 0.0

        # avg_wait
        if n_tasks > 0:
            total_wait = sum(
                max(0, env_timeline - (t.create_time if t.create_time >= 0 else t.ready_time))
                for t in transfers
            )
            avg_wait = total_wait / n_tasks
            if avg_wait > 0:
                avg_wait = min(avg_wait / max(env_timeline, 1), 1.0)  # 归一化
        else:
            avg_wait = 0.0

        # pending_ratio
        pending_ratio = n_tasks / max(n_agv, 1)
        pending_ratio = min(pending_ratio / 4.0, 1.0)  # 假设 >4 任务/AGV 为高

        # loaded_utilization
        total_loaded = 0.0
        total_all = 0.0
        for a in agents:
            total_loaded += getattr(a, 'total_loaded_time', 0)
            total_all += (getattr(a, 'total_loaded_time', 0)
                          + getattr(a, 'total_empty_time', 0)
                          + getattr(a, 'total_idle_time', 0))
        loaded_util = total_loaded / max(total_all, 1)

        return np.array([avg_cong, starvation_ratio, avg_wait, pending_ratio, loaded_util],
                        dtype=np.float32)
