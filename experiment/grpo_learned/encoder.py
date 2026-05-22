"""
观察编码器 — 将 task_observation 编码为模型可用的 tensor

输入: obs = {"machines": [...], "pending_transfers": [...], "agents": [...], "env_timeline": int}
输出: 编码后的特征 tensor

编码策略:
1. AGV 编码: 每个 AGV → 固定维度向量
2. Task 编码: 每个 Task → 固定维度向量
3. Machine 编码: 每个 Machine → 固定维度向量
4. Pairwise 特征: (AGV, Task) → 交叉特征
"""

import numpy as np
from typing import Dict, Any, List, Tuple


def _manhattan(p1, p2):
    if p1 is None or p2 is None:
        return 0.0
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


class ObsEncoder:
    """
    将 task_observation 编码为 numpy 数组。

    固定维度设计:
    - max_agvs: 最大 AGV 数量 (padding)
    - max_tasks: 最大 Task 数量 (padding)
    - agv_dim: AGV 特征维度 = 5 (x, y, is_idle, util, finished_count)
    - task_dim: Task 特征维度 = 6 (dest_x, dest_y, urgency, wait_time, src_x, src_y)
    - pair_dim: Pairwise 特征维度 = 3 (distance, congestion, starvation)
    """

    def __init__(self, max_agvs: int = 16, max_tasks: int = 32):
        self.max_agvs = max_agvs
        self.max_tasks = max_tasks
        self.agv_dim = 5
        self.task_dim = 6
        self.pair_dim = 3

    def encode(self, obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """
        编码观察为 numpy 数组。

        Returns:
            {
                "agv_features": [max_agvs, agv_dim],
                "task_features": [max_tasks, task_dim],
                "pair_features": [max_agvs, max_tasks, pair_dim],
                "agv_mask": [max_agvs],  # True = 有效 AGV
                "task_mask": [max_tasks],  # True = 有效 Task
                "idle_mask": [max_agvs],  # True = 空闲 AGV
            }
        """
        agents = obs.get("agents", [])
        transfers = obs.get("pending_transfers", [])
        machines = obs.get("machines", [])
        env_timeline = obs.get("env_timeline", 0)

        from collections import Counter
        job_pending_count = Counter(t.job_id for t in transfers)

        # 机器位置映射
        machine_at = {}
        for m in machines:
            machine_at[m.location] = m

        # --- AGV 特征 ---
        agv_features = np.zeros((self.max_agvs, self.agv_dim), dtype=np.float32)
        agv_mask = np.zeros(self.max_agvs, dtype=bool)
        idle_mask = np.zeros(self.max_agvs, dtype=bool)

        for i, agent in enumerate(agents[:self.max_agvs]):
            agv_mask[i] = True
            agv_features[i, 0] = agent.pos[0] if agent.pos else 0  # x
            agv_features[i, 1] = agent.pos[1] if agent.pos else 0  # y
            agv_features[i, 2] = 1.0 if agent.current_task is None else 0.0  # is_idle
            # utilization
            total = agent.total_loaded_time + agent.total_empty_time + agent.total_idle_time
            agv_features[i, 3] = agent.total_loaded_time / max(total, 1)
            agv_features[i, 4] = float(len(agent.finished_tasks))  # finished_count
            if agent.current_task is None:
                idle_mask[i] = True

        # --- Task 特征 ---
        task_features = np.zeros((self.max_tasks, self.task_dim), dtype=np.float32)
        task_mask = np.zeros(self.max_tasks, dtype=bool)

        for j, task in enumerate(transfers[:self.max_tasks]):
            task_mask[j] = True
            task_features[j, 0] = task.destination[0] if task.destination else 0  # dest_x
            task_features[j, 1] = task.destination[1] if task.destination else 0  # dest_y
            task_features[j, 2] = float(job_pending_count.get(task.job_id, 0))  # urgency
            wait_time = max(0, env_timeline - (task.create_time if task.create_time >= 0 else task.ready_time))
            task_features[j, 3] = float(wait_time)  # wait_time
            task_features[j, 4] = task.source[0] if task.source else 0  # src_x
            task_features[j, 5] = task.source[1] if task.source else 0  # src_y

        # --- Pairwise 特征 ---
        pair_features = np.zeros((self.max_agvs, self.max_tasks, self.pair_dim), dtype=np.float32)

        all_agv_positions = [(a.id, a.pos) for a in agents]
        for i, agent in enumerate(agents[:self.max_agvs]):
            for j, task in enumerate(transfers[:self.max_tasks]):
                # distance
                pair_features[i, j, 0] = _manhattan(agent.pos, task.destination)

                # congestion at destination
                congestion = 0
                for other_id, other_pos in all_agv_positions:
                    if other_id != agent.id and _manhattan(other_pos, task.destination) < 5:
                        congestion += 1
                pair_features[i, j, 1] = float(congestion)

                # machine starvation
                dest_machine = machine_at.get(task.destination)
                starvation = 0.0
                if dest_machine is not None and dest_machine.current_op is None:
                    starvation = 1.0
                pair_features[i, j, 2] = starvation

        # 归一化
        agv_features = self._normalize(agv_features, agv_mask)
        task_features = self._normalize(task_features, task_mask)
        pair_features = self._normalize_pairs(pair_features, agv_mask, task_mask)

        return {
            "agv_features": agv_features,
            "task_features": task_features,
            "pair_features": pair_features,
            "agv_mask": agv_mask,
            "task_mask": task_mask,
            "idle_mask": idle_mask,
        }

    @staticmethod
    def _normalize(features: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """对有效行做 min-max 归一化"""
        valid = features[mask]
        if len(valid) == 0:
            return features
        for col in range(features.shape[1]):
            vals = valid[:, col]
            vmin, vmax = vals.min(), vals.max()
            if vmax > vmin:
                features[mask, col] = (vals - vmin) / (vmax - vmin)
        return features

    @staticmethod
    def _normalize_pairs(pairs: np.ndarray, agv_mask: np.ndarray, task_mask: np.ndarray) -> np.ndarray:
        """对有效 pair 做 min-max 归一化"""
        valid_pairs = pairs[agv_mask][:, task_mask, :]
        if len(valid_pairs) == 0 or valid_pairs.size == 0:
            return pairs
        flat = valid_pairs.reshape(-1, pairs.shape[2])
        for col in range(pairs.shape[2]):
            vals = flat[:, col]
            vmin, vmax = vals.min(), vals.max()
            if vmax > vmin:
                for i in range(pairs.shape[0]):
                    if agv_mask[i]:
                        for j in range(pairs.shape[1]):
                            if task_mask[j]:
                                pairs[i, j, col] = (pairs[i, j, col] - vmin) / (vmax - vmin)
        return pairs
