"""
自适应耦合分配器 (Adaptive Coupling Assigner)

核心思想：根据当前环境状态（拥塞程度、机器利用率、任务积压量）
动态调整各维度权重，实现上下文感知的任务分配。

当拥塞严重时 → 提高拥塞回避权重
当机器空闲多时 → 提高饥饿惩罚权重
当任务积压多时 → 提高紧急度和等待权重

这种自适应机制使分配器能够根据系统实时状态做出更优决策，
比固定权重策略更鲁棒。
"""

from typing import Dict, Any, List
from collections import Counter

from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Component.Assigner.template_assigner.assigner import Assigner
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask, Machine, AGV

try:
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def _manhattan(p1, p2):
    if p1 is None or p2 is None:
        return float('inf')
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


@AssignerFactory.register_solver("adaptive_coupling")
class AdaptiveCouplingAssigner(Assigner):
    """
    自适应耦合分配器

    在 CouplingHungarianAssigner 基础上增加动态权重调整：
    - 拥塞严重 → 提高 w_congestion
    - 机器空闲多 → 提高 w_starvation
    - 任务积压 → 提高 w_urgency 和 w_wait

    参数:
        base_w_*:    基础权重（在正常情况下的值）
        congestion_radius: 拥塞计算半径
    """

    def __init__(
        self,
        base_w_distance: float = 1.0,
        base_w_congestion: float = 2.0,
        base_w_starvation: float = 3.0,
        base_w_urgency: float = 2.0,
        base_w_wait: float = 1.5,
        congestion_radius: int = 5,
    ):
        self.base_w_distance = base_w_distance
        self.base_w_congestion = base_w_congestion
        self.base_w_starvation = base_w_starvation
        self.base_w_urgency = base_w_urgency
        self.base_w_wait = base_w_wait
        self.congestion_radius = congestion_radius

    def _compute_adaptive_weights(self, agents, machines, transfers, env_timeline):
        """根据环境状态动态调整权重"""
        w_d = self.base_w_distance
        w_c = self.base_w_congestion
        w_s = self.base_w_starvation
        w_u = self.base_w_urgency
        w_w = self.base_w_wait

        # 1. 拥塞程度: AGV密度（AGV数量 / 网格面积估算）
        n_agv = len(agents)
        if n_agv > 0:
            # 计算AGV间的平均距离
            positions = [a.pos for a in agents if a.pos is not None]
            if len(positions) > 1:
                total_dist = 0
                count = 0
                for i in range(len(positions)):
                    for j in range(i + 1, min(i + 5, len(positions))):  # 采样避免O(n²)
                        total_dist += _manhattan(positions[i], positions[j])
                        count += 1
                avg_dist = total_dist / max(count, 1)
                # 平均距离越小 → 拥堵越严重 → 提高拥塞权重
                if avg_dist < 4:
                    w_c *= 2.0
                elif avg_dist < 6:
                    w_c *= 1.5

        # 2. 机器饥饿程度: 空闲机器比例
        if machines:
            idle_machines = sum(1 for m in machines if m.current_op is None)
            idle_ratio = idle_machines / len(machines)
            if idle_ratio > 0.6:
                w_s *= 2.0  # 超过60%机器空闲 → 强烈优先送料
            elif idle_ratio > 0.3:
                w_s *= 1.5

        # 3. 任务积压程度
        if transfers:
            avg_wait = 0
            for t in transfers:
                wt = env_timeline - (t.create_time if t.create_time >= 0 else t.ready_time)
                avg_wait += max(0, wt)
            avg_wait /= len(transfers)

            if avg_wait > 20:
                w_u *= 1.5
                w_w *= 2.0
            elif avg_wait > 10:
                w_w *= 1.5

            # 任务/AGV 比率高 → 积压严重
            pending_per_agv = len(transfers) / max(n_agv, 1)
            if pending_per_agv > 3:
                w_u *= 1.3

        return w_d, w_c, w_s, w_u, w_w

    def plan(self, obs: Dict[str, Any]):
        agents: List[AGV] = obs.get("agents", [])
        machines: List[Machine] = obs.get("machines", [])
        transfers_to_assign: List[RoutingTask] = obs.get("pending_transfers", [])
        env_timeline = obs.get("env_timeline", 0)

        if not agents or not transfers_to_assign:
            assignments = {agent.id: None for agent in agents}
            return {"assignments": assignments, "pending_transfers": transfers_to_assign}

        idle_agents = [a for a in agents if a.current_task is None]
        if not idle_agents:
            assignments = {a.id: None for a in agents}
            return {"assignments": assignments, "pending_transfers": transfers_to_assign}

        n_agv = len(idle_agents)
        n_task = len(transfers_to_assign)

        # ---- 动态权重计算 ----
        w_d, w_c, w_s, w_u, w_w = self._compute_adaptive_weights(
            agents, machines, transfers_to_assign, env_timeline
        )

        # ---- 预计算特征 ----
        all_agv_positions = [(a.id, a.pos) for a in agents]

        machine_at = {}
        for m in machines:
            machine_at[m.location] = m

        job_pending_count = Counter(t.job_id for t in transfers_to_assign)

        # ---- 收集原始特征值 ----
        raw_distances = []
        raw_congestions = []
        raw_starvations = []
        raw_urgencies = []
        raw_waits = []

        for i, agent in enumerate(idle_agents):
            for j, task in enumerate(transfers_to_assign):
                dist = _manhattan(agent.pos, task.destination)
                raw_distances.append(dist)

                congestion = 0
                for other_id, other_pos in all_agv_positions:
                    if other_id != agent.id and _manhattan(other_pos, task.destination) < self.congestion_radius:
                        congestion += 1
                raw_congestions.append(float(congestion))

                starvation_score = 0.0
                dest_machine = machine_at.get(task.destination)
                if dest_machine is not None:
                    if dest_machine.current_op is None:
                        starvation_score += 1.0
                        if not dest_machine.history_ops:
                            starvation_score += 0.5
                raw_starvations.append(starvation_score)

                urgency = job_pending_count.get(task.job_id, 0)
                raw_urgencies.append(float(urgency))

                wait_time = max(0, env_timeline - (task.create_time if task.create_time >= 0 else task.ready_time))
                raw_waits.append(float(wait_time))

        def _normalize(values):
            min_v = min(values) if values else 0
            max_v = max(values) if values else 1
            if max_v == min_v:
                return [0.0] * len(values)
            return [(v - min_v) / (max_v - min_v) for v in values]

        norm_d = _normalize(raw_distances)
        norm_c = _normalize(raw_congestions)
        norm_s = _normalize(raw_starvations)
        norm_u = _normalize(raw_urgencies)
        norm_w = _normalize(raw_waits)

        # ---- 构建代价矩阵 ----
        cost_matrix = [[0.0] * n_task for _ in range(n_agv)]
        idx = 0
        for i in range(n_agv):
            for j in range(n_task):
                cost = (
                    w_d * norm_d[idx]
                    + w_c * norm_c[idx]
                    - w_s * norm_s[idx]
                    - w_u * norm_u[idx]
                    - w_w * norm_w[idx]
                )
                cost_matrix[i][j] = cost
                idx += 1

        # ---- 求解最优匹配 ----
        if HAS_SCIPY and n_agv > 1 and n_task > 1:
            cost = np.array(cost_matrix, dtype=np.float64)
            row_ind, col_ind = linear_sum_assignment(cost)
            matched_pairs = list(zip(row_ind, col_ind))
        else:
            matched_pairs = self._greedy_match(cost_matrix, n_agv, n_task)

        # ---- 构建结果 ----
        assignments = {a.id: None for a in agents}
        assigned_task_indices = set()

        for agv_idx, task_idx in matched_pairs:
            if agv_idx < n_agv and task_idx < n_task:
                assignments[idle_agents[agv_idx].id] = transfers_to_assign[task_idx]
                assigned_task_indices.add(task_idx)

        remaining = [t for i, t in enumerate(transfers_to_assign) if i not in assigned_task_indices]

        return {"assignments": assignments, "pending_transfers": remaining}

    @staticmethod
    def _greedy_match(cost_matrix, n_agv, n_task):
        used_agvs = set()
        used_tasks = set()
        pairs = []

        edges = []
        for i in range(n_agv):
            for j in range(n_task):
                edges.append((cost_matrix[i][j], i, j))
        edges.sort()

        for cost, i, j in edges:
            if i not in used_agvs and j not in used_tasks:
                pairs.append((i, j))
                used_agvs.add(i)
                used_tasks.add(j)
                if len(pairs) == min(n_agv, n_task):
                    break

        return pairs
