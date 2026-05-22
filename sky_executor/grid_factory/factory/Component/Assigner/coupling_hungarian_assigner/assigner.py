"""
耦合感知匈牙利分配器 (Coupling-Aware Hungarian Assigner)

核心思想：将 FJSP-MAPF 耦合层的多维信息融合到代价矩阵中，
通过匈牙利算法求全局最优匹配，同时考虑：

1. **运输距离** (Transport Distance) — AGV到任务目的地的曼哈顿距离
2. **机器饥饿惩罚** (Machine Starvation Penalty) — 目标机器空闲/队列空时优先
3. **拥塞回避** (Congestion Avoidance) — 目标区域AGV密度惩罚
4. **作业紧急度** (Job Urgency / MWKR) — 剩余工序多的Job优先
5. **任务等待时间** (Task Waiting Time) — 长时间等待的任务优先

代价公式:
  cost(agv, task) = w_d × norm(distance)
                  + w_c × norm(congestion)
                  - w_s × starvation_bonus   (饥饿机器优先 → 减少代价)
                  - w_u × urgency_bonus      (紧急任务优先 → 减少代价)
                  - w_w × wait_bonus         (等待久的任务优先 → 减少代价)

各项先归一化到 [0,1]，再通过权重加权和。匈牙利算法保证全局最优匹配。

参考文献:
  - Li et al. (2026) 三层框架: DQN调度 → 任务分配 → PBS路径规划
  - DDQN-MCTS (2025) FJSP-AGV 联合优化
  - MWKR 调度理论
"""

from typing import Dict, Any, List, Optional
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


@AssignerFactory.register_solver("coupling_hungarian")
class CouplingHungarianAssigner(Assigner):
    """
    耦合感知匈牙利分配器

    将 FJSP 调度信息（机器状态、Job紧急度）和 MAPF 信息（AGV拥塞）
    融合到匈牙利算法的代价矩阵中，实现全局最优的任务-AGV匹配。

    参数:
        w_distance:      运输距离权重
        w_congestion:    拥塞惩罚权重
        w_starvation:    机器饥饿奖励权重（越大越优先给空闲机器送料）
        w_urgency:       Job紧急度奖励权重（越大越优先完成剩余工序多的Job）
        w_wait:          任务等待时间奖励权重（越大越优先分配等待久的任务）
        congestion_radius: 拥塞计算半径
    """

    def __init__(
        self,
        w_distance: float = 1.0,
        w_congestion: float = 2.0,
        w_starvation: float = 3.0,
        w_urgency: float = 2.0,
        w_wait: float = 1.5,
        congestion_radius: int = 5,
    ):
        self.w_distance = w_distance
        self.w_congestion = w_congestion
        self.w_starvation = w_starvation
        self.w_urgency = w_urgency
        self.w_wait = w_wait
        self.congestion_radius = congestion_radius

    def plan(self, obs: Dict[str, Any]):
        agents: List[AGV] = obs.get("agents", [])
        machines: List[Machine] = obs.get("machines", [])
        transfers_to_assign: List[RoutingTask] = obs.get("pending_transfers", [])
        env_timeline = obs.get("env_timeline", 0)

        if not agents or not transfers_to_assign:
            assignments = {agent.id: None for agent in agents}
            return {"assignments": assignments, "pending_transfers": transfers_to_assign}

        # 收集空闲 AGV
        idle_agents = [a for a in agents if a.current_task is None]
        if not idle_agents:
            assignments = {a.id: None for a in agents}
            return {"assignments": assignments, "pending_transfers": transfers_to_assign}

        n_agv = len(idle_agents)
        n_task = len(transfers_to_assign)

        # ---- 预计算特征 ----

        # 1. AGV位置 → 用于拥塞计算
        all_agv_positions = [(a.id, a.pos) for a in agents]

        # 2. 机器状态映射: location → Machine
        machine_at = {}
        for m in machines:
            machine_at[m.location] = m

        # 3. Job紧急度: 每个Job的剩余任务数 (MWKR)
        job_pending_count = Counter(t.job_id for t in transfers_to_assign)
        if job_pending_count:
            max_urgency = max(job_pending_count.values())
        else:
            max_urgency = 1

        # 4. 最大等待时间 (用于归一化)
        max_wait = 1.0
        for t in transfers_to_assign:
            wt = env_timeline - (t.create_time if t.create_time >= 0 else t.ready_time)
            if wt > max_wait:
                max_wait = wt

        # ---- 构建多维度代价矩阵 ----
        # cost_matrix[i][j] = AGV i 执行 Task j 的综合代价
        cost_matrix = [[0.0] * n_task for _ in range(n_agv)]

        # 先收集各项的原始值用于归一化
        raw_distances = []
        raw_congestions = []
        raw_starvations = []
        raw_urgencies = []
        raw_waits = []

        for i, agent in enumerate(idle_agents):
            for j, task in enumerate(transfers_to_assign):
                dist = _manhattan(agent.pos, task.destination)
                raw_distances.append(dist)

                # 拥塞: 任务目的地附近的AGV数
                congestion = 0
                for other_id, other_pos in all_agv_positions:
                    if other_id != agent.id and _manhattan(other_pos, task.destination) < self.congestion_radius:
                        congestion += 1
                raw_congestions.append(float(congestion))

                # 机器饥饿: 目的地机器是否空闲且队列为空
                starvation_score = 0.0
                dest_machine = machine_at.get(task.destination)
                if dest_machine is not None:
                    if dest_machine.current_op is None:
                        starvation_score += 1.0  # 机器完全空闲
                        if not dest_machine.history_ops:
                            starvation_score += 0.5  # 从未工作过（更饥饿）
                raw_starvations.append(starvation_score)

                # Job紧急度
                urgency = job_pending_count.get(task.job_id, 0)
                raw_urgencies.append(float(urgency))

                # 任务等待时间
                wait_time = max(0, env_timeline - (task.create_time if task.create_time >= 0 else task.ready_time))
                raw_waits.append(float(wait_time))

        # 归一化函数: 线性归一化到 [0, 1]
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

        # 构建最终代价矩阵
        idx = 0
        for i in range(n_agv):
            for j in range(n_task):
                # 距离和拥塞是正代价（越大越不好）
                # 饥饿奖励、紧急度奖励、等待奖励是负代价（越大越优先 → 减少代价）
                cost = (
                    self.w_distance * norm_d[idx]
                    + self.w_congestion * norm_c[idx]
                    - self.w_starvation * norm_s[idx]
                    - self.w_urgency * norm_u[idx]
                    - self.w_wait * norm_w[idx]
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
        """贪心匹配 (scipy 不可用时的 fallback)"""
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
