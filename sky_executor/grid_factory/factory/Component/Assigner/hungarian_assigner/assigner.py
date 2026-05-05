"""
匈牙利算法最优匹配分配器

使用 scipy.optimize.linear_sum_assignment 实现全局最优匹配
最小化所有 AGV→task 的总曼哈顿距离
这是单步最优匹配的上界 baseline

如果没有 scipy，自动退化为贪心匹配
"""

from typing import Dict, Any, List
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Component.Assigner.template_assigner.assigner import Assigner
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask, Machine, AGV

try:
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def _manhattan(p1, p2):
    if p1 is None or p2 is None:
        return float('inf')
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


@AssignerFactory.register_solver("hungarian")
class HungarianAssigner(Assigner):
    """
    匈牙利算法最优匹配分配器
    构建代价矩阵 (AGV × Task)，求全局最优一对一匹配
    """

    def plan(self, obs: Dict[str, Any]):
        agents: List[AGV] = obs.get("agents", [])
        transfers_to_assign: List[RoutingTask] = obs.get("pending_transfers", [])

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
        n_match = min(n_agv, n_task)

        # 构建代价矩阵
        cost_matrix = [[0] * n_task for _ in range(n_agv)]
        for i, agent in enumerate(idle_agents):
            for j, task in enumerate(transfers_to_assign):
                cost_matrix[i][j] = _manhattan(agent.pos, task.destination)

        if HAS_SCIPY and n_agv > 1 and n_task > 1:
            # 匈牙利算法求最优匹配
            import numpy as np
            cost = np.array(cost_matrix, dtype=np.float64)
            row_ind, col_ind = linear_sum_assignment(cost)
            matched_pairs = list(zip(row_ind, col_ind))
        else:
            # 无 scipy 或只有 1 个 AGV/Task，退化为贪心
            matched_pairs = self._greedy_match(cost_matrix, n_agv, n_task)

        # 构建结果
        assignments = {a.id: None for a in agents}
        assigned_task_indices = set()

        for agv_idx, task_idx in matched_pairs:
            if agv_idx < n_agv and task_idx < n_task:
                assignments[idle_agents[agv_idx].id] = transfers_to_assign[task_idx]
                assigned_task_indices.add(task_idx)

        # 剩余未分配的任务
        remaining = [t for i, t in enumerate(transfers_to_assign) if i not in assigned_task_indices]

        return {"assignments": assignments, "pending_transfers": remaining}

    @staticmethod
    def _greedy_match(cost_matrix, n_agv, n_task):
        """贪心匹配 (scipy 不可用时的 fallback)"""
        used_agvs = set()
        used_tasks = set()
        pairs = []

        # 收集所有 (cost, agv, task) 三元组，按代价排序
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
