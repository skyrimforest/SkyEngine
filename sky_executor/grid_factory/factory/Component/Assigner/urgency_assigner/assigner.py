"""
紧急度优先任务分配器 (MWKR-style)

策略：优先分配"剩余工作最多"的 Job 的运输任务
- 统计每个 Job 在待分配列表中的任务数作为剩余工作量的估计
- 同等紧急度时，选距离最近的

调度理论中的 MWKR (Most Work Remaining) 原则应用于运输层：
优先完成剩余工序多的 Job，减少在制品 (WIP) 积压
"""

from typing import Dict, Any, List
from collections import Counter
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Component.Assigner.template_assigner.assigner import Assigner
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask, Machine, AGV


def _manhattan(p1, p2):
    if p1 is None or p2 is None:
        return float('inf')
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


@AssignerFactory.register_solver("urgency")
class UrgencyAssigner(Assigner):
    """
    MWKR 紧急度分配器
    优先为剩余工作多的 Job 运输，距离作为 tiebreaker
    """

    def __init__(self, distance_weight: float = 0.3):
        self.distance_weight = distance_weight

    def plan(self, obs: Dict[str, Any]):
        agents: List[AGV] = obs.get("agents", [])
        transfers_to_assign: List[RoutingTask] = obs.get("pending_transfers", [])

        if not agents or not transfers_to_assign:
            assignments = {agent.id: None for agent in agents}
            return {"assignments": assignments, "pending_transfers": transfers_to_assign}

        # 统计每个 Job 的剩余运输任务数 (MWKR 估计)
        job_pending_count = Counter(t.job_id for t in transfers_to_assign)

        available_tasks = transfers_to_assign.copy()
        assignments = {}

        for agent in agents:
            if agent.current_task is not None:
                assignments[agent.id] = None
                continue

            if not available_tasks:
                assignments[agent.id] = None
                continue

            agent_pos = agent.pos

            # 评分：紧急度越高越好 (负号)，距离越近越好
            # score = -urgency + distance_weight * distance
            # 越小越好 → 选 score 最小的
            def score_task(task: RoutingTask, _pos=agent_pos):
                urgency = job_pending_count.get(task.job_id, 0)
                distance = _manhattan(_pos, task.destination)
                return -urgency + self.distance_weight * distance

            best_task = min(available_tasks, key=score_task)
            available_tasks.remove(best_task)
            assignments[agent.id] = best_task

        return {"assignments": assignments, "pending_transfers": available_tasks}
