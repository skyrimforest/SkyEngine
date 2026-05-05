"""
最近距离任务分配器
为每个空闲 AGV 分配距离最近的任务 (基于 AGV → task.destination 曼哈顿距离)
"""

from typing import Dict, Any, List
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Component.Assigner.template_assigner.assigner import Assigner
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask, Machine, AGV


def _manhattan(p1, p2):
    if p1 is None or p2 is None:
        return float('inf')
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


@AssignerFactory.register_solver("nearest")
class NearestAssigner(Assigner):
    """
    AGV-中心贪心最近距离分配器
    遍历每个空闲 AGV，选择 destination 距离最近的任务
    """

    def plan(self, obs: Dict[str, Any]):
        agents: List[AGV] = obs.get("agents", [])
        transfers_to_assign: List[RoutingTask] = obs.get("pending_transfers", [])

        if not agents or not transfers_to_assign:
            assignments = {agent.id: None for agent in agents}
            return {"assignments": assignments, "pending_transfers": transfers_to_assign}

        available_tasks = transfers_to_assign.copy()
        assignments = {}

        for agent in agents:
            if agent.current_task is not None:
                assignments[agent.id] = None
                continue

            if not available_tasks:
                assignments[agent.id] = None
                continue

            # 选距离 AGV → destination 最近的任务
            agent_pos = agent.pos
            nearest_task = min(
                available_tasks,
                key=lambda t: _manhattan(agent_pos, t.destination)
            )
            available_tasks.remove(nearest_task)
            assignments[agent.id] = nearest_task

        return {"assignments": assignments, "pending_transfers": available_tasks}
