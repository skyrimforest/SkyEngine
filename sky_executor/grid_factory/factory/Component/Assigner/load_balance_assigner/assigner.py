"""
负载均衡任务分配器
优先为任务完成数少的 AGV 分配任务，同时选距离最近的任务
"""

from typing import Dict, Any, List
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Component.Assigner.template_assigner.assigner import Assigner
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask, Machine, AGV


def _manhattan(p1, p2):
    if p1 is None or p2 is None:
        return float('inf')
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


@AssignerFactory.register_solver("load_balance")
class LoadBalanceAssigner(Assigner):
    """
    负载均衡 + 最近距离分配器
    按已完成任务数排序 AGV (少的优先)，每个 AGV 选距离最近的任务
    """

    def plan(self, obs: Dict[str, Any]):
        agents: List[AGV] = obs.get("agents", [])
        transfers_to_assign: List[RoutingTask] = obs.get("pending_transfers", [])

        if not agents or not transfers_to_assign:
            assignments = {agent.id: None for agent in agents}
            return {"assignments": assignments, "pending_transfers": transfers_to_assign}

        available_tasks = transfers_to_assign.copy()
        assignments = {}

        # 按已完成任务数排序 AGV (负载少的优先分配)
        idle_agents = [a for a in agents if a.current_task is None]
        idle_agents.sort(
            key=lambda a: len(a.finished_tasks) if hasattr(a, 'finished_tasks') else 0
        )

        for agent in idle_agents:
            if not available_tasks:
                assignments[agent.id] = None
                continue

            # 选距离最近的任务
            agent_pos = agent.pos
            nearest_task = min(
                available_tasks,
                key=lambda t: _manhattan(agent_pos, t.destination)
            )
            available_tasks.remove(nearest_task)
            assignments[agent.id] = nearest_task

        # 非 idle 的 AGV
        for agent in agents:
            if agent.id not in assignments:
                assignments[agent.id] = None

        return {"assignments": assignments, "pending_transfers": available_tasks}
