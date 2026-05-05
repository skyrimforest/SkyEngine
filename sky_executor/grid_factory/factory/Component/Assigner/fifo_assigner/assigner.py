"""
FIFO 先到先服务分配器

按任务创建时间 (create_time) 排序，最早的任务优先分配
分配时为每个任务选距离最近的空闲 AGV

这是调度理论中最简单也最常用的公平策略
"""

from typing import Dict, Any, List
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Component.Assigner.template_assigner.assigner import Assigner
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask, Machine, AGV


def _manhattan(p1, p2):
    if p1 is None or p2 is None:
        return float('inf')
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


@AssignerFactory.register_solver("fifo")
class FIFOAssigner(Assigner):
    """
    FIFO 任务分配器
    任务按 create_time 排序，每个任务分配给最近的空闲 AGV
    """

    def plan(self, obs: Dict[str, Any]):
        agents: List[AGV] = obs.get("agents", [])
        transfers_to_assign: List[RoutingTask] = obs.get("pending_transfers", [])

        if not agents or not transfers_to_assign:
            assignments = {agent.id: None for agent in agents}
            return {"assignments": assignments, "pending_transfers": transfers_to_assign}

        # 按 create_time 排序 (最早的优先)
        sorted_tasks = sorted(
            transfers_to_assign,
            key=lambda t: t.create_time if t.create_time >= 0 else t.ready_time
        )

        # 收集空闲 AGV，按距离可动态选择
        idle_agents = [a for a in agents if a.current_task is None]

        assignments = {a.id: None for a in agents}
        remaining_tasks = []

        for task in sorted_tasks:
            if not idle_agents:
                remaining_tasks.append(task)
                continue

            # 选距离最近的空闲 AGV
            best_agent = min(
                idle_agents,
                key=lambda a: _manhattan(a.pos, task.destination)
            )
            assignments[best_agent.id] = task
            idle_agents.remove(best_agent)

        return {"assignments": assignments, "pending_transfers": remaining_tasks}
