"""
SJT (Shortest Job Transport) 最短运输优先分配器

策略：优先完成运输距离最短的任务，减少 AGV 在途时间
- 计算每个任务的预估运输距离: source → destination (曼哈顿)
- 运输距离短的任务优先分配给最近的 AGV

类比调度理论中的 SPT (Shortest Processing Time)：
SPT 最小化平均完成时间，SJT 最小化平均运输完成时间
"""

from typing import Dict, Any, List
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Component.Assigner.template_assigner.assigner import Assigner
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask, Machine, AGV


def _manhattan(p1, p2):
    if p1 is None or p2 is None:
        return float('inf')
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


@AssignerFactory.register_solver("sjt")
class SJTAssigner(Assigner):
    """
    SJT 最短运输优先分配器
    任务按运输距离排序 (短距离优先)，每个任务分配给最近的空闲 AGV
    """

    def plan(self, obs: Dict[str, Any]):
        agents: List[AGV] = obs.get("agents", [])
        transfers_to_assign: List[RoutingTask] = obs.get("pending_transfers", [])

        if not agents or not transfers_to_assign:
            assignments = {agent.id: None for agent in agents}
            return {"assignments": assignments, "pending_transfers": transfers_to_assign}

        # 按运输距离排序 (source → destination)
        # depot 任务 (source=(-1,0)) 的运输距离用 AGV→dest 估计，设一个较小的固定值
        def transport_distance(task: RoutingTask):
            src = task.source
            dst = task.destination
            if src and len(src) == 2 and src[0] < 0:
                # depot 任务，运输距离用一个较小值使其优先
                return 0
            return _manhattan(src, dst)

        sorted_tasks = sorted(transfers_to_assign, key=transport_distance)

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
