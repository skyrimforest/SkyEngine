"""
最少拥堵任务分配器
综合考虑距离和目标区域附近的 AGV 密度，避免把多个 AGV 派往同一区域
"""

from typing import Dict, Any, List
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Component.Assigner.template_assigner.assigner import Assigner
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask, Machine, AGV


def _manhattan(p1, p2):
    if p1 is None or p2 is None:
        return float('inf')
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


@AssignerFactory.register_solver("least_congestion")
class LeastCongestionAssigner(Assigner):
    """
    拥堵感知任务分配器
    score = AGV→dest距离 + congestion_weight × dest附近AGV数
    """

    def __init__(self, congestion_weight: float = 3.0, congestion_radius: int = 5):
        self.congestion_weight = congestion_weight
        self.congestion_radius = congestion_radius

    def plan(self, obs: Dict[str, Any]):
        agents: List[AGV] = obs.get("agents", [])
        transfers_to_assign: List[RoutingTask] = obs.get("pending_transfers", [])

        if not agents or not transfers_to_assign:
            assignments = {agent.id: None for agent in agents}
            return {"assignments": assignments, "pending_transfers": transfers_to_assign}

        # 预计算所有 AGV 位置 (包括正在执行任务的)
        all_agv_positions = [(a.id, a.pos) for a in agents]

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

            def calc_score(task: RoutingTask, _agv_id=agent.id, _agv_pos=agent_pos):
                dest = task.destination
                distance = _manhattan(_agv_pos, dest)

                # 计算 destination 附近的其他 AGV 数量
                congestion = 0
                for other_id, other_pos in all_agv_positions:
                    if other_id != _agv_id:
                        if _manhattan(other_pos, dest) < self.congestion_radius:
                            congestion += 1

                return distance + self.congestion_weight * congestion

            best_task = min(available_tasks, key=calc_score)
            available_tasks.remove(best_task)
            assignments[agent.id] = best_task

        return {"assignments": assignments, "pending_transfers": available_tasks}
