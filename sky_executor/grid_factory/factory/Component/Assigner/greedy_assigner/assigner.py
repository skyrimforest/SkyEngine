"""
贪心复合任务分配器
综合考虑距离 + 任务等待时间，为每个空闲 AGV 选择最优任务

评分公式: score = distance_to_dest - α * wait_time
优先选择距离近且等待久的任务
"""

from typing import Dict, Any, List
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Component.Assigner.template_assigner.assigner import Assigner
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask, Machine, AGV


def _manhattan(p1, p2):
    if p1 is None or p2 is None:
        return float('inf')
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


@AssignerFactory.register_solver("greedy")
class GreedyAssigner(Assigner):
    """
    贪心复合分配器
    综合距离和等待时间的加权和，选择最优 task-AGV 对
    """

    def __init__(self, wait_weight: float = 0.5):
        self.wait_weight = wait_weight

    def plan(self, obs: Dict[str, Any]):
        agents: List[AGV] = obs.get("agents", [])
        machines = obs.get("machines", [])
        transfers_to_assign: List[RoutingTask] = obs.get("pending_transfers", [])
        env_timeline = obs.get("env_timeline", 0)

        if not agents or not transfers_to_assign:
            assignments = {agent.id: None for agent in agents}
            return {"assignments": assignments, "pending_transfers": transfers_to_assign}

        available_tasks = transfers_to_assign.copy()
        assignments = {}

        # 收集空闲 AGV
        idle_agents = [a for a in agents if a.current_task is None]

        for agent in idle_agents:
            if not available_tasks:
                break

            agent_pos = agent.pos
            best_task = min(
                available_tasks,
                key=lambda t: (
                    _manhattan(agent_pos, t.destination)
                    - self.wait_weight * max(0, env_timeline - (t.create_time if t.create_time >= 0 else t.ready_time))
                )
            )
            available_tasks.remove(best_task)
            assignments[agent.id] = best_task

        # 非 idle 的 AGV 标记为 None
        for agent in agents:
            if agent.id not in assignments:
                assignments[agent.id] = None

        return {"assignments": assignments, "pending_transfers": available_tasks}
