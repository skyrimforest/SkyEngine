# 从可行解中随机抽一个分配给当前的agent

import random
from typing import Dict, Any, List

from sky_executor.grid_factory.factory.grid_factory_env.Component.Assigner.assigner_factory import (
    AssignerFactory,
)
from sky_executor.grid_factory.factory.grid_factory_env.Component.Assigner.template_assigner.assigner import (
    Assigner,
)
from sky_executor.grid_factory.factory.grid_factory_env.Utils.structure import (
    RoutingTask,
    Machine,
)


@AssignerFactory.register_solver("random")
class RandomAssigner(Assigner):
    def plan(self, obs: Dict[str, Any]):
        """
        随机任务分配器
        -------------------
        输入:
            obs: 环境观测信息，包括：
                {
                    "pending_transfers": list[RoutingTask],
                    "machines": list[Machine],
                    "agents": list[AGV],  # 每个AGV对象至少应有 id 或 agv_id 字段
                }

        输出:
            assignments: list[dict]
                [
                    {
                        "agv_id": int,
                        "task": RoutingTask 或 None
                    },
                ]
            pending_transfers:list[RoutingTask]
        """
        agents = obs.get("agents", [])
        machines: List[Machine] = obs.get("machines", [])
        transfers_to_assign: List[RoutingTask] = obs.get("pending_transfers", [])

        if not agents:
            return None

        # 为防止重复分配，同步维护一份待分配池
        available_tasks = transfers_to_assign.copy()
        assignments = {}
        print(f"当前的任务池{available_tasks}")
        for agent in agents:
            agv_id = agent.id
            if not available_tasks:
                # 没任务可分配
                assignments[agv_id] = None
                continue

            # 随机选取一个任务
            task = random.choice(available_tasks)
            available_tasks.remove(task)
            # 随机选取一个机器
            task.destination = random.choice(machines).location
            # todo:根据更新的destination,告知列表中的所有后续任务的task,更改其source 修改为后续执行
            assignments[agv_id] = task
        actions = {"assignments": assignments, "pending_transfers": available_tasks}
        print(f"当前的动作{actions}")
        return actions
