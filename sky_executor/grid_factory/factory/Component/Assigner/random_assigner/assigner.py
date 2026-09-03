# 从可行解中随机抽一个分配给当前的agent

import random
from typing import Dict, Any, List

from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import (
    AssignerFactory,
)
from sky_executor.grid_factory.factory.Component.Assigner.template_assigner.assigner import (
    Assigner,
)
from sky_executor.grid_factory.factory.Utils.structure import (
    RoutingTask,
    Machine,
)


@AssignerFactory.register_solver("random")
class RandomAssigner(Assigner):
    STATE_SCHEMA_VERSION = "skycausal.random-assigner-state.v1"

    def __init__(self, seed: int = 42):
        self.seed = int(seed)
        self._rng = random.Random(self.seed)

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
            actions: 包含分配结果的字典，格式如下：{
                assignments: list[dict] # 当前已分配的job
                        [{
                            "agv_id": int,
                            "task": RoutingTask 或 None
                        }],
            pending_transfers:list[RoutingTask]  # 剩余的job
            }
        """
        agents = obs.get("agents", [])
        machines: List[Machine] = obs.get("machines", [])
        transfers_to_assign: List[RoutingTask] = obs.get("pending_transfers", [])

        if not agents:
            return None

        # 安全检查：确保 machines 列表不为空（修复"Cannot choose from an empty sequence"错误）
        if not machines:
            assignments = {agent.id: None for agent in agents}
            return {
                "assignments": assignments,
                "pending_transfers": transfers_to_assign,
            }

        # 为防止重复分配，同步维护一份待分配池
        available_tasks = transfers_to_assign.copy()
        assignments = {}
        for agent in agents:
            agv_id = agent.id
            if not available_tasks:
                # 没任务可分配
                assignments[agv_id] = None
                continue
            elif agent.current_task is not None:
                # 当前任务不为空，无法分配新任务
                assignments[agv_id] = None
                continue
            # 随机选取一个任务
            task = self._rng.choice(available_tasks)
            available_tasks.remove(task)
            assignments[agv_id] = task
        actions = {"assignments": assignments, "pending_transfers": available_tasks}
        return actions

    def get_state(self) -> dict:
        return {
            "schema_version": self.STATE_SCHEMA_VERSION,
            "seed": self.seed,
            "rng_state": self._rng.getstate(),
        }

    def set_state(self, state: dict) -> None:
        if state.get("schema_version") != self.STATE_SCHEMA_VERSION:
            raise ValueError(
                "unsupported random assigner state schema: "
                f"{state.get('schema_version')!r}"
            )
        self.seed = int(state["seed"])
        self._rng = random.Random()
        self._rng.setstate(state["rng_state"])
