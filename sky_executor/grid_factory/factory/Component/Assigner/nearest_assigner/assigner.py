"""
最近距离任务分配器
为每个空闲 AGV 分配距离最近的任务 (基于 AGV → task.destination 曼哈顿距离)
"""

from typing import Dict, Any, List
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
from sky_executor.grid_factory.factory.Component.Assigner.template_assigner.assigner import Assigner
from sky_executor.grid_factory.factory.Utils.feature_extractor import FeatureExtractor


@AssignerFactory.register_solver("nearest")
class NearestAssigner(Assigner):
    """
    AGV-中心贪心最近距离分配器
    遍历每个空闲 AGV，选择 destination 距离最近的任务
    """

    def __init__(self):
        self._extractor = FeatureExtractor()
        self.weights = {"distance": 1.0}

    def plan(self, obs: Dict[str, Any]):
        agents: List = obs.get("agents", [])

        features = self._extractor.extract(obs)
        idle_agents = features["idle_agents"]
        transfers = features["transfers"]

        if not idle_agents or not transfers:
            assignments = {agent.id: None for agent in agents}
            return {"assignments": assignments, "pending_transfers": transfers}

        cost_matrix = FeatureExtractor.compute_cost_matrix(
            features["raw_features"], self.weights
        )

        assignments, remaining = self.greedy_assign(
            cost_matrix, agents, idle_agents, transfers
        )
        return {"assignments": assignments, "pending_transfers": remaining}
