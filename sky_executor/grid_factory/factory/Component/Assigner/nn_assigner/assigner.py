"""
神经网络任务分配器
为每个空闲 AGV 分配任务，保证NN格式的输入输出。
此处进行特征提取,并调用NN进行预测,根据NN的输出结果转译为系统可读的分配结果。
"""

from random import random
from typing import Dict, Any, List
from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import (
    AssignerFactory,
)
from sky_executor.grid_factory.factory.Component.Assigner.template_assigner.assigner import (
    Assigner,
)
from sky_executor.grid_factory.factory.Utils.structure import RoutingTask, Machine, AGV
from sky_executor.grid_factory.factory.Utils.feature_extractor import FeatureExtractor


def _manhattan(p1, p2):
    if p1 is None or p2 is None:
        return float("inf")
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


@AssignerFactory.register_solver("nn")
class NeuralNetworkAssigner(Assigner):
    """
    AGV-神经网络格式的分配器
    -------------------
    输入:
        obs: 环境观测信息，包括：
            {
                "pending_transfers": list[RoutingTask],
                "machines": list[Machine],
                "agents": list[AGV],  # 每个AGV对象至少应有 id 或 agv_id 字段
                "map": list[list[int]],  # 把地图信息上移,让任务分配时也能考虑到map的特征。

            }

    输出:
        actions: 包含分配结果的字典，格式如下：
            {
                "assignments": list[dict] # 当前已分配的job
                        [{
                            "agv_id": int,
                            "task": RoutingTask 或 None
                        }],
                "pending_transfers": list[RoutingTask]  # 剩余的job
            }
    """

    def plan(self, obs: Dict[str, Any]):
        agents: List[AGV] = obs.get("agents", [])
        transfers_to_assign: List[RoutingTask] = obs.get("pending_transfers", [])

        if not agents or not transfers_to_assign:
            assignments = {agent.id: None for agent in agents}
            return {
                "assignments": assignments,
                "pending_transfers": transfers_to_assign,
            }

        available_tasks = transfers_to_assign.copy()
        assignments = {}

        features_extractor = FeatureExtractor()
        raw_result = features_extractor.extract_raw(obs)
        nn_input = features_extractor._prepare_nn_input(raw_result)

        def nn(nn_input):
            import os
            import torch
            from sky_executor.grid_factory.factory.Utils.model.assigner_model import AssignerNet

            model_path = os.getenv("NN_MODEL_PATH", "nn_model.pth")
            model = AssignerNet()
            if os.path.exists(model_path):
                state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
                model.load_state_dict(state_dict)
            model.eval()

            with torch.no_grad():
                # 使用 score_matrix 便捷方法，直接输出 [n_idle, n_task]
                score_mat = model.score_matrix(
                    nn_input["agv_feat"],
                    nn_input["task_feat"],
                    nn_input["pair_feat"],
                    nn_input["env_stats"],
                )
            return score_mat

        nn_output = nn(nn_input)

        assignments, available_tasks = (
            features_extractor._translate_nn_output_to_assignments(
                nn_output, agents, available_tasks, assignments
            )
        )

        return {"assignments": assignments, "pending_transfers": available_tasks}
