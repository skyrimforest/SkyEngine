from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import (
    RouteSolverFactory,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.template_solver.route_solver import (
    RouteSolver,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.gpt_solver.gpt_models.gpt.inference import (
    MAPFGPTInference,
    MAPFGPTInferenceConfig,
)


@RouteSolverFactory.register_solver("mapf_gpt")
class MAPFGPTRouteSolver(RouteSolver):
    def __init__(self, model_path="weights/model-6M.pt", device="cuda"):
        super().__init__()

        # 初始化MAPF-GPT模型
        cfg = MAPFGPTInferenceConfig(path_to_weights=model_path, device=device)
        self.gpt_inference = MAPFGPTInference(cfg)
        self.device = device

    def plan(self, obs, transfer_requests=None):
        """
        obs: SkyEngine环境观测
        返回: 每个AGV的动作列表
        """
        # 1. 转换观测格式
        converted_obs = self._convert_observations(obs)

        # 2. 调用MAPF-GPT推理
        actions = self.gpt_inference.act(converted_obs)

        # 3. 返回动作（需要适配SkyEngine格式）
        return self._adapt_actions(actions)

    def _convert_observations(self, obs):
        """将SkyEngine观测转换为MAPF-GPT格式"""
        # 构造: list[dict] 每个智能体一个obs dict
        converted = []
        for agv_id, obs_data in enumerate(obs.get("agent_observation", [])):
            converted.append(
                {
                    "global_xy": tuple(obs_data["position"]),
                    "global_target_xy": tuple(obs_data["target"]),
                    "global_obstacles": obs_data["obstacles"],
                }
            )
        return converted

    def _adapt_actions(self, actions):
        """调整动作格式以匹配SkyEngine"""
        return [int(a) for a in actions]

    def reset(self):
        """重置内部状态"""
        self.gpt_inference.reset_states()
        super().__init__()
