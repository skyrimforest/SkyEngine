"""
HTTP RouteSolver — 通过 HTTP 调用 MAPF 微服务

Online 模式：适配 A*、MAPF-GPT 等逐帧决策算法。
支持两种 obs 格式:
  - "default": 直接序列化 Pogema default obs (numpy arrays)
  - "MAPF": 从 pogema_env.grid 构建 MAPF dict obs (GPT 等需要全局信息的求解器)
"""

import numpy as np
import requests
import os

from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import (
    RouteSolverFactory,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.template_solver.route_solver import (
    RouteSolver,
)


@RouteSolverFactory.register_solver("http")
class HTTPRouteSolver(RouteSolver):
    """通过 HTTP 调用 MAPF 服务的在线路由求解器"""

    def __init__(
        self,
        service_url: str = os.getenv("MAPF_SERVICE_URL", "http://localhost:8001"),
        timeout: float = float(os.getenv("HTTP_TIMEOUT", "6")),
        obs_type: str = os.getenv("MAPF_HTTP_OBS_TYPE", "default"),
        pogema_env=None,
        **kwargs,
    ):
        """
        Args:
            service_url: MAPF 服务地址
            timeout: HTTP 请求超时秒数
            obs_type: 观测格式 "default" 或 "MAPF"
            pogema_env: Pogema 环境引用（obs_type="MAPF" 时必需，通过 route_solver_kwargs 传入）
        """
        super().__init__()
        self.service_url = service_url.rstrip("/")
        self.timeout = timeout
        self.obs_type = obs_type
        self.pogema_env = pogema_env
        self.initialized = False

    @staticmethod
    def _serialize_obs(obs):
        """递归序列化 obs 为 JSON 兼容结构（支持 numpy / dict / list / tuple）"""
        if isinstance(obs, np.ndarray):
            return obs.tolist()
        if isinstance(obs, dict):
            return {k: HTTPRouteSolver._serialize_obs(v) for k, v in obs.items()}
        if isinstance(obs, (list, tuple)):
            return [HTTPRouteSolver._serialize_obs(o) for o in obs]
        if isinstance(obs, (int, float, bool)):
            return obs
        return obs

    def _build_mapf_obs(self, default_obs):
        """
        从 pogema_env.grid 构建 MAPF 格式 obs

        MAPF obs 格式（与 pogema observation_type="MAPF" 一致）:
        list[dict] 每个 dict 包含:
            obstacles, agents, xy, target_xy,
            global_obstacles, global_xy, global_target_xy
        """
        if self.pogema_env is None:
            raise RuntimeError(
                "obs_type='MAPF' 需要 pogema_env 引用。"
                "请在 Coordinator 的 route_solver_kwargs 中传入 pogema_env"
            )

        grid = self.pogema_env.grid
        num_agents = self.pogema_env.grid_config.num_agents

        # 全局信息
        global_obstacles = grid.get_obstacles()
        global_agents_xy = grid.get_agents_xy()
        global_targets_xy = grid.get_targets_xy()

        # 局部信息（相对坐标）
        agents_xy_relative = grid.get_agents_xy_relative()
        targets_xy_relative = grid.get_targets_xy_relative()

        mapf_obs = []
        for idx in range(num_agents):
            agent_obs = {
                'obstacles': grid.get_obstacles_for_agent(idx),
                'agents': grid.get_positions(idx),
                'xy': agents_xy_relative[idx],
                'target_xy': targets_xy_relative[idx],
                'global_obstacles': global_obstacles,
                'global_xy': global_agents_xy[idx],
                'global_target_xy': global_targets_xy[idx],
            }
            mapf_obs.append(agent_obs)

        return mapf_obs

    def plan(self, obs) -> list:
        # 如果需要 MAPF 格式，从 env 构建完整 MAPF obs
        # if self.obs_type == "MAPF":
        #     obs = self._build_mapf_obs(obs)

        payload = {"obs": self._serialize_obs(obs)}
        resp = requests.post(
            f"{self.service_url}/plan",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["actions"]

