"""
HTTP RouteSolver — 通过 HTTP 调用 MAPF 微服务

Online 模式：适配 A*、MAPF-GPT 等逐帧决策算法。
直接序列化 env 返回的 obs 并转发给 MAPF 服务，由 GridConfig 的 observation_type 控制格式。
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
        **kwargs,
    ):
        """
        Args:
            service_url: MAPF 服务地址
            timeout: HTTP 请求超时秒数
        """
        super().__init__()
        self.service_url = service_url.rstrip("/")
        self.timeout = timeout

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

    def plan(self, obs) -> list:
        payload = {"obs": self._serialize_obs(obs)}
        resp = requests.post(
            f"{self.service_url}/plan",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["actions"]
