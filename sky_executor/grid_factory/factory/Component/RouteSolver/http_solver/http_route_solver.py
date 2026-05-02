"""
HTTP RouteSolver — 通过 HTTP 调用 MAPF 微服务

Online 模式：适配 A*、MAPF-GPT 等逐帧决策算法。
调用plan即可，只需要序列化。
"""

import numpy as np
import requests
import os

from sky_executor.grid_factory.factory.Component.RouteSolver.template_solver.route_solver import (
    RouteSolver,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import (
    RouteSolverFactory,
)


@RouteSolverFactory.register_solver("http")
class HTTPRouteSolver(RouteSolver):
    """通过 HTTP 调用 MAPF 服务的在线路由求解器"""

    def __init__(
        self,
        service_url: str = os.getenv("MAPF_SERVICE_URL","http://localhots:8001"),
        timeout: float = float(os.getenv("HTTP_TIMEOUT", 600)),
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
        self.initialized = False

    @staticmethod
    def _serialize_obs(obs) -> list:
        """将 Pogema numpy obs 序列化为 JSON 兼容的嵌套 list"""
        if isinstance(obs, np.ndarray):
            return obs.tolist()
        if isinstance(obs, (list, tuple)):
            return [HTTPRouteSolver._serialize_obs(o) for o in obs]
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

