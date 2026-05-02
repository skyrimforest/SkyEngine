"""
Offline HTTP RouteSolver — 通过 HTTP 调用离线 MAPF 微服务

Offline 模式：适配 LaCAM、PIBT 等需预计算完整轨迹的算法。
调用顺序：init_with_grid() → plan() → plan() → ...

使用方式：
  solver = RouteSolverFactory.create("http-lacam", service_url="http://lacam:8001")
  solver.init_with_grid(grid, starts, goals)
  actions = solver.plan(obs)
"""

import numpy as np
import requests

from sky_executor.grid_factory.factory.Component.RouteSolver.template_solver.route_solver import (
    RouteSolver,
)
from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import (
    RouteSolverFactory,
)


@RouteSolverFactory.register_solver("http-lacam")
class OfflineHTTPRouteSolver(RouteSolver):
    """通过 HTTP 调用离线 MAPF 服务的路由求解器"""

    def __init__(self, service_url: str = "http://localhost:8001",
                 timeout: float = 120.0, **kwargs):
        super().__init__()
        self.service_url = service_url.rstrip("/")
        self.timeout = timeout
        self.initialized = False

    def init_with_grid(self, grid, starts, goals, config=None):
        """传入完整问题定义，触发离线求解

        Args:
            grid: 2D numpy bool array (True=free, False=obstacle)
            starts: list[(y,x)] 起始位置
            goals: list[(y,x)] 目标位置
            config: 算法参数 dict
        """
        grid_list = grid.tolist() if isinstance(grid, np.ndarray) else grid
        starts_list = [list(s) for s in starts]
        goals_list = [list(g) for g in goals]

        payload = {
            "grid": grid_list,
            "starts": starts_list,
            "goals": goals_list,
            "config": config or {},
        }
        resp = requests.post(
            f"{self.service_url}/init",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        self.initialized = True
        return resp.json()

    def plan(self, obs) -> list:
        if not self.initialized:
            raise RuntimeError("Must call init_with_grid() before plan()")

        resp = requests.post(
            f"{self.service_url}/plan",
            json={},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["actions"]


# 为 PIBT 注册别名
RouteSolverFactory.register("http-pibt", OfflineHTTPRouteSolver)
