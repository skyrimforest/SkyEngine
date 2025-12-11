"""
@Project ：SkyEngine
@File    ：packet_coordinator.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/10

Packet Factory Coordinator
复用grid_factory的Coordinator，适配packet_factory的观测格式
"""

from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator
from sky_executor.packet_factory.factory.Utils.structure import PacketFactoryObservation


class PacketCoordinator(Coordinator):
    """
    PacketFactory环境的协调器
    
    继承grid_factory的Coordinator，转换观测格式
    """
    
    def __init__(self, job_solver=None, route_solver=None, assigner=None):
        # 默认使用graph_dijkstra作为路径规划器
        if route_solver is None:
            from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import RouteSolverFactory
            route_solver = RouteSolverFactory.create("graph_dijkstra")
        
        super().__init__(job_solver=job_solver, route_solver=route_solver, assigner=assigner)
    
    def decide(self, obs: PacketFactoryObservation):
        """
        决策接口
        
        将PacketFactoryObservation转换为grid_factory的格式，
        然后调用父类的decide方法
        """
        # 转换观测格式
        converted_obs = {
            "job_observation": obs.job_observation,
            "agent_observation": self._convert_agent_observation(obs),
            "task_observation": obs.task_observation,
        }
        
        return super().decide(converted_obs)
    
    def _convert_agent_observation(self, obs: PacketFactoryObservation) -> dict:
        """
        将packet_factory的agent观测转换为适配route solver的格式
        
        添加graph信息供GraphRouteSolver使用
        """
        agent_obs = obs.agent_observation.copy()
        agent_obs["graph"] = obs.graph_observation.get("graph")
        return agent_obs
