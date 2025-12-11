"""
@Project ：SkyEngine  
@File    ：graph_route_solver.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/10

Graph-based Route Solver for PacketFactory
使用Dijkstra算法在图上进行路径规划
"""

from typing import Dict, List, Optional, Tuple
import heapq

from sky_executor.grid_factory.factory.Component.RouteSolver.template_solver.route_solver import RouteSolver
from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import RouteSolverFactory
from sky_executor.packet_factory.factory.Utils.structure import Graph, AGV


@RouteSolverFactory.register("graph_dijkstra")
class GraphDijkstraRouteSolver(RouteSolver):
    """
    基于Dijkstra算法的图路径规划器
    
    适配grid_factory的RouteSolver接口，但在图上规划路径
    """
    
    def __init__(self):
        super().__init__()
        self.graph: Optional[Graph] = None
    
    def plan(self, observation: Dict) -> Dict:
        """
        规划AGV路径
        
        Args:
            observation: {
                "agvs": List[AGV],
                "graph": Graph,
                "positions": Dict[int, int],  # agv_id -> current_node
                "targets": Dict[int, Optional[int]],  # agv_id -> target_node
            }
        
        Returns:
            {
                agv_id: {
                    "path": List[int],  # 节点序列
                    "distance": float,
                }
            }
        """
        agvs = observation.get("agvs", [])
        self.graph = observation.get("graph")
        positions = observation.get("positions", {})
        targets = observation.get("targets", {})
        
        if not self.graph:
            return {}
        
        actions = {}
        
        for agv in agvs:
            agv_id = agv.id
            current_node = positions.get(agv_id, agv.current_node)
            target_node = targets.get(agv_id, agv.target_node)
            
            if target_node is None or current_node == target_node:
                # 无目标或已到达
                actions[agv_id] = {"path": [current_node], "distance": 0.0}
                continue
            
            # 规划路径
            path, distance = self._dijkstra(current_node, target_node)
            
            if path:
                actions[agv_id] = {"path": path, "distance": distance}
            else:
                # 无法到达，保持原地
                actions[agv_id] = {"path": [current_node], "distance": 0.0}
        
        return actions
    
    def _dijkstra(self, start: int, goal: int) -> Tuple[List[int], float]:
        """
        Dijkstra最短路径算法
        
        Returns:
            (path, distance): 节点路径和总距离
        """
        if start == goal:
            return [start], 0.0
        
        if start not in self.graph.nodes or goal not in self.graph.nodes:
            return [], float('inf')
        
        # 优先队列：(distance, node, path)
        heap = [(0.0, start, [start])]
        visited = set()
        
        while heap:
            dist, current, path = heapq.heappop(heap)
            
            if current in visited:
                continue
            
            visited.add(current)
            
            if current == goal:
                return path, dist
            
            # 扩展邻居
            for neighbor, weight in self.graph.get_neighbors(current):
                if neighbor not in visited:
                    new_dist = dist + weight
                    new_path = path + [neighbor]
                    heapq.heappush(heap, (new_dist, neighbor, new_path))
        
        # 无法到达
        return [], float('inf')


@RouteSolverFactory.register("graph_astar")
class GraphAStarRouteSolver(RouteSolver):
    """
    基于A*算法的图路径规划器
    """
    
    def __init__(self):
        super().__init__()
        self.graph: Optional[Graph] = None
    
    def plan(self, observation: Dict) -> Dict:
        """规划AGV路径（A*版本）"""
        agvs = observation.get("agvs", [])
        self.graph = observation.get("graph")
        positions = observation.get("positions", {})
        targets = observation.get("targets", {})
        
        if not self.graph:
            return {}
        
        actions = {}
        
        for agv in agvs:
            agv_id = agv.id
            current_node = positions.get(agv_id, agv.current_node)
            target_node = targets.get(agv_id, agv.target_node)
            
            if target_node is None or current_node == target_node:
                actions[agv_id] = {"path": [current_node], "distance": 0.0}
                continue
            
            path, distance = self._astar(current_node, target_node)
            
            if path:
                actions[agv_id] = {"path": path, "distance": distance}
            else:
                actions[agv_id] = {"path": [current_node], "distance": 0.0}
        
        return actions
    
    def _astar(self, start: int, goal: int) -> Tuple[List[int], float]:
        """
        A*最短路径算法
        
        启发式：欧氏距离
        """
        if start == goal:
            return [start], 0.0
        
        if start not in self.graph.nodes or goal not in self.graph.nodes:
            return [], float('inf')
        
        def heuristic(node_id: int) -> float:
            """启发式函数：到目标的欧氏距离"""
            return self.graph.get_distance(node_id, goal)
        
        # 优先队列：(f_score, node, g_score, path)
        heap = [(heuristic(start), start, 0.0, [start])]
        visited = set()
        
        while heap:
            f_score, current, g_score, path = heapq.heappop(heap)
            
            if current in visited:
                continue
            
            visited.add(current)
            
            if current == goal:
                return path, g_score
            
            for neighbor, weight in self.graph.get_neighbors(current):
                if neighbor not in visited:
                    new_g = g_score + weight
                    new_f = new_g + heuristic(neighbor)
                    new_path = path + [neighbor]
                    heapq.heappush(heap, (new_f, neighbor, new_g, new_path))
        
        return [], float('inf')
