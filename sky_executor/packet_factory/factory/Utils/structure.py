"""
@Project ：SkyEngine
@File    ：structure.py
@IDE     ：PyCharm  
@Author  ：Skyrimforest
@Date    ：2025/12/10

Packet Factory 核心数据结构
与grid_factory保持一致的结构定义，但适配graph-based环境
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set
from pydantic import BaseModel
from enum import Enum


# ========= Graph 层 =========

@dataclass
class Node:
    """图中的节点（可以是路径点、机器位置等）"""
    node_id: int
    x: float
    y: float
    node_type: str = "waypoint"  # waypoint, machine, warehouse, parking
    capacity: int = 1  # 节点容量（可同时容纳的AGV数量）
    
    def __hash__(self):
        return hash(self.node_id)
    
    def __eq__(self, other):
        if isinstance(other, Node):
            return self.node_id == other.node_id
        return False


@dataclass
class Edge:
    """图中的边（AGV可通行的路径）"""
    edge_id: int
    from_node: int  # source node_id
    to_node: int    # target node_id
    weight: float = 1.0  # 边权重（距离/时间）
    bidirectional: bool = True  # 是否双向
    capacity: int = 1  # 边容量（可同时通过的AGV数量）
    path_type: str = "straight"  # straight, bezier, arc
    control_points: Optional[List[Tuple[float, float]]] = None  # 贝塞尔曲线控制点
    curvature: float = 0.0  # 弧线曲率（-1到1，0为直线）


class Graph:
    """表示工厂的物理布局图"""
    
    def __init__(self, nodes: List[Node], edges: List[Edge]):
        self.nodes: Dict[int, Node] = {n.node_id: n for n in nodes}
        self.edges: List[Edge] = edges
        self.adj_list: Dict[int, List[Tuple[int, float]]] = {}  # {node_id: [(neighbor_id, weight)]}
        self._build_adjacency()
    
    def _build_adjacency(self):
        """构建邻接表"""
        self.adj_list.clear()
        for node_id in self.nodes:
            self.adj_list[node_id] = []
        
        for edge in self.edges:
            self.adj_list[edge.from_node].append((edge.to_node, edge.weight))
            if edge.bidirectional:
                self.adj_list[edge.to_node].append((edge.from_node, edge.weight))
    
    def get_node(self, node_id: int) -> Optional[Node]:
        return self.nodes.get(node_id)
    
    def get_neighbors(self, node_id: int) -> List[Tuple[int, float]]:
        """获取某节点的邻居节点及边权重"""
        return self.adj_list.get(node_id, [])
    
    def get_distance(self, from_id: int, to_id: int) -> float:
        """计算两节点间的欧氏距离"""
        n1 = self.nodes.get(from_id)
        n2 = self.nodes.get(to_id)
        if n1 and n2:
            return ((n1.x - n2.x)**2 + (n1.y - n2.y)**2)**0.5
        return float('inf')


# ========= 任务层 =========

@dataclass
class Operation:
    """工序定义（与grid_factory保持一致）"""
    job_id: int
    op_id: int
    machine_options: List[int]  # 可选机器ID列表
    proc_time: float  # 处理时间
    release: float = 0.0
    due: Optional[float] = None
    
    # 调度决策
    assigned_machine: Optional[int] = None
    assigned_agv: Optional[int] = None
    assigned_node: Optional[int] = None  # 机器所在节点
    
    # 动态状态
    status: str = "PENDING"  # PENDING, TRANSPORTING, PROCESSING, FINISHED
    created_at: float = 0.0
    arrive_machine_at: float = -1
    start_process_at: float = -1
    finish_process_at: float = -1
    wait_for_machine_time: float = 0.0


@dataclass
class Job:
    """工件定义（与grid_factory保持一致）"""
    job_id: int
    ops: List[Operation]
    release: float = 0.0
    due: Optional[float] = None
    completion_time: float = -1.0
    
    @property
    def is_completed(self) -> bool:
        return all(op.status == "FINISHED" for op in self.ops)
    
    @property
    def current_op(self) -> Optional[Operation]:
        """获取当前待执行的工序"""
        for op in self.ops:
            if op.status != "FINISHED":
                return op
        return None


# ========= 机器层 =========

class Machine:
    """机器（处理设备）"""
    
    def __init__(self, machine_id: int, node_id: int, machine_type: str = "default"):
        self.id = machine_id
        self.node_id = node_id  # 机器所在节点
        self.machine_type = machine_type
        self.current_op: Optional[Operation] = None
        self.queue: List[Operation] = []  # 等待队列
        
        # 统计指标
        self.total_work_time: float = 0.0
        self.processed_ops_count: int = 0
        self.history_ops: List[Tuple[int, int, float, float]] = []  # (job_id, op_id, start, end)
    
    def __repr__(self):
        return f"Machine(id={self.id}, node={self.node_id}, type={self.machine_type})"


# ========= AGV层 =========

@dataclass
class RoutingTask:
    """AGV运输任务（与grid_factory保持一致）"""
    task_id: int
    job_id: int
    op_id: int
    source: int  # source node_id
    destination: int  # destination node_id
    ready_time: float  # 任务可开始时间
    
    # 状态跟踪
    status: str = "PENDING"  # PENDING, ASSIGNED, IN_TRANSIT, COMPLETED
    assigned_agv: Optional[int] = None
    create_time: float = -1
    assign_time: float = -1
    pickup_time: float = -1
    delivery_time: float = -1


class AGV:
    """自动导引车"""
    
    def __init__(self, agv_id: int, start_node: int, speed: float = 1.0):
        self.id = agv_id
        self.current_node: int = start_node
        self.target_node: Optional[int] = None
        self.path: List[int] = []  # 当前路径（节点序列）
        self.speed: float = speed
        
        # 任务管理
        self.current_task: Optional[RoutingTask] = None
        self.finished_tasks: List[RoutingTask] = []
        
        # 状态
        self.status: str = "IDLE"  # IDLE, MOVING, LOADING, UNLOADING
        self.carrying_job: Optional[Tuple[int, int]] = None  # (job_id, op_id)
        
        # 统计
        self.total_distance: float = 0.0
        self.idle_time: float = 0.0
        self.loaded_distance: float = 0.0
        self.empty_distance: float = 0.0
    
    def __repr__(self):
        return f"AGV(id={self.id}, node={self.current_node}, status={self.status})"


# ========= 配置类 =========

class GraphConfig(BaseModel):
    """Graph配置"""
    num_nodes: int = 20
    num_edges: int = 30
    layout: str = "grid"  # grid, random, custom
    width: float = 100.0
    height: float = 100.0
    seed: int = 42
    custom_nodes: Optional[List[Dict]] = None  # 自定义节点
    custom_edges: Optional[List[Dict]] = None  # 自定义边


class MachineConfig(BaseModel):
    """机器配置"""
    num_machines: int = 5
    placement_strategy: str = "random"  # random, clustered, distributed
    machine_types: List[str] = ["default"]
    seed: int = 42


class JobConfig(BaseModel):
    """Job配置"""
    num_jobs: int = 10
    num_ops_range: Tuple[int, int] = (2, 5)
    proc_time_range: Tuple[float, float] = (5.0, 20.0)
    release_strategy: str = "immediate"  # immediate, staggered, poisson
    seed: int = 42


class AGVConfig(BaseModel):
    """AGV配置"""
    num_agvs: int = 3
    speed: float = 1.0  # 默认速度（当speed_distribution为None时使用）
    speed_distribution: Optional[str] = None  # "uniform", "gaussian", "custom"
    speed_range: Tuple[float, float] = (0.5, 2.0)  # 速度范围（用于uniform分布）
    speed_mean: float = 1.0  # 高斯分布均值
    speed_std: float = 0.3  # 高斯分布标准差
    custom_speeds: Optional[List[float]] = None  # 自定义每个AGV的速度
    placement_strategy: str = "parking"  # parking, distributed, random
    parking_nodes: Optional[List[int]] = None
    seed: int = 42


# ========= 观测空间 =========

@dataclass
class PacketFactoryObservation:
    """环境观测（标准化接口）"""
    # Job observation
    job_observation: Dict
    
    # Agent observation (AGV positions, paths)
    agent_observation: Dict
    
    # Task observation (pending transfers, active tasks)
    task_observation: Dict
    
    # Graph observation (topology, congestion)
    graph_observation: Dict
    
    # Timeline
    timeline: float


# ========= 辅助函数 =========

def create_grid_graph(width: int, height: int, spacing: float = 10.0) -> Tuple[List[Node], List[Edge]]:
    """创建网格布局的图"""
    nodes = []
    edges = []
    node_id = 0
    edge_id = 0
    
    # 创建节点
    for i in range(height):
        for j in range(width):
            nodes.append(Node(
                node_id=node_id,
                x=j * spacing,
                y=i * spacing,
                node_type="waypoint"
            ))
            node_id += 1
    
    # 创建边（4-连通）
    for i in range(height):
        for j in range(width):
            current = i * width + j
            
            # 右边
            if j < width - 1:
                edges.append(Edge(
                    edge_id=edge_id,
                    from_node=current,
                    to_node=current + 1,
                    weight=spacing,
                    bidirectional=True
                ))
                edge_id += 1
            
            # 下边
            if i < height - 1:
                edges.append(Edge(
                    edge_id=edge_id,
                    from_node=current,
                    to_node=current + width,
                    weight=spacing,
                    bidirectional=True
                ))
                edge_id += 1
    
    return nodes, edges


def create_random_graph(num_nodes: int, num_edges: int, 
                       width: float, height: float, 
                       seed: int = 42) -> Tuple[List[Node], List[Edge]]:
    """创建随机布局的图"""
    import random
    random.seed(seed)
    
    # 创建节点
    nodes = []
    for i in range(num_nodes):
        nodes.append(Node(
            node_id=i,
            x=random.uniform(0, width),
            y=random.uniform(0, height),
            node_type="waypoint"
        ))
    
    # 创建边（确保连通性）
    edges = []
    edge_id = 0
    connected = {0}
    unconnected = set(range(1, num_nodes))
    
    # 先保证连通
    while unconnected:
        from_node = random.choice(list(connected))
        to_node = random.choice(list(unconnected))
        
        n1 = nodes[from_node]
        n2 = nodes[to_node]
        dist = ((n1.x - n2.x)**2 + (n1.y - n2.y)**2)**0.5
        
        edges.append(Edge(
            edge_id=edge_id,
            from_node=from_node,
            to_node=to_node,
            weight=dist,
            bidirectional=True
        ))
        edge_id += 1
        
        connected.add(to_node)
        unconnected.remove(to_node)
    
    # 添加额外边
    remaining_edges = num_edges - len(edges)
    for _ in range(remaining_edges):
        if edge_id >= num_edges:
            break
        
        from_node = random.randint(0, num_nodes - 1)
        to_node = random.randint(0, num_nodes - 1)
        
        if from_node != to_node:
            n1 = nodes[from_node]
            n2 = nodes[to_node]
            dist = ((n1.x - n2.x)**2 + (n1.y - n2.y)**2)**0.5
            
            edges.append(Edge(
                edge_id=edge_id,
                from_node=from_node,
                to_node=to_node,
                weight=dist,
                bidirectional=True
            ))
            edge_id += 1
    
    return nodes, edges
