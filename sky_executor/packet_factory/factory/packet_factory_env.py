"""
@Project ：SkyEngine
@File    ：packet_factory_env.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/12/10

Packet Factory Environment - Graph-based Manufacturing Simulation

重构版本，采用grid_factory的架构模式：
1. Gym标准接口（ParallelEnv）
2. Graph-based路径系统
3. 分层观测和决策（Job/Task/Route）
4. 可复用的Coordinator框架
"""

from typing import List, Dict, Tuple, Optional
import random
import numpy as np

from pettingzoo import ParallelEnv

from sky_executor.packet_factory.factory.Utils.structure import (
    Graph, Node, Edge, Machine, AGV, Job, Operation, RoutingTask,
    GraphConfig, MachineConfig, JobConfig, AGVConfig,
    PacketFactoryObservation,
    create_grid_graph, create_random_graph
)
from sky_executor.utils.registry import register_component
from sky_logs.logger import LOGGER


@register_component("packet_factory")
class PacketFactoryEnv(ParallelEnv):
    """
    Graph-based工厂环境
    
    与grid_factory的区别：
    - 使用Graph代替Grid（更灵活的拓扑结构）
    - AGV在图节点间移动（而非网格）
    - 保持相同的Job/Machine/Operation概念
    - 复用Coordinator/Solver框架
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "name": "packet_factory_env"}
    
    def __init__(
        self,
        graph_config: Optional[GraphConfig] = None,
        machine_config: Optional[MachineConfig] = None,
        job_config: Optional[JobConfig] = None,
        agv_config: Optional[AGVConfig] = None,
    ):
        """初始化环境"""
        super().__init__()
        
        # 配置
        self.graph_config = graph_config or self._create_default_graph_config()
        self.machine_config = machine_config or self._create_default_machine_config()
        self.job_config = job_config or self._create_default_job_config()
        self.agv_config = agv_config or self._create_default_agv_config()
        
        # 环境状态
        self.env_timeline: float = 0.0
        self.time_step: float = 0.1  # 时间步长
        
        # 核心组件（在reset时初始化）
        self.graph: Optional[Graph] = None
        self.machines: List[Machine] = []
        self.agvs: List[AGV] = []
        self.jobs: List[Job] = []
        
        # 任务管理
        self.pending_transfers: List[RoutingTask] = []  # 待分配的运输任务
        self.active_transfers: List[RoutingTask] = []   # 执行中的运输任务
        self.completed_transfers: List[RoutingTask] = [] # 已完成的运输任务
        
        # 哈希索引
        self.hash_machines: Dict[int, Machine] = {}  # node_id -> Machine
        self.hash_operations: Dict[Tuple[int, int], Operation] = {}  # (job_id, op_id) -> Operation
        
        # 初始化
        self._initialize_components()
    
    def _create_default_graph_config(self) -> GraphConfig:
        """创建默认图配置"""
        return GraphConfig(
            num_nodes=25,
            num_edges=40,
            layout="grid",
            width=100.0,
            height=100.0,
            seed=42
        )
    
    def _create_default_machine_config(self) -> MachineConfig:
        """创建默认机器配置"""
        return MachineConfig(
            num_machines=5,
            placement_strategy="random",
            machine_types=["default"],
            seed=42
        )
    
    def _create_default_job_config(self) -> JobConfig:
        """创建默认Job配置"""
        return JobConfig(
            num_jobs=10,
            num_ops_range=(2, 4),
            proc_time_range=(5.0, 15.0),
            release_strategy="immediate",
            seed=42
        )
    
    def _create_default_agv_config(self) -> AGVConfig:
        """创建默认AGV配置"""
        return AGVConfig(
            num_agvs=3,
            speed=1.0,
            placement_strategy="random",
            seed=42
        )
    
    def _initialize_components(self):
        """初始化所有组件"""
        # 1. 创建图结构
        self._initialize_graph()
        
        # 2. 创建机器
        self._initialize_machines()
        
        # 3. 创建AGV
        self._initialize_agvs()
        
        # 4. 创建Jobs
        self._initialize_jobs()
        
        LOGGER.info(f"PacketFactory initialized: "
                   f"{len(self.graph.nodes)} nodes, "
                   f"{len(self.machines)} machines, "
                   f"{len(self.agvs)} AGVs, "
                   f"{len(self.jobs)} jobs")
    
    def _initialize_graph(self):
        """创建图结构"""
        config = self.graph_config
        
        if config.layout == "grid":
            # 网格布局
            grid_size = int(config.num_nodes ** 0.5)
            nodes, edges = create_grid_graph(grid_size, grid_size, spacing=config.width / grid_size)
        elif config.layout == "random":
            # 随机布局
            nodes, edges = create_random_graph(
                config.num_nodes, 
                config.num_edges,
                config.width, 
                config.height, 
                config.seed
            )
        elif config.layout == "custom" and config.custom_nodes and config.custom_edges:
            # 自定义布局
            nodes = [Node(**n) for n in config.custom_nodes]
            edges = [Edge(**e) for e in config.custom_edges]
        else:
            raise ValueError(f"Unsupported layout: {config.layout}")
        
        self.graph = Graph(nodes, edges)
    
    def _initialize_machines(self):
        """创建机器"""
        config = self.machine_config
        random.seed(config.seed)
        
        # 选择节点放置机器
        available_nodes = list(self.graph.nodes.keys())
        machine_nodes = random.sample(available_nodes, min(config.num_machines, len(available_nodes)))
        
        self.machines = []
        self.hash_machines = {}
        
        for i, node_id in enumerate(machine_nodes):
            machine_type = random.choice(config.machine_types)
            machine = Machine(machine_id=i, node_id=node_id, machine_type=machine_type)
            self.machines.append(machine)
            self.hash_machines[node_id] = machine
            
            # 标记节点类型
            self.graph.nodes[node_id].node_type = "machine"
    
    def _initialize_agvs(self):
        """创建AGV（支持不同速度配置）"""
        config = self.agv_config
        random.seed(config.seed)
        np_random = np.random.RandomState(config.seed)
        
        # 生成AGV速度
        speeds = self._generate_agv_speeds(config, np_random)
        
        # 选择起始节点
        if config.placement_strategy == "parking" and config.parking_nodes:
            start_nodes = config.parking_nodes[:config.num_agvs]
        else:
            # 排除机器节点
            available_nodes = [nid for nid in self.graph.nodes.keys() 
                             if nid not in self.hash_machines]
            start_nodes = random.sample(available_nodes, min(config.num_agvs, len(available_nodes)))
        
        self.agvs = []
        for i, node_id in enumerate(start_nodes):
            speed = speeds[i] if i < len(speeds) else config.speed
            agv = AGV(agv_id=i, start_node=node_id, speed=speed)
            self.agvs.append(agv)
            print(f"[PacketFactory] AGV {i} created with speed={speed:.2f} at node {node_id}")
    
    def _generate_agv_speeds(self, config: AGVConfig, np_random) -> List[float]:
        """生成AGV速度列表"""
        if config.custom_speeds:
            # 使用自定义速度
            return config.custom_speeds[:config.num_agvs]
        elif config.speed_distribution == "uniform":
            # 均匀分布
            return np_random.uniform(config.speed_range[0], config.speed_range[1], config.num_agvs).tolist()
        elif config.speed_distribution == "gaussian":
            # 高斯分布
            speeds = np_random.normal(config.speed_mean, config.speed_std, config.num_agvs)
            # 确保速度为正
            speeds = np.clip(speeds, 0.1, 10.0)
            return speeds.tolist()
        else:
            # 默认：所有AGV相同速度
            return [config.speed] * config.num_agvs
    
    def _initialize_jobs(self):
        """创建Jobs"""
        config = self.job_config
        random.seed(config.seed)
        
        self.jobs = []
        self.hash_operations = {}
        
        for job_id in range(config.num_jobs):
            num_ops = random.randint(*config.num_ops_range)
            ops = []
            
            for op_id in range(num_ops):
                # 随机选择可用机器
                num_options = random.randint(1, min(3, len(self.machines)))
                machine_options = random.sample(
                    [m.id for m in self.machines], 
                    num_options
                )
                
                proc_time = random.uniform(*config.proc_time_range)
                
                op = Operation(
                    job_id=job_id,
                    op_id=op_id,
                    machine_options=machine_options,
                    proc_time=proc_time,
                    release=0.0 if config.release_strategy == "immediate" else random.uniform(0, 50)
                )
                ops.append(op)
                self.hash_operations[(job_id, op_id)] = op
            
            job = Job(
                job_id=job_id,
                ops=ops,
                release=0.0
            )
            self.jobs.append(job)
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """重置环境"""
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        # 重置时间
        self.env_timeline = 0.0
        
        # 重新初始化组件
        self._initialize_components()
        
        # 清空任务
        self.pending_transfers = []
        self.active_transfers = []
        self.completed_transfers = []
        
        # 重置AGV状态
        for agv in self.agvs:
            agv.status = "IDLE"
            agv.current_task = None
            agv.finished_tasks = []
            agv.path = []
            agv.carrying_job = None
        
        # 重置机器状态
        for machine in self.machines:
            machine.current_op = None
            machine.queue = []
        
        # 返回初始观测
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, info
    
    def step(self, actions: Dict):
        """执行一步
        
        Args:
            actions: {
                "job_actions": JobSolver的决策,
                "agent_actions": RouteSolver的决策（AGV路径），
                "assign_actions": Assigner的任务分配
            }
        """
        # 1. 处理Job层决策（创建新的运输任务）
        self._process_job_actions(actions.get("job_actions", {}))
        
        # 2. 处理任务分配
        self._process_assign_actions(actions.get("assign_actions", {}))
        
        # 3. 处理AGV移动
        self._process_agent_actions(actions.get("agent_actions", {}))
        
        # 4. 更新机器状态
        self._update_machines()
        
        # 5. 更新时间
        self.env_timeline += self.time_step
        
        # 6. 检查完成状态
        terminated = all(job.is_completed for job in self.jobs)
        truncated = self.env_timeline >= 1000  # 超时
        
        # 7. 计算奖励
        rewards = self._calculate_rewards()
        
        # 8. 获取观测
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, rewards, terminated, truncated, info
    
    def _process_job_actions(self, job_actions: Dict):
        """处理Job层决策"""
        # Job决策产生的新operation分配
        new_assignments = job_actions.get("assignments", [])
        
        for assignment in new_assignments:
            job_id = assignment.get("job_id")
            op_id = assignment.get("op_id")
            machine_id = assignment.get("machine_id")
            
            if (job_id, op_id) not in self.hash_operations:
                continue
            
            op = self.hash_operations[(job_id, op_id)]
            op.assigned_machine = machine_id
            
            # 创建运输任务
            machine = self.machines[machine_id]
            source_node = self._get_operation_source(op)
            dest_node = machine.node_id
            
            task = RoutingTask(
                task_id=len(self.completed_transfers) + len(self.active_transfers) + len(self.pending_transfers),
                job_id=job_id,
                op_id=op_id,
                source=source_node,
                destination=dest_node,
                ready_time=self.env_timeline,
                create_time=self.env_timeline
            )
            self.pending_transfers.append(task)
    
    def _process_assign_actions(self, assign_actions: Dict):
        """处理任务分配"""
        assignments = assign_actions.get("assignments", {})
        
        for agv_id, task in assignments.items():
            if isinstance(task, RoutingTask) and task in self.pending_transfers:
                # 分配任务给AGV
                task.assigned_agv = agv_id
                task.status = "ASSIGNED"
                task.assign_time = self.env_timeline
                
                agv = self.agvs[agv_id]
                agv.current_task = task
                agv.status = "MOVING"
                
                self.pending_transfers.remove(task)
                self.active_transfers.append(task)
    
    def _process_agent_actions(self, agent_actions: Dict):
        """处理AGV移动"""
        for agv_id, action in agent_actions.items():
            if agv_id >= len(self.agvs):
                continue
            
            agv = self.agvs[agv_id]
            
            # 更新AGV路径
            path = action.get("path", [])
            if path:
                agv.path = path
                agv.target_node = path[-1]
            
            # 模拟移动（简化版：每步移动一个节点）
            if agv.path and len(agv.path) > 1:
                next_node = agv.path[1]
                
                # 计算移动距离
                dist = self.graph.get_distance(agv.current_node, next_node)
                agv.total_distance += dist
                
                # 更新位置
                agv.current_node = next_node
                agv.path = agv.path[1:]
                
                # 检查是否到达目标
                if agv.current_task and agv.current_node == agv.target_node:
                    self._handle_agv_arrival(agv)
    
    def _handle_agv_arrival(self, agv: AGV):
        """处理AGV到达目标"""
        task = agv.current_task
        if not task:
            return
        
        if agv.current_node == task.destination:
            # 完成任务
            task.status = "COMPLETED"
            task.delivery_time = self.env_timeline
            
            agv.finished_tasks.append(task)
            agv.current_task = None
            agv.status = "IDLE"
            agv.carrying_job = None
            
            if task in self.active_transfers:
                self.active_transfers.remove(task)
                self.completed_transfers.append(task)
            
            # 触发机器处理
            op = self.hash_operations.get((task.job_id, task.op_id))
            if op and op.assigned_machine is not None:
                machine = self.machines[op.assigned_machine]
                machine.queue.append(op)
                op.arrive_machine_at = self.env_timeline
                op.status = "PROCESSING"
    
    def _update_machines(self):
        """更新机器状态"""
        for machine in self.machines:
            # 如果机器空闲且有等待任务
            if machine.current_op is None and machine.queue:
                op = machine.queue.pop(0)
                machine.current_op = op
                op.start_process_at = self.env_timeline
            
            # 检查当前任务是否完成
            if machine.current_op:
                op = machine.current_op
                if self.env_timeline >= op.start_process_at + op.proc_time:
                    # 完成工序
                    op.finish_process_at = self.env_timeline
                    op.status = "FINISHED"
                    
                    machine.total_work_time += op.proc_time
                    machine.processed_ops_count += 1
                    machine.history_ops.append((
                        op.job_id, op.op_id, 
                        op.start_process_at, op.finish_process_at
                    ))
                    
                    machine.current_op = None
                    
                    # 检查Job是否完成
                    job = self.jobs[op.job_id]
                    if job.is_completed:
                        job.completion_time = self.env_timeline
    
    def _get_operation_source(self, op: Operation) -> int:
        """获取工序的源节点（简化：返回随机节点）"""
        if op.op_id == 0:
            # 第一个工序：从仓库出发
            warehouse_nodes = [nid for nid, node in self.graph.nodes.items()
                             if node.node_type == "warehouse"]
            if warehouse_nodes:
                return warehouse_nodes[0]
        else:
            # 后续工序：从前一个机器出发
            prev_op = self.hash_operations.get((op.job_id, op.op_id - 1))
            if prev_op and prev_op.assigned_machine is not None:
                return self.machines[prev_op.assigned_machine].node_id
        
        # 默认：随机节点
        return random.choice(list(self.graph.nodes.keys()))
    
    def _calculate_rewards(self) -> Dict:
        """计算奖励"""
        # 简化版：根据完成的任务数量给奖励
        total_reward = len(self.completed_transfers) * 1.0
        return {agv.id: total_reward / len(self.agvs) for agv in self.agvs}
    
    def _get_observation(self) -> PacketFactoryObservation:
        """获取观测"""
        return PacketFactoryObservation(
            job_observation=self._get_job_observation(),
            agent_observation=self._get_agent_observation(),
            task_observation=self._get_task_observation(),
            graph_observation=self._get_graph_observation(),
            timeline=self.env_timeline
        )
    
    def _get_job_observation(self) -> Dict:
        """Job观测"""
        return {
            "jobs": self.jobs,
            "machines": self.machines,
            "operations": self.hash_operations,
        }
    
    def _get_agent_observation(self) -> Dict:
        """Agent观测"""
        return {
            "agvs": self.agvs,
            "positions": {agv.id: agv.current_node for agv in self.agvs},
            "targets": {agv.id: agv.target_node for agv in self.agvs},
        }
    
    def _get_task_observation(self) -> Dict:
        """任务观测"""
        return {
            "pending_transfers": self.pending_transfers,
            "active_transfers": self.active_transfers,
            "machines": self.machines,
            "agvs": self.agvs,
        }
    
    def _get_graph_observation(self) -> Dict:
        """图观测"""
        return {
            "graph": self.graph,
            "congestion": self._calculate_congestion(),
        }
    
    def _calculate_congestion(self) -> Dict[int, int]:
        """计算各节点的拥堵度"""
        congestion = {nid: 0 for nid in self.graph.nodes}
        for agv in self.agvs:
            congestion[agv.current_node] += 1
        return congestion
    
    def _get_info(self) -> Dict:
        """获取额外信息"""
        return {
            "timeline": self.env_timeline,
            "completed_jobs": sum(1 for job in self.jobs if job.is_completed),
            "active_tasks": len(self.active_transfers),
            "pending_tasks": len(self.pending_transfers),
        }
    
    def render(self, mode="human"):
        """渲染环境（简化版）"""
        if mode == "human":
            print(f"\n{'='*60}")
            print(f"Time: {self.env_timeline:.1f}")
            print(f"Jobs: {sum(1 for j in self.jobs if j.is_completed)}/{len(self.jobs)} completed")
            print(f"Tasks: {len(self.pending_transfers)} pending, {len(self.active_transfers)} active")
            print(f"{'='*60}\n")
    
    def close(self):
        """关闭环境"""
        pass
    
    @property
    def agents(self):
        """返回智能体ID列表"""
        return [agv.id for agv in self.agvs]
    
    @property
    def possible_agents(self):
        """返回可能的智能体ID列表"""
        return list(range(self.agv_config.num_agvs))
