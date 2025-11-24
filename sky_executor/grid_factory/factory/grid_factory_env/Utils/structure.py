"""
@Project ：SkyEngine
@File    ：structure.py.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/10/17 19:27
"""

# 此处列举了常用的结构

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from pydantic import BaseModel, Field


# ========= 任务层  =========
@dataclass
class Operation:
    # ----------- 静态任务属性（初始化时确定） -----------
    job_id: int
    op_id: int
    machine_options: List[int]  # 可选机器列表
    proc_time: float  # 处理时间
    release: float = 0.0  # 发布时间
    due: Optional[float] = None  # 交期
    # ----------- 调度决策相关属性 -----------
    assigned_machine: Optional[int] = None  # 决策阶段选定
    assigned_robot: Optional[int] = None  # 负责运送的小车
    assigned_node: Optional[int] = None  # 实际执行节点（如果机器和物理节点分离）
    # ----------- 动态状态（执行过程生成） -----------
    arrival_time: float = 0.0  # 到达时间,实际上暂时理解为arrival_time==start_time
    start_time: float = 0.0  # 开始时间
    end_time: float = 0.0  # 完工时间
    transfer_time: float = 0.0  # 搬运时间
    wait_time: float = 0.0  # 等待时间


@dataclass
class Job:
    job_id: int
    ops: List[Operation]
    release: float = 0.0  # 发布时间
    due: Optional[float] = None  # 交期


class Machine:
    """Machine 逻辑节点"""

    def __init__(self, machine_id: int, location: Tuple[int, int]):
        self.id = machine_id
        self.location = location
        self.current_op: Optional[Operation] = None

    def __repr__(self):
        return f"Machine(id={self.id}, location={self.location})"


class MachineConfig(BaseModel):
    """Machine 配置"""
    num_machines: int = 5
    strategy: str = "random"
    seed: int = 42
    zones: int = 4
    grid_spacing: int = 5
    noise: float = 1.0


class JobConfig(BaseModel):
    """Job 配置"""

    num_jobs: int = 6  # 总任务数
    min_ops_per_job: int = 2  # 每个任务的最少工序数
    max_ops_per_job: int = 4  # 每个任务的最多工序数
    min_proc_time: int = 2  # 工序最短加工时间
    max_proc_time: int = 8  # 工序最长加工时间
    machine_choices: int = 2  # 每个工序可选机器数
    total_machines: int = 5  # 机器总数，用于分配 machine_options
    seed: int = 42  # 随机种子


@dataclass
class JobSolverResult:
    """用于静态调度"""

    machine_schedule: Dict[
        int, List[Tuple[float, float, int, int]]
    ]  # machine_id -> [(start_time, end_time, job_id, op_id)]
    op_meta: Dict[Tuple[int, int], Dict]  # (job_id, op_id) -> {...}
    transfer_requests: List[Dict]
    stats: Dict


# ========= 路由层  =========
class RoutingTask(BaseModel):
    """
    RoutingTask 表示一个待执行的搬运任务。
    无论是静态调度还是动态决策，都通过此结构描述。
    RoutingTask(job_id=1, op_id=2, source=(1, 3))
    """
    # task_id: int = Field(..., description="任务本身 的 ID")
    job_id: int = Field(..., description="所属 Job 的 ID")
    op_id: int = Field(..., description="操作 Operation 的 ID")
    source: Tuple[int, int] = Field(..., description="任务起点坐标或机器位置")
    destination: Optional[Tuple[int, int]] = Field(
        None, description="任务目标坐标，若为 None 则表示需动态决策"
    )
    candidate_machines: List[int] = Field(
        default_factory=list, description="可选的目标机器 ID 列表"
    )
    ready_time: float = Field(..., description="任务可开始执行的时间")

    @property
    def dynamic(self) -> bool:
        """是否为动态决策任务（即 destination 尚未确定）"""
        return self.destination is None

    def assign_destination(self, dest: Tuple[int, int]):
        """为动态任务分配目标，并更新状态"""
        object.__setattr__(self, "destination", dest)

    class Config:
        frozen = False  # 允许修改属性
        validate_assignment = True  # 修改时自动类型校验


class AGV(BaseModel):
    """AGV 逻辑节点"""
    id: int  # agent 索引
    pos: Tuple[int, int]  # 当前坐标
    current_task: Optional[RoutingTask]  # 正在执行的任务 或 None
    finished_tasks: list[RoutingTask]  # 已完成任务（可选）
