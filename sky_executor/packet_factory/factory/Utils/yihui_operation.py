#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
operation_properties.py

定义系统内四类动作的属性，用于Python中的调度和管理
包含位置感知的动态时间计算
Created on: 2025年2月25日
Author: System
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict, Any
import time
import math


class LocationType(Enum):
    """位置类型枚举"""
    # 仓库相关
    WAREHOUSE = "warehouse"           # 仓库（存放半成品和原材料）
    WASTE_POINT = "waste_point"       # 废料点（角落）
    
    # PLC1相关（第一列）
    PLC1_INTERACT_A = "plc1_interact_a"     # PLC1第一个交互点
    PLC1_INTERACT_B = "plc1_interact_b"     # PLC1第二个交互点
    PLC1_BUFFER = "plc1_buffer"             # PLC1缓冲区
    
    # PLC2相关（第二列）
    PLC2_INTERACT_A = "plc2_interact_a"     # PLC2第一个交互点
    PLC2_INTERACT_B = "plc2_interact_b"     # PLC2第二个交互点
    PLC2_BUFFER = "plc2_buffer"             # PLC2缓冲区


@dataclass
class Location:
    """位置定义"""
    location_type: LocationType
    x: float                          # X坐标
    y: float                          # Y坐标
    name: str = ""                    # 位置名称
    
    def __post_init__(self):
        if not self.name:
            self.name = self.location_type.value
    
    def distance_to(self, other: 'Location', use_manhattan: bool = True) -> float:
        """计算到另一个位置的距离
        
        Args:
            other: 目标位置
            use_manhattan: 是否使用曼哈顿距离（True）或欧几里得距离（False）
        """
        if use_manhattan:
            # 曼哈顿距离（更符合AGV在网格中的移动）
            return abs(self.x - other.x) + abs(self.y - other.y)
        else:
            # 欧几里得距离
            return math.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2)
    
    def __str__(self) -> str:
        return f"{self.name}({self.x}, {self.y})"


class FactoryLayout:
    """工厂布局定义"""
    
    def __init__(self, agv_speed_ms_per_unit: float = 100):
        """初始化工厂布局
        
        Args:
            agv_speed_ms_per_unit: AGV每单位距离所需时间（毫秒/单位）
        """
        self.agv_speed_ms_per_unit = agv_speed_ms_per_unit
        self.locations: Dict[LocationType, Location] = {}
        self._init_default_layout()
    
    def _init_default_layout(self):
        """初始化默认工厂布局
        
        布局说明（矩阵坐标）:
        ```
        Y
        ^
        |
        10 +-----+-----+-----+
           |     |     |     |
        8  | PLC1| PLC2|BUFF2|
           | INT |     |     |
        6  +-----+-----+-----+
           |     |     |     |
        4  |PLC1 |PLC2 |     |
           |INTB | INTB|     |
        2  +-----+-----+-----+
           |     |     |     |
        0  |WASTE|WHSE | ... | -> X
           +-----+-----+-----+
        ```
        
        每列有3个位置（2个交互点 + 1个缓冲区）+ 共同的仓库和废料点
        """
        # 仓库和废料点（在角落）
        self.locations[LocationType.WASTE_POINT] = Location(
            LocationType.WASTE_POINT, 0, 0, "清除废料点"
        )
        self.locations[LocationType.WAREHOUSE] = Location(
            LocationType.WAREHOUSE, 1, 0, "仓库/取货点"
        )
        
        # PLC1（第一列，X=0）
        self.locations[LocationType.PLC1_INTERACT_A] = Location(
            LocationType.PLC1_INTERACT_A, 0, 8, "PLC1交互点A"
        )
        self.locations[LocationType.PLC1_INTERACT_B] = Location(
            LocationType.PLC1_INTERACT_B, 0, 6, "PLC1交互点B"
        )
        self.locations[LocationType.PLC1_BUFFER] = Location(
            LocationType.PLC1_BUFFER, 0, 4, "PLC1缓冲区"
        )
        
        # PLC2（第二列，X=2）
        self.locations[LocationType.PLC2_INTERACT_A] = Location(
            LocationType.PLC2_INTERACT_A, 2, 8, "PLC2交互点A"
        )
        self.locations[LocationType.PLC2_INTERACT_B] = Location(
            LocationType.PLC2_INTERACT_B, 2, 6, "PLC2交互点B"
        )
        self.locations[LocationType.PLC2_BUFFER] = Location(
            LocationType.PLC2_BUFFER, 2, 4, "PLC2缓冲区"
        )
    
    def get_location(self, location_type: LocationType) -> Optional[Location]:
        """获取位置"""
        return self.locations.get(location_type)
    
    def calculate_travel_time_ms(self, from_loc: Location, to_loc: Location) -> int:
        """计算两点间的移动时间（毫秒）"""
        distance = from_loc.distance_to(to_loc, use_manhattan=True)
        return int(distance * self.agv_speed_ms_per_unit)
    
    def print_layout(self):
        """打印工厂布局"""
        print("\n=== Factory Layout ===")
        print(f"AGV Speed: {self.agv_speed_ms_per_unit} ms per unit distance")
        print("\nLocations:")
        for loc_type, location in self.locations.items():
            print(f"  {location.name:<20} {location}")
        print("=======================\n")


# 全局工厂布局实例
DEFAULT_FACTORY_LAYOUT = FactoryLayout(agv_speed_ms_per_unit=100)


class OperationType(Enum):
    """操作类型枚举"""
    CLEAR_WASTE = "ClearWasteOperation"
    LOAD_RAW_MATERIALS = "LoadRawMaterialsOperation"
    STORE_GOODS = "StoreGoodsOperation"
    MATERIAL_TRANSFER = "MaterialTransferOperation"


@dataclass
class OperationProperty:
    """动作属性数据类"""
    operation_name: str              # 操作名称
    operation_desc: str              # 操作描述
    base_time_overhead_ms: int       # 基础时间开销（毫秒，不包括移动时间）
    max_iterations: int              # 最大循环次数
    mobile_timeout_ms: int           # 移动设备超时时间（毫秒）
    priority: int                    # 优先级（1-10，1最低）
    requires_scrap_clear: bool       # 是否需要清除废料
    requires_raw_materials: bool     # 是否需要原材料
    is_location_aware: bool = True   # 是否考虑位置因素

    def get_timeout_seconds(self) -> float:
        """获取超时时间（秒）"""
        return self.mobile_timeout_ms / 1000.0

    def get_time_overhead_seconds(self) -> float:
        """获取基础时间开销（秒）"""
        return self.base_time_overhead_ms / 1000.0
    
    def calculate_total_time_ms(self, 
                               current_location: Optional[Location] = None,
                               target_location: Optional[Location] = None,
                               factory_layout: Optional[FactoryLayout] = None) -> int:
        """计算实际操作总时间（包括移动时间）
        
        Args:
            current_location: 当前位置
            target_location: 目标位置
            factory_layout: 工厂布局实例
            
        Returns:
            总时间（毫秒）
        """
        total_ms = self.base_time_overhead_ms
        
        # 如果提供了位置信息，计算移动时间
        if (self.is_location_aware and 
            current_location is not None and 
            target_location is not None and 
            factory_layout is not None):
            travel_time_ms = factory_layout.calculate_travel_time_ms(
                current_location, target_location
            )
            total_ms += travel_time_ms
        
        return total_ms


# 清除废料动作定义（时间相对固定，但可能需要从不同位置返回）
CLEAR_WASTE_PROPERTY = OperationProperty(
    operation_name="ClearWasteOperation",
    operation_desc="清除废料动作（固定目标点）",
    base_time_overhead_ms=10000,      # 实际清除废料的时间
    max_iterations=1,
    mobile_timeout_ms=1600,
    priority=7,
    requires_scrap_clear=False,
    requires_raw_materials=False,
    is_location_aware=True
)

# 加载原材料动作定义（从仓库取料，送到PLC1）
LOAD_RAW_MATERIALS_PROPERTY = OperationProperty(
    operation_name="LoadRawMaterialsOperation",
    operation_desc="加载原材料动作（仓库->PLC1）",
    base_time_overhead_ms=12000,      # 仓库交互和机械臂操作时间
    max_iterations=3,
    mobile_timeout_ms=1600,
    priority=9,
    requires_scrap_clear=False,
    requires_raw_materials=True,
    is_location_aware=True
)

# 半成品入库动作定义（从PLC2取成品，送回仓库）
STORE_GOODS_PROPERTY = OperationProperty(
    operation_name="StoreGoodsOperation",
    operation_desc="半成品入库动作（PLC2->仓库）",
    base_time_overhead_ms=10000,      # PLC2交互和仓库操作时间
    max_iterations=1,
    mobile_timeout_ms=1600,
    priority=8,
    requires_scrap_clear=True,
    requires_raw_materials=False,
    is_location_aware=True
)

# 物料转运动作定义（PLC1->PLC2，距离变化最大）
MATERIAL_TRANSFER_PROPERTY = OperationProperty(
    operation_name="MaterialTransferOperation",
    operation_desc="物料转运动作（PLC1<->PLC2）",
    base_time_overhead_ms=8000,       # 两个PLC的交互时间
    max_iterations=1,
    mobile_timeout_ms=1600,
    priority=6,
    requires_scrap_clear=True,
    requires_raw_materials=False,
    is_location_aware=True
)

# 操作属性映射表
OPERATION_PROPERTIES_MAP = {
    OperationType.CLEAR_WASTE: CLEAR_WASTE_PROPERTY,
    OperationType.LOAD_RAW_MATERIALS: LOAD_RAW_MATERIALS_PROPERTY,
    OperationType.STORE_GOODS: STORE_GOODS_PROPERTY,
    OperationType.MATERIAL_TRANSFER: MATERIAL_TRANSFER_PROPERTY,
}

# 按优先级排序的操作列表
OPERATION_PRIORITY_ORDER = [
    OperationType.LOAD_RAW_MATERIALS,      # 优先级 9
    OperationType.STORE_GOODS,              # 优先级 8
    OperationType.CLEAR_WASTE,              # 优先级 7
    OperationType.MATERIAL_TRANSFER,        # 优先级 6
]


class OperationStatus(Enum):
    """操作状态枚举"""
    PENDING = "pending"              # 待执行
    RUNNING = "running"              # 执行中
    COMPLETED = "completed"          # 已完成
    FAILED = "failed"                # 失败
    SKIPPED = "skipped"              # 跳过
    TIMEOUT = "timeout"              # 超时


@dataclass
class OperationTask:
    """操作任务"""
    operation_type: OperationType      # 操作类型
    task_id: str                       # 任务ID
    current_location: Optional[Location] = None  # 当前位置
    target_location: Optional[Location] = None   # 目标位置
    status: OperationStatus = OperationStatus.PENDING
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    error_msg: Optional[str] = None
    iteration_count: int = 0           # 当前循环次数
    factory_layout: Optional[FactoryLayout] = field(default_factory=lambda: DEFAULT_FACTORY_LAYOUT)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def property(self) -> OperationProperty:
        """获取操作属性"""
        return OPERATION_PROPERTIES_MAP[self.operation_type]

    def get_estimated_time_ms(self) -> int:
        """获取预估执行时间（毫秒）"""
        return self.property.calculate_total_time_ms(
            self.current_location,
            self.target_location,
            self.factory_layout
        )

    def get_estimated_time_seconds(self) -> float:
        """获取预估执行时间（秒）"""
        return self.get_estimated_time_ms() / 1000.0

    def duration_ms(self) -> Optional[int]:
        """获取实际执行耗时（毫秒）"""
        if self.start_time is None or self.end_time is None:
            return None
        return int((self.end_time - self.start_time) * 1000)

    def is_completed(self) -> bool:
        """是否已完成"""
        return self.status in [OperationStatus.COMPLETED, OperationStatus.SKIPPED]

    def is_failed(self) -> bool:
        """是否失败"""
        return self.status in [OperationStatus.FAILED, OperationStatus.TIMEOUT]

    def mark_running(self) -> None:
        """标记为运行中"""
        self.status = OperationStatus.RUNNING
        self.start_time = time.time()

    def mark_completed(self) -> None:
        """标记为已完成"""
        self.status = OperationStatus.COMPLETED
        self.end_time = time.time()

    def mark_failed(self, error_msg: str) -> None:
        """标记为失败"""
        self.status = OperationStatus.FAILED
        self.error_msg = error_msg
        self.end_time = time.time()

    def mark_timeout(self) -> None:
        """标记为超时"""
        self.status = OperationStatus.TIMEOUT
        self.error_msg = "Operation timeout"
        self.end_time = time.time()

    def __str__(self) -> str:
        loc_info = ""
        if self.current_location and self.target_location:
            loc_info = f", {self.current_location.name} -> {self.target_location.name}"
        return f"OperationTask(id={self.task_id}, type={self.operation_type.value}{loc_info}, status={self.status.value})"


class OperationScheduler:
    """操作调度器"""

    def __init__(self, factory_layout: Optional[FactoryLayout] = None):
        """初始化调度器
        
        Args:
            factory_layout: 工厂布局实例，如果为None则使用全局默认实例
        """
        self.task_queue: List[OperationTask] = []
        self.completed_tasks: List[OperationTask] = []
        self.failed_tasks: List[OperationTask] = []
        self.factory_layout = factory_layout or DEFAULT_FACTORY_LAYOUT

    def add_task(self, 
                 operation_type: OperationType, 
                 task_id: str,
                 current_location: Optional[Location] = None,
                 target_location: Optional[Location] = None) -> OperationTask:
        """添加任务到队列
        
        Args:
            operation_type: 操作类型
            task_id: 任务ID
            current_location: 当前位置
            target_location: 目标位置
        """
        task = OperationTask(
            operation_type=operation_type,
            task_id=task_id,
            current_location=current_location,
            target_location=target_location,
            factory_layout=self.factory_layout
        )
        self.task_queue.append(task)
        return task

    def get_next_task(self) -> Optional[OperationTask]:
        """获取下一个待执行的任务"""
        for task in self.task_queue:
            if task.status == OperationStatus.PENDING:
                return task
        return None

    def get_task_by_id(self, task_id: str) -> Optional[OperationTask]:
        """根据ID获取任务"""
        for task in self.task_queue:
            if task.task_id == task_id:
                return task
        return None

    def get_tasks_by_type(self, operation_type: OperationType) -> List[OperationTask]:
        """获取指定类型的所有任务"""
        return [task for task in self.task_queue if task.operation_type == operation_type]

    def get_pending_count(self) -> int:
        """获取待执行任务数"""
        return sum(1 for task in self.task_queue if task.status == OperationStatus.PENDING)

    def get_running_count(self) -> int:
        """获取运行中的任务数"""
        return sum(1 for task in self.task_queue if task.status == OperationStatus.RUNNING)

    def estimate_total_time_ms(self) -> int:
        """估计所有待执行任务总耗时（毫秒）"""
        total_ms = 0
        for task in self.task_queue:
            if task.status == OperationStatus.PENDING or task.status == OperationStatus.RUNNING:
                total_ms += task.get_estimated_time_ms()
        return total_ms

    def estimate_total_time_seconds(self) -> float:
        """估计所有待执行任务总耗时（秒）"""
        return self.estimate_total_time_ms() / 1000.0

    def get_statistics(self) -> dict:
        """获取调度统计信息"""
        return {
            "total_tasks": len(self.task_queue),
            "pending_tasks": self.get_pending_count(),
            "running_tasks": self.get_running_count(),
            "completed_tasks": len(self.completed_tasks),
            "failed_tasks": len(self.failed_tasks),
            "estimated_remaining_time_ms": self.estimate_total_time_ms(),
            "estimated_remaining_time_seconds": self.estimate_total_time_seconds(),
        }

    def print_statistics(self) -> None:
        """打印统计信息"""
        stats = self.get_statistics()
        print("\n=== Operation Scheduler Statistics ===")
        print(f"Total tasks: {stats['total_tasks']}")
        print(f"Pending tasks: {stats['pending_tasks']}")
        print(f"Running tasks: {stats['running_tasks']}")
        print(f"Completed tasks: {stats['completed_tasks']}")
        print(f"Failed tasks: {stats['failed_tasks']}")
        print(f"Estimated remaining time: {stats['estimated_remaining_time_seconds']:.2f}s")
        print("=====================================\n")

    def print_queue(self) -> None:
        """打印任务队列"""
        print("\n=== Task Queue ===")
        for i, task in enumerate(self.task_queue, 1):
            prop = task.property
            est_time = task.get_estimated_time_seconds()
            print(f"{i}. {task.task_id}")
            print(f"   Type: {task.operation_type.value}")
            print(f"   Description: {prop.operation_desc}")
            if task.current_location and task.target_location:
                print(f"   Route: {task.current_location.name} -> {task.target_location.name}")
            print(f"   Status: {task.status.value}")
            print(f"   Estimated time: {est_time:.1f}s")
            print(f"   Priority: {prop.priority}")
        print("==================\n")


@dataclass
class SimulationStep:
    task: OperationTask
    order_id: str
    battery_index: int
    start_time_ms: int
    end_time_ms: int
    bubble_time_ms: int

    @property
    def operation_duration_ms(self) -> int:
        return self.end_time_ms - self.start_time_ms


@dataclass
class SimulationResult:
    steps: List[SimulationStep] = field(default_factory=list)

    @property
    def makespan_ms(self) -> int:
        if not self.steps:
            return 0
        return max(step.end_time_ms for step in self.steps)

    @property
    def total_bubble_ms(self) -> int:
        return sum(step.bubble_time_ms for step in self.steps)

    @property
    def total_operation_time_ms(self) -> int:
        return sum(step.operation_duration_ms for step in self.steps)

    def step_by_task_id(self) -> Dict[str, SimulationStep]:
        return {step.task.task_id: step for step in self.steps}


def _build_task_id(order_id: str, battery_index: int, op_type: OperationType) -> str:
    return f"{order_id}_{op_type.name.lower()}_{battery_index}"


def build_winghui_order_tasks(order_id: str, battery_count: int, layout: FactoryLayout) -> List[OperationTask]:
    warehouse = layout.get_location(LocationType.WAREHOUSE)
    plc1 = layout.get_location(LocationType.PLC1_INTERACT_A)
    plc2 = layout.get_location(LocationType.PLC2_INTERACT_A)

    if not (warehouse and plc1 and plc2):
        raise ValueError("关键位置尚未初始化：仓库或PLC交互点缺失")

    tasks: List[OperationTask] = []
    for battery_index in range(1, battery_count + 1):
        tasks.append(OperationTask(
            operation_type=OperationType.LOAD_RAW_MATERIALS,
            task_id=_build_task_id(order_id, battery_index, OperationType.LOAD_RAW_MATERIALS),
            current_location=warehouse,
            target_location=plc1,
            factory_layout=layout,
            metadata={
                "order_id": order_id,
                "battery_index": battery_index,
                "stage": "load"
            }
        ))
        tasks.append(OperationTask(
            operation_type=OperationType.MATERIAL_TRANSFER,
            task_id=_build_task_id(order_id, battery_index, OperationType.MATERIAL_TRANSFER),
            current_location=plc1,
            target_location=plc2,
            factory_layout=layout,
            metadata={
                "order_id": order_id,
                "battery_index": battery_index,
                "stage": "transfer"
            }
        ))
        tasks.append(OperationTask(
            operation_type=OperationType.STORE_GOODS,
            task_id=_build_task_id(order_id, battery_index, OperationType.STORE_GOODS),
            current_location=plc2,
            target_location=warehouse,
            factory_layout=layout,
            metadata={
                "order_id": order_id,
                "battery_index": battery_index,
                "stage": "store"
            }
        ))

    return tasks


def simulate_native_winghui_pipeline(order_quantities: List[int],
                                     layout: FactoryLayout = DEFAULT_FACTORY_LAYOUT,
                                     bubble_ms: int = 2500) -> SimulationResult:
    all_tasks: List[OperationTask] = []
    for idx, quantity in enumerate(order_quantities, start=1):
        order_id = f"ORDER{idx:02d}"
        all_tasks.extend(build_winghui_order_tasks(order_id, quantity, layout))

    steps: List[SimulationStep] = []
    current_time = 0
    for position, task in enumerate(all_tasks):
        positional_bubble = bubble_ms if position > 0 else 0
        start_time = current_time + positional_bubble
        duration = task.get_estimated_time_ms()
        end_time = start_time + duration
        metadata = task.metadata
        steps.append(SimulationStep(
            task=task,
            order_id=metadata.get("order_id", ""),
            battery_index=metadata.get("battery_index", 0),
            start_time_ms=start_time,
            end_time_ms=end_time,
            bubble_time_ms=positional_bubble
        ))
        current_time = end_time

    return SimulationResult(steps=steps)


def simulate_optimized_winghui_pipeline(order_quantities: List[int],
                                        layout: FactoryLayout = DEFAULT_FACTORY_LAYOUT) -> SimulationResult:
    pending = []
    for idx, quantity in enumerate(order_quantities, start=1):
        order_id = f"ORDER{idx:02d}"
        pending.extend(build_winghui_order_tasks(order_id, quantity, layout))

    agv_location = layout.get_location(LocationType.WAREHOUSE)
    current_time = 0
    steps: List[SimulationStep] = []

    while pending:
        best_task = min(
            pending,
            key=lambda t: layout.calculate_travel_time_ms(agv_location, t.current_location)
            if agv_location and t.current_location else 0
        )
        travel_ms = layout.calculate_travel_time_ms(agv_location, best_task.current_location)
        start_time = current_time + travel_ms
        duration = best_task.get_estimated_time_ms()
        end_time = start_time + duration
        metadata = best_task.metadata
        steps.append(SimulationStep(
            task=best_task,
            order_id=metadata.get("order_id", ""),
            battery_index=metadata.get("battery_index", 0),
            start_time_ms=start_time,
            end_time_ms=end_time,
            bubble_time_ms=travel_ms
        ))
        current_time = end_time
        agv_location = best_task.target_location or agv_location
        pending.remove(best_task)

    return SimulationResult(steps=steps)


def compare_task_bubbles(native_result: SimulationResult,
                         optimized_result: SimulationResult) -> List[Dict[str, Any]]:
    native_map = native_result.step_by_task_id()
    optimized_map = optimized_result.step_by_task_id()
    comparisons = []
    for task_id in sorted(native_map):
        native_step = native_map[task_id]
        optimized_step = optimized_map.get(task_id)
        if not optimized_step:
            continue
        comparisons.append({
            "task_id": task_id,
            "operation": native_step.task.operation_type.value,
            "order_id": native_step.order_id,
            "battery_index": native_step.battery_index,
            "native_bubble_ms": native_step.bubble_time_ms,
            "optimized_bubble_ms": optimized_step.bubble_time_ms,
            "bubble_delta_ms": native_step.bubble_time_ms - optimized_step.bubble_time_ms,
            "native_duration_ms": native_step.operation_duration_ms,
            "optimized_duration_ms": optimized_step.operation_duration_ms,
        })
    return comparisons


# 辅助函数
def get_operation_property(operation_type: OperationType) -> OperationProperty:
    """根据操作类型获取属性"""
    return OPERATION_PROPERTIES_MAP.get(operation_type)


def get_all_operations() -> dict:
    """获取所有操作的属性"""
    return {op_type.value: prop for op_type, prop in OPERATION_PROPERTIES_MAP.items()}


def print_operation_summary(factory_layout: Optional[FactoryLayout] = None) -> None:
    """打印所有操作的摘要"""
    layout = factory_layout or DEFAULT_FACTORY_LAYOUT
    print("\n=== Operation Summary ===")
    print(f"{'Operation':<35} {'Base(s)':<10} {'Priority':<10} {'Description'}")
    print("-" * 85)
    for op_type in OPERATION_PRIORITY_ORDER:
        prop = OPERATION_PROPERTIES_MAP[op_type]
        print(f"{prop.operation_name:<35} {prop.get_time_overhead_seconds():<10.1f} {prop.priority:<10} {prop.operation_desc}")
    print("===========================\n")


if __name__ == "__main__":
    # 演示用法
    print_operation_summary()
    
    # 打印工厂布局
    DEFAULT_FACTORY_LAYOUT.print_layout()

    # 创建调度器示例
    scheduler = OperationScheduler(DEFAULT_FACTORY_LAYOUT)
    
    # 获取位置
    warehouse = DEFAULT_FACTORY_LAYOUT.get_location(LocationType.WAREHOUSE)
    waste_point = DEFAULT_FACTORY_LAYOUT.get_location(LocationType.WASTE_POINT)
    plc1_a = DEFAULT_FACTORY_LAYOUT.get_location(LocationType.PLC1_INTERACT_A)
    plc2_a = DEFAULT_FACTORY_LAYOUT.get_location(LocationType.PLC2_INTERACT_A)

    # 添加一些示例任务，包括位置信息
    scheduler.add_task(OperationType.LOAD_RAW_MATERIALS, "task_001", 
                      warehouse, plc1_a)
    scheduler.add_task(OperationType.STORE_GOODS, "task_002", 
                      plc2_a, warehouse)
    scheduler.add_task(OperationType.MATERIAL_TRANSFER, "task_003", 
                      plc1_a, plc2_a)
    scheduler.add_task(OperationType.CLEAR_WASTE, "task_004", 
                      warehouse, waste_point)
    scheduler.add_task(OperationType.LOAD_RAW_MATERIALS, "task_005", 
                      warehouse, plc1_a)

    # 打印队列
    scheduler.print_queue()

    # 打印统计信息
    scheduler.print_statistics()

    order_quantities = [4, 8, 12]
    native_result = simulate_native_winghui_pipeline(order_quantities)
    optimized_result = simulate_optimized_winghui_pipeline(order_quantities)

    makespan_delta = native_result.makespan_ms - optimized_result.makespan_ms
    print("\n=== Winghui Pipeline Simulation Comparison ===")
    print(f"Native makespan: {native_result.makespan_ms}ms, total bubble: {native_result.total_bubble_ms}ms")
    print(f"Optimized makespan: {optimized_result.makespan_ms}ms, total bubble: {optimized_result.total_bubble_ms}ms")
    print(f"Makespan reduction: {makespan_delta}ms")

    comparisons = compare_task_bubbles(native_result, optimized_result)
    filtered_comparisons = [c for c in comparisons if c["bubble_delta_ms"] > 0]
    top_improvements = sorted(filtered_comparisons, key=lambda c: c["bubble_delta_ms"], reverse=True)[:5]
    if top_improvements:
        print("Top bubble reductions:")
        for comp in top_improvements:
            print(f"  {comp['task_id']}: {comp['native_bubble_ms']}ms -> {comp['optimized_bubble_ms']}ms (delta {comp['bubble_delta_ms']}ms) [{comp['operation']} | {comp['order_id']}#{comp['battery_index']}]")
    else:
        print("No bubble improvement was observed in the baseline tasks.")

    # 演示任务执行流程
    print("=== Simulating Task Execution ===")
    task = scheduler.get_next_task()
    if task:
        print(f"Executing: {task}")
        task.mark_running()
        print(f"Status: {task.status.value}")
        print(f"Estimated time: {task.get_estimated_time_seconds():.2f}s")
        
        # 模拟执行延迟
        time.sleep(0.5)
        
        task.mark_completed()
        scheduler.completed_tasks.append(task)
        scheduler.task_queue.remove(task)
        print(f"Completed in: {task.duration_ms()}ms (simulated)")

    scheduler.print_statistics()
