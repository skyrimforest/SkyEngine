"""
@Project ：SkyEngine
@File    ：SCHEDULE_DECISION_ANALYSIS.md
@Author  ：Skyrimforest
@Date    ：2025/12/16

ScheduleDecision 概念分析与重构建议
"""

# ScheduleDecision 是什么？

`ScheduleDecision` 是在 `run_preexperiment_new.py` 中定义的数据结构，表示 **已做出的调度决策**。

## 结构定义

```python
@dataclass
class ScheduleDecision:
    """单个调度决策"""
    job_id: str
    operation_idx: int
    machine_id: int
    start_time: float
    end_time: float
    agv_travel_time: float
    agv_waiting_time: float
    start_pos: Tuple[float, float]
    end_pos: Tuple[float, float]
```

## 概念含义

ScheduleDecision 记录了某个 **工件的某个工序** 在调度后的完整执行计划：

| 字段 | 含义 | 用途 |
|------|------|------|
| `job_id` | 工件ID | 追踪该决策属于哪个工件 |
| `operation_idx` | 工序序号 | 标识该工件的第几道工序 |
| `machine_id` | 分配的机器ID | 该工序被分配到哪台机器 |
| `start_time` | 开始时间 | 工序何时开始加工 |
| `end_time` | 结束时间 | 工序何时完成加工 |
| `agv_travel_time` | AGV运输时间 | 运输该工序所需的时间 |
| `agv_waiting_time` | AGV等待时间 | AGV因系统拥堵而等待的时间 |
| `start_pos` | 起始位置 | 工序所在机器的位置 |
| `end_pos` | 结束位置 | 下一台机器的位置 |

## 现有类似结构

### 1. `Operation` (packet_factory/structure.py)

```python
@dataclass
class Operation:
    job_id: int
    op_id: int
    machine_options: List[int]
    proc_time: float
    
    # 调度决策字段
    assigned_machine: Optional[int] = None
    assigned_agv: Optional[int] = None
    assigned_node: Optional[int] = None
    
    # 动态状态
    status: str = "PENDING"
    created_at: float = 0.0
    arrive_machine_at: float = -1
    start_process_at: float = -1
    finish_process_at: float = -1
    wait_for_machine_time: float = 0.0
```

**相似度**: ⭐⭐⭐⭐ (80%)
- ✅ 包含 job_id, op_id, assigned_machine
- ✅ 包含 start_process_at, finish_process_at (对应 start_time, end_time)
- ✅ 包含 wait_for_machine_time (部分对应 agv_waiting_time)
- ❌ 缺少 agv_travel_time, start_pos, end_pos

### 2. `RoutingTask` (packet_factory/structure.py)

```python
@dataclass
class RoutingTask:
    task_id: int
    job_id: int
    op_id: int
    source: int
    destination: int
    ready_time: float
    
    # 状态跟踪
    status: str = "PENDING"
    assigned_agv: Optional[int] = None
    create_time: float = -1
    assign_time: float = -1
    pickup_time: float = -1
    delivery_time: float = -1
```

**相似度**: ⭐⭐⭐ (60%)
- ✅ 包含 job_id, op_id
- ✅ 包含 source, destination (位置信息)
- ✅ 包含 pickup_time, delivery_time (AGV时间)
- ❌ 缺少 start_process_at, finish_process_at (处理时间)

### 3. `ScheduledOperation` (job_shop_lib)

```python
class ScheduledOperation:
    operation: Operation
    start_time: int
    machine_id: int
```

**相似度**: ⭐⭐⭐ (60%)
- ✅ 包含 operation 对象引用、start_time、machine_id
- ❌ 缺少 end_time, AGV相关字段

---

# 重构建议

## 方案1: 扩展 `Operation` 类 ✅ 推荐

直接在 `Operation` 中添加缺失的字段：

```python
@dataclass
class Operation:
    job_id: int
    op_id: int
    machine_options: List[int]
    proc_time: float
    release: float = 0.0
    due: Optional[float] = None
    
    # 调度决策
    assigned_machine: Optional[int] = None
    assigned_node: Optional[int] = None
    
    # 动态状态
    status: str = "PENDING"
    created_at: float = 0.0
    arrive_machine_at: float = -1
    start_process_at: float = -1
    finish_process_at: float = -1
    
    # ✨ 新增：AGV相关字段
    agv_travel_time: float = 0.0
    agv_waiting_time: float = 0.0
    wait_for_machine_time: float = 0.0
    source_node: Optional[int] = None
    destination_node: Optional[int] = None
```

**优点**:
- ✅ 一个对象完整记录调度决策的所有信息
- ✅ 与现有数据结构无缝集成
- ✅ Operation对象即可用于运行时跟踪，也可用于决策分析
- ✅ 避免数据重复

**缺点**:
- Operation 对象会变得有些臃肿

## 方案2: 创建 `ScheduleDecision` 类（复用性更好）

在 `structure.py` 中创建专门的 `ScheduleDecision` 类：

```python
@dataclass
class ScheduleDecision:
    """完整的调度决策记录"""
    job_id: int
    op_id: int
    operation: Operation  # 操作对象引用
    
    # 调度结果
    assigned_machine: int
    assigned_node: int
    
    # 时间信息
    start_time: float
    end_time: float
    processing_time: float
    
    # AGV相关
    agv_travel_time: float
    agv_waiting_time: float
    source_node: int
    destination_node: int
    
    # 状态
    status: str = "PENDING"  # PENDING, ASSIGNED, IN_PROGRESS, COMPLETED
    
    @property
    def makespan(self) -> float:
        """该决策对总时长的贡献"""
        return self.end_time
    
    @property
    def total_time(self) -> float:
        """包括AGV等待的总时间"""
        return self.processing_time + self.agv_travel_time + self.agv_waiting_time
```

**优点**:
- ✅ 专门用于记录"已做出的决策"
- ✅ 与运行时的 Operation 状态分离
- ✅ 可以方便地用于决策分析、性能评估
- ✅ 提供专用的计算方法（makespan, total_time）

**缺点**:
- 需要维护额外的数据结构

## 方案3: 混合方案 ⭐⭐⭐⭐⭐ 最推荐

在 packet_factory 中同时保留两个概念：
1. **Operation**: 工序的定义和运行时状态
2. **ScheduleDecision**: 调度决策的完整记录

```python
# Operation: 定义 + 运行时状态
@dataclass
class Operation:
    # ... 现有字段 ...
    assigned_machine: Optional[int] = None
    assigned_node: Optional[int] = None
    status: str = "PENDING"
    start_process_at: float = -1
    finish_process_at: float = -1

# ScheduleDecision: 决策的完整记录
@dataclass
class ScheduleDecision:
    """调度决策的完整快照"""
    operation: Operation  # 引用
    assigned_machine: int
    start_time: float
    end_time: float
    agv_travel_time: float
    agv_waiting_time: float
    source_node: int
    destination_node: int
    decided_at: float  # 何时做出的决策
```

这样可以：
- Operation 追踪运行时的演变过程
- ScheduleDecision 记录关键决策点的快照
- 两者相辅相成，支持完整的决策分析

---

# 改进 run_preexperiment_new.py 的方案

### 当前方式
```python
class SimplifiedOrToolsBaseline:
    def schedule(self, jobs):
        decisions = []
        # ... 逻辑 ...
        decisions.append(ScheduleDecision(...))
        return makespan, decisions, metrics
```

### 改进方式（使用 Operation）
```python
class SimplifiedOrToolsBaseline:
    def schedule(self, jobs: List[Job]):
        """
        使用 Operation 对象直接记录调度决策
        """
        for job in jobs:
            for op_idx, operation in enumerate(job.ops):
                # 做调度决策
                operation.assigned_machine = chosen_machine
                operation.assigned_node = machine_node
                operation.start_process_at = start_time
                operation.finish_process_at = end_time
                operation.agv_travel_time = travel_time
                operation.agv_waiting_time = waiting_time
        
        # 直接从 job.ops 收集决策信息用于分析
        return makespan, jobs, metrics
```

**优势**:
- ✅ 不需要创建额外的 ScheduleDecision 对象
- ✅ Operation 对象本身就完整记录了决策
- ✅ 与 PacketFactory 的数据结构统一
- ✅ 减少代码重复

---

# 建议行动

1. **在 `sky_executor/packet_factory/factory/Utils/structure.py` 中扩展 `Operation`**:
   - 添加 `agv_travel_time`, `agv_waiting_time` 字段
   - 添加 `source_node`, `destination_node` 字段

2. **在 `run_preexperiment_new.py` 中采用混合方案**:
   ```python
   # 可选：创建 ScheduleDecision 作为决策快照
   @dataclass
   class ScheduleDecision:
       operation: Operation
       decided_at: float
   
   # 主要逻辑改为直接修改 Operation 对象
   ```

3. **更新调度算法**:
   - 直接操作 `Job.ops[i]` 而不是创建中间对象
   - 使用 `operation.start_process_at` 代替 `decision.start_time`

---

# 代码示例对比

## 改进前
```python
def schedule(self, jobs):
    decisions = []
    for job in jobs:
        for op_idx, (machine_id, proc_time) in enumerate(job.operations):
            decision = ScheduleDecision(
                job_id=job.job_id,
                operation_idx=op_idx,
                machine_id=machine_id,
                start_time=start_time,
                end_time=end_time,
                agv_travel_time=travel_time,
                agv_waiting_time=waiting_time,
                start_pos=(0, 0),
                end_pos=(0, 0)
            )
            decisions.append(decision)
    return makespan, decisions, metrics
```

## 改进后
```python
def schedule(self, jobs: List[Job]):
    for job in jobs:
        for op in job.ops:
            op.assigned_machine = machine_id
            op.assigned_node = machine_node
            op.start_process_at = start_time
            op.finish_process_at = end_time
            op.agv_travel_time = travel_time
            op.agv_waiting_time = waiting_time
            op.source_node = source_node
            op.destination_node = destination_node
    
    return makespan, jobs, metrics
```

**优势**:
- ❌ 移除了临时的 `ScheduleDecision` 对象
- ✅ Operation 对象充当了决策记录的角色
- ✅ 数据更紧凑，结构更清晰
- ✅ 与 PacketFactory 的数据模型完全对齐

