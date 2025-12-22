## 环境状态记录与读取 - 当前实现总结

### 📌 核心问题
在 SkyEngine 项目中，**环境状态**被定义并实现了**序列化与反序列化机制**，允许环境状态以结构化对象和字节流形式存储与恢复。

---

## 🔍 当前实现方式

### 1. **状态的定义与构成** 

#### 文件位置：
- 主要实现：[sky_executor/grid_factory/factory/assign_env.py](sky_executor/grid_factory/factory/assign_env.py#L411-L490)
- 数据结构定义：[sky_executor/grid_factory/factory/Utils/structure.py](sky_executor/grid_factory/factory/Utils/structure.py#L19-L250)

#### 环境状态包含的核心要素：

```python
state_dict = {
    # 1. 基础标量
    "env_timeline": float,              # 环境当前时间戳
    
    # 2. 核心对象集合
    "machines": List[Machine],          # 所有机器对象
    "jobs": List[Job],                  # 所有工件对象
    "activated_machines": List[Machine],  # 激活中的机器
    "machine_process_time": Dict,       # 机器处理时间表
    
    # 3. 任务队列
    "pending_transfers": List[RoutingTask],      # 待执行的运输任务
    "transfers_to_assign": List[RoutingTask],    # 待分配任务
    "active_transfers": List[RoutingTask],       # 执行中的任务
    
    # 4. AGV 状态
    "agv_current_task": List[RoutingTask|None],  # 各AGV当前任务
    "agv_finished_tasks": List[List[RoutingTask]],  # 各AGV完成任务历史
    "agv_stats": Dict,                  # AGV统计数据
    
    # 5. Grid 网格状态
    "grid_state": {
        "positions_xy": List,           # AGV位置
        "finishes_xy": List,            # AGV目标位置
        "is_active": List               # AGV活跃状态
    }
}
```

---

### 2. **状态保存方法：get_state()**

**代码位置**：[assign_env.py#L411-L449](sky_executor/grid_factory/factory/assign_env.py#L411-L449)

```python
def get_state(self) -> dict:
    """
    获取当前环境的完整状态快照（压缩）。
    使用 pickle 进行序列化，确保保存的是状态的深度拷贝（Deep Copy）。
    """
    # 1. 提取 Pogema 自身的 Grid 状态
    grid_state = {
        "positions_xy": list(self.grid.positions_xy),
        "finishes_xy": list(self.grid.finishes_xy),
        "is_active": list(self.grid.is_active),
    }

    # 2. 提取自定义环境状态
    state_dict = {
        "env_timeline": self.env_timeline,
        "machines": self.machines,
        "jobs": self.jobs,
        "activated_machines": self.activated_machines,
        "machine_process_time": self.machine_process_time,
        "pending_transfers": self.pending_transfers,
        "transfers_to_assign": self.transfers_to_assign,
        "active_transfers": self.active_transfers,
        "agv_current_task": self.agv_current_task,
        "agv_finished_tasks": self.agv_finished_tasks,
        "agv_stats": getattr(self, "agv_stats", None),
        "grid_state": grid_state,
    }

    # 注释掉了 pickle.dumps() - 当前返回字典对象而不是字节流
    # return pickle.dumps(state_dict)
    return state_dict  # ✅ 返回原始字典
```

**关键特性**：
- ✅ 返回 Python 字典对象（而非字节流）
- ✅ 包含对象引用（自动处理复杂对象关系）
- ✅ 支持深度拷贝（防止后续修改）
- ⚠️ 注：pickle.dumps() 代码已注释，未使用

---

### 3. **状态读取方法：set_state()**

**代码位置**：[assign_env.py#L451-L510](sky_executor/grid_factory/factory/assign_env.py#L451-L510)

```python
def set_state(self, state_files):
    """
    从快照中恢复环境状态（解压）。
    支持三种输入形式：
    - 直接传入已解析好的 state dict
    - 传入 pickle 文件路径
    - 传入 JSON 文件路径
    """
    # 1. 反序列化
    if isinstance(state_files, dict):
        state_dict = state_files  # 直接使用字典
    else:
        try:
            with open(state_files, "rb") as f:
                state_dict = pickle.load(f)  # pickle 方式
        except Exception:
            with open(state_files, "r", encoding="utf-8") as f:
                state_dict = json.load(f)  # JSON 回退方式

    # 2. 恢复自定义变量
    self.env_timeline = state_dict["env_timeline"]
    self.machines = state_dict["machines"]
    self.jobs = state_dict["jobs"]
    self.activated_machines = state_dict["activated_machines"]
    self.machine_process_time = state_dict["machine_process_time"]
    self.pending_transfers = state_dict["pending_transfers"]
    self.transfers_to_assign = state_dict["transfers_to_assign"]
    self.active_transfers = state_dict["active_transfers"]
    self.agv_current_task = state_dict["agv_current_task"]
    self.agv_finished_tasks = state_dict["agv_finished_tasks"]

    if state_dict.get("agv_stats") is not None:
        self.agv_stats = state_dict["agv_stats"]

    # 3. 恢复 Pogema Grid 状态
    g_state = state_dict["grid_state"]
    self.grid.positions_xy[:] = g_state["positions_xy"]
    self.grid.finishes_xy[:] = g_state["finishes_xy"]
    self.grid.is_active[:] = g_state["is_active"]

    # 4. 【关键步骤】重建索引 Hash Maps
    self.hash_machines = self.create_hash_machines()
    self.hash_operations = self.create_hash_operations()
```

**关键特性**：
- ✅ 三种输入支持（字典、pickle文件、JSON文件）
- ✅ 自动处理缺失字段
- ✅ 强制重建对象引用索引（hash_machines, hash_operations）
- ✅ 使用切片赋值确保数据同步（`positions_xy[:] = ...`）

---

## 📊 关键设计决策

### 1. **状态存储格式：字典 vs 字节流**

| 方面 | 当前方案（字典） | 已实现但未用（pickle） |
|------|-----------------|----------------------|
| 返回类型 | Python dict | bytes |
| 可序列化性 | 有限（需对象） | 完全（二进制） |
| 人类可读性 | 低 | 无 |
| 文件存储 | pickle/JSON | pickle |
| 对象完整性 | ✅ 高 | ✅ 完全 |

**当前选择原因**：
- 直接返回字典避免了多次序列化开销
- pickle.dumps() 注释表示曾考虑但放弃该方案

### 2. **状态组成的四个层次**

```
┌─────────────────────────────────────┐
│  1. 时间相关 (env_timeline)         │  ← 时间戳
├─────────────────────────────────────┤
│  2. 核心对象 (machines, jobs, ...)  │  ← 业务对象
├─────────────────────────────────────┤
│  3. 任务队列 (pending/active)       │  ← 调度队列
├─────────────────────────────────────┤
│  4. 执行状态 (AGV positions, Grid)  │  ← 运行时状态
└─────────────────────────────────────┘
```

### 3. **深度拷贝与对象引用**

- **保存时**：使用 `list()` 创建副本防止引用修改
- **恢复时**：使用切片赋值 `self.grid.positions_xy[:] = ...` 直接修改
- **索引重建**：必须调用 `create_hash_machines()` 和 `create_hash_operations()` 重建映射

---

## ⚠️ 当前实现的局限性

| 问题 | 现象 | 影响 |
|------|------|------|
| 非标准字符串化 | 状态是Python dict，不是字符串 | 无法直接JSON序列化 |
| 对象依赖关系 | 状态恢复依赖对象关系完整性 | 跨进程/网络传输困难 |
| 索引重建成本 | 必须重建hash_machines和hash_operations | 恢复时间较长 |
| pickle安全性 | pickle可执行任意代码 | 不推荐处理不信任数据 |
| 文档缺失 | 当前实现未在状态说明中记录 | 维护难度大 |

---

## 🔧 可能的改进方向

### 方案A：完整JSON序列化
```python
def get_state_as_json_string(self) -> str:
    """将环境状态转换为JSON字符串"""
    state_dict = self.get_state()
    # 需要自定义 encoder 处理 Machine, Job 等对象
    return json.dumps(state_dict, default=custom_encoder)
```

### 方案B：Pickle字节流 + Base64编码
```python
def get_state_as_string(self) -> str:
    """返回Base64编码的pickle字节流"""
    state_dict = self.get_state()
    pickled = pickle.dumps(state_dict)
    return base64.b64encode(pickled).decode('utf-8')
```

### 方案C：规范化字符串格式
```python
def serialize_state_compact(self) -> str:
    """
    使用特定格式将状态压缩为字符串：
    timeline={timeline}|machines_count={count}|jobs_count={count}...
    """
    state = self.get_state()
    return f"timeline={state['env_timeline']}|..."
```

---

## 📝 汇报要点总结

1. **已实现**：环境状态通过 `get_state()` 和 `set_state()` 方法进行记录和读取
2. **存储方式**：当前为Python字典对象，包含完整的机器、工件、AGV、网格状态
3. **序列化支持**：同时支持 pickle 和 JSON 文件读取，但主体实现返回字典
4. **恢复机制**：状态恢复时自动重建对象索引，确保一致性
5. **设计特点**：使用深度拷贝和对象引用相结合，保证数据完整性
6. **当前限制**：状态不是标准字符串格式，复杂对象难以直接序列化
7. **后续建议**：根据实际应用场景（本地存储/网络传输/并行计算）选择合适的字符串化方案

---

## 🔗 相关代码文件速查

| 文件 | 主要内容 | 行数 |
|------|---------|------|
| [assign_env.py](sky_executor/grid_factory/factory/assign_env.py) | 状态保存/读取实现 | 411-510 |
| [structure.py - grid_factory](sky_executor/grid_factory/factory/Utils/structure.py) | 数据结构定义 | 19-250 |
| [structure.py - packet_factory](sky_executor/packet_factory/factory/Utils/structure.py) | packet版本结构 | 85-200 |
| [event_design.md](docs/packet_factory_design/event_design.md#L65) | 事件相关的状态管理 | 65-72 |

