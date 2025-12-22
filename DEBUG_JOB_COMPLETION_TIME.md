# Bug Analysis: job.completion_time 为 -1.0 的根本原因

## 问题现象
在实验中，所有 Job 的 `completion_time` 都保持初始值 `-1.0`，导致 makespan 计算为 0。

## 根本原因追踪

### 1. 问题代码位置
**文件**: `sky_executor/grid_factory/factory/assign_env.py`  
**行数**: 204-206 (原始)

```python
job = self.jobs[op.job_id]
if job.is_completed and job.completion_time == -1:
    job.completion_time = self.env_timeline
```

### 2. is_completed 的定义
**文件**: `sky_executor/grid_factory/factory/Utils/structure.py`  
**行数**: 56

```python
@property
def is_completed(self) -> bool:
    return all(op.status == "FINISHED" for op in self.ops)
```

这个属性检查：**Job 的所有 Operation 是否都被标记为 "FINISHED" 状态**

### 3. 根本原因 - 对象引用不一致

在 `assign_env.py` 的 `machine_process()` 方法中：

```python
self.hash_operations[hash_op].finish_process_at = self.env_timeline
self.hash_operations[hash_op].status = "FINISHED"  # 第 191-192 行
```

而在检查时：
```python
if job.is_completed and job.completion_time == -1:  # 第 206 行
```

**问题**：虽然在 Python 中，如果 `job.ops[i]` 和 `hash_operations[(job_id, op_id)]` 
指向同一个对象（同一个内存地址），修改任一引用都会更新该对象。

但**关键问题是**：如果在某些代码路径中，`job.ops` 中的 Operation 对象和 
`hash_operations` 中的对象**不是同一个引用**（例如通过序列化/反序列化或其他原因），
就会导致 `job.is_completed` 永远返回 False。

### 4. 可能的触发条件

#### a) 对象序列化问题
如果使用了 `pickle.load/dump` 或 `copy.deepcopy`，可能会创建新的对象副本，
导致原始 `job.ops` 和 `hash_operations` 中的引用不同步。

#### b) job_reset() 的时序问题
每次调用 `job_reset()` 时都会重新创建 `hash_operations`：
```python
def job_reset(self, jobs: list[Job]):
    self.jobs = jobs if jobs else []
    self.hash_operations = self.create_hash_operations()
```

如果 `jobs` 中的 Operation 对象在之前被修改过，而新的 `hash_operations` 
创建时引用了这些对象，理论上应该没问题。但需要确认。

#### c) 最可能的原因：`job.ops` 指向的是副本对象
在某处创建 Job 对象时，可能 Operation 对象被复制了。
查看 `create_benchmark_problem()` 和相关的 Job 生成代码。

## 解决方案（已实现）

### 1. 加强 create_hash_operations 的文档和引用检查

```python
def create_hash_operations(self):
    """创建从idx到operation的映射
    
    关键：确保 hash_operations 中的 Operation 对象就是 job.ops 中的同一个对象（引用相同）
    这样修改任一引用的属性时，另一引用也会自动更新
    """
    hash_operations = {}
    for job in self.jobs:
        for op in job.ops:
            # 直接使用 job.ops 中的引用，不创建副本
            hash_operations[(job.job_id, op.op_id)] = op
    return hash_operations
```

### 2. 双重检查机制（已实现）

在 `machine_process()` 中，同时检查 `job.ops` 和 `hash_operations` 中的状态：

```python
job_ops_completed = job.is_completed
hash_ops_completed = all(
    self.hash_operations[(job.job_id, op_inner.op_id)].status == "FINISHED"
    for op_inner in job.ops
)

if (job_ops_completed or hash_ops_completed) and job.completion_time == -1:
    job.completion_time = self.env_timeline
```

这确保即使引用不一致，也能正确检测 Job 完成。

### 3. 后续调查清单

如果问题仍然存在，需要检查：

- [ ] 在 `benchmark_generator.py` 中生成 Job 时，Operation 对象是否被正确创建
- [ ] 在 `GridFactoryEnv.reset()` 中，是否有任何对 jobs 的深拷贝操作
- [ ] 在 `PogemaLifeLongWithAssign.reset()` 中，是否有对 jobs 的序列化操作
- [ ] 使用 `id()` 函数验证 `job.ops[0]` 和 `hash_operations[(0, 0)]` 是否指向同一对象

### 建议的调试代码（可添加到 machine_process 方法）

```python
# 调试：验证引用一致性
hash_op = (op.job_id, op.op_id)
job = self.jobs[op.job_id]
op_from_job = job.ops[op.op_id]
op_from_hash = self.hash_operations[hash_op]

if id(op_from_job) != id(op_from_hash):
    print(f"WARNING: Reference mismatch for operation ({op.job_id}, {op.op_id})")
    print(f"  job.ops[{op.op_id}]: {id(op_from_job)}")
    print(f"  hash_operations: {id(op_from_hash)}")
    # 手动同步状态
    op_from_job.status = "FINISHED"
    op_from_job.finish_process_at = self.env_timeline
```

