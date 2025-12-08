# Makespan vs Travel Time 数据异常分析与修复

## 问题现象

实验结果出现了逻辑矛盾：

```
5×3 best:     Makespan=429.67  vs  Travel Time=1300.33  ← 倒过来了！
10×4 best:    Makespan=946.67  vs  Travel Time=1941.33  ← 还是倒过来！
15×5 best:    Makespan=171.33  vs  Travel Time=808.67   ← 继续倒过来！
```

**这是不可能的**，因为 Makespan ≥ Travel Time 总是应该成立的。

---

## 问题原因

### 单位混淆（Unit Mismatch）

在 `run_preexperiment.py` 中的错误代码：

```python
# 原始错误代码
agv_stats = getattr(pogema_env, 'agv_stats', {})
total_agv_travel_time = sum(v.get('dist', 0) for v in agv_stats.values())
#                                     ^^^^ 这是曼哈顿距离！
```

### `agv_stats` 中各字段的含义

从 `grid_factory_env/Utils/assign_env.py` 中的代码：

```python
# 每个时间步更新这些计数器
dist = abs(current_pos[0] - prev_pos[0]) + abs(current_pos[1] - prev_pos[1])  # 曼哈顿距离

stats = {
    "dist": 0,      # ← 累计曼哈顿距离（格子数）
    "loaded": 0,    # ← AGV 携带物品移动的时间步数
    "empty": 0,     # ← AGV 空载移动的时间步数
    "idle": 0       # ← AGV 停止不动的时间步数
}

stats["dist"] += dist              # 累加格子距离
if has_task and is_moving:
    stats["loaded"] += 1           # 有任务且在移动 → loaded 加 1
elif not has_task and is_moving:
    stats["empty"] += 1            # 无任务但在移动 → empty 加 1
else:
    stats["idle"] += 1             # 没有移动 → idle 加 1
```

**关键认识**：
- `dist`: **格子数**（累计曼哈顿距离），范围很大（可能 1000+）
- `loaded`, `empty`, `idle`: **时间步数**（每步加 1），范围是 0~max_steps（2000）
- `makespan`: **时间步数**（最大的任务完成时间）

### 为什么结果乱套了？

```
total_agv_travel_time = sum(dist)  # 1300+ 格子数
makespan = 429                      # 429 时间步

显然：格子数 > 时间步，数值毫无可比性！
```

---

## 修复方案

### 正确的定义

**AGV Travel Time** 应该理解为 **AGV 的实际运动时间**，即：

```python
# 修复后的正确代码
agv_stats = getattr(pogema_env, 'agv_stats', {})

# 各项统计（都是时间步数）
total_agv_loaded_time = sum(v.get('loaded', 0) for v in agv_stats.values())     # 携带物品移动
total_agv_empty_time = sum(v.get('empty', 0) for v in agv_stats.values())       # 空载移动
agv_idle_time_total = sum(v.get('idle', 0) for v in agv_stats.values())         # 停止不动

# AGV 运输距离（仅用于参考，单位是格子数）
total_agv_distance = sum(v.get('dist', 0) for v in agv_stats.values())

# AGV 的实际运动时间 = loaded + empty
# （这是 AGV 真正在动的时间，通常 << makespan，因为有并行性）
total_agv_travel_time = total_agv_loaded_time + total_agv_empty_time
```

### 逻辑关系

现在数据关系就正确了：

```
total_agv_travel_time = loaded + empty  (时间步)
agv_idle_time_total = idle             (时间步)
loaded + empty + idle ≤ makespan × num_agvs  (有并行性，所以可能小于)

且：total_agv_travel_time << makespan  (正常情况)
因为 AGV 并行工作，多个 AGV 的时间累加才能接近 makespan
```

---

## 修复后的预期结果

假设有 3 个 AGV，makespan = 429：

```
理想情况下应该看到类似：
Problem Method Makespan Travel Time (loaded+empty)  Idle Time
5×3     best   429.67   ~150 (3个AGV × ~50步)      ~100
5×3     greedy 381.33   ~140 (3个AGV × ~47步)      ~90

而不是：
Makespan=429 vs Travel Time=1300（完全无法比较）
```

---

## 指标含义澄清

修复后的完整指标解释：

| 指标 | 单位 | 含义 | 正常范围 |
|------|------|------|---------|
| `makespan` | 时间步 | 从开始到所有任务完成 | 0~2000 |
| `total_agv_travel_time` | 时间步 | 所有AGV的运动时间总和 | 0~2000×num_agvs |
| `agv_idle_time_total` | 时间步 | 所有AGV的停止时间总和 | 0~2000×num_agvs |
| `total_agv_distance` | 格子数 | 所有AGV的移动距离（曼哈顿） | 0~(很大) |
| `machine_utilization_avg` | 比率 | 机器的平均工作利用率 | 0~1 |

**关键约束**：
```
loaded + empty + idle = 每个AGV的总时间步 = min(makespan, timeline)
```

因此：
```
total_agv_travel_time ≤ makespan × num_agvs
```

---

## 文件变更

文件：`SkyEngine/experiment/pre_experiment/run_preexperiment.py`

**修改位置**：`run_integrated_experiment()` 函数的 AGV 统计收集部分

**修改前**（错误）：
```python
agv_stats = getattr(pogema_env, 'agv_stats', {})
total_agv_travel_time = sum(v.get('dist', 0) for v in agv_stats.values())
agv_idle_time_total = sum(v.get('idle', 0) for v in agv_stats.values())
```

**修改后**（正确）：
```python
agv_stats = getattr(pogema_env, 'agv_stats', {})

total_agv_loaded_time = sum(v.get('loaded', 0) for v in agv_stats.values())
total_agv_empty_time = sum(v.get('empty', 0) for v in agv_stats.values())
agv_idle_time_total = sum(v.get('idle', 0) for v in agv_stats.values())

total_agv_distance = sum(v.get('dist', 0) for v in agv_stats.values())

# AGV 的实际运动时间（时间步，单位一致）
total_agv_travel_time = total_agv_loaded_time + total_agv_empty_time
```

---

## 验证方法

修复后，应该看到这样的关系：

```python
# 每个AGV的总时间步
total_steps_per_agv = loaded + empty + idle ≈ min(timeline, makespan)

# 所有AGV的总运动时间
total_agv_travel_time = Σ(loaded) + Σ(empty) ≤ makespan × num_agvs

# 应该满足
assert total_agv_travel_time <= makespan * num_agvs
assert total_agv_travel_time + agv_idle_time_total <= makespan * num_agvs
```

如果这些关系成立，说明修复成功！

