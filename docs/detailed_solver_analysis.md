# 深度解析：为什么加了AGV约束还不够？Greedy如何工作？

## 问题1: 为什么加了AGV约束还存在问题？

### 发现的Bug
```python
# experiment/pre_experiment/run_preexperiment.py 第308行
job_solver = JobSolverFactory.create(job_solver_name)  # ❌ 没有传递n_agvs！

# 应该是：
job_solver = JobSolverFactory.create(job_solver_name, 
                                     consider_agv_delay=True,
                                     n_agvs=n_agvs)  # ✅ 传递AGV数量
```

**结果**: 即使我在ORScheduler.py中添加了AGV资源约束，实际运行时`n_agvs=None`，所以约束没有生效！

### 即使传递了n_agvs，仍然不够的原因

OR-Tools的AGV约束是**简化的资源约束**：

```python
# ORScheduler.py中的AGV约束（我添加的）
model.AddCumulative(transfer_intervals, demands, n_agvs)
# 含义：任何时刻，正在转运的任务数 ≤ n_agvs
```

**这个约束的局限性**：

1. **基于估计的转运时间**
```python
transfer_time = manhattan_distance(M1, M2)  # 估计=5步

实际转运时间可能是：
- 最好情况：5步（直线无障碍）
- 一般情况：7-8步（需要等待、绕路）
- 最坏情况：10+步（严重拥堵）

问题：OR-Tools基于"5步"做资源分配，实际需要"8步"
→ 资源冲突仍然发生！
```

2. **无法建模路径冲突**
```
时刻5:
  AGV1: 在(2,3)，目标M5(5,5) - 需要路径 →→→↑↑
  AGV2: 在(4,2)，目标M3(3,3) - 需要路径 ←↑

冲突点: (3,3) 两个AGV会在这里相遇！

OR-Tools的cumulative约束：
  ✓ 知道两个AGV都在使用
  ✗ 不知道它们会在(3,3)冲突
  ✗ 不知道需要额外等待时间
```

3. **AGV分配问题未建模**
```python
# OR-Tools只知道：
"有2个AGV可用，当前3个转运任务"
→ 安排时间错开，保证任意时刻≤2个

# 但不知道：
"AGV1在M1附近，AGV2在M5附近"
→ 如果让AGV1去M5、AGV2去M1，会浪费很多时间

问题：AGV的"位置"和"派遣"没有建模
```

---

## 问题2: 最优求解器只是将AGV作为资源约束？

**是的，而且是非常粗糙的资源约束！**

### OR-Tools模型的三层抽象

#### 第一层：纯JSSP（无AGV）
```python
# 只建模机器和操作
for op in operations:
    model.Add(end_prev <= start_curr)  # 前后顺序
model.AddNoOverlap(machine_intervals)  # 机器互斥
```
**结果**: FT06找到最优解55 ✅

#### 第二层：JSSP + AGV延迟估计
```python
# 添加转运延迟
agv_delay = manhattan_distance(M_prev, M_curr)
model.Add(end_prev + agv_delay <= start_curr)
```
**结果**: 仍然假设无限AGV，计划过于乐观 ❌

#### 第三层：JSSP + AGV资源约束（我添加的）
```python
# 添加AGV数量限制
model.AddCumulative(transfer_intervals, demands, n_agvs)
```
**结果**: 稍好，但仍然不够，因为：
- 转运时间仍然是估计的
- 路径冲突未建模
- AGV位置和派遣未建模

#### 理想的第四层：完整AGV建模（极其复杂）
```python
# 需要添加的约束：

# 1. 每个AGV的轨迹变量
for agv_id in range(n_agvs):
    for t in range(horizon):
        agv_location[agv_id, t] = (x, y)

# 2. AGV在网格上的移动约束
model.Add(|x[t+1] - x[t]| + |y[t+1] - y[t]| <= 1)

# 3. 路径不冲突（同一格子同一时刻最多1个AGV）
for x, y in grid:
    for t in range(horizon):
        model.Add(sum(agv_at[agv_id, x, y, t]) <= 1)

# 4. AGV任务分配
for transfer_task in tasks:
    assigned_agv[task] = some_agv_id
    
# 5. 路径规划集成到调度中
# ...

问题：变量数爆炸！
- 10个job × 5个op × 20×20网格 × 200步 × 3个AGV
- ≈ 6,000,000 个变量
- 求解时间：几小时甚至无法求解
```

**所以OR-Tools只能做粗糙的资源约束，无法精确建模AGV！**

---

## 问题3: Greedy求解器依靠什么原则？

让我详细解析Greedy的工作机制：

### Greedy的核心思想
```python
# 不做全局规划，每个时间步根据当前状态做最优决策
while 有未完成的操作:
    1. 观察当前状态（实时）
    2. 找出所有"ready"的操作（前序已完成）
    3. 根据优先级规则选一个操作
    4. 分配给可用的机器
    5. 请求AGV转运（如果需要）
```

### Greedy的具体工作流程

#### 初始化阶段
```python
# sky_executor/grid_factory/factory/Component/JobSolver/utils/op_priority_greedy.py

def priority_greedy(jobs, machines, priority_rule="SPT"):
    # 1. 初始化数据结构
    m_avail = {m.id: 0.0 for m in machines}  # 机器空闲时间
    pending_ops = [op for job in jobs for op in job.ops]  # 待调度操作
    op_meta = {}  # 操作元数据
    transfers = []  # 转运请求
```

#### 主循环：贪心决策
```python
    while len(pending_ops) > 0:
        # 2. 找出所有ready的操作
        ready_ops = []
        for op in pending_ops:
            if op.op_id == 0:  # 第一个操作总是ready
                ready_ops.append(op)
            else:
                prev_op = job.ops[op.op_id - 1]
                if prev_op已完成:  # 前序完成才ready
                    ready_ops.append(op)
        
        if not ready_ops:
            break  # 没有ready的，可能有bug
        
        # 3. 根据优先级规则排序
        ready_ops = sort_by_priority(ready_ops, priority_rule)
        
        # 4. 选择最高优先级的操作
        chosen_op = ready_ops[0]
```

#### 优先级规则详解
```python
def sort_by_priority(ops, rule):
    if rule == "SPT":  # Shortest Processing Time
        # 加工时间短的优先
        return sorted(ops, key=lambda op: op.proc_time)
    
    elif rule == "FIFO":  # First In First Out
        # Job ID小的优先
        return sorted(ops, key=lambda op: (op.job_id, op.op_id))
    
    elif rule == "LPT":  # Longest Processing Time
        # 加工时间长的优先
        return sorted(ops, key=lambda op: -op.proc_time)
    
    elif rule == "RANDOM":
        # 随机选择
        return random.shuffle(ops)
```

**为什么SPT（最短加工时间优先）效果好？**
- 快速清空短任务 → 减少等待
- 避免长任务阻塞 → 提高吞吐量
- 在车间调度中是经典启发式

#### 机器分配
```python
        # 5. 为chosen_op选择机器
        best_machine = None
        earliest_start = float('inf')
        
        for machine_id in chosen_op.machine_options:
            # 计算在这台机器上的最早开始时间
            machine_avail_time = m_avail[machine_id]
            
            # 如果有前序操作，考虑转运时间
            if chosen_op.op_id > 0:
                prev_machine = 前一个操作的机器
                transfer_time = estimate_transfer(prev_machine, machine_id)
                prev_end_time = 前一个操作的结束时间
                
                start_time = max(machine_avail_time, 
                                prev_end_time + transfer_time)
            else:
                start_time = machine_avail_time
            
            # 选择最早能开始的机器
            if start_time < earliest_start:
                earliest_start = start_time
                best_machine = machine_id
        
        # 6. 分配！
        分配chosen_op到best_machine
        更新m_avail[best_machine] = earliest_start + proc_time
        
        # 7. 如果需要转运，记录转运请求
        if 有前序操作:
            transfers.append({
                'from': prev_machine,
                'to': best_machine,
                'ready_time': prev_end_time
            })
        
        # 8. 从pending中移除
        pending_ops.remove(chosen_op)
```

### Greedy vs Best的关键差异

| 维度 | Best (OR-Tools) | Greedy (Priority) |
|------|-----------------|-------------------|
| **决策时机** | t=0时刻一次性决策 | 每个时间步动态决策 |
| **信息来源** | 估计的转运时间 | 实际的系统状态 |
| **AGV感知** | 不知道AGV在哪 | 知道哪些AGV空闲 |
| **适应能力** | 计划固定，无法调整 | 实时适应变化 |
| **计算复杂度** | 高（优化问题） | 低（贪心选择） |
| **理论保证** | 有最优性（如果模型准确） | 无最优性保证 |
| **实际表现** | 模型不准→表现差 | 适应现实→表现好 |

### Greedy为什么在AGV环境中更优？

**核心原因：实时信息的价值 > 全局优化的价值**

```python
# 场景：t=5时刻

# Best的决策（t=0时做的）：
"让Job0用M3，因为全局最优"
# 但实际：Job0的AGV还在路上，要t=8才到

# Greedy的决策（t=5时做的）：
观察：M3现在空闲
观察：Job0的材料还没到
观察：Job1的材料已经ready了
决策："让Job1先用M3！"  ✓

结果：M3立即被利用，没有浪费
```

---

## 解决方案

### 立即修复：传递n_agvs参数
```python
# run_preexperiment.py
job_solver = JobSolverFactory.create(
    job_solver_name,
    consider_agv_delay=True,
    n_agvs=n_agvs  # 传递实际AGV数量
)
```

### 长期改进：混合策略
```python
class HybridSolver:
    """用Best生成优先级，用Greedy执行"""
    
    def __init__(self):
        # 用OR-Tools生成操作优先级
        or_plan = ORToolsSolver().solve()
        self.priority_scores = extract_priority(or_plan)
        # 例: Job0Op1 → score=10
        #     Job1Op0 → score=8
    
    def plan(self, obs):
        # 用Greedy选择，但遵循OR-Tools的优先级
        ready_ops = find_ready_ops(obs)
        
        # 按OR-Tools的优先级排序
        ready_ops.sort(key=lambda op: self.priority_scores[op])
        
        # 贪心分配
        return greedy_assign(ready_ops[0], obs)
```

### 实验建议
对比以下配置：
1. Best (n_agvs=None) - 当前的（差）
2. Best (n_agvs=实际值) - 改进后的
3. Greedy - 基线
4. Hybrid - 混合方案

看看Best加了真实AGV约束后能提升多少！
