# 天工系统正确性验证计划

下个迭代的目标：完善特征提取 + 确认系统正确性 + 验证 reward/指标有效性。

---

## 第一部分：系统正确性验证（必须先通过）

这是地基。如果仿真本身有 bug，后面所有特征、reward、训练都没意义。

### 1.1 Episode 生命周期完整性

**目标**：确认一个 episode 能正常从 reset 到 job_all_done 走完。

**检查方法**：跑一个最简场景（2 AGV，2 Machine，2 Job），打开 debug_mode，逐步检查。

```python
# 验证脚本骨架
env = create_env_from_instance(simple_instance)
obs, info = env.reset()
for step in range(max_steps):
    actions = coordinator.decide(obs)
    obs, rewards, terminations, truncations, infos = env.step(actions)

    # 检查 1: 所有 job 最终都能完成
    # 检查 2: 没有 AGV 卡死（有任务但不动超过 N 步）
    # 检查 3: 没有任务被永久遗忘（pending_transfers 不会无限增长）
```

**具体 checklist**：

- [ ] `env.reset()` 返回合法 obs（三个 observation 都非空）
- [ ] `env.step()` 不抛异常，返回五元组
- [ ] 每个 Job 的工序按顺序执行（op_0 → op_1 → ... → FINISHED）
- [ ] 所有 Job 最终 `is_completed = True`
- [ ] Episode 在 `max_episode_steps` 内结束（如果实例足够简单）
- [ ] `terminations["job_done"]` 在所有 Job 完成时为 True

**常见陷阱**：
- `buffered_tasks` 中的任务因为前置工序逻辑错误永远无法释放
- Machine `input_queue` 溢出或清空时机不对导致工序丢失
- AGV 到达目标后 `_deliver` 没正确触发

### 1.2 时序正确性

**目标**：确认 `env_timeline`、各时间戳（create_time, assign_time, finish_time）的逻辑正确。

**检查方法**：打印一个 Job 全生命周期的所有时间戳。

```
期望时间线：
  t=0:  Job 创建，op_0 由 JobSolver 分配机器 → 生成 transfer_task
  t=0:  transfer_task.create_time = 0
  t=2:  Assigner 分配 AGV → transfer_task.assign_time = 2
  t=8:  AGV 到达目标 → transfer_task.finish_time = 8
  t=8:  物料进入 machine.input_queue
  t=8:  Machine 开始加工 → op.start_process_at = 8
  t=12: Machine 加工完成 → op.finish_process_at = 12, status=FINISHED
  t=12: op_1 的 transfer_task 前置条件满足，从 buffered_tasks 释放
  ...
```

**具体 checklist**：

- [ ] `create_time < assign_time < finish_time`（每个 RoutingTask）
- [ ] `arrive_machine_at <= start_process_at`（物料到了才开始加工）
- [ ] `start_process_at + proc_time ≈ finish_process_at`（加工时间匹配）
- [ ] `env_timeline` 单调递增，每 step +1
- [ ] AGV stats（loaded/empty/idle）之和 = env_timeline

**验证脚本**：

```python
# 跑完后检查所有 RoutingTask 的时间戳一致性
for agent_tasks in env.pogema_env.agv_finished_tasks:
    for task in agent_tasks:
        assert task.create_time >= 0
        assert task.assign_time >= task.create_time, f"assign before create: {task}"
        assert task.finish_time >= task.assign_time, f"finish before assign: {task}"

# 检查 Operation 时间戳
for job in env.pogema_env.jobs:
    for op in job.ops:
        if op.status == "FINISHED":
            assert op.finish_process_at >= op.start_process_at >= 0
```

### 1.3 数据流完整性：从 Observation 到 Action

**目标**：确认 Coordinator 的三层级联不会丢失或篡改信息。

**检查点**：

```
job_observation → JobSolver.plan() → job_actions
                                          ↓
task_observation → Assigner.plan() → assign_actions
                                          ↓
agent_observation → RouteSolver.plan() → agent_actions
                                          ↓
env.step(actions) → 更新状态
```

**具体 checklist**：

- [ ] `job_actions["transfer_requests"]` 中的 task 数量合理（不多不少）
- [ ] `assign_actions["assignments"]` 中的 agv_id 都是合法的
- [ ] `assign_actions["pending_transfers"]` 确实是未分配的任务
- [ ] Assigner 分配的 task 在 `task_observation["pending_transfers"]` 中存在
- [ ] RouteSolver 收到正确的 AGV 位置和目标信息
- [ ] AGV 不会被分配正在执行的任务

### 1.4 Machine 加工逻辑正确性

**目标**：确认 `machine_process()` 的行为正确——这是最容易出 bug 的地方。

**检查方法**：单步跟踪一台机器的完整加工过程。

```python
# 检查：机器是否正确处理 input_queue
# 场景：两个 AGV 同时给同一台机器送两个工序
# 期望：先到的工序先加工，后到的排队

# 检查点：
# 1. input_queue 先进先出（FIFO）
# 2. 同一时刻只有一个 current_op
# 3. 加工时间精确等于 proc_time
# 4. processed_ops_count 递增
# 5. history_ops 记录完整
```

**具体 checklist**：

- [ ] Machine 空闲 + input_queue 非空 → 立即加载新任务
- [ ] Machine 加工中 + input_queue 有新任务 → 新任务排队等待
- [ ] Machine 加工完成 → 正确 FINISHED 当前 op，检查队列加载下一个
- [ ] input_queue 为空且 current_op 完成 → Machine 进入休眠
- [ ] `activated_machines` 列表正确增减（不重复、不遗漏）

---

## 第二部分：指标（Metrics）正确性验证

### 2.1 Coupling Metrics

**transport_delay_ratio**

```
定义：(actual_transport_time - bfs_shortest) / bfs_shortest
```

**验证方法**：

```python
# 构造一个简单场景：
# AGV 在 (0,0)，Task 从 (0,0) 到 (5,0)，无障碍物
# BFS 最短路 = 5
# 实际运输时间应该 ≥ 5

# 检查：
# 1. bfs_shortest 计算是否正确（对比手算）
# 2. actual = finish_time - assign_time 是否只包含 source→destination 段
#    注意：当前实现中 actual 包含了 AGV 空驶到 source 的部分吗？
```

**关键问题需要确认**：

- [ ] `actual = finish_time - assign_time` 包含什么？
  - 如果 AGV 在 assign 时已经在 source → actual ≈ bfs_shortest（理想情况）
  - 如果 AGV 需要先空驶到 source → actual 包含空驶时间 → delay_ratio 被放大
  - **这个是 bug 还是 feature？** 需要明确 delay 的定义

- [ ] `_bfs()` 只考虑静态障碍物，不考虑 AGV 碰撞 → delay_ratio 只反映"绕路延迟"，不反映"拥堵延迟"
  - 这是合理的（拥堵延迟由 MAPF 层处理），但需要文档化

- [ ] `delay_ratio = 0` 的情况：
  - 没有已完成的任务 → 分母为 0 → 应该返回 0（当前实现通过 `_mean([])` = 0.0 处理）

**machine_waiting_for_inbound_transfer_ratio**

```
定义：当前被 AGV 饿住的机器占比
条件：machine.current_op is None AND input_queue 为空 AND 有 AGV 正在送来
```

**验证**：

```python
# 构造场景：4 台机器，2 台空闲无任务，1 台空闲但有 AGV 正在送来，1 台忙碌
# 期望 ratio = 1/4（只有那台"等着送料"的机器算 waiting）

# 检查 active_destinations 是否准确：
# active_transfers 中的 task.destination 是否都是有效位置
```

**具体 checklist**：

- [ ] `active_destinations` 集合正确（来自 `active_transfers`，不是 `pending_transfers`）
- [ ] Machine 的 `input_queue` 属性存在（防止 AttributeError）
- [ ] ratio ∈ [0, 1]

### 2.2 FJSP Metrics

**machine_utilization**

```python
# 定义：Σ work_time / (num_machines × total_time)
# 验证：单台机器加工 5 步，总时间 20 步 → utilization = 5/20 = 0.25
```

**operation_queue_waiting_time_mean**

```python
# 定义：物料到达机器后 → 开始加工的等待时间
# = start_process_at - arrive_machine_at

# 验证场景：
# t=10: AGV 送达，arrive_machine_at = 10
# t=10: Machine 空闲，立即开始加工，start_process_at = 10
# queue_wait = 0 ✓

# t=10: AGV 送达，但 Machine 正在加工
# t=15: Machine 完成当前任务，开始加工这个
# start_process_at = 15
# queue_wait = 5 ✓
```

**具体 checklist**：

- [ ] `start_process_at` 在 `machine_process_time[m.id] == 0` 时设置，只设一次
- [ ] 只统计 `arrive_machine_at >= 0 AND start_process_at >= 0` 的 op
- [ ] `wait > 0` 才计入（避免 AGV 送达同时开始加工的 0 值拉低均值）

### 2.3 MAPF Metrics

**swap_conflict_count**

```python
# 验证：两个 AGV 交换位置
# prev: A at (0,0), B at (1,0)
# curr: A at (1,0), B at (0,0)
# → swap_conflict = 1 ✓
```

**tasked_stationary_count**

```python
# 有任务但没动 = blocked 或已到达目标等待卸货
# 需要区分：
# - AGV 到达目标但还没被 task_step 处理 → 合理的 stationary
# - AGV 被其他 AGV 堵住 → 这是我们要惩罚的
# 当前不区分，可能误判
```

**具体 checklist**：

- [ ] swap_conflict 只在 `prev_positions is not None` 时计算（第一步不算）
- [ ] AGV stats 中 loaded + empty + idle = env_timeline（每步恰好加 1）

---

## 第三部分：Reward 有效性验证

### 3.1 Reward 信号与性能的相关性

**核心问题**：reward 高 = 系统真的好？

**验证方法**：跑多组不同策略，对比 reward 排名与实际 makespan 排名。

```python
# 实验设计
strategies = ["random", "nearest", "fifo", "hungarian", "coupling_hungarian"]
results = {}

for strategy in strategies:
    env.reset()
    total_reward = 0
    for step in range(max_steps):
        actions = coordinator.decide(obs)
        obs, rewards, terminations, truncations, infos = env.step(actions)
        total_reward += infos.get('metrics_reward', 0)
        if terminations["job_done"]:
            break

    summary = env.metrics_hub.get_episode_summary()
    results[strategy] = {
        "total_reward": total_reward,
        "makespan": summary.get("full_makespan"),
        "transport_delay": summary.get("transport_delay_ratio"),
    }

# 检查：reward 排名 vs makespan 排名
# 如果 reward 最高的策略 makespan 也最短 → reward 有效
# 如果不一致 → reward 设计有问题
```

**具体 checklist**：

- [ ] Dense reward 在好策略下持续高于差策略
- [ ] Sparse reward（episode-end）与 makespan 负相关
- [ ] reward 不全是 0（信号确实存在）
- [ ] reward 不全是同一值（信号有区分度）

### 3.2 MoE-GRPO 的 Custom Reward 与环境 Reward 的关系

**关键问题**：MoE-GRPO trainer 中自定义的 reward 权重：

```python
# trainer.py 中的 reward
reward_weights = {
    "transport_delay_ratio": -1.0,
    "machine_waiting_for_inbound_transfer_ratio": -2.0,
    "swap_conflict_count": -0.5,
    "agv_loaded_utilization": 0.3,
}
```

**vs** 环境的 RewardCalculator 权重：

```python
# reward.py 中的权重
_weights = {
    "tasked_stationary_count": -0.1,
    "swap_conflict_count": -0.05,
    "machine_utilization": 0.01,
    "full_makespan": -1.0,
    "transport_delay_ratio": -10.0,
    "machine_waiting_for_inbound_transfer_ratio": -5.0,
}
```

**检查**：

- [ ] Trainer 使用的指标 key 与 MetricsHub 产出的 key 完全一致（拼写、大小写）
- [ ] Trainer 使用 delta（`Δ`）形式的 reward，而 RewardCalculator 使用绝对值 → 确认两者的语义差异不会导致训练方向错误
- [ ] Trainer 的 `compute_reward` 在 `prev_metrics=None` 时正确处理（第一步的 reward）

### 3.3 Reward 的数值范围和稳定性

```python
# 跑 100 步，记录每步的 reward 和各指标分量
# 检查：
# - reward 是否有数量级差异（某个分量压倒其他）
# - reward 是否有 NaN / Inf
# - reward 的方差是否合理（不太大 = 稳定，不太小 = 有区分度）
```

**具体 checklist**：

- [ ] 各指标分量的典型数值范围（如 transport_delay_ratio 通常在 0~2 之间？）
- [ ] Reward 各分量加权后的贡献比例
- [ ] 没有 NaN / Inf

---

## 第四部分：FeatureExtractor 特征验证

### 4.1 特征数值范围检查

```python
# 跑一个完整 episode，每步记录所有 pair_features 和 env_stats
# 检查：

# 1. 归一化是否正确：所有特征 ∈ [0, 1]
for step_data in all_steps:
    pf = step_data["pair_features"]  # [n_agv, n_task, 5]
    assert pf.min() >= -0.01 and pf.max() <= 1.01  # 允许浮点误差

# 2. 同一维度在不同步的分布是否合理
# distance 应该是 [0, max_map_distance] → 归一化后 [0, 1]
# congestion 应该是整数计数 → 归一化后 [0, 1]
# starvation 应该是 0 或 1.5 → 归一化后 [0, 1]
# urgency 应该是整数 → 归一化后 [0, 1]
# wait_time 应该是非负数 → 归一化后 [0, 1]
```

### 4.2 特征语义正确性

**distance 特征**：

```python
# 当前用 Manhattan 距离
# 验证：选两个已知位置，手算 Manhattan，对比 FeatureExtractor 输出

# 例如：AGV at (0,0), Task destination at (3,4)
# Manhattan = |3-0| + |4-0| = 7
# 归一化后应该 = 7 / max_distance_in_step
```

**congestion 特征**：

```python
# 统计 destination 附近 CONGESTION_RADIUS 内的其他 AGV 数量
# 验证：放 3 个 AGV 在 destination 附近，1 个远离
# congestion for nearby AGV = 2（排除自身）
# congestion for far AGV = 3
```

**starvation 特征**：

```python
# 当前逻辑：
# if machine.current_op is None: starvation += 1.0
#     if not history_ops: starvation += 0.5
# 结果：空闲且无历史 = 1.5，空闲有历史 = 1.0，忙碌 = 0.0

# 验证：
# Machine 从未工作过 → starvation = 1.5
# Machine 工作过但现在空闲 → starvation = 1.0
# Machine 正在加工 → starvation = 0.0
```

**urgency (MWKR) 特征**：

```python
# job_pending_count = Counter(t.job_id for t in transfers)
# urgency = job_pending_count.get(task.job_id, 0)

# 注意：这里统计的是"同一个 Job 有多少个 pending transfer"
# 不是 "这个 Job 还剩多少工序"
# 这两个值可能不同！如果 Job 有 5 个工序但只有 2 个已 release 为 transfer
# urgency = 2（pending transfers 数），不是 5（剩余工序数）

# 确认这是否是期望的语义
```

**wait_time 特征**：

```python
# wait_time = max(0, env_timeline - (task.create_time if create_time >= 0 else ready_time))
# 如果 task 还没 create（create_time = -1），用 ready_time

# 验证：task 在 t=10 创建，当前 t=15 → wait_time = 5 ✓
```

### 4.3 env_stats 全局特征验证

```python
# avg_congestion: 所有 AGV 对之间距离 < 5 的比例
# 验证：4 AGV 全在同一位置 → 6/6 = 1.0（6 = C(4,2) 对）
#       4 AGV 都相距 > 5 → 0/6 = 0.0

# starvation_ratio: 空闲机器占比
# 验证：5 台机器，2 台空闲 → 0.4

# avg_wait: 平均任务等待时间 / env_timeline（归一化到 [0,1]）
# 验证：3 个任务分别等了 5, 10, 15 步，env_timeline = 20
#       avg_wait = (5+10+15)/3 / 20 = 0.5

# pending_ratio: 任务数/AGV数，capped at 1.0（假设 >4 为高）
# 验证：8 任务 4 AGV → 8/4/4 = 0.5

# loaded_utilization: AGV 载重利用率
# 验证：AGV loaded 10 步，empty 5 步，idle 5 步 → 10/20 = 0.5
```

### 4.4 归一化的边界情况

```python
# 当所有值相同时（如所有 AGV 到所有 Task 的距离相同）：
# vmin == vmax → 跳过归一化，保持原始值 0.0
# 这意味着"如果所有选项一样好/坏，特征全为 0"

# 潜在问题：如果所有 distance 相同，distance 特征全为 0
# → Expert 无法区分距离维度 → 退化为只用其他 4 维
# 这不是 bug，但需要知道

# 验证：构造所有 distance 相同的场景，确认不报错
```

---

## 第五部分：GRPO 训练信号验证

### 5.1 Trainer 的指标 Key 对齐

```python
# 在 trainer.py 中，compute_reward 使用的 key：
reward_weights = {
    "transport_delay_ratio": -1.0,
    "machine_waiting_for_inbound_transfer_ratio": -2.0,
    "swap_conflict_count": -0.5,
    "agv_loaded_utilization": 0.3,
}

# MetricsHub.on_step_end 产出的 metrics key（来自三个 collector）：
# fjsp: machine_utilization, machine_non_processing_time_mean, machine_load_variance, operation_queue_waiting_time_mean
# mapf: swap_conflict_count, tasked_stationary_count, agv_loaded_utilization, agv_busy_utilization, agv_travel_time_total, agv_waiting_time_total
# coupling: transport_delay_ratio, transport_blocking_delay_mean, machine_waiting_for_inbound_transfer_ratio

# 交叉检查：trainer 中的每个 key 都在 metrics 中存在
expected_keys = set(reward_weights.keys())
available_keys = set(metrics.keys())  # 从实际运行中获取
missing = expected_keys - available_keys
assert len(missing) == 0, f"Trainer 引用了不存在的指标: {missing}"
```

### 5.2 GRPO Rollout 逻辑验证

```python
# trainer.py 中 rollout 的执行流程：
# 1. 采样 K=4 组 expert weights
# 2. 对每组 weights → 生成 score matrix → 匈牙利匹配 → assignment
# 3. 构建 actions = {job_actions, agent_actions, assign_actions}
# 4. env.step(actions) × rollout_steps

# 关键问题：
# - K 个 rollout 共享同一个 env 状态吗？
#   当前代码：temp_obs = obs，每次 rollout 从同一个 obs 开始
#   但 env.step() 会修改 env 内部状态！
#   第 2 个 rollout 的起点已经不是原始 obs 了！

# 这是一个严重的 bug 候选！
```

**这是最重要的一项检查**：

- [ ] 确认 K 个 rollout 是否从相同的 env 状态开始
- [ ] 如果不是 → GRPO 的组内对比无效（不同起点无法对比）
- [ ] 修复方案：rollout 前保存 env state，每次 rollout 后恢复

```python
# 验证方法：在 rollout 循环前后打印 env_timeline
# 如果 env_timeline 在 K 个 rollout 之间递增 → bug 确认
```

### 5.3 GRPO Loss 的数值稳定性

```python
# 检查：
# 1. log_probs 是否有 NaN（Gumbel 噪声可能产生极端值）
# 2. advantages 是否有除零（K=1 时 std=0）
# 3. loss 是否爆炸（梯度裁剪是否生效）
```

---

## 第六部分：执行顺序

按依赖关系排序，**必须按顺序执行**：

```
Phase 1: 系统正确性（1-2天）
  ├── 1.1 Episode 生命周期
  ├── 1.2 时序正确性
  ├── 1.3 数据流完整性
  └── 1.4 Machine 加工逻辑

Phase 2: 指标正确性（1天）
  ├── 2.1 Coupling metrics
  ├── 2.2 FJSP metrics
  └── 2.3 MAPF metrics

Phase 3: Reward 有效性（半天）
  ├── 3.1 多策略对比
  ├── 3.2 Trainer vs 环境 reward 对齐
  └── 3.3 数值范围

Phase 4: 特征验证（半天）
  ├── 4.1 数值范围
  ├── 4.2 语义正确性
  ├── 4.3 env_stats 验证
  └── 4.4 边界情况

Phase 5: 训练信号验证（半天）
  ├── 5.1 Key 对齐
  ├── 5.2 Rollout 状态隔离 ← 重点关注
  └── 5.3 Loss 稳定性
```

**最关键的三个检查**：

1. **GRPO Rollout 状态隔离**（5.2）：如果 K 个 rollout 从不同状态开始，整个训练就是无效的。这是最高优先级。

2. **时序正确性**（1.2）：create_time / assign_time / finish_time 的一致性。如果时间戳有 bug，所有 delay 指标都不可信。

3. **Reward 与性能相关性**（3.1）：用多策略对比验证 reward 排名 = 性能排名。如果不相关，MoE-GRPO 的训练方向就是错的。

---

## 附：快速验证脚本模板

```python
"""system_check.py — 天工系统正确性快速验证"""
import os, sys
os.environ["DATA_DIR"] = "./dataset"
os.environ["SOLVER_JOB"] = "greedy"
os.environ["SOLVER_ROUTE"] = "astar"
os.environ["SOLVER_ASSIGN"] = "random"
os.environ["NUM_AGV"] = "4"
os.environ["NUM_STEPS"] = "500"

from run import create_env_from_instance
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

FJSP_INSTANCE = os.getenv("FJSP_INSTANCE", "J20P10M10.json")
MAPF_INSTANCE = os.getenv("MAPF_INSTANCE", "medium-mazes-seed-0000@10-medium-mazes-part1.yaml")

env = create_env_from_instance(FJSP_INSTANCE, MAPF_INSTANCE)
obs, info = env.reset()
coordinator = Coordinator(job_solver="greedy", route_solver="astar", assigner="random")

# === Phase 1: Episode 生命周期 ===
print("=== Phase 1: Episode Lifecycle ===")
step = 0
for step in range(500):
    actions = coordinator.decide(obs)
    obs, rewards, terminations, truncations, infos = env.step(actions)
    m = infos.get('metrics', {})

    # 检查 AGV 卡死
    if m.get('tasked_stationary_count', 0) > 0:
        stationary = m['tasked_stationary_count']
        if step > 50:
            print(f"  [WARN] Step {step}: {stationary} AGV(s) with task but not moving")

    if terminations.get("job_done"):
        print(f"  Episode completed at step {step}")
        break

# === Phase 2: 时序正确性 ===
print("\n=== Phase 2: Timestamp Consistency ===")
errors = []
for agent_tasks in env.pogema_env.agv_finished_tasks:
    for task in agent_tasks:
        if task.assign_time < task.create_time:
            errors.append(f"assign before create: task={task.task_id}")
        if task.finish_time < task.assign_time:
            errors.append(f"finish before assign: task={task.task_id}")

for job in env.pogema_env.jobs:
    for op in job.ops:
        if op.status == "FINISHED":
            if op.finish_process_at < op.start_process_at:
                errors.append(f"op finish before start: job={op.job_id} op={op.op_id}")

if errors:
    print(f"  FOUND {len(errors)} timestamp errors:")
    for e in errors[:10]:
        print(f"    - {e}")
else:
    print("  All timestamps consistent ✓")

# === Phase 3: 指标范围 ===
print("\n=== Phase 3: Metrics Range Check ===")
summary = env.metrics_hub.get_episode_summary()
for k, v in summary.items():
    if isinstance(v, float):
        flag = "⚠️ " if abs(v) > 100 else "  "
        print(f"  {flag}{k}: {v:.4f}")
    else:
        print(f"    {k}: {v}")

# === Phase 4: AGV Stats ===
print("\n=== Phase 4: AGV Stats Consistency ===")
for idx, stats in env.pogema_env.agv_stats.items():
    total = stats['loaded'] + stats['empty'] + stats['idle']
    expected = step + 1  # env_timeline after last step
    match = "✓" if total == expected else f"✗ (got {total}, expected {expected})"
    print(f"  AGV {idx}: loaded={stats['loaded']} empty={stats['empty']} idle={stats['idle']} {match}")
```
