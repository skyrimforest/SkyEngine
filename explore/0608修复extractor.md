# 特征提取一致性检查流程

> 目标：确认 FeatureExtractor 输出的每个特征维度，与各规则 Assigner 手写的对应计算逻辑语义一致。
> 如果不一致 → 需要决定：统一到 FeatureExtractor，还是差异是有意为之。

---

## 一、现状总览

### FeatureExtractor 提供的 Pairwise 特征 (8D)

| 维度 | 名称 | 计算方式 |
|------|------|----------|
| 0 | distance | `_distance(agent.pos, task.destination)` (支持 manhattan/bfs) |
| 1 | congestion | `task.destination` 附近 (< CONGESTION_RADIUS=5) 的**其他 AGV** 数量 |
| 2 | starvation | `task.destination` 对应机器的饥饿分数 (空闲+1.0, 无历史再+0.5) |
| 3 | urgency | 同 Job 在 pending_transfers 中的剩余任务数 (MWKR) |
| 4 | wait_time | `max(0, env_timeline - create_time)` |
| 5 | competition | 能到达 task.destination (< COMPETITION_RADIUS=8) 的**其他空闲 AGV** 数量 |
| 6 | machine_ready_time | `max(0, 机器剩余加工时间 - 预计运输时间)` (过早配送惩罚) |
| 7 | agv_workload | AGV 载重利用率 `total_loaded_time / total_all_time` |

### 各 Assigner 特征使用情况

| Assigner | 用了 FeatureExtractor | 手写的特征 |
|----------|----------------------|-----------|
| CouplingHungarianAssigner | 是 (`extract(mode="coupling")`) | - |
| AdaptiveCouplingAssigner | 是 (`extract(mode="coupling")`) | - |
| NeuralNetworkAssigner | 是 (`extract_raw()`) | - |
| NearestAssigner | **否** | distance (AGV→dest) |
| HungarianAssigner | **否** | distance (AGV→dest) |
| UrgencyAssigner | **否** | urgency (job_pending_count) + distance |
| LeastCongestionAssigner | **否** | distance + congestion (dest 附近其他 AGV 数) |
| GreedyAssigner | **否** | distance + wait_time |
| LoadBalanceAssigner | **否** | distance + finished_task_count 排序 |
| FIFOAssigner | **否** | create_time 排序 + distance |
| SJTAssigner | **否** | source→dest transport distance + distance (AGV→dest) |
| RandomAssigner | **否** | 无特征 |

---

## 二、逐项对比检查清单

### Check 1: distance — `_manhattan(agv.pos, task.destination)`

**FeatureExtractor 实现** (`feature_extractor.py:192-195`):
```python
raw[i, j, 0] = self._distance(agent.pos, task.destination)
# _distance → _manhattan: abs(p1[0]-p2[0]) + abs(p1[1]-p2[1])
# None → float('inf')
```

**需要对比的 Assigner**:

- [ ] **NearestAssigner** (`nearest_assigner/assigner.py:12-15,49`)
  - 手写 `_manhattan`: `abs(p1[0]-p2[0]) + abs(p1[1]-p2[1])`, None→inf
  - 用法: `_manhattan(agent_pos, t.destination)`
  - **预期**: 与 FeatureExtractor 的 distance **完全一致**

- [ ] **HungarianAssigner** (`hungarian_assigner/assigner.py:23-26,58`)
  - 手写 `_manhattan`: 同上
  - 用法: `_manhattan(agent.pos, task.destination)` 构建 cost_matrix
  - **预期**: 与 FeatureExtractor **完全一致**

- [ ] **UrgencyAssigner** (`urgency_assigner/assigner.py:19-22,64`)
  - 手写 `_manhattan`: 同上
  - 用法: `_manhattan(_pos, task.destination)` 作为 tiebreaker
  - **预期**: 与 FeatureExtractor **完全一致**

- [ ] **LeastCongestionAssigner** (`least_congestion_assigner/assigner.py:12-15,56`)
  - 手写 `_manhattan`: 同上
  - 用法: `_manhattan(_agv_pos, dest)` 作为 score 的一部分
  - **预期**: 与 FeatureExtractor **完全一致**

- [ ] **GreedyAssigner** (`greedy_assigner/assigner.py:15-18,54`)
  - 手写 `_manhattan`: 同上
  - 用法: `_manhattan(agent_pos, t.destination)`
  - **预期**: 与 FeatureExtractor **完全一致**

- [ ] **LoadBalanceAssigner** (`load_balance_assigner/assigner.py:12-15,51`)
  - 手写 `_manhattan`: 同上
  - 用法: `_manhattan(agent_pos, t.destination)`
  - **预期**: 与 FeatureExtractor **完全一致**

- [ ] **FIFOAssigner** (`fifo_assigner/assigner.py:12-15,57`)
  - 手写 `_manhattan`: 同上
  - 用法: `_manhattan(a.pos, task.destination)` (task→最近AGV)
  - **注意**: FIFO 是 task-centric，distance 方向是 AGV→dest，与 FeatureExtractor 一致

- [ ] **SJTAssigner** (`sjt_assigner/assigner.py:12-15,63`)
  - 手写 `_manhattan`: 同上
  - 用法: `_manhattan(a.pos, task.destination)` (最近AGV)
  - **额外**: `_manhattan(src, dst)` 计算运输距离，FeatureExtractor **没有这个特征**
  - **预期**: AGV→dest 部分一致；src→dst 是 SJT 独有逻辑

> **distance 注意点**: 所有 `_manhattan` 实现完全相同（复制粘贴），但 FeatureExtractor 支持 bfs 距离模式。如果传了 `bfs_distance_matrix`，距离值会不同。规则 Assigner 永远只用 manhattan。

---

### Check 2: congestion — dest 附近其他 AGV 数量

**FeatureExtractor 实现** (`feature_extractor.py:198-203`):
```python
# 遍历所有 AGV (包括 busy 的): all_agv_positions
# other_id != agent.id (排除自己)
# _manhattan(other_pos, task.destination) < CONGESTION_RADIUS (=5)
congestion = 其他 AGV 在 dest 附近 (<5) 的数量
```

**需要对比的 Assigner**:

- [ ] **LeastCongestionAssigner** (`least_congestion_assigner/assigner.py:25,59-63`)
  - `congestion_weight=3.0`, `congestion_radius=5`
  - 遍历所有 AGV (包括 busy 的): `all_agv_positions = [(a.id, a.pos) for a in agents]`
  - `other_id != _agv_id` (排除自己)
  - `_manhattan(other_pos, dest) < self.congestion_radius` (=5)
  - **预期**: 与 FeatureExtractor **完全一致** (同样的半径、同样排除自己、同样遍历全部 AGV)

> **congestion 结论**: LeastCongestionAssigner 的 congestion 计算与 FeatureExtractor 的第 1 维 **语义一致**，参数也相同 (radius=5)。

---

### Check 3: urgency — Job 剩余任务数 (MWKR)

**FeatureExtractor 实现** (`feature_extractor.py:163,217`):
```python
job_pending_count = Counter(t.job_id for t in transfers)  # 只统计 pending_transfers
raw[i, j, 3] = float(job_pending_count.get(task.job_id, 0))
```

**需要对比的 Assigner**:

- [ ] **UrgencyAssigner** (`urgency_assigner/assigner.py:44,64`)
  - `job_pending_count = Counter(t.job_id for t in transfers_to_assign)` (= pending_transfers)
  - `urgency = job_pending_count.get(task.job_id, 0)`
  - **预期**: 与 FeatureExtractor **完全一致** — 都是统计 pending_transfers 中同 job_id 的任务数

> **urgency 结论**: UrgencyAssigner 的 urgency 计算与 FeatureExtractor 的第 3 维 **完全一致**。

---

### Check 4: wait_time — 任务等待时间

**FeatureExtractor 实现** (`feature_extractor.py:220-224`):
```python
wait_time = max(0, env_timeline - (t.create_time if t.create_time >= 0 else t.ready_time))
raw[i, j, 4] = float(wait_time)
```

**需要对比的 Assigner**:

- [ ] **GreedyAssigner** (`greedy_assigner/assigner.py:54-57`)
  - `max(0, env_timeline - (t.create_time if t.create_time >= 0 else t.ready_time))`
  - **预期**: 与 FeatureExtractor **完全一致** — 相同的 create_time/ready_time fallback 逻辑

> **wait_time 结论**: GreedyAssigner 的 wait_time 计算与 FeatureExtractor 的第 4 维 **完全一致**。

---

### Check 5: starvation — 机器饥饿分数

**FeatureExtractor 实现** (`feature_extractor.py:206-213`):
```python
dest_machine = machine_at.get(task.destination)
if dest_machine.current_op is None:
    starvation_score += 1.0
    if not dest_machine.history_ops:
        starvation_score += 0.5
```

**需要对比的 Assigner**: 无 Assigner 手写了 starvation 计算。

> **starvation 结论**: FeatureExtractor 独有，无对比项。无需验证一致性。

---

### Check 6: competition — dest 附近其他空闲 AGV 数量

**FeatureExtractor 实现** (`feature_extractor.py:166-175`):
```python
# 遍历 idle_agents
# _distance(ag.pos, task.destination) < COMPETITION_RADIUS (=8)
# count = max(0, count - 1)  # 排除自身
```

**需要对比的 Assigner**: 无 Assigner 手写了 competition 计算。

> **competition 结论**: FeatureExtractor 独有，无对比项。无需验证一致性。

---

### Check 7: machine_ready_time — 过早配送惩罚

**FeatureExtractor 实现** (`feature_extractor.py:231-247`):
```python
remaining = max(0, proc_time - elapsed)
travel_est = raw[i, j, 0]  # 运输时间估计 = distance
machine_ready_penalty = max(0, remaining - travel_est)
```

**需要对比的 Assigner**: 无 Assigner 手写了 machine_ready_time。

> **machine_ready_time 结论**: FeatureExtractor 独有，无对比项。无需验证一致性。

---

### Check 8: agv_workload — AGV 载重利用率

**FeatureExtractor 实现** (`feature_extractor.py:182-188`):
```python
total_loaded / max(total_loaded + total_empty + total_idle, 1)
```

**需要对比的 Assigner**:

- [ ] **LoadBalanceAssigner** (`load_balance_assigner/assigner.py:38-39`)
  - `len(a.finished_tasks)` 排序 AGV（按完成任务数，非利用率）
  - **差异**: LoadBalance 按 finished_tasks 数量排序，FeatureExtractor 按 loaded_time 比例。语义不同但是有意设计。

> **agv_workload 结论**: LoadBalanceAssigner 的排序逻辑与 FeatureExtractor 的 agv_workload **语义不同**，这是有意为之，不需要统一。

---

## 三、编写自动化验证脚本

> 手动对比只能确认"代码看起来一致"。需要写一个脚本，在同一 obs 上同时跑 FeatureExtractor 和各规则 Assigner 的手写逻辑，数值对比。

### 脚本设计

```
验证脚本: experiment/check_feature_consistency.py

步骤:
1. 创建一个小规模环境 (3AGV × 5Job × 5Machine)，跑一步，拿到 obs
2. 用 FeatureExtractor.extract(obs) 拿到 raw_features [n_idle, n_task, 8]
3. 对每个未迁移的 Assigner:
   a. 手动复现其 plan() 中的特征计算，提取出 raw 数值
   b. 与 FeatureExtractor raw_features 的对应维度逐值对比
   c. 输出: PASS (差异 < 1e-6) / FAIL (列出差异)
4. 汇总表格输出
```

### 具体对比项

| Assigner | 对比维度 | 对比方式 |
|----------|----------|----------|
| NearestAssigner | distance (dim 0) | 每个 (agv, task) 对比 `_manhattan` vs `raw[i,j,0]` |
| HungarianAssigner | distance (dim 0) | cost_matrix 元素 vs `raw[i,j,0]` |
| UrgencyAssigner | urgency (dim 3) + distance (dim 0) | `job_pending_count` vs `raw[i,j,3]`; distance 同上 |
| LeastCongestionAssigner | congestion (dim 1) + distance (dim 0) | 手算 congestion vs `raw[i,j,1]`; distance 同上 |
| GreedyAssigner | wait_time (dim 4) + distance (dim 0) | wait_time 公式 vs `raw[i,j,4]`; distance 同上 |
| FIFOAssigner | distance (dim 0) | 同 NearestAssigner |
| SJTAssigner | distance (dim 0) + 额外 (src→dst) | distance 同上; src→dst 标注为"FeatureExtractor 未覆盖" |
| LoadBalanceAssigner | distance (dim 0) | 同 NearestAssigner |

---

## 四、检查结论模板

对每个 Check 填写:

| Check | 特征维度 | 一致性 | 说明 |
|-------|---------|--------|------|
| 1 | distance (dim 0) | 待验证 | 代码层面 `_manhattan` 实现一致，但需运行时数值确认 |
| 2 | congestion (dim 1) | 待验证 | 与 LeastCongestionAssigner 对比 |
| 3 | urgency (dim 3) | 待验证 | 与 UrgencyAssigner 对比 |
| 4 | wait_time (dim 4) | 待验证 | 与 GreedyAssigner 对比 |
| 5 | starvation (dim 2) | N/A | 无规则 Assigner 使用 |
| 6 | competition (dim 5) | N/A | 无规则 Assigner 使用 |
| 7 | machine_ready_time (dim 6) | N/A | 无规则 Assigner 使用 |
| 8 | agv_workload (dim 7) | 不适用 | LoadBalanceAssigner 用 finished_tasks 排序，非 workload |

---

## 五、后续决策

验证完成后:

- **如果全部一致**: 标记 Phase 0 的此任务完成，记录结论。
- **如果有差异**:
  1. 判断差异是否影响规则基线的实验结果
  2. 如果不影响 → 记录差异原因，标记完成
  3. 如果影响 → 决定是否将规则 Assigner 迁移到 FeatureExtractor

### 关于"是否要迁移所有 Assigner 到 FeatureExtractor"

**不建议在 Phase 0 迁移**。原因:
- 规则 Assigner 是 baseline，修改会引入变量，影响 baseline 可比性
- 当前代码层面的 `_manhattan` 等实现已完全一致
- 迁移是重构，更适合放在 Phase 1 之后作为代码清理工作

**建议**: Phase 0 只做验证（跑脚本确认数值一致），不做迁移。
