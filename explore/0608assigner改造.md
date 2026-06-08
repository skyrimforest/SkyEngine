# Assigner 统一 FeatureExtractor 改造方案

> 目标：所有规则 Assigner 统一通过 FeatureExtractor 获取特征，删除各自手写的 `_manhattan` 和特征计算逻辑。

---

## 一、现状

### 已统一（不需要改）

| Assigner | 注册名 | 用法 |
|----------|--------|------|
| CouplingHungarianAssigner | `coupling_hungarian` | `extract()` → `compute_cost_matrix()` → 匈牙利 |
| AdaptiveCouplingAssigner | `adaptive_coupling` | `extract()` → 动态 weights → `compute_cost_matrix()` → 匈牙利 |
| NeuralNetworkAssigner | `nn` | `extract_raw()` → `_prepare_nn_input()` → NN 推理 |

### 需要改造（共 8 个）

| Assigner | 注册名 | 手写的评分逻辑 |
|----------|--------|---------------|
| NearestAssigner | `nearest` | `min(distance)` 贪心 |
| HungarianAssigner | `hungarian` | `distance` 矩阵 → 匈牙利 |
| UrgencyAssigner | `urgency` | `-urgency + 0.3*distance` 贪心 |
| LeastCongestionAssigner | `least_congestion` | `distance + 3.0*congestion` 贪心 |
| GreedyAssigner | `greedy` | `distance - 0.5*wait_time` 贪心 |
| LoadBalanceAssigner | `load_balance` | 按 finished_tasks 排序 AGV + min(distance) |
| FIFOAssigner | `fifo` | 按 create_time 排序 task + min(distance) |
| SJTAssigner | `sjt` | 按 src→dst 排序 task + min(distance) |

### 不需要改

| Assigner | 注册名 | 原因 |
|----------|--------|------|
| RandomAssigner | `random` | 不使用任何特征 |
| TemplateAssigner | — | 基类，无逻辑 |

---

## 二、改造分类

### 第一类：纯权重型（5 个）

特征完全可以用 `compute_cost_matrix(weights)` 表达，改动最小。

**统一模式**：
```
1. self._extractor.extract(obs) → features
2. compute_cost_matrix(features["raw_features"], self.weights) → cost_matrix
3. 贪心 or 匈牙利匹配 → assignments
```

#### 2.1 NearestAssigner

**改造前**：
```python
def plan(self, obs):
    for agent in agents:
        nearest_task = min(available_tasks,
            key=lambda t: _manhattan(agent_pos, t.destination))
```

**改造后**：
```python
class NearestAssigner(Assigner):
    def __init__(self):
        self._extractor = FeatureExtractor()
        self.weights = {"distance": 1.0}

    def plan(self, obs):
        features = self._extractor.extract(obs)
        idle_agents = features["idle_agents"]
        transfers = features["transfers"]

        if not idle_agents or not transfers:
            return {"assignments": {a.id: None for a in obs.get("agents", [])},
                    "pending_transfers": transfers}

        cost_matrix = FeatureExtractor.compute_cost_matrix(
            features["raw_features"], self.weights)

        # 贪心匹配：按行，每个 AGV 选最小代价的未分配 task
        assignments, remaining = self._greedy_assign(
            cost_matrix, obs.get("agents", []), idle_agents, transfers)
        return {"assignments": assignments, "pending_transfers": remaining}
```

**weights**: `{"distance": 1.0}`
**匹配策略**: AGV 中心贪心

#### 2.2 HungarianAssigner

**改造前**：
```python
cost_matrix[i][j] = _manhattan(agent.pos, task.destination)
# → scipy 匈牙利匹配
```

**改造后**：与 CouplingHungarianAssigner 结构完全一致，只是 weights 只有 distance。

```python
class HungarianAssigner(Assigner):
    def __init__(self):
        self._extractor = FeatureExtractor()
        self.weights = {"distance": 1.0}

    def plan(self, obs):
        features = self._extractor.extract(obs)
        # ... 与 CouplingHungarianAssigner 相同的匹配逻辑
```

**weights**: `{"distance": 1.0}`
**匹配策略**: 匈牙利（scipy fallback 贪心）

#### 2.3 UrgencyAssigner

**改造前**：
```python
score = -urgency + 0.3 * distance  # job_pending_count + _manhattan
best_task = min(available_tasks, key=score_task)
```

**改造后**：
```python
class UrgencyAssigner(Assigner):
    def __init__(self, distance_weight: float = 0.3):
        self._extractor = FeatureExtractor()
        self.weights = {"distance": distance_weight, "urgency": -1.0}

    def plan(self, obs):
        features = self._extractor.extract(obs)
        # ... 贪心匹配
```

**weights**: `{"distance": 0.3, "urgency": -1.0}`（urgency 负值 = 奖励，urgency 越大 cost 越低）
**匹配策略**: AGV 中心贪心
**参数保留**: `distance_weight` 可调

#### 2.4 LeastCongestionAssigner

**改造前**：
```python
score = distance + 3.0 * congestion
best_task = min(available_tasks, key=calc_score)
```

**改造后**：
```python
class LeastCongestionAssigner(Assigner):
    def __init__(self, congestion_weight: float = 3.0):
        self._extractor = FeatureExtractor()
        self.weights = {"distance": 1.0, "congestion": congestion_weight}

    def plan(self, obs):
        features = self._extractor.extract(obs)
        # ... 贪心匹配
```

**weights**: `{"distance": 1.0, "congestion": 3.0}`
**匹配策略**: AGV 中心贪心
**参数保留**: `congestion_weight` 可调
**注意**: 不再需要 `congestion_radius` 参数（统一使用 FeatureExtractor 的 CONGESTION_RADIUS=5）

#### 2.5 GreedyAssigner

**改造前**：
```python
score = distance - 0.5 * wait_time
best_task = min(available_tasks, key=...)
```

**改造后**：
```python
class GreedyAssigner(Assigner):
    def __init__(self, wait_weight: float = 0.5):
        self._extractor = FeatureExtractor()
        self.weights = {"distance": 1.0, "wait_time": -wait_weight}

    def plan(self, obs):
        features = self._extractor.extract(obs)
        # ... 贪心匹配
```

**weights**: `{"distance": 1.0, "wait_time": -0.5}`（wait_time 负值 = 奖励，等得越久越优先）
**匹配策略**: AGV 中心贪心
**参数保留**: `wait_weight` 可调

---

### 第二类：需额外排序逻辑（3 个）

FeatureExtractor 的 pairwise 矩阵无法直接表达这些排序，但可以从 `raw_features` 或返回的对象中获取 distance，不再手写 `_manhattan`。

#### 2.6 LoadBalanceAssigner

**特殊逻辑**: AGV 按 `finished_tasks` 数量排序（少的优先分配）

**改造思路**:
- AGV 排序逻辑保留（不是特征计算，是决策策略）
- distance 从 `features["raw_features"][:,:,0]` 取

```python
class LoadBalanceAssigner(Assigner):
    def __init__(self):
        self._extractor = FeatureExtractor()

    def plan(self, obs):
        agents = obs.get("agents", [])
        features = self._extractor.extract(obs)
        idle_agents = features["idle_agents"]
        transfers = features["transfers"]
        raw = features["raw_features"]  # [n_idle, n_task, 8]

        if not idle_agents or not transfers:
            return {"assignments": {a.id: None for a in agents},
                    "pending_transfers": transfers}

        # 按 finished_tasks 排序 (保留原逻辑)
        idle_sorted = sorted(
            enumerate(idle_agents),
            key=lambda x: len(x[1].finished_tasks) if hasattr(x[1], 'finished_tasks') else 0
        )

        available = list(range(len(transfers)))
        assignments = {a.id: None for a in agents}

        for orig_i, agent in idle_sorted:
            if not available:
                break
            # 从 raw_features 取 distance 维度
            best_j = min(available,
                         key=lambda j: raw[orig_i, j, 0] if np.isfinite(raw[orig_i, j, 0]) else float('inf'))
            available.remove(best_j)
            assignments[agent.id] = transfers[best_j]

        remaining = [transfers[j] for j in available]
        return {"assignments": assignments, "pending_transfers": remaining}
```

**删除**: 手写 `_manhattan` 函数
**保留**: AGV 排序策略（`finished_tasks` 排序）

#### 2.7 FIFOAssigner

**特殊逻辑**: Task 按 `create_time` 排序（最早优先），然后每个 task 找最近的 AGV

**改造思路**:
- Task 排序逻辑保留
- distance 从 `raw_features[:,:,0]` 取

```python
class FIFOAssigner(Assigner):
    def __init__(self):
        self._extractor = FeatureExtractor()

    def plan(self, obs):
        agents = obs.get("agents", [])
        features = self._extractor.extract(obs)
        idle_agents = features["idle_agents"]
        transfers = features["transfers"]
        raw = features["raw_features"]  # [n_idle, n_task, 8]

        if not idle_agents or not transfers:
            return {"assignments": {a.id: None for a in agents},
                    "pending_transfers": transfers}

        # 按 create_time 排序 (保留原逻辑)
        sorted_indices = sorted(
            range(len(transfers)),
            key=lambda i: transfers[i].create_time if transfers[i].create_time >= 0 else transfers[i].ready_time
        )

        idle_available = list(range(len(idle_agents)))
        assignments = {a.id: None for a in agents}
        remaining = []

        for task_j in sorted_indices:
            if not idle_available:
                remaining.append(transfers[task_j])
                continue
            # 从 raw_features 取 distance，找最近 AGV
            best_i = min(idle_available,
                         key=lambda i: raw[i, task_j, 0] if np.isfinite(raw[i, task_j, 0]) else float('inf'))
            idle_available.remove(best_i)
            assignments[idle_agents[best_i].id] = transfers[task_j]

        remaining += [transfers[j] for j in sorted_indices if transfers[j] not in assignments.values()]
        return {"assignments": assignments, "pending_transfers": remaining}
```

**删除**: 手写 `_manhattan` 函数
**保留**: Task 排序策略（`create_time` 排序）
**注意**: FIFO 是 task-centric 匹配（每个 task 找最近 AGV），raw_features 的维度方向是 [AGV, Task]，所以取 `raw[i, task_j, 0]` 是正确的（AGV_i 到 Task_j 的距离）

#### 2.8 SJTAssigner

**特殊逻辑**: Task 按 `source→destination` 运输距离排序（短距离优先）

**改造思路**:
- Task 排序逻辑保留
- src→dst 距离不在 pairwise 特征中，需要从 RoutingTask 对象计算
- AGV→dest 的 distance 从 `raw_features[:,:,0]` 取

```python
class SJTAssigner(Assigner):
    def __init__(self):
        self._extractor = FeatureExtractor()

    @staticmethod
    def _transport_distance(task):
        """计算 source→destination 运输距离"""
        src, dst = task.source, task.destination
        if src and len(src) == 2 and src[0] < 0:
            return 0  # depot 任务优先
        if src is None or dst is None:
            return float('inf')
        return abs(src[0] - dst[0]) + abs(src[1] - dst[1])

    def plan(self, obs):
        agents = obs.get("agents", [])
        features = self._extractor.extract(obs)
        idle_agents = features["idle_agents"]
        transfers = features["transfers"]
        raw = features["raw_features"]

        if not idle_agents or not transfers:
            return {"assignments": {a.id: None for a in agents},
                    "pending_transfers": transfers}

        # 按 src→dst 运输距离排序 (保留原逻辑)
        sorted_indices = sorted(
            range(len(transfers)),
            key=lambda i: self._transport_distance(transfers[i])
        )

        idle_available = list(range(len(idle_agents)))
        assignments = {a.id: None for a in agents}
        remaining = []

        for task_j in sorted_indices:
            if not idle_available:
                remaining.append(transfers[task_j])
                continue
            best_i = min(idle_available,
                         key=lambda i: raw[i, task_j, 0] if np.isfinite(raw[i, task_j, 0]) else float('inf'))
            idle_available.remove(best_i)
            assignments[idle_agents[best_i].id] = transfers[task_j]

        remaining += [transfers[j] for j in sorted_indices
                      if transfers[j] not in assignments.values()]
        return {"assignments": assignments, "pending_transfers": remaining}
```

**删除**: 手写 `_manhattan` 函数（AGV→dest 部分不再需要）
**保留**: `_transport_distance()` — 计算 src→dst，这是 SJT 独有逻辑，不在 pairwise 特征中

---

## 三、公共匹配方法提取

第一类 5 个 Assigner 都用相同的「AGV 中心贪心匹配」逻辑，可以提取到基类或工具方法中。

建议在 template_assigner 或单独的工具模块中添加：

```python
@staticmethod
def _greedy_assign(cost_matrix, all_agents, idle_agents, transfers):
    """
    AGV 中心贪心匹配。
    对每个空闲 AGV，选当前代价最小的未分配 task。
    """
    n_idle, n_task = cost_matrix.shape
    available = list(range(n_task))
    assignments = {a.id: None for a in all_agents}

    for i, agent in enumerate(idle_agents):
        if not available:
            break
        best_j = min(available, key=lambda j: cost_matrix[i, j])
        available.remove(best_j)
        assignments[agent.id] = transfers[best_j]

    remaining = [transfers[j] for j in available]
    return assignments, remaining
```

匈牙利匹配同理（CouplingHungarian 和 Hungarian 共用），已有 `_greedy_match` 作为 fallback。

---

## 四、改造后每个文件的变化

| Assigner | 删除 | 新增/修改 |
|----------|------|----------|
| NearestAssigner | `_manhattan()` + 手写 distance 逻辑 | `__init__` 加 `_extractor` + `weights` |
| HungarianAssigner | `_manhattan()` + 手写 cost_matrix | `__init__` 加 `_extractor` + `weights` |
| UrgencyAssigner | `_manhattan()` + 手写 urgency/distance | `__init__` 加 `_extractor` + `weights` |
| LeastCongestionAssigner | `_manhattan()` + 手写 congestion/distance | `__init__` 加 `_extractor` + `weights` |
| GreedyAssigner | `_manhattan()` + 手写 wait/distance | `__init__` 加 `_extractor` + `weights` |
| LoadBalanceAssigner | `_manhattan()` | AGV→task distance 改用 `raw[:,:,0]` |
| FIFOAssigner | `_manhattan()` | AGV→task distance 改用 `raw[:,:,0]` |
| SJTAssigner | `_manhattan()` (AGV→dest 部分) | 保留 `_transport_distance(src→dst)` |

---

## 五、改造顺序建议

1. **先提取公共方法** `_greedy_assign` 到 template_assigner 或工具模块
2. **改第一类**（Nearest → Hungarian → Urgency → LeastCongestion → Greedy）
   - 这 5 个改动模式完全一致，可以批量做
3. **改第二类**（LoadBalance → FIFO → SJT）
   - 这 3 个需要保留特殊排序，逐个改
4. **验证**：跑一轮基线实验对比改造前后的指标，确认无性能回归

---

## 六、风险与注意事项

1. **congestion_radius 统一**: LeastCongestionAssigner 原来默认 radius=5，和 FeatureExtractor 一致。但如果下游传入不同 radius，改造后无法自定义。如果有需要，可以在 FeatureExtractor 构造时传入。

2. **归一化差异**: `compute_cost_matrix()` 内部会做归一化。改造前各 Assigner 用的是原始值直接加权，改造后变成归一化后的加权。**这个差异可能导致权重需要微调**（比如 UrgencyAssigner 的 `distance_weight=0.3` 在归一化后可能需要不同值）。

3. **性能**: 每次调用 `extract()` 会计算全部 8 维特征，但很多 Assigner 只用 1-2 维。如果对性能敏感，可以考虑 lazy 计算。当前场景下可以忽略。

4. **基线可比性**: 改造后权重可能需要重新校准。建议先跑一轮 baseline 对比。

