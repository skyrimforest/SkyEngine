# FeatureExtractor 统一重构方案

**日期**: 2026-05-23
**更新**: 2026-05-23 — 新增 extract_raw() 双轨模式

---

## 〇、双轨架构总览

```
obs (task_observation)
         │
         ├─────────────────────────────────┐
         ▼                                 ▼
  extract()                          extract_raw()
  Pairwise 模式                      节点特征模式
  ────────────                       ──────────────
  pair_features [n_idle, n_task, 8]   agv_features     [n_agv, 10]
  raw_features  [n_idle, n_task, 8]   task_features    [n_task, 9]
  env_stats     [7]                   machine_features [n_machine, 8]
                                      job_features     [n_job, 7]
  供:                                 map_features     [5]
  - CouplingHungarianAssigner         env_stats        [7]
  - AdaptiveCouplingAssigner          + 关系信息 (task↔job, task↔machine)
  - MoE Expert (score 打分)          + pair_features (顺便带上)
                                      供:
                                      - MoE-GRPO Encoder
                                      - 未来 GNN / Cross-Attention
                                      - 任何需要全局信息的模型
```

## 一、现状问题

### 1.1 特征提取逻辑散落，职责不统一

当前系统中存在**三处独立的特征提取实现**，逻辑高度重复但各自维护：

| 位置 | 用途 | 特征维度 |
|------|------|---------|
| `Utils/feature_extractor.py` | MoE-GRPO / 通用 | 5D pairwise + 5D env_stats |
| `experiment/moe_grpo/feature_extractor.py` | MoE-GRPO 训练 | 5D pairwise + 5D env_stats（与上面完全相同） |
| `Component/Assigner/coupling_hungarian_assigner/assigner.py` | CouplingHungarianAssigner | 5D（自行提取+归一化+构建代价矩阵，全部耦合在 plan() 内） |

**核心矛盾**：`CouplingHungarianAssigner` 把特征提取、归一化、代价矩阵构建、匈牙利求解全部混在 `plan()` 里。后续任何新 Assigner（如 MoE-GRPO Assigner、GNN Assigner）要复用特征，只能重新实现一遍，或硬拷代码。

### 1.2 特征维度不足

当前 5 维特征来源于 `CouplingHungarianAssigner` 的原始设计：

```
[distance, congestion, starvation, urgency, wait_time]
```

`nn_design_deep_dive.md` 中已明确指出：5 维是对工厂状态**极度压缩**，丢失了关键信息：

| 缺失信息 | 为什么重要 | 对应维度 |
|----------|-----------|---------|
| 竞争价值 | AGV 不知道有多少其他空闲 AGV 也能接同一任务 | competition |
| 机器预计空闲时间 | 送过去可能要等，导致 transport delay | machine_ready_time |
| AGV 历史负载 | 避免过度使用某个 AGV | agv_workload |
| BFS 真实路径距离 | Manhattan 忽略障碍物，工厂有墙壁 | bfs_distance |

### 1.3 env_stats 与 pairwise 特征脱节

`_compute_env_stats()` 计算了 5 维全局统计量，但它独立于 pairwise 特征，且缺少时间维度信息（episode 进度、近期 delay 趋势），门控网络无法据此做出阶段感知的专家选择。

---

## 二、重构目标

> **FeatureExtractor 成为所有调度器（Assigner / MoE-GRPO / 未来 GNN）的唯一特征入口。**

具体目标：

1. **统一入口**：所有调度器通过 `FeatureExtractor.extract(obs)` 获取特征，不再各自实现
2. **特征增强**：pairwise 特征从 5D 扩展到 8D，env_stats 从 5D 扩展到 7D
3. **可配置输出**：支持 `mode` 参数，不同下游消费者可选择需要的特征粒度
4. **BFS 距离可选**：支持 Manhattan（默认）和 BFS（需要环境传入 distance_matrix）

---

## 三、统一接口设计

### 3.1 核心接口

```python
class FeatureExtractor:
    """
    统一特征提取器 — 所有调度器的唯一特征入口。

    输出:
      pair_features: [n_idle_agv, n_task, 8]   pairwise 归一化特征
      env_stats:     [7]                         全局环境统计量
      raw_features:  [n_idle_agv, n_task, 8]    原始未归一化特征（供规则式 Assigner 使用）
      idle_agents:   List[AGV]                   空闲 AGV 列表
      transfers:     List[RoutingTask]           待分配任务列表
      machines:      List[Machine]               机器列表
      cost_matrix:   [n_idle_agv, n_task]        预计算的加权代价矩阵（可选）
    """

    FEATURE_DIM = 8
    CONGESTION_RADIUS = 5

    def extract(self, obs: Dict[str, Any], mode: str = "default") -> Dict[str, Any]:
        """
        Args:
            obs: task_observation dict
            mode:
                "default"  — 返回全部（pairwise + env_stats + raw）
                "moe"      — MoE-GRPO 模式（pairwise + env_stats，numpy）
                "coupling" — CouplingHungarian 模式（raw_features + 可选 cost_matrix）
                "gnn"      — 预留 GNN 模式（节点特征 + 邻接信息）
        """

    def compute_cost_matrix(
        self,
        raw_features: np.ndarray,
        weights: Dict[str, float],
    ) -> np.ndarray:
        """
        从原始特征 + 权重构建代价矩阵（供规则式 Assigner 使用）。

        这将替代 CouplingHungarianAssigner 中自行构建代价矩阵的逻辑。
        """
```

### 3.2 Pairwise 特征维度（8D）

| 索引 | 特征名 | 含义 | 归一化方式 | 来源 |
|------|--------|------|-----------|------|
| 0 | distance | AGV 到任务目的地的距离 | min-max [0,1] | Manhattan（默认）或 BFS |
| 1 | congestion | 目的地附近 AGV 密度 | min-max [0,1] | 半径内 AGV 计数 |
| 2 | starvation | 目的地机器的饥饿程度 | min-max [0,1] | 机器空闲 + 历史为空 |
| 3 | urgency | 所属 Job 剩余任务数 (MWKR) | min-max [0,1] | Counter(job_id) |
| 4 | wait_time | 任务等待时间 | min-max [0,1] | env_timeline - create_time |
| 5 | **competition** | 能到达同一 Task 的其他空闲 AGV 数 | min-max [0,1] | 新增 |
| 6 | **machine_ready_time** | 目标机器预计空闲时间 | min-max [0,1] | 新增 |
| 7 | **agv_workload** | AGV 累计负载率 | min-max [0,1] | 新增 |

#### 新增维度详细说明

**dim 5: competition（竞争度）**

```python
# 统计每个 Task 附近有多少空闲 AGV 可以到达
for j, task in enumerate(transfers):
    competing_agvs = 0
    for i, agent in enumerate(idle_agents):
        if _manhattan(agent.pos, task.destination) < effective_radius:
            competing_agvs += 1
    # 填入所有 AGV 对此 Task 的竞争度
    raw[:, j, 5] = float(competing_agvs - 1)  # 排除自身，-1 表示无竞争
```

**Why**: AGV 知道有多少竞争者在抢同一任务 → 解决"机会成本"和"竞争价值"的缺失。高竞争 = 派这个 AGV 去的边际收益低（因为有替代者），低竞争 = 优先（因为只有它能做）。

**dim 6: machine_ready_time（机器预计空闲时间）**

```python
if dest_machine.current_op is not None:
    # 机器正在加工，估计剩余时间
    remaining = dest_machine.current_op.remaining_time  # 或通过 process_time 估计
    # 运输时间估计
    travel_time = raw[i, j, 0]  # 用距离近似
    # "过早配送"惩罚 = 机器还要多久才空闲 - 运输需要多久
    machine_ready_penalty = max(0, remaining - travel_time)
else:
    machine_ready_penalty = 0.0  # 机器已空闲，无惩罚
```

**Why**: 当前 starvation 只有二元信号（空/不空），不知道"还有多久空"。连续时间预测让 Assigner 避免过早配送导致 AGV 在机器旁空等。

**dim 7: agv_workload（AGV 负载率）**

```python
total_loaded = getattr(agent, 'total_loaded_time', 0)
total_all = (getattr(agent, 'total_loaded_time', 0)
             + getattr(agent, 'total_empty_time', 0)
             + getattr(agent, 'total_idle_time', 0))
agv_workload = total_loaded / max(total_all, 1)
```

**Why**: 避免持续给同一个 AGV 派任务（负载均衡的隐式表达）。高负载 AGV 应降低优先级。

### 3.3 Env Stats 特征维度（7D）

| 索引 | 特征名 | 含义 | 当前已有 |
|------|--------|------|---------|
| 0 | avg_congestion | 平均每 AGV 附近的 AGV 数 | 是 |
| 1 | starvation_ratio | 空闲机器占比 | 是 |
| 2 | avg_wait | 平均任务等待时间 | 是 |
| 3 | pending_ratio | 待分配任务 / AGV 数量 | 是 |
| 4 | loaded_utilization | AGV 载重利用率 | 是 |
| 5 | **episode_progress** | 当前步数 / 预计总步数 | **新增** |
| 6 | **recent_transport_delay** | 最近 N 步的平均 transport delay | **新增** |

---

## 四、下游消费者改造方案

### 4.1 CouplingHungarianAssigner 改造

**现状**：`plan()` 内包含 ~100 行特征提取 + 归一化 + 代价矩阵构建逻辑。

**改造后**：

```python
from sky_executor.grid_factory.factory.Utils.feature_extractor import FeatureExtractor

class CouplingHungarianAssigner(Assigner):
    def __init__(self, w_distance=1.0, w_congestion=2.0, ...):
        self.weights = {
            "distance": w_distance,
            "congestion": w_congestion,
            "starvation": -w_starvation,   # 注意符号：奖励取负
            "urgency": -w_urgency,
            "wait_time": -w_wait,
        }
        self._extractor = FeatureExtractor()

    def plan(self, obs):
        # 1. 统一特征提取
        features = self._extractor.extract(obs, mode="coupling")

        idle_agents = features["idle_agents"]
        transfers = features["transfers"]

        if not idle_agents or not transfers:
            return {"assignments": {a.id: None for a in obs.get("agents", [])}, ...}

        # 2. 用提取器构建代价矩阵
        cost_matrix = self._extractor.compute_cost_matrix(
            features["raw_features"], self.weights
        )

        # 3. 匈牙利匹配（不变）
        ...
```

**收益**：
- 删除 assigner 内 ~80 行重复的特征提取代码
- 自动获得新增的 3D 特征（如果 weights 中包含对应键）
- 如果想只用原始 5D，weights 中不包含新维度键即可，向后兼容

### 4.2 AdaptiveCouplingAssigner 改造

**现状**：继承 CouplingHungarianAssigner，在 `plan()` 中根据环境状态动态调整权重。

**改造后**：动态权重调整逻辑保持不变，但基于 `FeatureExtractor` 的 `env_stats` 来做判断（不再自行计算 avg_dist / idle_ratio 等）：

```python
def _compute_adaptive_weights(self, env_stats, base_weights):
    weights = dict(base_weights)
    avg_cong = env_stats[0]       # 已归一化的平均拥堵
    starvation_ratio = env_stats[1]

    if avg_cong > 0.6:
        weights["congestion"] *= 2.0
    if starvation_ratio > 0.6:
        weights["starvation"] *= 2.0
    ...
    return weights
```

### 4.3 MoE-GRPO 训练框架改造

**现状**：`experiment/moe_grpo/feature_extractor.py` 是 `Utils/feature_extractor.py` 的拷贝。

**改造后**：
- 删除 `experiment/moe_grpo/feature_extractor.py`
- 训练代码直接引用 `Utils/feature_extractor.py`
- Expert 的 `feature_dim` 从 5 改为 8
- Expert 初始化权重从 5 维扩展到 8 维

```python
# experiment/moe_grpo/moe_assigner.py
from sky_executor.grid_factory.factory.Utils.feature_extractor import FeatureExtractor
```

Expert 初始化权重更新：

```python
EXPERT_INIT_WEIGHTS = {
    "nearest":    [-1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "congestion": [ 0.0, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "starvation": [ 0.0,  0.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "urgency":    [ 0.0,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0,  0.0],
    "wait":       [ 0.0,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0],
    "coupling":   [-1.0, -2.0,  3.0,  2.0,  1.5,  0.0,  0.0,  0.0],
    "balanced":   [-0.4, -0.2,  0.2,  0.1,  0.1, -0.2, -0.3, -0.2],
}
```

前 5 维保持原有语义，新增的 3 维初始化为 0（让训练自己发现价值），`balanced` 给新维度一个温和的先验。

### 4.4 其他 Assigner（不需改动或可选改动）

- **HungarianAssigner**：只用 distance，可以通过 `FeatureExtractor` 的 dim 0 获取，但改造不是必须的（改动量不大但收益有限）
- **LeastCongestionAssigner**：distance + congestion，对应 dim 0 + dim 1
- **UrgencyAssigner**：urgency + distance，对应 dim 3 + dim 0
- **LoadBalanceAssigner**：AGV 负载，对应 dim 7

这些 Assigner 如果要改造，模式统一为：`extractor.extract(obs)` → 取对应维度 → 匈牙利/贪心匹配。

---

## 五、BFS 距离支持

### 5.1 接口设计

```python
class FeatureExtractor:
    def __init__(self, distance_mode: str = "manhattan", bfs_distance_matrix: Optional[Dict] = None):
        """
        Args:
            distance_mode: "manhattan"（默认）或 "bfs"
            bfs_distance_matrix: {(pos1, pos2): distance} 的预计算字典，
                                  由 TransferTimeEstimator Level-1 提供
        """
```

### 5.2 使用方式

```python
# 初始化时传入 BFS 距离矩阵
estimator = TransferTimeEstimator(penv)
extractor = FeatureExtractor(distance_mode="bfs", bfs_distance_matrix=estimator.bfs_cache)

# 或默认用 Manhattan（不需要额外依赖）
extractor = FeatureExtractor()
```

### 5.3 注意事项

BFS 距离矩阵需要在环境初始化时预计算一次，后续每步复用。`FeatureExtractor` 只消费这个矩阵，不负责计算。

---

## 六、实现步骤与优先级

### Phase 1: FeatureExtractor 核心升级（P0）

1. **扩展 `Utils/feature_extractor.py`**
   - `FEATURE_DIM` 从 5 → 8
   - 新增 competition / machine_ready_time / agv_workload 的提取逻辑
   - `extract()` 方法返回值增加 `raw_features` 和 `idle_agents`
   - 新增 `compute_cost_matrix()` 方法
   - 新增 `mode` 参数（"default" / "moe" / "coupling"）
   - 支持 BFS 距离（可选构造参数）

2. **编写特征验证测试**
   - 构造 mock obs，验证 8D 输出形状和归一化范围
   - 验证 competition / machine_ready_time / agv_workload 的计算正确性
   - 验证 `compute_cost_matrix()` 与 CouplingHungarianAssigner 原有逻辑等价

### Phase 2: CouplingHungarianAssigner 重构（P0）

3. **重构 CouplingHungarianAssigner**
   - 删除 `plan()` 内的特征提取代码
   - 改为调用 `FeatureExtractor.extract(obs, mode="coupling")`
   - 调用 `compute_cost_matrix()` 构建代价矩阵
   - 确保行为与重构前完全一致（回归测试）

4. **重构 AdaptiveCouplingAssigner**
   - 同上，基于 `env_stats` 做动态权重调整

### Phase 3: MoE-GRPO 对齐（P1）

5. **删除 `experiment/moe_grpo/feature_extractor.py`**
   - 改为引用 `Utils/feature_extractor.py`

6. **更新 Expert 网络**
   - `feature_dim` 从 5 → 8
   - 更新 `EXPERT_INIT_WEIGHTS` 为 8 维
   - `hidden_dim` 可选从 16 → 32（nn_design_deep_dive 建议）

7. **更新 Gating Network 输入**
   - env_stats 从 5D → 7D
   - Encoder 的 Linear 层相应调整

### Phase 4: env_stats 增强（P1）

8. **扩展 `_compute_env_stats()`**
   - 新增 `episode_progress`（需要 obs 传入 `max_steps`）
   - 新增 `recent_transport_delay`（需要 obs 传入或通过外部注入）

---

## 七、兼容性保证

| 场景 | 保证 |
|------|------|
| CouplingHungarianAssigner 默认权重 | `compute_cost_matrix()` 只使用 weights 中定义的维度，新维度不参与 |
| 不传 BFS 距离矩阵 | 自动回退到 Manhattan |
| 现有测试 | 保持通过 |
| MoE-GRPO 训练 | Expert 前 5 维初始化不变，新增 3 维初始为 0 |

---

## 八、文件变更清单

| 文件 | 变更类型 | 说明 |
|------|---------|------|
| `Utils/feature_extractor.py` | 重写 | 核心：8D 特征 + cost_matrix + BFS 支持 |
| `Component/Assigner/coupling_hungarian_assigner/assigner.py` | 重构 | 删除内部特征提取，改用 FeatureExtractor |
| `Component/Assigner/adaptive_coupling_assigner/assigner.py` | 重构 | 改用 FeatureExtractor 的 env_stats |
| `experiment/moe_grpo/feature_extractor.py` | **删除** | 不再需要独立拷贝 |
| `experiment/moe_grpo/moe_assigner.py` | 修改 | import 路径 + feature_dim 5→8 |
| `experiment/moe_grpo/trainer.py` | 修改 | import 路径 |
| `experiment/moe_grpo/init_experts.py` | 修改 | 权重维度 5→8 |
| `test/feature_test/test_features.py` | 更新 | 新增 8D 特征的测试用例 |

---

## 九、关键设计决策

### 9.1 为什么用 `compute_cost_matrix()` 而不是让 Assigner 自己构建？

**决策**：FeatureExtractor 提供 `compute_cost_matrix(raw_features, weights)` 方法。

**Why**: 规则式 Assigner 的本质就是"特征 × 权重 → 代价矩阵 → 匈牙利匹配"。把代价矩阵构建放到 FeatureExtractor 中：
- 避免 Assigner 重复实现归一化 → 加权 → 矩阵构建的流程
- 未来新增特征维度时，所有 Assigner 自动受益
- 权重词典的 key 是特征名（如 "distance"），不是索引，天然向后兼容

### 9.2 为什么 mode 参数而不是多个方法？

**决策**：一个 `extract()` + `mode` 参数。

**Why**: 不同模式返回的数据结构高度重叠（都基于同一组特征计算）。多个方法会导致核心计算逻辑重复。mode 参数只是控制返回哪些字段。

### 9.3 新增维度的权重默认为 0

**决策**：规则式 Assigner（如 CouplingHungarian）默认不使用新增的 3 个维度。

**Why**: 保持向后兼容。如果 CouplingHungarianAssigner 想利用新维度，只需在 weights 字典中添加对应键值即可，无需改代码。MoE-GRPO 则通过训练自动发现新维度的价值。

---

## 十、风险与缓解

| 风险 | 缓解措施 |
|------|---------|
| machine_ready_time 需要机器的 process_time 信息 | 如果 Machine 对象没有该字段，回退为 starvation 二元信号 |
| BFS 距离矩阵在仿真重置后可能失效 | BFS 基于静态地图，不会随仿真步变化，初始化一次即可 |
| CouplingHungarianAssigner 重构后行为不一致 | 先跑回归测试对比重构前后的 cost_matrix 数值 |
| Expert 网络 5→8 维度变化导致已训练模型不可用 | 当前尚无已训练模型，不存在兼容问题 |
