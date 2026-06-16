# Assigner 统一 FeatureExtractor 改造方案

> 目标：所有规则 Assigner 统一通过 FeatureExtractor 获取特征，删除各自手写的 `_manhattan` 和特征计算逻辑。
> **状态：已全部完成。**

---

## 一、当前状态（改造后）

### 1.1 所有 Assigner 依赖总表

| Assigner | 注册名 | FeatureExtractor 调用方式 | compute_cost_matrix | 自有决策逻辑 |
|----------|--------|--------------------------|-------------------|-------------|
| CouplingHungarianAssigner | `coupling_hungarian` | `extract(mode="coupling")` | ✅ 多维权重 | 无 |
| AdaptiveCouplingAssigner | `adaptive_coupling` | `extract(mode="coupling")` + 读 `env_stats` | ✅ 动态权重 | 根据 env_stats 调权重 |
| NearestAssigner | `nearest` | `extract()` | ✅ `{distance: 1.0}` | 无 |
| HungarianAssigner | `hungarian` | `extract()` | ✅ `{distance: 1.0}` | 无 |
| UrgencyAssigner | `urgency` | `extract()` | ✅ `{distance: 0.3, urgency: -1.0}` | 无 |
| LeastCongestionAssigner | `least_congestion` | `extract()` | ✅ `{distance: 1.0, congestion: 3.0}` | 无 |
| GreedyAssigner | `greedy` | `extract()` | ✅ `{distance: 1.0, wait_time: -0.5}` | 无 |
| LoadBalanceAssigner | `load_balance` | `extract()` → 读 `raw[:,:,0]` | ❌ | AGV 按 finished_tasks 排序 |
| FIFOAssigner | `fifo` | `extract()` → 读 `raw[:,:,0]` | ❌ | Task 按 create_time 排序 |
| SJTAssigner | `sjt` | `extract()` → 读 `raw[:,:,0]` | ❌ | Task 按 src→dst 排序 |
| NeuralNetworkAssigner | `nn` | `extract_raw()` | ❌ | NN 推理 |
| RandomAssigner | `random` | 不使用 | ❌ | 纯随机 |
| TemplateAssigner | — | 不使用 | ❌ | 基类，提供 greedy_assign / hungarian_match |

### 1.2 调用链路

```
obs (dict)
  │
  ├── 规则 Assigner (11个)
  │     └── FeatureExtractor.extract(obs)
  │           ├── ComponentExtractor: encode_agvs/tasks/machines/jobs/map
  │           ├── MetricsExtractor: build_env_stats(prev_metrics)
  │           └── PosteriorExtractor: compute_pairwise [n_idle, n_task, 8]
  │                 │
  │                 ├─→ compute_cost_matrix(raw, weights)  ──→  匈牙利 / 贪心匹配
  │                 └─→ raw[:,:,0] (distance 维度)          ──→  自有排序逻辑
  │
  └── NN Assigner
        └── FeatureExtractor.extract_raw(obs)
              │
              └── _translate_feature_to_nn_input()  ──→  NN 推理
                    └── _translate_nn_output_to_assignments()
```

---

## 二、第一类：纯权重型（7 个）

统一模式：`extract()` → `compute_cost_matrix(weights)` → 匹配。

### 2.1 NearestAssigner

```python
weights = {"distance": 1.0}
匹配策略: AGV 中心贪心 (template.greedy_assign)
```

### 2.2 HungarianAssigner

```python
weights = {"distance": 1.0}
匹配策略: 匈牙利 (scipy, fallback 贪心)
```

### 2.3 UrgencyAssigner

```python
weights = {"distance": 0.3, "urgency": -1.0}  # urgency 负值 = 优先级奖励
匹配策略: AGV 中心贪心
```

### 2.4 LeastCongestionAssigner

```python
weights = {"distance": 1.0, "congestion": 3.0}
匹配策略: AGV 中心贪心
```

### 2.5 GreedyAssigner

```python
weights = {"distance": 1.0, "wait_time": -0.5}  # wait_time 负值 = 等越久越优先
匹配策略: AGV 中心贪心
```

### 2.6 CouplingHungarianAssigner

```python
weights = {"distance": ..., "congestion": ..., "starvation": ..., "urgency": ..., "wait_time": ...}
匹配策略: 匈牙利
```

### 2.7 AdaptiveCouplingAssigner

```python
# 动态调整 weights，基于 env_stats[7]
匹配策略: 匈牙利
```

---

## 三、第二类：带特殊排序（3 个）

使用 `extract()` 获取 `raw_features`，从 `raw[:,:,0]` 读 distance 维度，配合自有排序逻辑。

### 3.1 LoadBalanceAssigner

```python
# AGV 按 finished_tasks 数量排序（少的优先分配）
# distance 从 raw[i, j, 0] 取
```

### 3.2 FIFOAssigner

```python
# Task 按 create_time 排序（最早优先）
# distance 从 raw[i, j, 0] 取
```

### 3.3 SJTAssigner

```python
# Task 按 source→destination 运输距离排序（短距离优先）
# AGV→dest distance 从 raw[i, j, 0] 取
# 保留 _transport_distance() 计算 src→dst（不在 pairwise 特征中）
```

---

## 四、compute_cost_matrix 行为

改造后 `compute_cost_matrix` **不做归一化**，直接对 raw 做加权求和：

```python
cost_matrix = Σ(weight_k * raw[:,:,k])  # 对每个 (AGV, Task) 对
```

- inf 用有限最大值替代（depot 任务代价最高但不会被屏蔽）
- 和改造前各 Assigner 直接用原始值加权的行为**完全一致**
- 权重不需要因归一化差异而微调

---

## 五、公共匹配方法

`TemplateAssigner` 提供：

```python
@staticmethod
greedy_assign(cost_matrix, all_agents, idle_agents, transfers)
    # AGV 中心贪心：每个空闲 AGV 选最小代价的未分配 task

@staticmethod
hungarian_match(cost_matrix, all_agents, idle_agents, transfers)
    # scipy 匈牙利匹配，fallback 贪心
```

---

## 六、已删除项

| 删除内容 | 原所属 Assigner |
|----------|----------------|
| `_manhattan()` 函数 | Nearest, Hungarian, Urgency, LeastCongestion, Greedy, LoadBalance, FIFO, SJT |
| 手写 distance 距阵 | Hungarian |
| 手写 urgency + distance 评分 | Urgency |
| 手写 congestion + distance 评分 | LeastCongestion |
| 手写 wait_time + distance 评分 | Greedy |
| `congestion_radius` 参数 | LeastCongestion（统一使用 FeatureExtractor 的 CONGESTION_RADIUS=5） |

---

## 七、遗留事项

1. **congestion_radius 统一**: 所有 Assigner 共用 FeatureExtractor 的 `CONGESTION_RADIUS=5`，如需自定义需在 FeatureExtractor 构造时传入。
2. **性能**: 每次调用 `extract()` 计算全部 8 维特征，但很多 Assigner 只用 1-2 维。当前规模可忽略。
3. **基线可比性**: 改造后 `compute_cost_matrix` 不做归一化，和改造前行为一致，但建议跑一轮 baseline 对比确认。
