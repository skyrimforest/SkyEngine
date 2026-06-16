# MetricsExtractor 逻辑分析

## 整体结构

```
build_env_stats(obs)
    ├── obs 有 prev_metrics? → _from_metrics()   # 主路径（lag-1）
    └── obs 无 prev_metrics? → _from_scratch()   # fallback（第一步/测试）
```

输出固定 7 维向量 `env_stats [7]`，两条路径输出相同维度、不同数据源。

---

## 逐维度分析

### dim 0: avg_congestion — 平均拥堵度

| 路径 | 数据源 | 算法 |
|------|--------|------|
| `_from_metrics` | **自行计算**（MetricsHub 无此字段） | 遍历所有 AGV 对，统计 manhattan 距离 < CONGESTION_RADIUS(5) 的对数，除以 n_agv*(n_agv-1) |
| `_from_scratch` | **自行计算** | 完全相同的逻辑 |

**两条路径一致**，都自行计算。复杂度 O(n_agv²)。

**问题**：MetricsHub 里没有 avg_congestion 指标，但 mapf.py 有热力图（occupancy_heatmap），后续可以用热力图替代这个 O(n²) 的实时计算。

---

### dim 1: starvation_ratio — 机器饥饿率

| 路径 | 数据源 | 算法 |
|------|--------|------|
| `_from_metrics` | `1.0 - metrics["machine_utilization"]` | 从 fjsp.py 的 machine_utilization 反推 |
| `_from_scratch` | 遍历 machines，统计 `current_op is None` 的比例 | 直接数空闲机器 |

**两条路径语义不同**：
- `_from_metrics`：`1 - 机器利用率` = 机器非工作时间占比（包含无任务、等AGV、等排队等）
- `_from_scratch`：`当前空闲机器数 / 总机器数` = 瞬时空闲率

`machine_utilization = total_work_time / (n * total_t)` 是累积平均值，而 scratch 版本是瞬时快照。两者数值方向一致但值不同。

---

### dim 2: avg_wait — 平均等待时间

| 路径 | 数据源 | 算法 |
|------|--------|------|
| `_from_metrics` | `metrics["operation_queue_waiting_time_mean"] / env_timeline` | fjsp.py 的工序排队等待时间均值，除以当前步数归一化 |
| `_from_scratch` | 遍历 transfers，算每个任务 `env_timeline - create_time` 的均值，除以 env_timeline 归一化 | 任务等待分配的时间 |

**两条路径语义不同**：
- `_from_metrics`：工序到达机器后**排队等加工**的时间（fjsp.py 遍历 ops 的 `start_process_at - arrive_machine_at`）
- `_from_scratch`：任务**等待被分配**的时间（task 创建到当前步数）

这是两个完全不同的等待：一个是"机器前的排队"，一个是"等AGV来接"。

---

### dim 3: pending_ratio — 待分配任务比

| 路径 | 数据源 | 算法 |
|------|--------|------|
| `_from_metrics` | `n_tasks / n_agv / 4.0`，clamp 到 [0,1] | 纯除法 |
| `_from_scratch` | 完全相同 | 纯除法 |

**两条路径一致**。不需要 Metrics 数据，直接从 obs 取 n_tasks 和 n_agv。

---

### dim 4: loaded_utilization — AGV 载重利用率

| 路径 | 数据源 | 算法 |
|------|--------|------|
| `_from_metrics` | `metrics["agv_loaded_utilization"]` | 直接取 mapf.py 的 `total_loaded / total_time` |
| `_from_scratch` | 遍历 agents，累加 `total_loaded_time / total_all` | 从 AGV 属性自行计算 |

**两条路径语义一致**：都是 AGV 载货行驶时间占总时间比。值应该接近。

---

### dim 5: episode_progress — 进度

| 路径 | 数据源 | 算法 |
|------|--------|------|
| `_from_metrics` | `env_timeline / max_steps`，clamp 到 [0,1] | 纯除法 |
| `_from_scratch` | 完全相同 | 纯除法 |

**两条路径一致**。不需要 Metrics 数据。

---

### dim 6: recent_transport_delay — 运输延迟

| 路径 | 数据源 | 算法 |
|------|--------|------|
| `_from_metrics` | `metrics["transport_delay_ratio"]`，clamp 到 [0,1] | coupling.py 的 `(actual - bfs_shortest) / bfs_shortest` |
| `_from_scratch` | `obs["recent_transport_delay"]`，clamp 到 [0,1] | assign_env 从未设置此字段，**永远是 0** |

**核心差异**：
- `_from_metrics`：打通了死字段，用 coupling.py 的 BFS 延迟比，有真实数据
- `_from_scratch`：死字段，永远为 0

---

## MetricsHub 可用字段总览

三条 collectors 产出的全部字段：

| Collector | 字段 | 含义 | MetricsExtractor 用了吗 |
|-----------|------|------|------------------------|
| fjsp | `machine_utilization` | 机器平均利用率 | ✓ dim 1 反推 |
| fjsp | `machine_non_processing_time_mean` | 平均非加工时间 | **未用** |
| fjsp | `machine_load_variance` | 负载方差 | **未用** |
| fjsp | `operation_queue_waiting_time_mean` | 工序排队等待均值 | ✓ dim 2 |
| mapf | `swap_conflict_count` | 交换冲突数 | **未用** |
| mapf | `tasked_stationary_count` | 有任务但未动 | **未未用** |
| mapf | `agv_loaded_utilization` | AGV 载重利用率 | ✓ dim 4 |
| mapf | `agv_busy_utilization` | AGV 忙碌利用率 | **未用** |
| mapf | `agv_travel_time_total` | 总行驶时间 | **未用** |
| mapf | `agv_waiting_time_total` | 总等待时间 | **未用** |
| coupling | `transport_delay_ratio` | 运输延迟比 | ✓ dim 6 |
| coupling | `transport_blocking_delay_mean` | 运输绝对延迟均值 | **未用** |
| coupling | `machine_waiting_for_inbound_transfer_ratio` | 被AGV饿住的机器比 | **未用** |

**总计**：MetricsHub 产出 13 个字段，MetricsExtractor 只用了 4 个。

---

## 问题汇总

| 问题 | 说明 |
|------|------|
| **dim 1 语义不一致** | `_from_metrics` 用累积利用率反推，`_from_scratch` 用瞬时空闲率，值不同 |
| **dim 2 语义不一致** | `_from_metrics` 是机器前排队等待，`_from_scratch` 是等 AGV 分配等待，完全不同的等待 |
| **dim 6 死字段** | fallback 路径永远为 0 |
| **dim 0 重复计算** | 两条路径都自行算拥堵，没有从 Metrics 取。但 Metrics 也确实没有这个字段 |
| **Metrics 利用率低** | 13 个字段只用了 4 个，machine_load_variance、busy_utilization 等有价值的指标未利用 |
| **dim 3、dim 5 不需要 Metrics** | 纯除法，两条路径完全相同，_from_metrics 里也自行计算了 |
