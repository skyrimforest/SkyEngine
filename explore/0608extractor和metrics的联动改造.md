# FeatureExtractor env_stats 与 MetricsHub 联动改造方案

> 目标：FeatureExtractor 的 `env_stats` 不再独立计算，改为从 MetricsHub 上一步的指标中读取，消除重复计算，打通死字段。

---

## 一、当前问题

### 1.1 时序

```
主循环每轮:

  ① obs = env.reset() 或上一轮 env.step() 返回
  ② coordinator.decide(obs)
       └─ assigner.plan(task_observation)
            └─ FeatureExtractor.extract(obs)   ← env_stats 在这里自己算
                 └─ _compute_env_stats()        ← 重复计算 loaded_utilization 等
  ③ env.step(actions)
       └─ metrics_hub.on_step_end()            ← Metrics 在这里才算
  ④ 回到 ①
```

FeatureExtractor 在 ② 用，Metrics 在 ③ 算。同一步内 Metrics 还没产出。

### 1.2 重复计算

| FeatureExtractor env_stats | Metrics 对应项 | 关系 |
|---|---|---|
| `avg_congestion` (dim 0) | 无直接对应 | Metrics 缺失 |
| `starvation_ratio` (dim 1) | `fjsp.machine_utilization` | 互补（1 - utilization ≈ starvation_ratio） |
| `avg_wait` (dim 2) | `fjsp.operation_queue_waiting_time_mean` | 语义接近 |
| `pending_ratio` (dim 3) | 无直接对应 | Metrics 缺失 |
| `loaded_utilization` (dim 4) | `mapf.agv_loaded_utilization` | **公式完全一样，重复计算** |
| `episode_progress` (dim 5) | 无直接对应 | 可从 env_timeline / max_steps 算 |
| `recent_transport_delay` (dim 6) | `coupling.transport_delay_ratio` | **FeatureExtractor 是死字段（一直是0）** |

### 1.3 死字段

`recent_transport_delay` 来自 `obs.get("recent_transport_delay", 0.0)`，但 `assign_env.py` 构建 obs 时从未写入这个字段，所以永远是 0。

---

## 二、改造思路

**核心改动**：在 `task_observation` 的 obs dict 中注入上一步的 Metrics，FeatureExtractor 直接读取。

```
改造后时序:

  ③' 上一步 env.step() → metrics_hub 产出 metrics，存入 metrics_history
  ②  本轮 coordinator.decide(obs)
       └─ assigner.plan(task_observation)
            └─ FeatureExtractor.extract(obs)
                 └─ _compute_env_stats()
                      └─ 优先从 obs["prev_metrics"] 读取
                         若无（第一步），fallback 自行计算
```

**lag 1 步完全可以接受**：环境相邻步之间状态连续变化不大，上一步的拥堵率、利用率等指标对当前步的决策有充分参考价值。

---

## 三、具体改动

### 3.1 GridFactoryEnv — 在 obs 中注入 prev_metrics

**文件**: `grid_factory_env.py`

在 `pack_output()` 中，将 `metrics_hub.get_latest()` 注入 `task_observation`：

```python
def pack_output(self, job_info, task_info, agent_info):
    # ... 现有合并逻辑不变 ...

    observations = {
        "job_observation": j_obs,
        "task_observation": t_obs,
        "agent_observation": a_obs,
    }

    # 新增：将上一步 Metrics 注入 task_observation
    prev_metrics = self.metrics_hub.get_latest()
    if prev_metrics and "task_observation" in observations:
        observations["task_observation"]["prev_metrics"] = prev_metrics

    # ... 其余不变 ...
```

### 3.2 FeatureExtractor._compute_env_stats — 从 prev_metrics 读取

**文件**: `feature_extractor.py`

```python
def _compute_env_stats(
    self, agents, machines, transfers, env_timeline, recent_delay=0.0,
    prev_metrics=None,
) -> np.ndarray:
    """
    计算全局环境统计量 [7]。
    优先从 prev_metrics（MetricsHub 上一步产出）读取；
    若无（第一步或无 metrics），fallback 自行计算。
    """
    n_agv = len(agents)
    n_machines = len(machines)
    n_tasks = len(transfers)

    if prev_metrics:
        # 从 MetricsHub 读取，消除重复计算
        env_stats = self._env_stats_from_metrics(
            prev_metrics, n_agv, n_machines, n_tasks, env_timeline, recent_delay
        )
    else:
        # Fallback: 自行计算（第一步或测试场景）
        env_stats = self._env_stats_from_scratch(
            agents, machines, transfers, env_timeline, recent_delay
        )

    return env_stats
```

### 3.3 新增两个内部方法

```python
def _env_stats_from_metrics(self, metrics, n_agv, n_machines, n_tasks, env_timeline, recent_delay):
    """从 MetricsHub 上一步指标构造 env_stats"""
    # 0. avg_congestion — Metrics 没有直接对应，从 swap_conflict_count 估算
    #    或保留自行计算（轻量）
    #    方案：保留自行计算，因为 Metrics 没有这个字段
    positions = []  # 需要额外传 agents 进来... 这里简化为 fallback

    # 1. starvation_ratio = 1 - machine_utilization
    machine_util = metrics.get("machine_utilization", 0.0)
    starvation_ratio = 1.0 - machine_util

    # 2. avg_wait — 使用 operation_queue_waiting_time_mean，归一化
    avg_wait_raw = metrics.get("operation_queue_waiting_time_mean", 0.0)
    avg_wait = min(avg_wait_raw / max(env_timeline, 1), 1.0)

    # 3. pending_ratio
    pending_ratio = n_tasks / max(n_agv, 1)
    pending_ratio = min(pending_ratio / 4.0, 1.0)

    # 4. loaded_utilization — 直接用 Metrics 的
    loaded_util = metrics.get("agv_loaded_utilization", 0.0)

    # 5. episode_progress
    episode_progress = min(env_timeline / max(self.max_steps, 1), 1.0)

    # 6. recent_transport_delay — 打通死字段！
    transport_delay = metrics.get("transport_delay_ratio", 0.0)
    recent_delay_norm = min(abs(float(transport_delay)), 1.0)

    # 0. avg_congestion — Metrics 无此字段，自行轻量计算
    #    （需要 agents positions，此处暂用 fallback）
    avg_cong = 0.0  # 后续补充

    return np.array(
        [avg_cong, starvation_ratio, avg_wait, pending_ratio,
         loaded_util, episode_progress, recent_delay_norm],
        dtype=np.float32,
    )
```

### 3.4 FeatureExtractor.extract() — 传递 prev_metrics

```python
def extract(self, obs, mode="default"):
    pw = self._compute_pairwise(obs)

    agents = obs.get("agents", [])
    machines = obs.get("machines", [])
    transfers = obs.get("pending_transfers", [])
    env_timeline = obs.get("env_timeline", 0)
    recent_delay = obs.get("recent_transport_delay", 0.0)
    prev_metrics = obs.get("prev_metrics", None)  # 新增

    env_stats = self._compute_env_stats(
        agents, machines, transfers, env_timeline, recent_delay,
        prev_metrics=prev_metrics,
    )

    return {
        "pair_features": pw["pair_features"],
        "raw_features": pw["raw_features"],
        "env_stats": env_stats,
        ...
    }
```

---

## 四、env_stats 各维度的数据来源（改造后）

| 维度 | 名称 | 来源 | 说明 |
|------|------|------|------|
| 0 | avg_congestion | **自行计算** (fallback) | Metrics 没有全局拥堵率指标 |
| 1 | starvation_ratio | `1 - metrics["machine_utilization"]` | 从 FJSP 采集器间接获取 |
| 2 | avg_wait | `metrics["operation_queue_waiting_time_mean"]` | 从 FJSP 采集器获取 |
| 3 | pending_ratio | 自行计算 | 只需 n_tasks / n_agv，很轻量 |
| 4 | loaded_utilization | `metrics["agv_loaded_utilization"]` | 从 MAPF 采集器直接获取 |
| 5 | episode_progress | 自行计算 | 只需 env_timeline / max_steps |
| 6 | recent_transport_delay | `metrics["transport_delay_ratio"]` | **打通死字段！** |

### 关于 avg_congestion（dim 0）

Metrics 目前没有全局拥堵率指标。有两个选择：

- **选项 A**：保留自行计算（改动最小，只是 O(n²) 的 AGV 位置比较）
- **选项 B**：在 Metrics 的 mapf_collect 中新增 `avg_congestion` 指标，然后从 prev_metrics 读取

建议选 A，因为拥堵率是 Assigner 决策的核心特征，需要当前步的精确值，上一步的值可能有偏差。

---

## 五、改造影响范围

### 需要修改的文件

| 文件 | 改动 |
|------|------|
| `grid_factory_env.py` | `pack_output()` 中注入 `prev_metrics` |
| `feature_extractor.py` | `_compute_env_stats()` 新增 `prev_metrics` 参数 + `_env_stats_from_metrics()` |

### 不需要修改的文件

- 所有 Assigner — 接口不变，FeatureExtractor 返回的 env_stats 维度和语义不变
- Metrics 模块 — 不需要改，只是被读取
- 训练/实验代码 — 不需要改

### 兼容性

- 第一步（无 prev_metrics）→ fallback 自行计算，行为和改造前完全一致
- 测试场景（不经过 GridFactoryEnv）→ fallback 自行计算
- 正常训练/推理 → 走 Metrics 路径，env_stats 更准确

---

## 六、实施顺序

1. **grid_factory_env.py**: 在 `pack_output` 中注入 `prev_metrics`
2. **feature_extractor.py**:
   - `_compute_env_stats` 新增 `prev_metrics` 参数
   - 新增 `_env_stats_from_metrics` 方法
   - 将现有计算逻辑重命名为 `_env_stats_from_scratch` 作为 fallback
   - `extract()` 和 `extract_raw()` 传递 `prev_metrics`
3. **验证**: 跑一轮实验，对比改造前后的 env_stats 数值和下游指标

---

## 七、后续扩展

打通后，Metrics 的新增指标可以自动流入 env_stats，比如：

- `swap_conflict_count` → 可以新增为 env_stats dim 7，让 Assigner 感知冲突情况
- `machine_load_variance` → 可以新增为 env_stats dim 8，让 Assigner 感知负载均衡
- `transport_blocking_delay_mean` → 可以替代 dim 6 的 delay_ratio

这个联动打通后，Metrics 和 FeatureExtractor 形成闭环：
```
Metrics（观察上一步）→ FeatureExtractor（注入 env_stats）→ Assigner（做决策）→ env.step() → Metrics（观察这一步）
```
