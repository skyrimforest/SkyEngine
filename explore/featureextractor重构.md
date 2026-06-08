# FeatureExtractor 三组件重构方案

> 目标：将 FeatureExtractor 拆分为三个职责明确的子组件，FeatureExtractor 本身退化为 Facade（门面），对外接口完全不变。

---

## 一、当前结构

```
FeatureExtractor (~1015 行)
├── __init__()
├── _distance()
├── _compute_pairwise()          → pairwise [n_idle, n_task, 8]
├── extract()                    → pairwise + env_stats
├── extract_raw()                → 全部节点 + pairwise + env_stats
├── compute_cost_matrix()        → static, 加权代价矩阵
├── _normalize()                 → pairwise 归一化
├── _compute_env_stats()         → env_stats [7]
├── _encode_agvs()               → [n_agv, 10]
├── _encode_tasks()              → [n_task, 9]
├── _encode_machines()           → [n_machine, 8]
├── _encode_jobs()               → [n_job, 8]
├── _encode_map()                → [5]
├── _count_components()          → map helper
├── _normalize_nodes()           → 节点归一化
├── _prepare_nn_input()          → NN padding/mask
└── _translate_nn_output_to_assignments()  → NN 输出转分配
```

**问题**：所有逻辑混在一个类里，组件特征、指标特征、后验特征没有物理隔离。

---

## 二、目标结构

```
feature_extractor.py
│
├── ComponentExtractor      ← 第一类：组件特征
│   ├── __init__(distance_mode, bfs_distance_matrix, max_steps)
│   ├── _distance()
│   ├── compute_pairwise()        → pairwise [n_idle, n_task, 8]
│   ├── encode_agvs()             → [n_agv, 10]
│   ├── encode_tasks()            → [n_task, 9]
│   ├── encode_machines()         → [n_machine, 8]
│   ├── encode_jobs()             → [n_job, 8]
│   ├── encode_map()              → [5]
│   ├── normalize()               → pairwise 归一化 (static)
│   ├── normalize_nodes()         → 节点归一化 (static)
│   └── _count_components()       → map helper (static)
│
├── MetricsExtractor        ← 第二类：指标特征
│   ├── __init__(max_steps)
│   └── build_env_stats()         → env_stats [7]
│       ├── 从 prev_metrics 映射（主路径）
│       └── fallback 自行计算（第一步/测试场景）
│
├── PosteriorExtractor      ← 第三类：后验特征（Phase 2-3）
│   ├── __init__()
│   └── extract_posterior()       → extra_features dict
│
└── FeatureExtractor        ← Facade，对外接口不变
    ├── __init__()                → 内部创建三个子组件
    ├── extract()                 → 委托 ComponentExtractor + MetricsExtractor
    ├── extract_raw()             → 委托 ComponentExtractor + MetricsExtractor
    ├── compute_cost_matrix()     → static, 不变
    ├── _prepare_nn_input()       → 不变
    └── _translate_nn_output_to_assignments() → 不变
```

---

## 三、方法归属映射

### 3.1 ComponentExtractor（组件特征）

从环境对象的属性中提取数值特征，不涉及任何指标计算。

| 原 FeatureExtractor 方法 | ComponentExtractor 方法 | 说明 |
|---|---|---|
| `_compute_pairwise()` | `compute_pairwise()` | 去掉下划线前缀，作为公开方法 |
| `_encode_agvs()` | `encode_agvs()` | 同上 |
| `_encode_tasks()` | `encode_tasks()` | 同上 |
| `_encode_machines()` | `encode_machines()` | 同上 |
| `_encode_jobs()` | `encode_jobs()` | 同上 |
| `_encode_map()` | `encode_map()` | 同上 |
| `_distance()` | `_distance()` | 私有，保持不变 |
| `_normalize()` | `normalize()` | 改为 static |
| `_normalize_nodes()` | `normalize_nodes()` | 改为 static |
| `_count_components()` | `_count_components()` | static，保持不变 |
| `CONGESTION_RADIUS` | `CONGESTION_RADIUS` | 常量迁移 |
| `COMPETITION_RADIUS` | `COMPETITION_RADIUS` | 常量迁移 |
| `FEATURE_DIM` | `FEATURE_DIM` | 常量迁移 |
| `AGV_DIM` 等 | `AGV_DIM` 等 | 常量迁移 |

### 3.2 MetricsExtractor（指标特征）

从 `obs["prev_metrics"]` 读取 MetricsHub 上一步产出，不自己算指标。

| 原 FeatureExtractor 方法 | MetricsExtractor 方法 | 说明 |
|---|---|---|
| `_compute_env_stats()` | `build_env_stats()` | 核心改造：优先从 prev_metrics 读取 |
| — | `_from_metrics()` | 新增：从 prev_metrics 映射 |
| — | `_from_scratch()` | 新增：原逻辑迁移为 fallback |
| `ENV_STATS_DIM` | `ENV_STATS_DIM` | 常量迁移 |
| `max_steps` | `max_steps` | 构造参数迁移 |

**`build_env_stats()` 逻辑**：

```python
def build_env_stats(self, obs) -> np.ndarray:
    prev_metrics = obs.get("prev_metrics", None)
    if prev_metrics:
        return self._from_metrics(prev_metrics, obs)
    else:
        return self._from_scratch(obs)
```

**各维度来源（有 prev_metrics 时）**：

| dim | 名称 | 来源 |
|-----|------|------|
| 0 | avg_congestion | 自行计算（Metrics 无此字段，需实时位置） |
| 1 | starvation_ratio | `1.0 - metrics["machine_utilization"]` |
| 2 | avg_wait | `metrics["operation_queue_waiting_time_mean"]` 归一化 |
| 3 | pending_ratio | 自行计算（n_tasks / n_agv，纯除法） |
| 4 | loaded_utilization | `metrics["agv_loaded_utilization"]` |
| 5 | episode_progress | 自行计算（env_timeline / max_steps，纯除法） |
| 6 | recent_transport_delay | `metrics["transport_delay_ratio"]`（打通死字段） |

### 3.3 PosteriorExtractor（后验特征）

Phase 1 只做透传，Phase 2-3 扩展。

```python
class PosteriorExtractor:
    def extract_posterior(self, obs: Dict) -> Optional[Dict]:
        return obs.get("extra_features", None)
```

### 3.4 FeatureExtractor（Facade）

```python
class FeatureExtractor:
    def __init__(self, distance_mode="manhattan", bfs_distance_matrix=None, max_steps=1):
        self._component = ComponentExtractor(distance_mode, bfs_distance_matrix, max_steps)
        self._metrics = MetricsExtractor(max_steps)
        self._posterior = PosteriorExtractor()

    def extract(self, obs, mode="default"):
        pw = self._component.compute_pairwise(obs)
        env_stats = self._metrics.build_env_stats(obs)
        extra = self._posterior.extract_posterior(obs)

        return {
            "pair_features": pw["pair_features"],
            "raw_features": pw["raw_features"],
            "env_stats": env_stats,
            "extra_features": extra,
            "idle_agents": pw["idle_agents"],
            "transfers": pw["transfers"],
            "machines": pw["machines"],
            "idle_indices": pw["idle_indices"],
        }

    def extract_raw(self, obs):
        agents = obs.get("agents", [])
        machines = obs.get("machines", [])
        transfers = obs.get("pending_transfers", [])
        jobs = obs.get("jobs", None)
        env_timeline = obs.get("env_timeline", 0)

        idle_agents = [a for a in agents if a.current_task is None]
        idle_indices = [i for i, a in enumerate(agents) if a.current_task is None]

        agv_feat = self._component.encode_agvs(agents, env_timeline)
        task_feat = self._component.encode_tasks(transfers, machines, env_timeline)
        machine_feat = self._component.encode_machines(machines, env_timeline)
        job_feat = self._component.encode_jobs(jobs, transfers, env_timeline) if jobs else None
        map_feat = self._component.encode_map(obs)

        pw = self._component.compute_pairwise(obs)
        env_stats = self._metrics.build_env_stats(obs)

        # ... 组装关系信息 + 返回 dict ...
```

**关键**：`compute_cost_matrix()`、`_prepare_nn_input()`、`_translate_nn_output_to_assignments()` 保留在 FeatureExtractor 上不动，因为它们是「格式转换 + 匹配工具」，不属于任何一类特征。

---

## 四、环境侧改动

### 4.1 grid_factory_env.py — pack_output 注入 prev_metrics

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

这一步是打通 MetricsHub → FeatureExtractor 的桥梁。

---

## 五、下游影响分析（23 个文件）

### 5.1 无需改动（Facade 保证接口不变）

所有下游通过 `from ... import FeatureExtractor` 导入，Facade 模式确保：

| 文件 | 使用方式 | 是否需改动 |
|------|---------|-----------|
| `Component/Assigner/nn_assigner/assigner.py` | `FeatureExtractor()` → `extract_raw()` → `_prepare_nn_input()` | **否** |
| `Component/Assigner/coupling_hungarian_assigner/assigner.py` | `FeatureExtractor()` → `extract()` → `compute_cost_matrix()` | **否** |
| `Component/Assigner/adaptive_coupling_assigner/assigner.py` | 同上 | **否** |
| `Component/Assigner/nearest_assigner/assigner.py` | `FeatureExtractor()` → `extract()` → `compute_cost_matrix()` | **否** |
| `Component/Assigner/hungarian_assigner/assigner.py` | 同上 | **否** |
| `Component/Assigner/urgency_assigner/assigner.py` | 同上 | **否** |
| `Component/Assigner/least_congestion_assigner/assigner.py` | 同上 | **否** |
| `Component/Assigner/greedy_assigner/assigner.py` | 同上 | **否** |
| `Component/Assigner/load_balance_assigner/assigner.py` | `FeatureExtractor()` → `extract()` | **否** |
| `Component/Assigner/fifo_assigner/assigner.py` | 同上 | **否** |
| `Component/Assigner/sjt_assigner/assigner.py` | 同上 | **否** |
| `trainer/grpo_trainer.py` | `FeatureExtractor()` → `extract_raw()` → `_prepare_nn_input()` | **否** |
| `trainer/ppo_trainer.py` | 同上 | **否** |
| `trainer/reinforce_trainer.py` | 同上 | **否** |
| `trainer/dqn_trainer.py` | 同上 | **否** |
| `experiment/distill_expert_to_nn/data_collector.py` | `extract()` → `compute_cost_matrix()` | **否** |
| `experiment/moe_grpo/moe_assigner.py` | `extract()` | **否** |
| `experiment/moe_grpo/expert.py` | FeatureExtractor 引用 | **否** |
| `experiment/moe_grpo/trainer.py` | `extract()` | **否** |
| `experiment/moe_ppo/moe_assigner.py` | `extract()` | **否** |
| `experiment/moe_ppo/trainer.py` | `extract()` | **否** |
| `Utils/model/expert_assigner_model.py` | 引用 `FEATURE_DIM` 常量 | **否**（常量保留在模块级别） |
| `test/feature_test/test_features.py` | FeatureExtractor 测试 | **否** |

### 5.2 需要改动

| 文件 | 改动 |
|------|------|
| `Utils/feature_extractor.py` | 主要改造对象（拆分为三个子类 + Facade） |
| `grid_factory_env.py` | `pack_output()` 注入 `prev_metrics` |

### 5.3 稳定性保证

1. **模块级常量不变**：`FEATURE_NAMES`、`FEATURE_NAME_TO_IDX`、`FEATURE_DIM` 保持在模块顶层，expert_assigner_model.py 的 `from ... import FEATURE_DIM` 不受影响
2. **FeatureExtractor 类保留**：作为 Facade，所有 `from ... import FeatureExtractor` 不变
3. **公开方法签名不变**：`extract()`、`extract_raw()`、`compute_cost_matrix()`、`_prepare_nn_input()`、`_translate_nn_output_to_assignments()` 的签名和返回值格式完全不变
4. **新增返回字段**：`extract()` 的返回 dict 新增 `"extra_features"` 键（值为 None 或 dict），下游不用也不会报错

---

## 六、实施步骤

### Step 1：创建 ComponentExtractor

将 FeatureExtractor 中的以下方法迁移到 ComponentExtractor：

- `_compute_pairwise()` → `compute_pairwise()`
- `_encode_agvs()` → `encode_agvs()`
- `_encode_tasks()` → `encode_tasks()`
- `_encode_machines()` → `encode_machines()`
- `_encode_jobs()` → `encode_jobs()`
- `_encode_map()` → `encode_map()`
- `_distance()` → `_distance()`
- `_normalize()` → `normalize()`（static）
- `_normalize_nodes()` → `normalize_nodes()`（static）
- `_count_components()` → `_count_components()`（static）
- 常量：`FEATURE_DIM`、`AGV_DIM`、`TASK_DIM`、`MACHINE_DIM`、`JOB_DIM`、`MAP_DIM`、`CONGESTION_RADIUS`、`COMPETITION_RADIUS`

### Step 2：创建 MetricsExtractor

- 将 `_compute_env_stats()` 的 fallback 逻辑迁移到 `_from_scratch()`
- 新增 `_from_metrics()` 从 prev_metrics 映射
- 新增 `build_env_stats()` 统一入口
- 常量：`ENV_STATS_DIM`

### Step 3：创建 PosteriorExtractor

- 简单透传 `obs.get("extra_features", None)`

### Step 4：FeatureExtractor 退化为 Facade

- `__init__()` 创建三个子组件
- `extract()` 和 `extract_raw()` 委托给子组件
- `compute_cost_matrix()`、`_prepare_nn_input()`、`_translate_nn_output_to_assignments()` 保留不动
- 删除所有已迁移的内部方法

### Step 5：grid_factory_env.py 注入 prev_metrics

- `pack_output()` 中将 `metrics_hub.get_latest()` 注入 `task_observation`

### Step 6：验证

- 跑 `test/feature_test/test_features.py` 确认测试通过
- 跑一轮基线实验对比 env_stats 数值

---

## 七、风险

| 风险 | 缓解措施 |
|------|---------|
| `compute_cost_matrix()` 内部调 `FeatureExtractor._normalize()` | 改为调 `ComponentExtractor.normalize()`，或保留为模块级 static |
| `_prepare_nn_input()` 读取 `features["agv_features"]` 等字段名 | 返回 dict 的 key 不变，无风险 |
| prev_metrics 第一步为空 | fallback 自行计算，行为和改造前一致 |
| avg_congestion 仍需自行计算（需要 AGV 实时位置） | 保留在 MetricsExtractor._from_scratch() 中，或后续迁移到 Metrics |
