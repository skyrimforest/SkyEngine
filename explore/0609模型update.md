# NN Assigner & Model 层现状分析与 Update 清单

> FeatureExtractor 重构完成后，NN Assigner 和 Model 层需要同步更新。
> **状态：已全部修复。**

---

## 一、数据流全链路

```
obs (dict)
  │
  ▼
FeatureExtractor.extract_raw(obs)
  │ 输出 raw_result (dict):
  │   agv_features  [n_agv, 10]
  │   task_features [n_task, 9]
  │   pair_features [n_idle, n_task, 8]
  │   env_stats     [7]
  │   idle_indices, idle_agents, transfers, ...
  │
  ▼
FeatureExtractor._translate_feature_to_nn_input(raw_result)
  │ 输出 nn_input (dict):
  │   agv_feat   [MAX_N_IDLE, 10]     (padded, float32 tensor)
  │   task_feat  [MAX_N_TASK, 9]      (padded)
  │   pair_feat  [MAX_N_IDLE, MAX_N_TASK, 8]  (padded)
  │   env_stats  [7]                  (float32 tensor)
  │   agv_mask   [MAX_N_IDLE]         (bool tensor)
  │   task_mask  [MAX_N_TASK]         (bool tensor)
  │   pair_mask  [MAX_N_IDLE, MAX_N_TASK] (bool tensor)
  │   idle_agents, transfers, n_idle, n_task
  │
  ├── nn_assigner 路径:
  │     model.score_matrix(agv, task, pair, env, pair_mask) → [n_idle, n_task]
  │
  └── trainer 路径:
        model.score_matrix(agv, task, pair, env, pair_mask) → [n_idle, n_task]
```

---

## 二、Model 统一接口

所有三个模型现在都有 `score_matrix(agv_feat, task_feat, pair_feat, env_stats, pair_mask=None)` 方法：

| 文件 | 类名 | score_matrix() |
|------|------|----------------|
| `plain_assigner_model.py` | `AssignerNet` | 拼接 → network → reshape → mask清零 |
| `expert_assigner_model.py` | `ExpertAssignerModel` | forward_with_context → mask清零 |
| `tower_assinger_model.py` | `TowerAssignerNet` | 委托 forward()（从 pair_mask 派生 agv/task mask） |

---

## 三、修复清单

### ~~问题 1：nn_assigner import 路径错误~~（已修复）

`assigner_model` → `plain_assigner_model`。同时将 FeatureExtractor 和 model 加载移到 `__init__`。

---

### ~~问题 2：forward() 接口不一致~~（已修复）

所有 trainer 统一调用 `model.score_matrix(agv, task, pair, env, pair_mask=mask)`。

涉及文件：
- `trainer/grpo_trainer.py`
- `trainer/ppo_trainer.py`
- `trainer/reinforce_trainer.py`
- `trainer/dqn_trainer.py`

同时给 `TowerAssignerNet` 新增了 `score_matrix()` 方法，从 pair_mask 派生 agv_mask/task_mask 后委托 forward()。

---

### ~~问题 3：mask 未传入~~（已修复）

nn_assigner 和所有 trainer 现在都传入 `pair_mask`：

- nn_assigner: `model.score_matrix(..., pair_mask=nn_input["pair_mask"])`
- GRPO/REINFORCE: `model.score_matrix(..., pair_mask=nn_input["pair_mask"].to(device))`
- PPO: buffer 新增 `pair_masks` 列表，rollout 和 update 阶段都传入
- DQN: `_state_to_tensor` 增加 pair_mask，replay buffer 也保存 pair_mask

---

### ~~问题 4：PPO backbone 调用~~（已修复）

`PPOValueHead.forward()` 内部改为 `self.backbone.score_matrix(...)`，兼容所有三种 backbone。

---

### ~~问题 5：env_stats 维度名称注释~~（已修复）

三个模型文件的 env_stats 注释统一更新为：

```
swap_conflict_ratio, starvation_ratio, avg_wait_norm,
pending_ratio, loaded_utilization, episode_progress,
transport_delay_ratio
```

---

### ~~问题 6：nn_assigner 重复初始化~~（已修复）

FeatureExtractor 和 model 加载移到 `__init__`，`plan()` 不再每次重新创建。
