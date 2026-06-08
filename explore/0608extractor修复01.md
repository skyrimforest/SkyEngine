# ComponentExtractor 问题清单与修复方案

> 当前 ComponentExtractor 负责 5 种单实体的特征编码 + 归一化。
> 下游 NN Trainer（GRPO/PPO/REINFORCE/DQN）通过 `extract_raw()` 使用这些特征。

---

## ~~问题 1：地图数据没有注入 obs~~（已修复）

在 `assign_env.py` 的 `task_step()` 中注入了 obstacle_grid、grid_height、grid_width。

---

## ~~问题 2：normalize_nodes~~（已修复：删除 normalize_nodes，返回原始值）

已从所有 encode 方法中移除 `normalize_nodes` 调用，直接返回原始数值。归一化交给 NN 网络内部处理。

---

## ~~问题 3：encode_map 硬编码归一化分母~~（已修复）

encode_map 改为返回原始数值 + 透传 obstacle_grid。不再做 `/50` `/10` 硬编码归一化。

返回格式从 `np.ndarray [5]` 改为 `dict`：
```python
{
    "map_features": np.ndarray [5],      # 原始数值
    "obstacle_grid": np.ndarray [H, W],  # 透传供后续 CNN
    "grid_height": int,
    "grid_width": int,
}
```

extract_raw 返回 dict 新增 `obstacle_grid`、`grid_height`、`grid_width` 三个字段。

---

## ~~问题 5：encode_tasks 的 machines 参数多余~~（已修复）

删除了 `encode_tasks` 签名中的 `machines` 参数。

---

## ~~问题 6：_count_components 用 list 当 BFS 队列~~（已修复）

已改为 `collections.deque`，`popleft()` O(1)。

---

## 问题 4：encode_jobs 跨组件依赖 transfers（暂不修）

保持现状，后续需要时改为从 Job 自身的 ops 中统计 PENDING 状态数量。

---

## 后续架构方向

当前 encode 阶段输出的是「每个实体一个特征向量」。后续引入 Grid Encoder：

```
obs["obstacle_grid"] [H, W]  →  CNN  →  grid_embedding [H', W', C']
                                              ↓
每个实体按 (x, y) 从 grid_embedding 中采样  →  得到空间上下文向量
                                              ↓
拼接: 实体特征 + 空间上下文  →  送入 AssignerNet
```

问题 1 的地图数据注入是 Grid Encoder 的前置条件。
