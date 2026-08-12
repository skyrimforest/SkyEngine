# SkyCausal Snapshot Schema

版本：`skycausal.counterfactual-state.v1`

## 1. 适用范围

Snapshot 是连续物理时钟中的瞬时分支点，用于：

```text
同状态重放
MCTS rollout
配对反事实实验
freshness 审计
```

它不是离线预求解结果，也不允许暂停正式在线主环境的物理时钟。

## 2. 公开接口

```python
snapshot = env.export_snapshot(
    coordinator=coordinator,
    runtime_state={
        "pending_insert_request_ids": [],
        "current_combo": {},
    },
)
digest = env.snapshot_hash(snapshot)

observation = env.import_snapshot(snapshot, coordinator=coordinator)
clone = env.clone_from_snapshot(snapshot, coordinator=clone_coordinator)
```

已有的 `get_state/set_state/fork` 仍保留；新接口只提供 schema 校验、
统一哈希和明确的 clone 语义。

## 3. 必需字段

| 字段 | 含义 |
|---|---|
| `schema_version` | Snapshot schema 版本 |
| `env_timeline` | `GridFactoryEnv` 物理步 |
| `pogema_env` | 制造、机器、运输、AGV、网格和采样器状态 |
| `exception_injector` | 异常队列、活动异常、历史、指标和 RNG |
| `metrics_hub` | 指标步、上一位置和完整历史 |
| `python_random_state` | Python 全局随机状态 |
| `numpy_random_state` | NumPy 全局随机状态 |
| `animation_history` | 可选动画历史 |
| `coordinator` | 可选 JobSolver、Assigner、RouteSolver 状态 |
| `runtime_state` | 插单队列标识、当前组合等外层运行时元状态 |

`pogema_env` 至少包含：

```text
jobs / operations
machines / queues / suspended operations
pending / buffered / active routing tasks
AGV position / target / current task / status
grid obstacles / active flags / RNG
processing-time sampler
event and topology epochs
MAPF heatmaps
```

## 4. Snapshot Hash

`snapshot_hash()` 使用 SHA-256 和 pickle protocol 4。

原因是 snapshot 是保留共享 `Operation` 引用、NumPy 数组和 RNG
状态的 Python 对象图；普通 JSON 会破坏别名和类型。哈希只允许在相同
schema、Python 主版本和依赖锁环境中比较。正式实验必须同时记录代码
commit、`uv.lock` 和镜像摘要。

## 5. Exogenous Tape

版本：`skycausal.exogenous-tape.v1`

Tape 显式记录未来外生量，而不是仅保存一个随机种子：

```python
{
  "schema_version": "skycausal.exogenous-tape.v1",
  "exception_events": [
    {
      "step_offset": 3,
      "type": "machine_breakdown",
      "machine_id": 0,
      "duration_steps": 5
    }
  ],
  "processing_times": [
    {
      "job_id": 0,
      "op_id": 1,
      "machine_id": 2,
      "value": 17
    }
  ],
  "strict_processing_times": true
}
```

约束：

1. `step_offset` 相对于恢复后的 branch point，且必须大于 0。
2. tape 模式关闭概率异常注入，只执行 tape 中的事件。
3. 加工时间按 `(job_id, op_id, machine_id)` 取值，不依赖不同策略的
   RNG 消费顺序。
4. 开启加工时间不确定性且 `strict_processing_times=true` 时，缺失
   对应 draw 立即失败，不允许悄悄回退到随机采样。
5. `exogenous_seed` 只用于旧实验兼容；正式配对反事实优先使用 tape。

## 6. Phase 1 验收

硬验收：

```text
同 snapshot + 同 tape + 同 solver artifact
→ 连续 20 step 动作一致
→ 每 step 事件一致
→ 每 step snapshot hash 一致
→ 每 step 指标一致
→ 最终状态与指标一致
```

外部 wall-clock solver 不纳入环境确定性测试。它们必须另做资源隔离、
session 隔离和同 seed 重复性审计。
