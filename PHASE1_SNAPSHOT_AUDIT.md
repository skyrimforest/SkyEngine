# SkyCausal Phase 1 Snapshot 审计

审计日期：2026-08-12
分支：`trae/skycausal-research`
结论：`PHASE_1_GATE_PASS`

## 1. Gate 目标

验证以下契约：

```text
同 snapshot
+ 同 exogenous tape
+ 同 solver artifact
→ 连续 20 step 逐步一致
```

比较对象包括：

```text
solver 动作
异常事件
reward
termination / truncation
完整指标
每 step snapshot hash
```

## 2. 新增能力

### Snapshot API

```python
env.export_snapshot(...)
env.import_snapshot(...)
env.snapshot_hash(...)
env.clone_from_snapshot(...)
```

这些接口复用既有 `get_state/set_state/fork`，没有建立第二套状态系统。

Snapshot 包含：

```text
制造与机器状态
工序队列与运输任务
AGV、网格与 MAPF 状态
异常队列和活动异常
加工时间采样器
Python / NumPy / Pogema RNG
MetricsHub
Coordinator 及三个 solver 组件
外层 runtime_state
```

### Exogenous Tape

版本：`skycausal.exogenous-tape.v1`

实现两类显式外生量：

1. 以 branch point 为基准的异常事件 `step_offset`。
2. 以 `(job_id, op_id, machine_id)` 为键的加工时间 draw。

tape 模式下：

```text
禁用概率异常混入
加工时间不依赖策略的 RNG 消费顺序
strict 模式缺少 draw 时立即失败
```

## 3. 发现并修复的问题

### reset 观测 schema 不一致

原来：

```text
reset() 第 0 步缺 obstacle_grid
step() 后才包含 obstacle_grid
```

现在 `reset()` 统一通过 `observe()` 返回完整 schema。

### Docker 镜像隐式依赖源码挂载

原在线镜像未复制 `sky_logs/logger.py`，旧 Compose 挂载
`./sky_logs:/app/sky_logs` 时意外把源码带入容器。

修复为：

```text
镜像显式 COPY sky_logs
Compose 只挂载 /app/runtime_logs
无源码挂载 import 验证
```

该修复已同步到 `trae/skyengine-phase0-stable`。

## 4. 硬验收结果

同一 mid-episode snapshot 执行三条分支：

```text
原环境 import + tape
同环境再次 import + tape
独立 clone + tape
```

结果：

```text
20/20 step 动作完全一致
20/20 step 事件完全一致
20/20 step 指标完全一致
20/20 step snapshot hash 完全一致
```

Tape 实际命中：

```text
machine_breakdown + recovery
agv_breakdown + recovery
(job=0, op=0, machine=0) processing_time = 17
```

## 5. 回归结果

### 宿主机

```text
test/skycausal：382 passed
执行内核与配置回归：30 passed
```

旧 `test/env_test/test_lifecycle.py` 仍因缺失正式 `dataset/fjsp`
无法收集，与 Phase 0 记录一致。

### 容器

```text
镜像：skyengine-online:phase1-research
摘要：sha256:dec798ba3e43f192062fb2d5581184fae470c64c65552eb07189481ccda254de
Phase 1 container test：3 passed
```

容器使用镜像内实现源码，只读挂载测试文件。

## 6. 已知边界

1. Snapshot hash 是 Python 原生对象图的 pickle protocol 4 摘要；
   跨 Python 主版本比较必须同时审计锁文件和镜像摘要。
2. Python/NumPy 全局 RNG 适用于进程隔离 rollout，不支持同进程多线程
   并发 clone。
3. 外部 wall-clock FJSP/MAPF solver 不属于环境确定性 Gate，仍需
   session 隔离、资源隔离和重复性审计。
4. `runtime_state` 可承载插单队列和当前组合，但运行时插单能力仍保持
   关闭，不能据此宣称插单闭环完成。

## 7. Gate 决策

Phase 1 通过，允许进入 Phase 2 的“组合统一”审计。

当前仓库已经存在 `SolverManifest`、`PortfolioMetaAction` 和开放
Solver Catalog。Phase 2 应先核对这些实现是否完整覆盖
`JobSolver + Assigner + RouteSolver`，禁止从零重写。
