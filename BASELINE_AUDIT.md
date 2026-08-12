# SkyEngine Phase 0 基线审计

审计日期：2026-08-12
分支：`trae/skyengine-phase0-stable`
基准提交：`543dd33`
结论：`PHASE_0_GATE_PASS`

## 1. Gate 范围

本 Gate 只验证工程基线：

```text
create
→ play
→ 连续物理推进
→ 动态 machine_breakdown
→ continue
→ pause/resume
→ job_done
→ stop
```

执行组合为：

```text
GreedyJobSolver
+ ReservationAStarRouteSolver
+ NearestAssigner
```

不验证深层 MCTS、因果模型、外部 FJSP/MAPF 服务或论文结论。

## 2. 已修复阻断

1. 删除 `sim_server._run_loop()` 对不存在方法
   `_drain_pending_inserts()` 的调用，统一使用 `_drain_insert_queue()`。
2. `sim_server.create()` 支持显式选择本地或 HTTP
   JobSolver、RouteSolver 和 Assigner。
3. 运行时插单默认声明为 `supports_job_insertion=false`；
   API 返回 `capability_unavailable`，不再把请求送入缺失 `/replan`
   契约的异步失败链路。
4. reset 后使用 `GridFactoryEnv.observe()` 重建完整第 0 步观测，
   消除初始观测与后续 step 的 schema 差异。
5. 为 RouteSolver 增加 `local/global` 观测模式；
   Coordinator 可从 `task_observation` 生成全局 MAPF 输入。
6. 修复 JSON 工厂坐标到 Pogema padded 坐标的映射。
   原实现只平移 AGV，不平移机器，导致机器目标落在边界墙外。
7. `/sim/state` 增加组件、运行错误和 `termination_reason`，
   可区分 `job_done`、`step_limit`、`manual_stop` 和
   `runtime_error`。
8. 合并 Python 依赖到根 `pyproject.toml`，删除漂移的
   `pyproject-online.toml`，更新 `uv.lock`。
9. 在线镜像显式打包 `sky_executor`、`sky_logs`、配置和最小数据；
   Compose 仅挂载 `/app/runtime_logs` 输出目录，不再依赖任何源码
   bind mount。
10. 新增 CPU-only `docker-compose-dev.yaml` 和最小数据集。

## 3. 最小数据

```text
dataset/minimal/factory/tiny_online.json
dataset/minimal/fjsp/tiny_2x2.json
dataset/minimal/mapf/tiny_8x8.yaml
```

这些文件只用于工程 smoke，不是论文 benchmark。

## 4. 实际验证

### Python 回归

```text
45 passed
```

覆盖：

```text
异常注入
插单能力 Gate 与原型局部语义
特急抢占
加工时间采样
路由恢复
counterfactual fork
配置坐标适配
```

### 宿主机在线闭环

```text
Total=8  PASS=8  FAIL=0
termination_reason=job_done
final_step=77
```

### Docker

```text
docker compose -f docker-compose-dev.yaml config
docker compose -f docker-compose-dev.yaml build
docker compose -f docker-compose-dev.yaml up \
  --abort-on-container-exit --exit-code-from smoke
docker run --rm skyengine-online:phase0-self-contained \
  python -c "import sim_server, sky_logs.logger"
```

结果：

```text
镜像：skyengine-online:phase0-self-contained
摘要：sha256:fc99b2ca269b154eda8331a4279a9ef753a30808f320bac6b36baeff4d29973f
无源码挂载 import：PASS
Compose smoke：8/8 PASS
termination_reason=job_done
final_step=77
```

验证结束后已移除 Compose 容器和开发网络。

## 5. 已知边界

1. `test/env_test/test_lifecycle.py` 在测试收集阶段依赖缺失的
   `dataset/fjsp`，不能纳入本轮全量回归。禁止用最小 smoke 数据
   冒充正式 benchmark 修复该问题。
2. 运行时插单仍未接入
   `ResidualFJSPProblem + OnlineFJSPGateway + PlanRevisionActivator`，
   因此保持关闭。
3. 外部 HTTP FJSP/MAPF 服务未进入本 Gate，需单独做服务契约和
   session 隔离验证。
4. 本 Gate 只证明单个最小 episode 的工程闭环，不构成算法效果或
   统计显著性证据。

## 6. Gate 决策

Phase 0 的规定验收项均已通过：

```text
Docker build：PASS
Docker compose：PASS
完整 episode：PASS
create/play/event/continue/pause/resume/stop：PASS
核心 pytest：PASS
```

允许进入 Phase 1 的状态克隆与确定性验证。未通过 Phase 1 的
逐 step 重放前，禁止进入并行 rollout、Depth=1 或 Full MCTS。
