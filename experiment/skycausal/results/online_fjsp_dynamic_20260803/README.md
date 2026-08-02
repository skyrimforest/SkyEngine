# 动态计划替换与局部排程修复验证证据

验收状态：基础设施 Gate 通过。

## 实现版本

- SkyEngine：`51e6dd4`
- SkyEngine-FJSP：`0c5b6aa`
- CP-SAT image：
  `sha256:d2d0f9c748981bae6c502eb557d9da23d8193d237d0309bb763ad1437b790025`
- 验证 schema：`skycausal.online-fjsp-validation.v2`

## 实镜像结果

真实 `skyengine-fjsp-best` 镜像通过 23/23 项检查。

除 2026-08-02 的 10 项无状态查询/回放检查外，本轮新增验证：

1. 机器故障触发恢复等级 3；
2. 局部范围只包含受影响工序 `1:0`；
3. 工序从故障机器 0 改派到健康机器 1；
4. 机器 0 上正在加工的 `0:0` 保持冻结且不重启；
5. 旧 task 1 被取消，新 task 2 原子安装；
6. 被取消 task 未进入完成历史；
7. 两个工序各完成一次运输，没有重复交付；
8. pickup/delivery 时间和位置语义合法；
9. 动态修订后 38 步到达 terminal；
10. 两个同源分支输入 hash、决策 hash 和激活审计一致；
11. 两个同源分支终态和完成时间一致；
12. 强制激活中途失败后，物理执行状态完整回滚；
13. 服务端全局 playback cursor 仍未初始化。

关键结果：

```text
branch timeline: 10
repair scope: ["1:0"]
machine change: 0 -> 1
processing operation preserved: true
cancelled task ids: [1]
replacement task ids: [2]
finished operations: ["0:0", "1:0"]
job completion times: [46, 41]
steps after activation: 38
paired decision hash equal: true
paired terminal result equal: true
live rollback physical state equal: true
```

完整机器可读证据见 `validation.json`。

## 回归

- SkyEngine SkyCausal：52 项通过；
- SkyEngine 环境与异常：18 项通过；
- CP-SAT 镜像内测试：2 项通过；
- 在线 FJSP 实镜像闭环：23/23 检查通过。

本机 Python 未安装 OR-Tools，因此镜像内 2 项测试在
`skyengine-fjsp-best` 容器内执行。

## 支持的结论

当前可以证明：

- 未发出、buffered、待分配和 assigned-before-pickup 运输可安全撤销；
- loaded transport、machine queue 和 processing operation 会被拒绝修改；
- 计划替换具备 task-id 去重、route cache 失效和失败回滚；
- 恢复等级 3 可以调用真实 CP-SAT 并完成局部动态修订；
- snapshot/fork 可以复现计划输入、决策、激活审计和终态。

## 证据边界

本结果属于单场景基础设施 smoke，不证明：

- 恢复等级 3 相比恢复等级 0-2 能降低 makespan；
- 当前局部 Job 后缀范围在多实例上最优；
- 恢复等级 4 已实现；
- DE、PSO 或 DRL 已支持动态激活；
- 可以启动因果模型、BNN 或强化学习。

下一步必须先审批小规模同源 paired value Gate，再决定是否扩展实验。
