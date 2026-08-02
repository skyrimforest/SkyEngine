# 在线 FJSP 反事实基础设施验证证据

验收状态：前三步通过，等待下一阶段审批。

> 本目录保留 2026-08-02 的查询/回放历史证据。动态激活后续结果见
> `../online_fjsp_dynamic_20260803/`。

## 实现版本

- SkyEngine：`30b2b75`
- SkyEngine-FJSP：`0c5b6aa`
- CP-SAT image：
  `sha256:d2d0f9c748981bae6c502eb557d9da23d8193d237d0309bb763ad1437b790025`
- 验证 schema：`skycausal.online-fjsp-validation.v1`

## 已验证

真实 `skyengine-fjsp-best` 镜像通过 10 项闭环检查：

1. `/solve` 不改变旧服务的全局 playback cursor；
2. 相同当前状态生成相同输入 hash；
3. 相同 seed 的独立 CP-SAT 求解生成相同计划决策 hash；
4. 求解结果可以从本地 cache 重放，不再次调用容器；
5. 初始 CP-SAT 计划完成真实运输和加工；
6. 初次求解后禁用 HTTP session，episode 仍在 13 步内完成；
7. 加工中工序被写入冻结集合；
8. 后继未开始工序被写入可重调度集合；
9. 同一 branch point 的两次剩余问题输入 hash 一致；
10. 同一 branch point 的两次计划决策 hash 一致。

关键结果：

```text
terminal completion: true
finished transport: 1/1
job completion time: 11
frozen operations: ["0:0"]
rescheduled operations: ["0:1"]
replanned start/end: 13/16
```

完整机器可读证据见 `validation.json`。

## 哈希语义

`decision_output_hash` 只覆盖机器分配、工序时间、运输请求和可执行性判断。
CP-SAT 的 `wall_time` 等运行遥测只进入 `artifact_hash`。因此两次独立求解允许
完整 artifact hash 不同，但计划决策 hash 必须相同。

## 回归

- SkyEngine SkyCausal：49 项通过；
- SkyEngine 环境与异常：18 项通过；
- CP-SAT 镜像内测试：2 项通过；
- 在线 FJSP 实镜像闭环：10/10 检查通过。

旧 `test_job_insertion` 依赖未安装的 `fastapi`；旧 lifecycle、feature、
metrics、reward 和 training-signal 脚本依赖当前仓库不存在的
`dataset/fjsp/J10P5M6.json`。这些脚本未计入通过数，也未将导入失败记为本轮
算法失败。

## 证据边界

当前已支持：

- 任意时刻构造剩余 FJSP 问题；
- 查询 CP-SAT 并生成不可变计划修订；
- snapshot/fork 后复现输入和计划决策；
- 初始计划完全本地回放。

当前尚未支持：

- 用动态计划修订替换环境中的 buffered/assigned/active transport；
- 恢复等级 3 的局部排程修复执行语义；
- 恢复等级 4 的 FJSP、assigner、MAPF 联合激活；
- DE、PSO、DRL gateway 适配；
- 大规模恢复收益实验。

动态修订的 `activate=True` 目前会显式拒绝，防止重复运输或旧任务泄漏。
