# 恢复等级 3 价值预验证证据

实验状态：`NOT_PASSED`

基础设施 Gate 全部通过，但固定触发的恢复等级 3 没有稳定降低 terminal
makespan。

## 实现与环境

- SkyEngine：`cdaaad0`
- SkyEngine-FJSP：`0c5b6aa`
- CP-SAT image：
  `sha256:d2d0f9c748981bae6c502eb557d9da23d8193d237d0309bb763ad1437b790025`
- FJSP：Fattahi `mfjs01`、Brandimarte `mk01`
- topology：maze、random
- seeds：0-4
- severity：5、15、30 步
- Assigner：nearest
- MAPF：liveness-guard
- episode cap：1500

## 样本

```text
attempted clean cases: 20
eligible branch points: 20/20
paired units: 60
disturbed episodes: 240
runner errors: 0
```

每个 paired unit 从同一 snapshot 分别运行恢复等级 0、1、2、3。

## 主结果

主比较：

```text
capped makespan(恢复等级 1)
- capped makespan(恢复等级 3)
```

正值表示恢复等级 3 更好。

| 指标 | 结果 |
|---|---:|
| Paired units | 60 |
| Win / Tie / Loss | 18 / 6 / 36 |
| Mean improvement | -15.78 steps |
| Median improvement | -11.00 steps |
| Mean relative improvement | -2.52% |
| Cluster bootstrap 95% CI | [-32.38, 0.68] |
| 等级 1 completion | 100% |
| 等级 3 completion | 100% |

固定触发的恢复等级 3 平均使 makespan 增加 15.78 步，预注册的“均值为正”和
“CI 下界大于 0”两项未通过。

## 子组

| 子组 | Mean improvement | 95% CI | W/T/L |
|---|---:|---:|---:|
| Fattahi | -27.90 | [-39.47, -15.80] | 2/6/22 |
| Brandimarte | -3.67 | [-33.43, 23.33] | 16/0/14 |
| Low severity | -28.25 | [-45.70, -14.10] | 2/2/16 |
| Medium severity | -9.05 | [-33.10, 14.20] | 8/2/10 |
| High severity | -10.05 | [-30.80, 11.05] | 8/2/10 |
| Maze | -16.27 | [-40.30, 5.80] | 11/3/16 |
| Random | -15.30 | [-36.97, 8.60] | 7/3/20 |

低强度故障下的无条件重调度尤其有害。

## 工程验收

- target coverage：100%；
- 恢复等级 3 activation：60/60；
- 物料/冻结不变量：60/60；
- 恢复等级 1 与等级 2 物理结果一致：60/60；
- 所有恢复等级 terminal completion：100%；
- canceled task 进入完成历史：0；
- 重复 Operation 交付：0；
- CP-SAT wall time：mean 0.0168 秒，p95 0.0462 秒，max 0.0469 秒；
- 服务调用前后 `/health.initialized=false`。

因此负结果不是由未完成 episode、重复运输、激活失败或 solver timeout 造成。

## 排程变更成本

恢复等级 3 平均产生：

- repair scope：11.80 个工序；
- changed operations：14.48；
- machine assignment changes：4.05；
- planned start-time shift total：1529.83。

范围：

```text
repair scope: 2-30
changed operations: 0-40
start-time shift total: 21-5304
```

## 后验诊断

以下结果不属于预注册 Gate，只用于解释下一步：

- 当前加工工序不在 clean realized critical path：
  mean `-28.72`，95% CI `[-46.23,-12.28]`；
- 当前加工工序位于 clean realized critical path：
  mean `+8.24`，95% CI `[-19.19,33.38]`；
- 等级 1 相对 no-event 没有正损失的 units：
  mean `-20.98`，95% CI `[-38.69,-3.40]`；
- 等级 1 确实产生正 makespan loss 的 units：
  mean `-0.20`，95% CI `[-19.21,24.27]`。

这表明“何时触发”比“能否重调度”更可能是当前瓶颈，但 realized critical path
是事后 oracle，不能直接作为在线计划规则。

## 结论边界

支持：

- 在线 CP-SAT 局部修复在多实例、多 topology、多 seed 下可稳定执行；
- 固定升级到恢复等级 3 不是单调有益的；
- 低强度、非关键影响下的过度调度变更是主要风险。

不支持：

- 恢复等级 3 总体改善 makespan；
- 当前结果足以启动 Causal、BNN 或 RL；
- 后验 critical-path 子组可以作为论文主结论；
- 应立即实现恢复等级 4。

## 文件

- `raw.json.gz`：完整原始结果，gzip 压缩；
- `raw_manifest.json`：commit、输入、镜像和 SHA256；
- `analysis.json`：paired records、bootstrap 和 Gate；
- `paired_value.png/pdf`：总体与子组 paired 效果；
- `nervousness_tradeoff.png/pdf`：收益与排程变更成本。

下一步应先设计简单、可在线观测的触发 baseline，例如故障持续时间、计划 slack、
受影响工序数和受影响 Job 数；这些基线仍无稳定正结果前，不进入学习方法。
