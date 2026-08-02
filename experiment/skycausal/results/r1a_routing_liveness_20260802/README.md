# 路由存活性与兜底验证证据

实现提交：
`b4ed45d10efb1512af2e3124fe809e60a7897b1c`

五份 manifest 均记录 `dirty=false`。所有 case 使用 Brandimarte `mk01`、
冻结的 maze 路网、高强度扰动分支和四台 AGV。

命名说明：新工作使用“恢复等级 0-4”。本目录是不可变历史证据，原始结果中的
`U0-U3` 分别对应恢复等级 0-3。

| 路由器 | Seed | 无扰动完成 | Makespan | 无扰动兜底 | 扰动分支完成 | 错误 |
|---|---:|---|---:|---:|---:|---:|
| 修复后的 local A* | 0 | 是 | 1102 | 无 | 10/12 | 0 |
| 带存活性守卫的 local A* | 0 | 是 | 752 | 接管 12 次 | 12/12 | 0 |
| reservation A* | 1 | 是 | 578 | PIBT 接管 2 次 | 12/12 | 0 |
| reservation A* | 2 | 是 | 480 | PIBT 接管 1 次 | 12/12 | 0 |
| reservation A* | 4 | 是 | 573 | PIBT 接管 2 次 | 12/12 | 0 |

存活性守卫在无扰动运行中协调接管 383 步。plain local A* 未完成的是 AGV
故障下的恢复等级 2 和恢复等级 3 分支；二者在 episode 上限前只完成 10 个
Job 中的 9 个，即 90% 作业完成率。这是执行完成率，不是 FJSP 求解精度。

reservation A* 在 seed 1、2、4 的扰动分支中分别触发 16、12、29 次 PIBT，
所有分支最终完成。

单步审计进一步验证：

- 55/55 个运输任务完成；
- 55/55 满足 `assign_time <= pickup_time <= finish_time`；
- 55/55 满足 `pickup_at == source`；
- vertex conflict 为 0；
- edge swap 为 0。

manifest 保存了输入和输出的 SHA256。本证据消除了先前 3 个 reservation solver
错误，但不改变运输重分配和局部排程修复在原实验中的负收益。
