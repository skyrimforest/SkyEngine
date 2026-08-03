# 单工序改派 v2 在线估计诊断

状态：60/60 units 可计算；校准 Gate 未通过。

v2 在不改变原子 treatment 和候选机器的条件下增加：

- AGV 最早可用时间；
- empty pickup distance；
- loaded distance；
- 替代机器 planned workload；
- successor slack-adjusted impact。

| 指标 | v1 | v2 |
|---|---:|---:|
| Mean estimated advantage | +4.47 | +3.62 |
| Pearson correlation | -0.04 | +0.05 |
| Sign accuracy | 50.0% | 51.7% |
| MAE | 46.70 | 45.35 |

按 v2 advantage > 0 触发改派：

- 改派 38、等待 22；
- 15 win / 22 tie / 23 loss；
- mean improvement `-4.93`；
- 95% CI `[-19.12, 9.60]`。

证据：

- commit：`68e3a5d504cd960d10f11b4c982b1a65c8b70567`；
- manifest：`dirty=false`；
- raw SHA256：
  `4d0b6d68705652667b188a8b79c87c31c04e8735918f3db231ddb59e1510995f`；
- deterministic gzip SHA256：
  `e9936317ccd8b5087a64a908547e22ec56fc9a8527518867c9ef68c27e19f0f2`。
