# 特征→聚合信息归因（可解释性分析，2026-08-27）

- 样本：E2a 配对 Δ 140 条（正类=切换更优 20 条）
- 全特征 5 折 CV AUC：0.96
- 仅决策点位置：0.703

| 域 | 特征数 | 最强特征 | |rho| | 域内均值 |rho| | 域单独 AUC | 去掉该域 AUC |
|---|---|---|---|---|---|---|
| production | 13 | completed_jobs_per_step | 0.329 | 0.129 | 0.864 | 0.937 |
| transport | 10 | mean_transfer_latency | 0.161 | 0.068 | 0.767 | 0.951 |
| traffic | 13 | agv_local_density | 0.232 | 0.058 | 0.689 | 0.958 |
| solver | 11 | fallback_count_window | 0.187 | 0.039 | 0.662 | 0.951 |
| progress | 9 | jobs_completed_per_step | 0.329 | 0.12 | 0.802 | 0.93 |
| availability | 56 | mean_transfer_latency | 0.110 | 0.009 | 0.532 | 0.951 |

## 决策层透明度（hero_v0b）

```json
{
 "search_invocations_with_glcb": 0,
 "committed_switches": 105,
 "switch_step_median": 0.0,
 "G_at_switch_median": null,
 "G_at_keep_median": null,
 "signal_counts": {
  "switch": {
   "root_once_then_rule": 70,
   "production_imbalance": 35,
   "progress_drop": 15,
   "solver_instability": 33,
   "transport_delay": 35,
   "congestion": 7
  },
  "keep": {
   "production_imbalance": 310,
   "solver_instability": 302,
   "transport_delay": 296,
   "progress_drop": 164,
   "root_once_then_rule": 2,
   "congestion": 54
  }
 }
}
```
