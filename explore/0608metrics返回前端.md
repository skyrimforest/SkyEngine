# Metrics 返回前端方案

## 数据流架构

```
sim_server.py (engine 容器, port 8080)
  ├→ GridFactoryEnv.step()
  │    └→ MetricsHub.on_step_end()
  │         ├→ collectors/fjsp.py, mapf.py, coupling.py 采集指标
  │         └→ 注入 infos['metrics'] + infos['metrics_reward']
  │
  ├→ _build_metrics_payload()  从 MetricsHub 构造前端格式
  ├→ _build_frame()            构造状态帧
  │
  └→ /stream/metrics SSE  ─→  /stream/state SSE
        │
        ▼  (httpx stream 透传, Docker 网络内)
DockerProxy.metrics_stream()  (backend 容器, 零加工纯转发)
        │
        ▼
backend/server.py  GET /stream/metrics (SSE)
        │
        ▼
前端 FactoryConnectionManager.connectMetrics()
        │
        ▼
onMetricsUpdate(data) → monitorStore.pushMetrics(data.metrics)
        │
        ├→ chartData: { machine: {labels, data}, agv: {labels, data}, job: {labels, data} }
        └→ keyMetrics: { efficiency: {value, type}, utilization: {value, type}, ... }
        │
        ▼
MetricsPanel.vue 渲染卡片 + ECharts 图表
```

---

## 已完成：sim_server.py 改动

### 1. 新增 `_build_metrics_payload()`

从 MetricsHub 读取 history 和 latest，构造前端 `pushMetrics` 期望的格式：

- **machine chart**: `machine_utilization` 时序（利用率）
- **agv chart**: `agv_busy_utilization` 时序（AGV 忙碌率）
- **job chart**: `transport_delay_ratio` 时序（运输延迟比）
- **keyMetrics cards**: efficiency / utilization / avgLatency / throughput

### 2. `_run_loop()` 改动

**每步 SSE event 结构（running）**：
```json
{
  "status": "running",
  "step": 42,
  "reward": {...},
  "metrics": {
    "machine": { "labels": [1,2,...,42], "data": [0.5, 0.6, ...] },
    "agv": { "labels": [1,2,...,42], "data": [0.3, 0.4, ...] },
    "job": { "labels": [1,2,...,42], "data": [0.1, 0.2, ...] },
    "keyMetrics": {
      "efficiency": { "value": "72.3%", "type": "success" },
      "utilization": { "value": "45.1%", "type": "info" },
      "avgLatency": { "value": "0.15", "type": "success" },
      "throughput": { "value": "128", "type": "info" }
    }
  },
  "raw_metrics": { ... },
  "metrics_reward": 0.032
}
```

**Episode 结束 SSE event（stopped）**：
```json
{
  "status": "stopped",
  "step": 256,
  "episode_summary": {
    "full_makespan": 256,
    "success_rate": 1.0,
    "agv_transit_heatmap": [[...], ...],
    "agv_occupancy_heatmap": [[...], ...],
    ...
  },
  "heatmap": {
    "transit": [[0, 3, 5, ...], ...],
    "occupancy": [[0, 12, 45, ...], ...],
    "obstacles": [[0, 1, 0, ...], ...]
  }
}
```

### 3. 前端无需改动

- `FactoryManage.vue` 的 `onMetricsUpdate(data)` 已读取 `data.metrics`
- `monitorStore.pushMetrics(data.metrics)` 直接消费 `{machine, agv, job, keyMetrics}` 结构
- `MetricsPanel.vue` 从 store 读取渲染卡片和图表
- 整条链路：**sim_server → DockerProxy 透传 → backend SSE → 前端**，无需修改中间层

---

## MetricsHub 产出的完整指标清单

每步 `infos['metrics']` 包含：

| 来源 | key | 类型 | 说明 | 前端映射 |
|---|---|---|---|---|
| fjsp | `machine_utilization` | float | 机器平均利用率 | efficiency 卡片 + machine chart |
| fjsp | `machine_non_processing_time_mean` | float | 平均非加工时间 | raw_metrics |
| fjsp | `machine_load_variance` | float | 负载方差 | raw_metrics |
| fjsp | `operation_queue_waiting_time_mean` | float | 排队等待时间均值 | raw_metrics |
| mapf | `swap_conflict_count` | int | AGV 交换冲突数 | raw_metrics |
| mapf | `tasked_stationary_count` | int | 有任务但停滞的 AGV 数 | raw_metrics |
| mapf | `agv_loaded_utilization` | float | AGV 载货率 | raw_metrics |
| mapf | `agv_busy_utilization` | float | AGV 非空闲率 | utilization 卡片 + agv chart |
| mapf | `agv_travel_time_total` | int | 总行驶时间 | throughput 卡片 |
| mapf | `agv_waiting_time_total` | int | 总空闲时间 | raw_metrics |
| coupling | `transport_delay_ratio` | float | 运输延迟比 | avgLatency 卡片 + job chart |
| coupling | `transport_blocking_delay_mean` | float | 运输绝对延迟均值 | raw_metrics |
| coupling | `machine_waiting_for_inbound_transfer_ratio` | float | 机器饥饿率 | raw_metrics |
| coupling (episode结束) | `full_makespan` | int | 总 makespan | episode_summary |
| coupling (episode结束) | `success_rate` | float | job 完成率 | episode_summary |

Episode 结束时额外包含：
- `agv_transit_heatmap`: list[list[int]] — 每个 cell 被经过次数
- `agv_occupancy_heatmap`: list[list[int]] — 每个 cell 被占据步数

---

## 后续可优化

- [ ] `GridFactoryProxy`（grouppro 那边）同步同样的改动
- [ ] 前端添加热力图可视化组件消费 heatmap 数据
- [ ] keyMetrics 卡片内容可根据业务需要调整映射
- [ ] chart 数据量大时改为增量推送（当前每步发全量 history）
