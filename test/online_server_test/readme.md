# SkyTest Online — sim_server HTTP API 测试

```
测试日期：2026-06-05
```

## 核心机制

通过 `ENGINE_CMD` 环境变量覆盖 engine 容器的启动命令，在容器内运行测试脚本。
测试脚本自动在后台启动 sim_server.py，然后对其 HTTP API 进行测试。

## 用法

### 容器内测试（推荐）

```bash
cd ~/project/finalpro/SkyEngine/

# 1. 仅内置求解器（无需 mapf/fjsp 服务，一条命令）:
ENGINE_CMD="uv run python -u test/online_server_test/skytest_server.py --no-http" \
docker compose -f docker-compose-online.yaml up --abort-on-container-exit --exit-code-from engine engine

# 2. 完整测试（带 HTTP 求解器，启动 mapf + fjsp）:
FJSP_IMAGE=skyengine-fjsp-pso:latest MAPF_IMAGE=skyengine-mapf-astar:latest \
ENGINE_CMD="uv run python -u test/online_server_test/skytest_server.py" \
docker compose -f docker-compose-online.yaml up --abort-on-container-exit --exit-code-from engine
```

### 宿主机测试

```bash
# 先启动 engine
docker compose -f docker-compose-online.yaml up -d engine

# 运行测试（--no-start 不自动启动 sim_server）
ENGINE_URL=http://localhost:8080 \
python test/online_server_test/skytest_server.py --no-start --no-http

# 测试完清理
docker compose -f docker-compose-online.yaml down --remove-orphans
```

## 参数

| 参数 | 说明 |
|------|------|
| `--no-http` | 跳过 HTTP 求解器，使用内置求解器 |
| `--no-start` | 不自动启动 sim_server（宿主机模式） |
| `--frames N` | SSE 消费帧数上限（默认 10） |

## 测试流程

```
Phase 1: 健康检查              GET  /health
Phase 2: 创建仿真环境           POST /sim/create  (完整 JSON config + 算法参数)
Phase 3: 启动仿真 + SSE 消费    POST /sim/play → GET /stream/state
Phase 4: 暂停 / 恢复           POST /sim/pause → POST /sim/play
Phase 5: 停止仿真              POST /sim/stop
```

## 输出示例

```
================================================================
  SkyTest Online — sim_server HTTP API 测试
================================================================
  ENGINE_URL:  http://localhost:8080
  HTTP求解器:  跳过
  SSE帧上限:   10

>>> Phase 1: 健康检查
  [OK] health check  (0.0s)  http://localhost:8080/health

>>> Phase 2: 创建仿真环境 (JSON config + 算法参数)
  [OK] sim/create (内置求解器)  (0.5s)  config_size=1204B

>>> Phase 3: 启动仿真 + SSE 消费 (最多 10 帧)
  [OK] sim/play  (0.0s)
    帧 0: ts=T+1s, agvs=[[5, 2]], transfers=1
    帧 1: ts=T+2s, agvs=[[6, 2]], transfers=1
    ...
  [OK] SSE /stream/state  (5.2s)  received 10 frames

>>> Phase 4: 暂停 / 恢复
  [OK] sim/pause  (0.1s)
  [OK] sim/play (resume)  (0.1s)

>>> Phase 5: 停止仿真
  [OK] sim/stop  (0.0s)

================================================================
  SkyTest Online — sim_server HTTP API 测试  结果汇总
================================================================
  [OK] health check  (0.0s)
  [OK] sim/create (内置求解器)  (0.5s)
  [OK] sim/play  (0.0s)
  [OK] SSE /stream/state  (5.2s)
  [OK] sim/pause  (0.1s)
  [OK] sim/play (resume)  (0.1s)
  [OK] sim/stop  (0.0s)
----------------------------------------------------------------
  Total=7  PASS=7  FAIL=0  SKIP=0
================================================================
```
