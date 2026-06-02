# SkyEngine 系统三级测试说明

```
测试日期：2026-06-02
```

## 核心机制

docker-compose.yaml 的 engine 服务支持 `ENGINE_CMD` 环境变量覆盖运行命令，默认为 `run.py`：

```yaml
command: [ "sh", "-c", "${ENGINE_CMD:-uv run python -u run.py}" ]
```

所有测试均通过 `docker compose up --abort-on-container-exit --exit-code-from engine` 一条命令启动。

## 执行顺序

```
Step 1: skytest03 — 宿主机构建镜像
Step 2: skytest01 — 容器内引擎单机测试
Step 3: skytest02 — 容器内系统组合测试
```

---

## skytest03 — Docker 镜像构建测试

运行环境: **宿主机** (仅调用 docker compose build)

```bash
cd ~/project/finalpro/SkyEngine/

# 构建全部
python test/system_stable_test/skytest03_system_build.py

# 跳过 GPU 镜像
python test/system_stable_test/skytest03_system_build.py --skip-gpu

# 只验证不构建
python test/system_stable_test/skytest03_system_build.py --verify
```

---

## skytest01 — 引擎单机测试

运行环境: **容器内** (docker compose up)

```bash
# 仅内置求解器:
ENGINE_CMD="uv run python -u test/system_stable_test/skytest01_engine_single.py --no-http" \
docker compose up --abort-on-container-exit --exit-code-from engine

# 完整测试 (内置 + HTTP):
FJSP_IMAGE=skyengine-fjsp-pso:latest MAPF_IMAGE=skyengine-mapf-astar:latest \
ENGINE_CMD="uv run python -u test/system_stable_test/skytest01_engine_single.py" \
docker compose up --abort-on-container-exit --exit-code-from engine
```

---

## skytest02 — 系统组合测试

运行环境: **宿主机** (循环调 docker compose up，仅依赖标准库)

```bash
# 快速 (~6 runs)
python test/system_stable_test/skytest02_system_multi.py --quick

# 标准 (~17 runs)
python test/system_stable_test/skytest02_system_multi.py

# 全量笛卡尔积 (4×2×11 = 88 runs)
python test/system_stable_test/skytest02_system_multi.py --full

# 跳过 GPU (不含 drl/gpt)
python test/system_stable_test/skytest02_system_multi.py --full --skip-gpu
```

---

## 完整流程示例

```bash
cd ~/project/finalpro/SkyEngine/

# 1. 构建镜像
python test/system_stable_test/skytest03_system_build.py --skip-gpu

# 2. 内置求解器测试 (容器内)
ENGINE_CMD="uv run python -u test/system_stable_test/skytest01_engine_single.py --no-http" \
docker compose up --abort-on-container-exit --exit-code-from engine

# 3. 完整引擎测试 (容器内, PSO + A*)
FJSP_IMAGE=skyengine-fjsp-pso:latest MAPF_IMAGE=skyengine-mapf-astar:latest \
ENGINE_CMD="uv run python -u test/system_stable_test/skytest01_engine_single.py" \
docker compose up --abort-on-container-exit --exit-code-from engine

# 4. 系统组合测试 (宿主机, 笛卡尔积)
python test/system_stable_test/skytest02_system_multi.py --full --skip-gpu
```
