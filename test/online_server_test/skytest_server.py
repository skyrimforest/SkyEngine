#!/usr/bin/env python3
"""
SkyEngine 在线仿真服务测试 — sim_server HTTP API
==================================================

运行方式 (两种):

  方式一: 容器内 (推荐，通过 ENGINE_CMD 覆盖命令)
    ENGINE_CMD="uv run python -u test/online_server_test/skytest_server.py" \
    docker compose -f docker-compose-online.yaml up --abort-on-container-exit --exit-code-from engine

    完整测试 (带 HTTP 求解器):
    FJSP_IMAGE=skyengine-fjsp-pso:latest MAPF_IMAGE=skyengine-mapf-astar:latest \
    ENGINE_CMD="uv run python -u test/online_server_test/skytest_server.py" \
    docker compose -f docker-compose-online.yaml up --abort-on-container-exit --exit-code-from engine

  方式二: 宿主机 (需先手动启动 engine)
    docker compose -f docker-compose-online.yaml up -d engine
    ENGINE_URL=http://localhost:8080 python test/online_server_test/skytest_server.py

测试流程:
  Phase 1: 健康检查
  Phase 2: 创建仿真环境 (新格式: 完整 JSON config + 算法参数)
  Phase 3: 启动仿真 + 消费 SSE state 流
  Phase 4: 暂停 / 恢复
  Phase 5: 停止仿真
"""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback

import requests

# ---------------------------------------------------------------------------
# 路径设置
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in [_PROJECT_ROOT, "/app"]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
ENGINE_URL = os.getenv("ENGINE_URL", "http://localhost:8080")
HEALTH_TIMEOUT = 60

# 测试用工厂配置 (和 config/grid_factory.json 同结构)
TEST_FACTORY_CONFIG = {
    "id": "test_factory",
    "name": "测试产线",
    "version": "1.0.0",
    "topology": {
        "gridWidth": 20,
        "gridHeight": 20,
        "zones": [],
        "machines": {
            "MACHINE_1_1": {
                "id": "TABLE_1_MACHINE_1",
                "name": "PLC 1-2",
                "location": [10, 6],
                "size": [1, 1],
                "status": "IDLE",
            },
            "MACHINE_1_2": {
                "id": "TABLE_1_MACHINE_2",
                "name": "PLC 1-1",
                "location": [10, 9],
                "size": [1, 1],
                "status": "IDLE",
            },
            "MACHINE_2_1": {
                "id": "TABLE_2_MACHINE_1",
                "name": "PLC 2-2",
                "location": [16, 6],
                "size": [1, 1],
                "status": "IDLE",
            },
            "MACHINE_2_2": {
                "id": "TABLE_2_MACHINE_2",
                "name": "PLC 2-1",
                "location": [16, 9],
                "size": [1, 1],
                "status": "IDLE",
            },
        },
        "waypoints": {},
    },
    "agvs": [
        {
            "id": 0,
            "name": "AGV-01",
            "initialLocation": [5, 2],
            "velocity": 1.0,
            "capacity": 100,
            "status": "IDLE",
        }
    ],
    "jobs": {
        "job_list": [
            {
                "job_id": 0,
                "name": "电池模组-A01",
                "operations": [
                    {"machine_id": 0, "duration": 5, "name": "涂胶"},
                    {"machine_id": 1, "duration": 3, "name": "贴片"},
                    {"machine_id": 2, "duration": 4, "name": "焊接"},
                ],
                "arrival_time": 0,
                "due_time": 50,
                "priority": 1,
            }
        ]
    },
}


# ---------------------------------------------------------------------------
# 结果收集 (和 skytest01 风格一致)
# ---------------------------------------------------------------------------
class Reporter:
    def __init__(self):
        self.results = []

    def pass_(self, name, detail="", elapsed=0.0):
        self.results.append((name, "PASS", detail, elapsed))
        print(f"  [OK] {name}  ({elapsed:.1f}s)  {detail}")

    def fail(self, name, detail="", elapsed=0.0):
        self.results.append((name, "FAIL", detail, elapsed))
        print(f"  [XX] {name}  ({elapsed:.1f}s)")
        if detail:
            for line in detail.splitlines()[:8]:
                print(f"         {line}")

    def skip(self, name, detail=""):
        self.results.append((name, "SKIP", detail, 0))
        print(f"  [--] {name}  {detail}")

    def summary(self) -> bool:
        counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
        for _, status, _, _ in self.results:
            counts[status] += 1

        print("\n" + "=" * 64)
        print("  SkyTest Online — sim_server HTTP API 测试  结果汇总")
        print("=" * 64)
        for name, status, detail, elapsed in self.results:
            tag = {"PASS": "OK", "FAIL": "XX", "SKIP": "--"}[status]
            line = f"  [{tag}] {name}"
            if elapsed > 0:
                line += f"  ({elapsed:.1f}s)"
            print(line)

        print("-" * 64)
        total = sum(counts.values())
        print(f"  Total={total}  PASS={counts['PASS']}  FAIL={counts['FAIL']}  SKIP={counts['SKIP']}")
        print("=" * 64)
        return counts["FAIL"] == 0


# ---------------------------------------------------------------------------
# HTTP 辅助
# ---------------------------------------------------------------------------
def api(method: str, path: str, **kwargs):
    url = f"{ENGINE_URL}{path}"
    resp = getattr(requests, method)(url, timeout=10.0, **kwargs)
    return resp


def check_algorithm_services(r: Reporter) -> bool:
    """检查 mapf/fjsp 算法服务是否可用"""
    mapf_url = os.getenv("MAPF_SERVICE_URL", "http://mapf:8001")
    fjsp_url = os.getenv("FJSP_SERVICE_URL", "http://fjsp:8002")

    mapf_ok = False
    fjsp_ok = False

    for url, name in [(mapf_url, "MAPF"), (fjsp_url, "FJSP")]:
        health_url = url.rstrip("/") + "/health"
        try:
            resp = requests.get(health_url, timeout=3)
            if resp.status_code == 200:
                r.pass_(f"算法服务就绪: {name}", url)
                if name == "MAPF":
                    mapf_ok = True
                else:
                    fjsp_ok = True
                continue
        except requests.ConnectionError:
            r.skip(f"算法服务就绪: {name}", f"{url} 不可达")
            continue
        except Exception:
            pass

        # 可达但 health 非 200，等待
        deadline = time.time() + HEALTH_TIMEOUT
        ok = False
        while time.time() < deadline:
            try:
                resp = requests.get(health_url, timeout=2)
                if resp.status_code == 200:
                    r.pass_(f"算法服务就绪: {name}", url)
                    ok = True
                    if name == "MAPF":
                        mapf_ok = True
                    else:
                        fjsp_ok = True
                    break
            except Exception:
                pass
            time.sleep(1)
        if not ok:
            r.skip(f"算法服务就绪: {name}", f"{url} 在 {HEALTH_TIMEOUT}s 内未就绪")

    return mapf_ok and fjsp_ok


# ---------------------------------------------------------------------------
# sim_server 后台启动 (容器内用)
# ---------------------------------------------------------------------------
_server_proc = None


def start_sim_server():
    """在后台启动 sim_server.py (仅在容器内、ENGINE_CMD 模式下需要)"""
    global _server_proc
    # 如果 ENGINE_URL 可达则不需要启动
    try:
        resp = requests.get(f"{ENGINE_URL}/health", timeout=1)
        if resp.status_code == 200:
            print("[skytest] sim_server 已在运行")
            return
    except Exception:
        pass

    print("[skytest] 启动 sim_server.py ...")
    _server_proc = subprocess.Popen(
        [sys.executable, "-u", "sim_server.py"],
        stdout=None,  # 输出直接打印到终端，方便看报错
        stderr=None,
    )
    # 等待就绪
    for i in range(HEALTH_TIMEOUT):
        try:
            resp = requests.get(f"{ENGINE_URL}/health", timeout=2)
            if resp.status_code == 200:
                print(f"[skytest] sim_server 就绪 (耗时 {i}s)")
                return
        except Exception:
            pass
        time.sleep(1)
    print("[skytest] sim_server 启动超时!")
    sys.exit(1)


def stop_sim_server():
    global _server_proc
    if _server_proc:
        _server_proc.terminate()
        _server_proc.wait(timeout=5)
        print("[skytest] sim_server 已停止")


# ---------------------------------------------------------------------------
# Phase 1: 健康检查
# ---------------------------------------------------------------------------
def test_health(r: Reporter):
    print("\n>>> Phase 1: 健康检查")
    t0 = time.time()
    try:
        resp = api("get", "/health")
        if resp.status_code == 200 and resp.json().get("status") == "ok":
            r.pass_("health check", f"{ENGINE_URL}/health", time.time() - t0)
        else:
            r.fail("health check", f"status_code={resp.status_code}, body={resp.text}", time.time() - t0)
    except Exception as e:
        r.fail("health check", traceback.format_exc(), time.time() - t0)


# ---------------------------------------------------------------------------
# Phase 2: 创建仿真环境
# ---------------------------------------------------------------------------
def test_create(r: Reporter, use_http: bool):
    print("\n>>> Phase 2: 创建仿真环境 (JSON config + 算法参数)")
    t0 = time.time()

    sim_config = {
        "config": TEST_FACTORY_CONFIG,
        "fjsp_algorithm": "pso",
        "mapf_algorithm": "astar",
        "solver_assign": "nearest",
    }

    label = "sim/create (HTTP求解器)" if use_http else "sim/create (内置求解器)"

    try:
        resp = api("post", "/sim/create", json=sim_config)
        if resp.status_code == 200 and resp.json().get("status") == "ok":
            detail = f"config_size={len(json.dumps(sim_config))}B, response={resp.json()}"
            r.pass_(label, detail, time.time() - t0)
        else:
            r.fail(label, f"status_code={resp.status_code}, body={resp.text}", time.time() - t0)
    except Exception as e:
        r.fail(label, traceback.format_exc(), time.time() - t0)


# ---------------------------------------------------------------------------
# Phase 3: 启动仿真 + 消费 SSE
# ---------------------------------------------------------------------------
def test_play_and_sse(r: Reporter, max_frames: int = 10):
    print(f"\n>>> Phase 3: 启动仿真 + SSE 消费 (最多 {max_frames} 帧)")

    # play
    t0 = time.time()
    try:
        resp = api("post", "/sim/play")
        if resp.status_code == 200:
            r.pass_("sim/play", f"response={resp.json()}", time.time() - t0)
        else:
            r.fail("sim/play", f"status_code={resp.status_code}", time.time() - t0)
            return
    except Exception as e:
        r.fail("sim/play", traceback.format_exc(), time.time() - t0)
        return

    # SSE
    t0 = time.time()
    frame_count = 0
    try:
        resp = requests.get(f"{ENGINE_URL}/stream/state", stream=True, timeout=60)
        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            data = json.loads(line[6:])
            status = data.get("status")
            frame = data.get("frame")

            if frame:
                ts = frame.get("timestamp", "?")
                agvs = frame.get("grid_state", {}).get("positions_xy", [])
                transfers = len(frame.get("active_transfers", []))
                print(f"    帧 {frame_count}: ts={ts}, agvs={agvs}, transfers={transfers}")
            else:
                print(f"    帧 {frame_count}: status={status}")

            frame_count += 1
            if status == "stopped" or frame_count >= max_frames:
                break

        r.pass_("SSE /stream/state", f"received {frame_count} frames", time.time() - t0)
    except Exception as e:
        r.fail("SSE /stream/state", traceback.format_exc(), time.time() - t0)


# ---------------------------------------------------------------------------
# Phase 4: 暂停 / 恢复
# ---------------------------------------------------------------------------
def test_pause_resume(r: Reporter):
    print("\n>>> Phase 4: 暂停 / 恢复")

    # 重新创建
    sim_config = {
        "config": TEST_FACTORY_CONFIG,
        "fjsp_algorithm": "pso",
        "mapf_algorithm": "astar",
        "solver_assign": "nearest",
    }
    api("post", "/sim/create", json=sim_config)
    api("post", "/sim/play")
    time.sleep(1)

    # 暂停
    t0 = time.time()
    try:
        resp = api("post", "/sim/pause")
        if resp.status_code == 200:
            state = api("get", "/sim/state").json()
            r.pass_("sim/pause", f"state={state}", time.time() - t0)
        else:
            r.fail("sim/pause", f"status_code={resp.status_code}", time.time() - t0)
    except Exception as e:
        r.fail("sim/pause", traceback.format_exc(), time.time() - t0)

    time.sleep(0.5)

    # 恢复
    t0 = time.time()
    try:
        resp = api("post", "/sim/play")
        if resp.status_code == 200:
            state = api("get", "/sim/state").json()
            r.pass_("sim/play (resume)", f"state={state}", time.time() - t0)
        else:
            r.fail("sim/play (resume)", f"status_code={resp.status_code}", time.time() - t0)
    except Exception as e:
        r.fail("sim/play (resume)", traceback.format_exc(), time.time() - t0)


# ---------------------------------------------------------------------------
# Phase 5: 停止仿真
# ---------------------------------------------------------------------------
def test_stop(r: Reporter):
    print("\n>>> Phase 5: 停止仿真")
    t0 = time.time()
    try:
        resp = api("post", "/sim/stop")
        if resp.status_code == 200:
            r.pass_("sim/stop", f"response={resp.json()}", time.time() - t0)
        else:
            r.fail("sim/stop", f"status_code={resp.status_code}", time.time() - t0)
    except Exception as e:
        r.fail("sim/stop", traceback.format_exc(), time.time() - t0)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SkyEngine 在线仿真服务测试")
    parser.add_argument("--no-http", action="store_true", help="跳过 HTTP 求解器，使用内置求解器")
    parser.add_argument("--frames", type=int, default=10, help="SSE 消费帧数上限")
    parser.add_argument("--no-start", action="store_true", help="不自动启动 sim_server (宿主机模式)")
    args = parser.parse_args()

    print("=" * 64)
    print("  SkyTest Online — sim_server HTTP API 测试")
    print("=" * 64)
    print(f"  ENGINE_URL:  {ENGINE_URL}")
    print(f"  HTTP求解器:  {'跳过' if args.no_http else '启用'}")
    print(f"  SSE帧上限:   {args.frames}")

    # 容器内模式: 自动启动 sim_server
    if not args.no_start:
        start_sim_server()

    r = Reporter()

    test_health(r)
    test_create(r, use_http=not args.no_http)
    test_play_and_sse(r, max_frames=args.frames)
    test_pause_resume(r)
    test_stop(r)

    # 清理
    stop_sim_server()

    ok = r.summary()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
