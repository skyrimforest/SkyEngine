#!/usr/bin/env python3
"""
SkyEngine 稳定性测试 01 — 引擎单机测试

运行环境: skyengine:latest 容器内
前置条件:
  - FJSP 和 MAPF 服务已通过 docker-compose 启动 (HTTP 测试阶段)
  - 或使用 --no-http 跳过 HTTP 测试

用法:
    # 仅内置求解器 (无需 FJSP/MAPF 服务，一条命令):
    ENGINE_CMD="uv run python -u test/system_stable_test/skytest01_engine_single.py --no-http" \
    docker compose up --abort-on-container-exit --exit-code-from engine

    # 完整测试 (内置 + HTTP，一条命令搞定):
    FJSP_IMAGE=skyengine-fjsp-pso:latest MAPF_IMAGE=skyengine-mapf-astar:latest \
    ENGINE_CMD="uv run python -u test/system_stable_test/skytest01_engine_single.py" \
    docker compose up --abort-on-container-exit --exit-code-from engine

    # 自定义参数:
    ENGINE_CMD="uv run python -u test/system_stable_test/skytest01_engine_single.py --steps 200 --assigners random hungarian" \
    docker compose up --abort-on-container-exit --exit-code-from engine

测试流程:
  Phase 1: 核心模块导入检查
  Phase 2: 环境创建 & reset
  Phase 3: 内置求解器 (greedy+astar) + 全量 Assigner
  Phase 4: 辅助服务健康检查 (FJSP + MAPF)
  Phase 5: HTTP 求解器 + 全量 Assigner
  Phase 6: step 输出格式验证
"""

import argparse
import os
import sys
import time
import traceback

import requests as http_req

# ---------------------------------------------------------------------------
# 路径设置 — 确保项目根目录在 sys.path
# 容器内: /app (uv run python 不会自动把 /app 加入 sys.path)
# 宿主机: SkyEngine 项目根目录
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in [_PROJECT_ROOT, "/app"]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
ALL_ASSIGNERS = [
    "random",
    "fifo",
    "nearest",
    "sjt",
    "load_balance",
    "urgency",
    "greedy",
    "least_congestion",
    "hungarian",
    "coupling_hungarian",
    "adaptive_coupling",
    # "nn" — 需要预训练模型 + torch，跳过
]

DEFAULT_FJSP = "J10P5M6.json"
DEFAULT_MAPF = "medium-mazes-seed-0000@10-medium-mazes-part1.yaml"
DEFAULT_STEPS = 100
HEALTH_TIMEOUT = 60  # 等待辅助服务就绪的最长时间 (秒)


# ---------------------------------------------------------------------------
# 结果收集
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
        print("  SkyTest 01 — 引擎单机测试  结果汇总")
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
# 辅助服务健康检查
# ---------------------------------------------------------------------------
def check_services(r: Reporter) -> bool:
    """检查 FJSP + MAPF 服务是否可用，不可用则 SKIP（不是 FAIL）"""
    mapf_url = os.getenv("MAPF_SERVICE_URL", "http://mapf:8001")
    fjsp_url = os.getenv("FJSP_SERVICE_URL", "http://fjsp:8002")

    print(f"\n  MAPF: {mapf_url}")
    print(f"  FJSP: {fjsp_url}")

    mapf_ok = False
    fjsp_ok = False

    for url, name in [(mapf_url, "MAPF"), (fjsp_url, "FJSP")]:
        health_url = url.rstrip("/") + "/health"
        # 先快速探测一次，不可达直接 SKIP（不等 60s）
        try:
            resp = http_req.get(health_url, timeout=3)
            if resp.status_code == 200:
                r.pass_(f"服务就绪: {name}", url)
                if name == "MAPF":
                    mapf_ok = True
                else:
                    fjsp_ok = True
                continue
        except http_req.ConnectionError:
            r.skip(f"服务就绪: {name}", f"{url} 不可达 (服务未启动)")
            continue
        except Exception:
            pass

        # 可达但 /health 非 200，等待就绪
        deadline = time.time() + HEALTH_TIMEOUT
        ok = False
        while time.time() < deadline:
            try:
                resp = http_req.get(health_url, timeout=2)
                if resp.status_code == 200:
                    r.pass_(f"服务就绪: {name}", url)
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
            r.skip(f"服务就绪: {name}", f"{url} 在 {HEALTH_TIMEOUT}s 内未就绪")

    return mapf_ok and fjsp_ok


def reset_services():
    """调用 /reset 清除服务端状态"""
    for url in [os.getenv("MAPF_SERVICE_URL", "http://mapf:8001"),
                os.getenv("FJSP_SERVICE_URL", "http://fjsp:8002")]:
        try:
            http_req.post(f"{url}/reset", timeout=5)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Phase 1: 导入检查
# ---------------------------------------------------------------------------
def test_imports(r: Reporter):
    print("\n>>> Phase 1: 模块导入检查")
    modules = [
        ("run.create_env_from_instance", "run"),
        ("Coordinator", "sky_executor.grid_factory.factory.Component.Coordinator.coordinator"),
        ("GridFactoryEnv", "sky_executor.grid_factory.factory.grid_factory_env"),
        ("AssignerFactory", "sky_executor.grid_factory.factory.Component.Assigner.assigner_factory"),
        ("JobSolverFactory", "sky_executor.grid_factory.factory.Component.JobSolver.job_solver_factory"),
        ("RouteSolverFactory", "sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory"),
    ]
    for name, mod_path in modules:
        t0 = time.time()
        try:
            __import__(mod_path)
            r.pass_(name, elapsed=time.time() - t0)
        except Exception as e:
            r.fail(name, traceback.format_exc(), time.time() - t0)


# ---------------------------------------------------------------------------
# Phase 2: 环境创建 & reset
# ---------------------------------------------------------------------------
def test_env_creation(r: Reporter, fjsp, mapf):
    print("\n>>> Phase 2: 环境创建 & reset")
    t0 = time.time()
    try:
        from run import create_env_from_instance

        env = create_env_from_instance(fjsp, mapf, random_target=False)
        obs, info = env.reset()

        required_keys = {"job_observation", "agent_observation", "task_observation"}
        missing = required_keys - set(obs.keys())
        if missing:
            r.fail("环境创建 & reset", f"obs 缺少 keys: {missing}", time.time() - t0)
            return None

        r.pass_("环境创建 & reset", f"obs_keys={sorted(obs.keys())}", time.time() - t0)
        return env
    except Exception as e:
        r.fail("环境创建 & reset", traceback.format_exc(), time.time() - t0)
        return None


# ---------------------------------------------------------------------------
# Phase 3: 内置求解器 + 全量 Assigner
# ---------------------------------------------------------------------------
def test_assigner_builtin(r: Reporter, assigner_name: str, fjsp: str, mapf: str, num_steps: int):
    t0 = time.time()
    label = f"内置[{assigner_name}]"
    try:
        from run import create_env_from_instance
        from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

        env = create_env_from_instance(fjsp, mapf, random_target=False)
        obs, _ = env.reset()

        coordinator = Coordinator(
            job_solver="greedy",
            route_solver="astar",
            assigner=assigner_name,
        )

        last_step = 0
        job_done = False
        for i in range(num_steps):
            actions = coordinator.decide(obs)
            obs, rewards, terminations, truncations, infos = env.step(actions)
            last_step = i + 1
            if terminations.get("job_done", False):
                job_done = True
                break

        r.pass_(label, f"steps={last_step}, job_done={job_done}", time.time() - t0)

    except Exception as e:
        r.fail(label, traceback.format_exc(), time.time() - t0)


# ---------------------------------------------------------------------------
# Phase 5: HTTP 求解器 + 全量 Assigner
# ---------------------------------------------------------------------------
def test_assigner_http(r: Reporter, assigner_name: str, fjsp: str, mapf: str, num_steps: int):
    t0 = time.time()
    label = f"HTTP[{assigner_name}]"
    try:
        from run import create_env_from_instance
        from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

        fjsp_url = os.getenv("FJSP_SERVICE_URL", "http://fjsp:8002")
        mapf_url = os.getenv("MAPF_SERVICE_URL", "http://mapf:8001")

        # 从 MAPF_IMAGE 自动推断 obs_type: gpt → "MAPF", 其余 → "default"
        mapf_image = os.getenv("MAPF_IMAGE", "")
        obs_type = "MAPF" if "gpt" in mapf_image.lower() else "default"

        env = create_env_from_instance(fjsp, mapf, random_target=False)
        obs, _ = env.reset()

        coordinator = Coordinator(
            job_solver="http",
            route_solver="http",
            assigner=assigner_name,
            job_solver_kwargs={"service_url": fjsp_url},
            route_solver_kwargs={
                "service_url": mapf_url,
                "pogema_env": env.pogema_env,
                "obs_type": obs_type,
            },
        )

        last_step = 0
        job_done = False
        for i in range(num_steps):
            actions = coordinator.decide(obs)
            obs, rewards, terminations, truncations, infos = env.step(actions)
            last_step = i + 1
            if terminations.get("job_done", False):
                job_done = True
                break

        r.pass_(label, f"steps={last_step}, job_done={job_done}", time.time() - t0)

    except Exception as e:
        r.fail(label, traceback.format_exc(), time.time() - t0)
    finally:
        reset_services()


# ---------------------------------------------------------------------------
# Phase 6: step 输出格式验证
# ---------------------------------------------------------------------------
def test_step_output_format(r: Reporter, fjsp, mapf):
    print("\n>>> Phase 6: step 输出格式验证")
    t0 = time.time()
    try:
        from run import create_env_from_instance
        from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

        env = create_env_from_instance(fjsp, mapf, random_target=False)
        obs, info = env.reset()

        coordinator = Coordinator(
            job_solver="greedy",
            route_solver="astar",
            assigner="random",
        )

        actions = coordinator.decide(obs)
        obs, rewards, terminations, truncations, infos = env.step(actions)

        errors = []
        for key in ("job_observation", "agent_observation", "task_observation"):
            if key not in obs:
                errors.append(f"obs 缺少 '{key}'")
        if "job_done" not in terminations:
            errors.append("terminations 缺少 'job_done'")
        for key in ("job_actions", "agent_actions", "assign_actions"):
            if key not in actions:
                errors.append(f"coordinator.decide() 缺少 '{key}'")
        metrics = infos.get("metrics", {})
        if not metrics:
            errors.append("infos 缺少 'metrics' 或 metrics 为空")

        if errors:
            r.fail("step 输出格式", "\n".join(errors), time.time() - t0)
        else:
            metric_keys = sorted(metrics.keys())[:6]
            r.pass_("step 输出格式", f"metrics_keys(前6)={metric_keys}", time.time() - t0)
    except Exception as e:
        r.fail("step 输出格式", traceback.format_exc(), time.time() - t0)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SkyEngine 稳定性测试 01 — 引擎单机")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="每个 assigner 跑多少步")
    parser.add_argument("--assigners", nargs="+", default=None, help="指定要测试的 assigner")
    parser.add_argument("--fjsp", default=DEFAULT_FJSP, help="FJSP 实例文件名")
    parser.add_argument("--mapf", default=DEFAULT_MAPF, help="MAPF 实例名")
    parser.add_argument("--no-http", action="store_true", help="跳过 HTTP 求解器测试")
    args = parser.parse_args()

    assigners = args.assigners or ALL_ASSIGNERS

    print("=" * 64)
    print("  SkyTest 01 — 引擎单机测试")
    print("=" * 64)
    print(f"  FJSP:     {args.fjsp}")
    print(f"  MAPF:     {args.mapf}")
    print(f"  Steps:    {args.steps}")
    print(f"  Assigners ({len(assigners)}): {assigners}")
    print(f"  HTTP:     {'跳过' if args.no_http else '启用'}")

    r = Reporter()

    # Phase 1
    test_imports(r)

    # Phase 2
    env = test_env_creation(r, args.fjsp, args.mapf)

    # Phase 3: 内置求解器
    if env is not None:
        print(f"\n>>> Phase 3: 内置求解器 (greedy+astar) + {len(assigners)} 个 Assigner x {args.steps} steps")
        for name in assigners:
            test_assigner_builtin(r, name, args.fjsp, args.mapf, args.steps)

    # Phase 4 & 5: 辅助服务 + HTTP 求解器
    if not args.no_http:
        print("\n>>> Phase 4: 辅助服务健康检查")
        services_ok = check_services(r)

        if services_ok:
            print(f"\n>>> Phase 5: HTTP 求解器 + {len(assigners)} 个 Assigner x {args.steps} steps")
            for name in assigners:
                test_assigner_http(r, name, args.fjsp, args.mapf, args.steps)
        else:
            print("\n  [!] 辅助服务不可用，跳过 HTTP 测试")

    # Phase 6
    test_step_output_format(r, args.fjsp, args.mapf)

    # Summary
    ok = r.summary()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
