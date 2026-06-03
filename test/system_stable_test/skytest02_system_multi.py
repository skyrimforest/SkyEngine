#!/usr/bin/env python3
"""
SkyEngine 稳定性测试 02 — 系统组合测试 (笛卡尔积)

运行环境: 宿主机 (本脚本通过 docker compose up 编排全链路，仅依赖 Python 标准库)

遍历 FJSP × MAPF × Assigner 组合，每组通过 docker compose up 跑一轮完整推理。

前置条件:
  - Docker 镜像已构建 (先跑 skytest03_system_build.py)
  - Docker daemon 运行中

用法:
    cd ~/project/finalpro/SkyEngine/
    python test/system_stable_test/skytest02_system_multi.py              # 标准模式 (~17 runs)
    python test/system_stable_test/skytest02_system_multi.py --quick      # 快速模式 (~6 runs)
    python test/system_stable_test/skytest02_system_multi.py --full       # 全量笛卡尔积 (~88 runs)
    python test/system_stable_test/skytest02_system_multi.py --dry-run    # 只打印计划
    python test/system_stable_test/skytest02_system_multi.py --skip-gpu   # 跳过 gpt/drl
"""

import argparse
import csv
import itertools
import os
import re
import subprocess
import sys
import time

# ---------------------------------------------------------------------------
# 实验矩阵
# ---------------------------------------------------------------------------
IMAGE_TAG = "test"

FJSP_IMAGES = [
    f"skyengine-fjsp-pso:{IMAGE_TAG}",
    f"skyengine-fjsp-best:{IMAGE_TAG}",
    f"skyengine-fjsp-de:{IMAGE_TAG}",
    f"skyengine-fjsp-drl:{IMAGE_TAG}",
]

MAPF_IMAGES = [
    f"skyengine-mapf-astar:{IMAGE_TAG}",
    f"skyengine-mapf-gpt:{IMAGE_TAG}",
]

ASSIGNERS = [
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
]

BASE_ENV = {
    "FJSP_INSTANCE": "J10P5M6.json",
    "MAPF_INSTANCE": "medium-mazes-seed-0000@10-medium-mazes-part1.yaml",
    "NUM_MACHINES": "5",
    "NUM_AGV": "8",
    "NUM_SIZE": "16",
    "NUM_DENSE": "0.1",
    "NUM_RADIUS": "5",
    "NUM_STEPS": "200",
    "OBS_TYPE": "default",
    "HTTP_TIMEOUT": "30",
    "MAPF_SERVICE_URL": "http://mapf:8001",
    "FJSP_SERVICE_URL": "http://fjsp:8002",
    "SEED": "42",
    "SOLVER_JOB": "http",
    "SOLVER_ROUTE": "http",
}

COMPOSE_FILE = "docker-compose.yaml"


# ---------------------------------------------------------------------------
# 结果收集
# ---------------------------------------------------------------------------
class Reporter:
    def __init__(self):
        self.results = []
        self._csv_rows = []

    def record(self, run_id, status, detail="", elapsed=0.0):
        self.results.append((run_id, status, detail, elapsed))
        tag = {"PASS": "OK", "FAIL": "XX", "SKIP": "--", "TIMEOUT": "TM"}.get(status, "??")
        print(f"  [{tag}] {run_id}  ({elapsed:.1f}s)  {detail}")
        self._csv_rows.append({"run_id": run_id, "status": status, "detail": detail, "elapsed": elapsed})

    def summary(self) -> bool:
        counts = {}
        for _, status, _, _ in self.results:
            counts[status] = counts.get(status, 0) + 1

        print("\n" + "=" * 72)
        print("  SkyTest 02 — 系统组合测试  结果汇总")
        print("=" * 72)
        for run_id, status, detail, elapsed in self.results:
            tag = {"PASS": "OK", "FAIL": "XX", "SKIP": "--", "TIMEOUT": "TM"}.get(status, "??")
            print(f"  [{tag}] {run_id}  ({elapsed:.1f}s)")

        print("-" * 72)
        total = sum(counts.values())
        parts = [f"{k}={v}" for k, v in sorted(counts.items())]
        print(f"  Total={total}  " + "  ".join(parts))
        print("=" * 72)
        return counts.get("FAIL", 0) == 0 and counts.get("TIMEOUT", 0) == 0

    def save_csv(self, path: str):
        if not self._csv_rows:
            return
        keys = list(self._csv_rows[0].keys())
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(self._csv_rows)
        print(f"\n  Results saved to {path}")


# ---------------------------------------------------------------------------
# 日志解析
# ---------------------------------------------------------------------------
def _short(image: str) -> str:
    return image.replace("skyengine-", "").replace(":latest", "")


def parse_run_log(log: str) -> dict:
    info = {}
    for key in ["full_makespan", "job_completion_rate", "machine_utilization",
                 "terminated_reason", "completed_makespan", "success_rate"]:
        m = re.search(rf"{re.escape(key)}:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", log)
        if m:
            info[key] = float(m.group(1))

    if "terminated_reason" not in info:
        if re.search(r"Episode ended", log):
            info["terminated_reason"] = "done"
        elif re.search(r"\bmax_steps\b", log):
            info["terminated_reason"] = "max_steps"
        else:
            info["terminated_reason"] = "unknown"

    return info


# ---------------------------------------------------------------------------
# 单次运行
# ---------------------------------------------------------------------------
def run_once(fjsp_image: str, mapf_image: str, assigner: str,
             reporter: Reporter, dry_run: bool = False, timeout: int = 300) -> dict:
    run_id = f"fjsp-{_short(fjsp_image)}_mapf-{_short(mapf_image)}_assign-{assigner}"

    if dry_run:
        reporter.record(run_id, "SKIP", "(dry-run)")
        return {"status": "dry_run"}

    env = {**BASE_ENV}
    env["SOLVER_ASSIGN"] = assigner

    compose_env = {**os.environ, **env}
    compose_env["FJSP_IMAGE"] = fjsp_image
    compose_env["MAPF_IMAGE"] = mapf_image

    cmd = [
        "docker", "compose", "-f", COMPOSE_FILE,
        "up", "--abort-on-container-exit", "--exit-code-from", "engine", "--no-color",
    ]

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd, env=compose_env, capture_output=True, text=True, timeout=timeout,
        )
        log = result.stdout + result.stderr
        elapsed = round(time.time() - t0, 1)
        info = parse_run_log(log)

        if result.returncode != 0 and not info.get("full_makespan"):
            # 打印关键日志用于排查
            print(f"\n  --- LOG [{run_id}] stdout (last 40 lines) ---")
            for line in result.stdout.strip().splitlines()[-40:]:
                print(f"  | {line}")
            if result.stderr.strip():
                print(f"  --- LOG [{run_id}] stderr (last 20 lines) ---")
                for line in result.stderr.strip().splitlines()[-20:]:
                    print(f"  | {line}")
            print(f"  --- END LOG ---")
            reporter.record(run_id, "FAIL",
                            f"exit={result.returncode}, reason={info.get('terminated_reason', '?')}", elapsed)
        else:
            reporter.record(run_id, "PASS",
                            f"reason={info.get('terminated_reason', '?')}, makespan={info.get('full_makespan', 'N/A')}", elapsed)
        return info

    except subprocess.TimeoutExpired:
        elapsed = round(time.time() - t0, 1)
        reporter.record(run_id, "TIMEOUT", f"hard timeout {timeout}s", elapsed)
        return {"status": "timeout"}
    except Exception as e:
        elapsed = round(time.time() - t0, 1)
        reporter.record(run_id, "FAIL", str(e), elapsed)
        return {"status": "error"}
    finally:
        subprocess.run(
            ["docker", "compose", "-f", COMPOSE_FILE, "down", "--remove-orphans"],
            env=compose_env, capture_output=True,
        )


# ---------------------------------------------------------------------------
# 构建测试计划
# ---------------------------------------------------------------------------
def build_plan(mode: str, fjsp_list: list, mapf_list: list, assigner_list: list) -> list[dict]:
    """
    quick:    每个 FJSP × astar + pso × 每个 MAPF = ~6 runs
    standard: quick + 每个 Assigner × pso × astar + 全部 FJSP × MAPF (固定 random) = ~17 runs
    full:     全部 FJSP × MAPF × Assigner 笛卡尔积
    """
    runs = []
    seen = set()

    def _add(fjsp, mapf, assigner):
        key = (fjsp, mapf, assigner)
        if key not in seen:
            seen.add(key)
            runs.append({"fjsp": fjsp, "mapf": mapf, "assigner": assigner})

    # 每个 FJSP × astar + random
    for fjsp in fjsp_list:
        _add(fjsp, mapf_list[0], assigner_list[0])

    # pso × 每个 MAPF + random
    for mapf in mapf_list:
        _add(fjsp_list[0], mapf, assigner_list[0])

    if mode in ("standard", "full"):
        # 每个 Assigner × pso × astar (assigner 覆盖)
        for a in assigner_list:
            _add(fjsp_list[0], mapf_list[0], a)

        # 全部 FJSP × MAPF 笛卡尔积 (固定 random assigner)
        for fjsp, mapf in itertools.product(fjsp_list, mapf_list):
            _add(fjsp, mapf, assigner_list[0])

    if mode == "full":
        for fjsp, mapf, assigner in itertools.product(fjsp_list, mapf_list, assigner_list):
            _add(fjsp, mapf, assigner)

    return runs


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SkyEngine 稳定性测试 02 — 系统组合测试")
    parser.add_argument("--quick", action="store_true", help="快速: 每个 solver 1 次 (~6 runs)")
    parser.add_argument("--full", action="store_true", help="全量: FJSP x MAPF x Assigner 笛卡尔积 (~88 runs)")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划")
    parser.add_argument("--skip-gpu", action="store_true", help="跳过 GPU 镜像 (drl, gpt)")
    parser.add_argument("--timeout", type=int, default=300, help="单次超时 (秒)")
    parser.add_argument("--out", default="test_system_multi_results.csv", help="CSV 输出路径")
    parser.add_argument("--only-fjsp", nargs="+", help="只测试指定 FJSP (短名, 如 pso best de drl)")
    parser.add_argument("--only-mapf", nargs="+", help="只测试指定 MAPF (短名, 如 astar gpt)")
    parser.add_argument("--only-assign", nargs="+", help="只测试指定 Assigner (如 random fifo)")
    args = parser.parse_args()

    timeout_per_run = args.timeout

    # 镜像过滤
    fjsp_list = [f for f in FJSP_IMAGES if not (args.skip_gpu and "drl" in f)]
    mapf_list = [m for m in MAPF_IMAGES if not (args.skip_gpu and "gpt" in m)]
    assigner_list = ASSIGNERS[:]

    # 细粒度过滤
    if args.only_fjsp:
        fjsp_list = [f for f in fjsp_list if _short(f) in args.only_fjsp]
    if args.only_mapf:
        mapf_list = [m for m in mapf_list if _short(m) in args.only_mapf]
    if args.only_assign:
        assigner_list = [a for a in assigner_list if a in args.only_assign]

    mode = "quick" if args.quick else ("full" if args.full else "standard")
    plan = build_plan(mode, fjsp_list, mapf_list, assigner_list)

    print("=" * 72)
    print("  SkyTest 02 — 系统组合测试")
    print("=" * 72)
    print(f"  Mode:    {mode}")
    print(f"  Runs:    {len(plan)}")
    print(f"  Timeout: {timeout_per_run}s / run")
    print(f"  FJSP:    {[_short(f) for f in fjsp_list]}")
    print(f"  MAPF:    {[_short(m) for m in mapf_list]}")
    print(f"  Assign:  {assigner_list}")
    print()

    if args.dry_run:
        print("--- Plan (dry-run) ---")
        for i, cfg in enumerate(plan, 1):
            print(f"  {i:>3d}. fjsp={_short(cfg['fjsp']):<5s}  mapf={_short(cfg['mapf']):<5s}  assign={cfg['assigner']}")
        return

    r = Reporter()
    try:
        for i, cfg in enumerate(plan, 1):
            print(f"\n[{i}/{len(plan)}]", end="")
            run_once(cfg["fjsp"], cfg["mapf"], cfg["assigner"], r, args.dry_run, timeout=timeout_per_run)
    except KeyboardInterrupt:
        print("\n\n  Ctrl+C 收到，正在清理 docker 容器...")
        subprocess.run(
            ["docker", "compose", "-f", COMPOSE_FILE, "down", "--remove-orphans"],
            env={**os.environ, **BASE_ENV},
            capture_output=True,
        )
        # 额外清理可能残留的容器
        subprocess.run(
            ["docker", "ps", "-q", "--filter", f"label=com.docker.compose.project"],
            capture_output=True, text=True,
        )
        print("  清理完毕，退出。")
        sys.exit(130)

    ok = r.summary()
    r.save_csv(args.out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
