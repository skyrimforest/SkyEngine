#!/usr/bin/env python3
"""
SkyEngine Assigner 横评实验

固定 MAPF=astar，遍历 FJSP solver × Assigner 策略 × seed，
量化不同 Assigner 对耦合性能的影响。

用法:
  python run_assigner_comparison.py                   # 默认 81 runs
  python run_assigner_comparison.py --dry-run         # 只打印计划，不跑
  python run_assigner_comparison.py --assigners random nearest hungarian
  python run_assigner_comparison.py --resume          # 断点续跑
"""

import argparse
import csv
import datetime
import os
import re
import subprocess
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 实验矩阵
# ---------------------------------------------------------------------------

FJSP_CONFIGS = [
    {"solver_job": "http", "fjsp_image": "skyengine-fjsp-pso:latest"},
    {"solver_job": "http", "fjsp_image": "skyengine-fjsp-best:latest"},
    {"solver_job": "http", "fjsp_image": "skyengine-fjsp-de:latest"},
    {"solver_job": "http", "fjsp_image": "skyengine-fjsp-drl:latest"},
]

FIXED_MAPF = {
    "solver_route": "http",
    "mapf_image": "skyengine-mapf-astar:latest",
    "mapf_obs_type": "default",
}

ASSIGNER_STRATEGIES = [
    "random",
    "fifo",
    "nearest",
    "sjt",
    "load_balance",
    "urgency",
    "greedy",
    "least_congestion",
    "hungarian",
]

BASE_ENV = {
    "FJSP_INSTANCE": "J10P5M6.json",
    "MAPF_INSTANCE": "medium-mazes-seed-0000@10-medium-mazes-part1.yaml",
    "NUM_MACHINES": "5",
    "NUM_AGV": "8",
    "NUM_SIZE": "16",
    "NUM_DENSE": "0.1",
    "NUM_RADIUS": "5",
    "NUM_STEPS": "500",
    "OBS_TYPE": "default",
    "HTTP_TIMEOUT": "6",
    "MAPF_SERVICE_URL": "http://mapf:8001",
    "FJSP_SERVICE_URL": "http://fjsp:8002",
}

DEFAULT_SEEDS = [42, 123, 456]

# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
FIELDNAMES = [
    "run_id", "timestamp",
    "solver_job", "solver_route", "solver_assign",
    "fjsp_image", "mapf_image", "seed",
    "fjsp_instance", "mapf_instance",
    "num_machines", "num_agv", "num_size", "num_dense", "num_steps", "obs_type",
    "machine_utilization", "machine_non_processing_time_mean",
    "machine_load_variance", "operation_queue_waiting_time_mean",
    "swap_conflict_count", "tasked_stationary_count",
    "agv_loaded_utilization", "agv_busy_utilization",
    "agv_travel_time_total", "agv_waiting_time_total",
    "transport_delay_ratio", "transport_blocking_delay_mean",
    "machine_waiting_for_inbound_transfer_ratio",
    "completed_makespan", "full_makespan",
    "success_rate", "job_completion_rate",
    "wall_time_s", "terminated_reason", "notes",
]

METRIC_KEYS = [
    "machine_utilization", "machine_non_processing_time_mean",
    "machine_load_variance", "operation_queue_waiting_time_mean",
    "swap_conflict_count", "tasked_stationary_count",
    "agv_loaded_utilization", "agv_busy_utilization",
    "agv_travel_time_total", "agv_waiting_time_total",
    "transport_delay_ratio", "transport_blocking_delay_mean",
    "machine_waiting_for_inbound_transfer_ratio",
    "completed_makespan", "full_makespan",
    "success_rate", "job_completion_rate",
]

# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _short(image: str) -> str:
    return image.replace("skyengine-", "").replace(":latest", "")


def parse_metrics(log: str) -> dict:
    metrics = {}
    for key in METRIC_KEYS:
        m = re.search(rf"{re.escape(key)}:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", log)
        metrics[key] = float(m.group(1)) if m else ""

    m = re.search(r"terminated_reason:\s*([A-Za-z0-9_\-]+)", log)
    if m:
        metrics["terminated_reason"] = m.group(1)
    elif re.search(r"Episode ended", log):
        metrics["terminated_reason"] = "done"
    elif re.search(r"\bmax_steps\b", log):
        metrics["terminated_reason"] = "max_steps"
    else:
        metrics["terminated_reason"] = "unknown"
    return metrics


# ---------------------------------------------------------------------------
# 单次运行
# ---------------------------------------------------------------------------
def run_once(cfg: dict, run_id: str, dry_run: bool) -> dict:
    env = {**BASE_ENV}
    env["SOLVER_JOB"] = cfg["solver_job"]
    env["SOLVER_ROUTE"] = cfg["solver_route"]
    env["SOLVER_ASSIGN"] = cfg["solver_assign"]
    env["SEED"] = str(cfg["seed"])

    compose_env = {**os.environ, **env}
    compose_env["FJSP_IMAGE"] = cfg["fjsp_image"]
    compose_env["MAPF_IMAGE"] = cfg["mapf_image"]
    compose_env["MAPF_HTTP_OBS_TYPE"] = cfg.get("mapf_obs_type", "default")

    cmd = [
        "docker", "compose", "-f", "docker-compose.yaml",
        "up", "--abort-on-container-exit", "--exit-code-from", "engine", "--no-color",
    ]

    print(f"\n[{run_id}] fjsp={_short(cfg['fjsp_image'])}  "
          f"assigner={cfg['solver_assign']}  seed={cfg['seed']}")

    if dry_run:
        print("  (dry-run)")
        return {"terminated_reason": "dry_run", "wall_time_s": 0}

    t0 = time.time()
    try:
        result = subprocess.run(cmd, env=compose_env, capture_output=True, text=True, timeout=600)
        log = result.stdout + result.stderr
        wall = round(time.time() - t0, 1)
        metrics = parse_metrics(log)
        metrics["wall_time_s"] = wall
        if result.returncode != 0 and not metrics.get("completed_makespan"):
            metrics["terminated_reason"] = "error"
            metrics["notes"] = f"exit={result.returncode}"
        return metrics
    except subprocess.TimeoutExpired:
        return {"terminated_reason": "timeout", "wall_time_s": round(time.time() - t0, 1), "notes": "hard timeout 600s"}
    except Exception as e:
        return {"terminated_reason": "error", "wall_time_s": round(time.time() - t0, 1), "notes": str(e)}
    finally:
        subprocess.run(
            ["docker", "compose", "-f", "docker-compose.yaml", "down", "--remove-orphans"],
            env=compose_env, capture_output=True,
        )


def _make_run_id(idx: int, cfg: dict) -> str:
    return (f"run_{idx:04d}_"
            f"{_short(cfg['fjsp_image'])}_"
            f"assign-{cfg['solver_assign']}_"
            f"s{cfg['seed']}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="SkyEngine Assigner 横评实验")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--assigners", nargs="+", default=ASSIGNER_STRATEGIES,
                    help="assigner 策略列表")
    ap.add_argument("--fjsp", nargs="+", default=None,
                    help="限制 FJSP solver (如 pso best de)")
    ap.add_argument("--runs", type=int, default=None,
                    help="每组 seed 数量")
    ap.add_argument("--out", default="results_assigner.csv")
    ap.add_argument("--resume", action="store_true", help="跳过已完成")
    args = ap.parse_args()

    seeds = list(range(args.runs)) if args.runs else DEFAULT_SEEDS
    fjsp_cfgs = FJSP_CONFIGS
    if args.fjsp:
        fjsp_cfgs = [c for c in FJSP_CONFIGS if any(f in c["fjsp_image"] for f in args.fjsp)]

    # 构建实验列表
    experiments = []
    for fc in fjsp_cfgs:
        for a in args.assigners:
            for s in seeds:
                experiments.append({**fc, **FIXED_MAPF, "solver_assign": a, "seed": s})

    out_path = Path(args.out)
    existing = set()
    if out_path.exists() and args.resume:
        with open(out_path) as f:
            existing = {row["run_id"] for row in csv.DictReader(f)}
        print(f"Resume: {len(existing)} done, skipping.")

    write_header = not out_path.exists() or not args.resume

    total = len(experiments)
    n_cfg = len(fjsp_cfgs) * len(args.assigners)
    print(f"Plan: {total} runs ({n_cfg} FJSP×Assigner × {len(seeds)} seeds)")
    print(f"  FJSP:      {[_short(c['fjsp_image']) for c in fjsp_cfgs]}")
    print(f"  Assigners: {args.assigners}")
    print(f"  MAPF:      fixed astar")
    print(f"  Seeds:     {seeds}")

    if args.dry_run:
        print("\n--- Plan ---")
        for i, c in enumerate(experiments, 1):
            print(f"  {_make_run_id(i, c)}")
        return

    with open(out_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        if write_header:
            w.writeheader()

        for i, cfg in enumerate(experiments, 1):
            rid = _make_run_id(i, cfg)
            if rid in existing:
                print(f"  skip {rid}")
                continue

            metrics = run_once(cfg, rid, args.dry_run)
            row = {
                "run_id": rid,
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "solver_job": cfg["solver_job"],
                "solver_route": cfg["solver_route"],
                "solver_assign": cfg["solver_assign"],
                "fjsp_image": cfg["fjsp_image"],
                "mapf_image": cfg["mapf_image"],
                "seed": cfg["seed"],
                "fjsp_instance": BASE_ENV["FJSP_INSTANCE"],
                "mapf_instance": BASE_ENV["MAPF_INSTANCE"],
                "num_machines": BASE_ENV["NUM_MACHINES"],
                "num_agv": BASE_ENV["NUM_AGV"],
                "num_size": BASE_ENV["NUM_SIZE"],
                "num_dense": BASE_ENV["NUM_DENSE"],
                "num_steps": BASE_ENV["NUM_STEPS"],
                "obs_type": BASE_ENV["OBS_TYPE"],
                **metrics,
            }
            row.setdefault("notes", "")
            w.writerow(row)
            f.flush()
            print(f"  [{i}/{total} {i/total*100:.0f}%] -> {args.out}")

    print(f"\nDone. {out_path.resolve()}")


if __name__ == "__main__":
    main()
