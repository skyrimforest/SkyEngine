#!/usr/bin/env python3
"""
SkyEngine 实验编排脚本
用法:
  python run_experiments.py                   # 默认矩阵
  python run_experiments.py --dry-run         # 只打印计划，不跑
  python run_experiments.py --runs 5          # 每组跑 5 次（不同seed）
  python run_experiments.py --out results.csv
"""

import argparse
import csv
import datetime
import itertools
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 实验矩阵定义
# solver 和 image 必须配对，不能随意笛卡尔积
# ---------------------------------------------------------------------------
# FJSP 求解器配置（solver_job 和 fjsp_image 配对）
FJSP_CONFIGS = [
    {"solver_job": "http", "fjsp_image": "skyengine-fjsp-pso:latest"},
    {"solver_job": "http", "fjsp_image": "skyengine-fjsp-best:latest"},
    {"solver_job": "http", "fjsp_image": "skyengine-fjsp-de:latest"},
    {"solver_job": "http", "fjsp_image": "skyengine-fjsp-drl:latest"},
]

# MAPF 求解器配置（solver_route 和 mapf_image 配对）
MAPF_CONFIGS = [
    {"solver_route": "http", "mapf_image": "skyengine-mapf-astar:latest", "mapf_obs_type": "default"},
    {"solver_route": "http", "mapf_image": "skyengine-mapf-gpt:latest", "mapf_obs_type": "MAPF"},
]

# 固定场景参数（可按需拆成多个场景 list）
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
    "SOLVER_ASSIGN": "random",
}

# 每组配置重复跑的 seed 列表（统计均值/方差用）
DEFAULT_SEEDS = [42, 123, 456]

# ---------------------------------------------------------------------------
# CSV schema
# ---------------------------------------------------------------------------
FIELDNAMES = [
    # 标识
    "run_id",
    "timestamp",
    "solver_job",
    "solver_route",
    "fjsp_image",
    "mapf_image",
    "mapf_obs_type",
    "seed",
    # 场景配置
    "fjsp_instance",
    "mapf_instance",
    "num_machines",
    "num_agv",
    "num_size",
    "num_dense",
    "num_steps",
    "obs_type",
    # FJSP 指标
    "machine_utilization",
    "machine_non_processing_time_mean",
    "machine_load_variance",
    "operation_queue_waiting_time_mean",
    # MAPF 指标
    "swap_conflict_count",
    "tasked_stationary_count",
    "agv_loaded_utilization",
    "agv_busy_utilization",
    "agv_travel_time_total",
    "agv_waiting_time_total",
    # 耦合指标
    "transport_delay_ratio",
    "transport_blocking_delay_mean",
    "machine_waiting_for_inbound_transfer_ratio",
    # Episode 汇总
    "completed_makespan",
    "full_makespan",
    "success_rate",
    "job_completion_rate",
    # 运行元数据
    "wall_time_s",
    "terminated_reason",
    "notes",
]

# 从引擎日志中抓取的数值字段（正则匹配）
METRIC_KEYS = [
    # FJSP
    "machine_utilization",
    "machine_non_processing_time_mean",
    "machine_load_variance",
    "operation_queue_waiting_time_mean",
    # MAPF
    "swap_conflict_count",
    "tasked_stationary_count",
    "agv_loaded_utilization",
    "agv_busy_utilization",
    "agv_travel_time_total",
    "agv_waiting_time_total",
    # Coupling
    "transport_delay_ratio",
    "transport_blocking_delay_mean",
    "machine_waiting_for_inbound_transfer_ratio",
    # Episode
    "completed_makespan",
    "full_makespan",
    "success_rate",
    "job_completion_rate",
]


# ---------------------------------------------------------------------------
# 日志解析
# ---------------------------------------------------------------------------
def _short_image_name(image: str) -> str:
    """skyengine-fjsp-pso:latest → fjsp-pso"""
    return (
        image.replace("skyengine-", "").replace(":latest", "").replace("/", "_").replace(":", "_")
    )


def parse_metrics(log: str) -> dict:
    metrics = {}
    for key in METRIC_KEYS:
        m = re.search(
            rf"{re.escape(key)}:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
            log,
        )
        metrics[key] = float(m.group(1)) if m else ""

    # terminated_reason: 优先解析 engine 明确输出的字段，否则回退到关键词匹配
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
    env["SEED"] = str(cfg["seed"])

    compose_env = {**os.environ, **env}
    # 覆盖 compose service image（通过 env 传给 docker compose）
    compose_env["FJSP_IMAGE"] = cfg["fjsp_image"]
    compose_env["MAPF_IMAGE"] = cfg["mapf_image"]
    # MAPF obs 格式（GPT 需要 MAPF，其他用 default）
    compose_env["MAPF_HTTP_OBS_TYPE"] = cfg.get("mapf_obs_type", "default")

    cmd = [
        "docker",
        "compose",
        "-f",
        "docker-compose.yaml",
        "up",
        "--abort-on-container-exit",
        "--exit-code-from",
        "engine",
        "--no-color",
    ]

    print(
        f"\n[{run_id}] solver_job={cfg['solver_job']} solver_route={cfg['solver_route']}"
        f"  fjsp={cfg['fjsp_image']}  seed={cfg['seed']}"
    )

    if dry_run:
        print("  (dry-run, skipping)")
        return {"terminated_reason": "dry_run", "wall_time_s": 0}

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd,
            env=compose_env,
            capture_output=True,
            text=True,
            timeout=600,  # 10 分钟硬超时
        )
        log = result.stdout + result.stderr
        wall = round(time.time() - t0, 1)
        metrics = parse_metrics(log)
        metrics["wall_time_s"] = wall
        if result.returncode != 0 and not metrics.get("completed_makespan"):
            metrics["terminated_reason"] = "error"
            metrics["notes"] = f"exit={result.returncode}"
        return metrics
    except subprocess.TimeoutExpired:
        return {
            "terminated_reason": "timeout",
            "wall_time_s": round(time.time() - t0, 1),
            "notes": "hard timeout 600s",
        }
    except Exception as e:
        return {
            "terminated_reason": "error",
            "wall_time_s": round(time.time() - t0, 1),
            "notes": str(e),
        }
    finally:
        subprocess.run(
            [
                "docker",
                "compose",
                "-f",
                "docker-compose.yaml",
                "down",
                "--remove-orphans",
            ],
            env=compose_env,
            capture_output=True,
        )


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def build_experiments(seeds):
    combos = list(itertools.product(FJSP_CONFIGS, MAPF_CONFIGS))

    experiments = []
    for fjsp_cfg, mapf_cfg in combos:
        for seed in seeds:
            experiments.append({**fjsp_cfg, **mapf_cfg, "seed": seed})
    return experiments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--runs", type=int, default=None, help="每组 seed 数量（覆盖 DEFAULT_SEEDS）"
    )
    parser.add_argument("--out", default="results.csv")
    parser.add_argument(
        "--resume", action="store_true", help="跳过 CSV 中已存在的 run_id"
    )
    args = parser.parse_args()

    seeds = list(range(args.runs)) if args.runs else DEFAULT_SEEDS
    experiments = build_experiments(seeds)

    out_path = Path(args.out)
    existing_ids: set = set()

    if out_path.exists() and args.resume:
        with open(out_path) as f:
            existing_ids = {row["run_id"] for row in csv.DictReader(f)}
        print(f"Resume mode: {len(existing_ids)} runs already done.")

    write_header = not out_path.exists() or not args.resume

    total = len(experiments)
    print(
        f"Plan: {total} runs  ({len(experiments)//len(seeds)} configs × {len(seeds)} seeds)"
    )

    with open(out_path, "a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=FIELDNAMES, extrasaction="ignore")
        if write_header:
            writer.writeheader()

        for idx, cfg in enumerate(experiments, start=1):
            run_id = (
                f"run_"
                f"{_short_image_name(cfg['fjsp_image'])}_"
                f"{_short_image_name(cfg['mapf_image'])}_"
                f"s{cfg['seed']}"
            )

            if run_id in existing_ids:
                print(f"  skip {run_id} (already done)")
                continue

            metrics = run_once(cfg, run_id, args.dry_run)

            row = {
                "run_id": run_id,
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "solver_job": cfg["solver_job"],
                "solver_route": cfg["solver_route"],
                "fjsp_image": cfg["fjsp_image"],
                "mapf_image": cfg["mapf_image"],
                "mapf_obs_type": cfg.get("mapf_obs_type", "default"),
                "seed": cfg["seed"],
                "fjsp_instance": BASE_ENV["FJSP_INSTANCE"],
                "mapf_instance": BASE_ENV["MAPF_INSTANCE"],
                "num_machines": BASE_ENV["NUM_MACHINES"],
                "num_agv": BASE_ENV["NUM_AGV"],
                "num_size": BASE_ENV["NUM_SIZE"],
                "num_dense": BASE_ENV["NUM_DENSE"],
                "num_steps": BASE_ENV["NUM_STEPS"],
                "obs_type": cfg.get("mapf_obs_type", "default"),
                **metrics,
            }
            row.setdefault("notes", "")
            writer.writerow(row)
            csvfile.flush()

            done_pct = idx / total * 100
            print(f"  [{idx}/{total} {done_pct:.0f}%] written → {args.out}")

    print(f"\nDone. Results saved to {out_path.resolve()}")


if __name__ == "__main__":
    main()
