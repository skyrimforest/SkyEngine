#!/usr/bin/env python
"""
预实验运行脚本 - AGV 数量控制版
优化点：
1. 显式控制 AGV 数量 (n_agvs)。
2. 在结果中记录 AGV 数量，方便对比分析。
3. 结构更加清晰，支持多维度实验 (规模 x AGV数量 x 算法)。
"""

import sys
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

from experiment.file_path import PRE_EXP_RESULTS_BASE

# === 1. 初始化与依赖导入 ===
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

try:
    from experiment.pre_experiment.Analysis import (
        generate_makespan_comparison,
        generate_metrics_timeseries,
        generate_summary_statistics,
    )
    from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
    from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
        Coordinator,
    )
    from sky_executor.grid_factory.factory.Component.JobSolver.job_solver_factory import (
        JobSolverFactory,
    )
    from sky_executor.grid_factory.factory.Component.RouteSolver.route_solver_factory import (
        RouteSolverFactory,
    )
    from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import (
        AssignerFactory,
    )

    # 引入 GridConfig 以便控制 Agent 数量
    from pogema import GridConfig
    from sky_executor.grid_factory.factory.Utils.structure import (
        MachineConfig,
        JobConfig,
    )
    from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import (
        MetricsMonitorFactory,
    )
    from sky_executor.grid_factory.factory.Benchmark.benchmark_generator import (
        StandardBenchmarkSuite,
    )
except ImportError as e:
    logger.critical(f"缺少核心依赖: {e}")
    sys.exit(1)

# === 2. 核心逻辑 ===


@dataclass
class ExperimentResult:
    experiment_id: str
    method: str
    n_jobs: int
    n_machines: int
    n_agvs: int
    seed: int
    makespan: float
    total_agv_travel_time: float
    agv_congestion_events: int
    agv_avg_waiting_time: float
    machine_utilization_avg: float


def get_benchmark_configs() -> List[Dict]:
    """生成实验配置"""
    configs = []
    for size in ["small", "medium", "large"]:
        try:
            b = StandardBenchmarkSuite.get_benchmark(size)
            # 可以在这里根据规模预设地图大小，或者统一使用默认
            grid_size = 32 if size == "small" else (48 if size == "medium" else 64)
            configs.append(
                {
                    "name": f"Bench-{size.upper()}",
                    "n_jobs": b.num_jobs,
                    "n_machines": b.num_machines,
                    "grid_size": grid_size,
                }
            )
        except Exception:
            logger.warning(f"无法加载 {size} 基准")
    return configs


def calc_metrics(env, timeline: int, monitors: List) -> Dict[str, Any]:
    """计算核心指标（整合了Monitor提取和兜底计算）"""
    metrics = {
        w.monitor_name: w.get_metrics() for w in monitors if hasattr(w, "get_metrics")
    }
    pe = getattr(
        env,
        "pogema_env",
        getattr(env.env, "pogema_env", None) if hasattr(env, "env") else None,
    )

    makespan = float(timeline)
    if pe:
        if pe.machines:
            makespan = float(max(m.total_work_time for m in pe.machines))
        elif pe.jobs:
            makespan = float(
                max(
                    (j.completion_time for j in pe.jobs if j.is_completed),
                    default=timeline,
                )
            )

    jm, am, lm = (
        metrics.get("JobTimeMonitor", {}),
        metrics.get("AGVMetricsMonitor", {}),
        metrics.get("JobLoadMonitor", {}),
    )
    fallback_util = (
        np.mean([m.total_work_time / makespan for m in pe.machines])
        if pe and pe.machines and makespan > 0
        else 0.0
    )

    return {
        "makespan": jm.get("makespan", makespan),
        "travel_time": am.get("avg_agv_travel_time", 0.0),
        "congestion": am.get("congestion_events", 0),
        "waiting": am.get("avg_waiting_time", 0.0),
        "utilization": lm.get("avg_machine_utilization", fallback_util),
        "full_data": metrics,
    }


def run_experiment(
    cfg: Dict, seed: int, method: str, n_agvs: int, monitor_names: List[str]
) -> tuple:
    """运行单个实验，支持指定 AGV 数量"""

    # 1. 显式创建 GridConfig 以控制 AGV 数量
    grid_cfg = GridConfig(
        num_agents=n_agvs,
        size=cfg.get("grid_size", 32),  # 默认 32x32，或从配置读取
        seed=seed,
        max_episode_steps=1000,
        obs_radius=5,
    )

    # 2. 初始化环境
    env = GridFactoryEnv(
        machine_config=MachineConfig(
            num_machines=cfg["n_machines"], grid_spacing=5, seed=seed
        ),
        job_config=JobConfig(num_jobs=cfg["n_jobs"], seed=seed),
        grid_config=grid_cfg,  # 传入自定义的 GridConfig
        random_target=False,
    )

    # 挂载 Monitors
    wrappers = []
    first_monitor = None
    blockage_monitor = None
    for name in monitor_names:
        try:
            m = MetricsMonitorFactory.create(name, env=env)
            if first_monitor:
                m.share_experiment_dir(first_monitor)
            else:
                first_monitor = m
            wrappers.append(m)
            if name == "map_heat_monitor":
                blockage_monitor = m
            env = m
        except Exception as e:
            logger.warning(f"Monitor挂载失败 {name}: {e}")

    # 3. 初始化求解器 (传入 n_agvs)
    # 对于 Best solver，显式传入资源限制；对于 Greedy，通常不需要，但也可以传入以供参考
    js_args = {"consider_agv_delay": True, "n_agvs": n_agvs} if method == "best" else {}

    coord = Coordinator(
        job_solver=JobSolverFactory.create(method, **js_args),
        route_solver=RouteSolverFactory.create("astar"),
        assigner=AssignerFactory.create("random"),
    )

    # 4. 运行
    obs, _ = env.reset(seed=seed)
    for step in range(1000):
        obs, _, _, _, _ = env.step(coord.decide(obs))
        if env.job_all_done():
            break

    # 5. 结算
    data = calc_metrics(env, step + 1, wrappers)
    res = ExperimentResult(
        experiment_id=f"{method}_J{cfg['n_jobs']}_M{cfg['n_machines']}_A{n_agvs}_S{seed}",
        method=method,
        n_jobs=cfg["n_jobs"],
        n_machines=cfg["n_machines"],
        n_agvs=n_agvs,
        seed=seed,
        makespan=data["makespan"],
        total_agv_travel_time=data["travel_time"],
        agv_congestion_events=data["congestion"],
        agv_avg_waiting_time=data["waiting"],
        machine_utilization_avg=data["utilization"],
    )
    return res, data["full_data"], blockage_monitor


def main():
    logger.info(">>> 开始预实验 (多 AGV 对比版)")
    output_dir = Path(PRE_EXP_RESULTS_BASE) / "experiment_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    configs = get_benchmark_configs()
    methods = ["best", "greedy"]

    # === 在这里修改要测试的 AGV 数量列表 ===
    agv_counts_list = [2, 5]  # 例如：对比 2 台 AGV 和 5 台 AGV 的效果

    monitors = [
        "job_time_monitor_new",
        "job_load_monitor_new",
        "agv_metrics_monitor",
        "map_heat_monitor",
    ]

    results, raw_metrics = [], defaultdict(list)

    # 四重循环：配置 -> AGV数量 -> 算法 -> 种子
    for cfg in configs:
        logger.info(f"=== 执行配置: {cfg['name']} ===")

        for n_agvs in agv_counts_list:
            logger.info(f"   [AGV数量: {n_agvs}]")

            for method in methods:
                for seed in range(2):  # 种子数 (可调)
                    try:
                        # 传入 n_agvs
                        res, raw, blk_mon = run_experiment(
                            cfg, seed, method, n_agvs, monitors
                        )

                        results.append(asdict(res))
                        # 记录时增加 n_agvs 维度
                        metric_key = f"{method}_agv{n_agvs}"
                        raw_metrics[metric_key].append(
                            {"cfg": cfg, "seed": seed, "metrics": raw}
                        )

                        if blk_mon:
                            # 路径增加 AGV 数量区分
                            save_path = (
                                output_dir
                                / "heatmaps"
                                / cfg["name"]
                                / f"agv_{n_agvs}"
                                / method
                                / f"seed_{seed}"
                            )
                            blk_mon.visualize_blockage_heatmap(str(save_path))

                        logger.info(
                            f"    > {method} | Seed {seed} | Makespan: {res.makespan:.1f} | Congestion: {res.agv_congestion_events}"
                        )
                    except Exception as e:
                        logger.error(
                            f"    > {method} | Seed {seed} | 失败: {e}", exc_info=True
                        )

    # 保存与报告
    if not results:
        return
    df = pd.DataFrame(results)
    df.to_csv(output_dir / "results.csv", index=False)
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(raw_metrics, f, default=str, indent=2)

    # === 优化后的打印逻辑 ===
    # 1. 聚合数据
    summary_df = df.groupby(["n_jobs", "n_machines", "n_agvs", "method"])[
        ["makespan", "total_agv_travel_time", "agv_congestion_events"]
    ].mean()

    # 2. 重命名列使其更紧凑（可选）
    summary_df.columns = ["Makespan", "Travel Time", "Congestion"]

    # 3. 尝试使用 tabulate 美化打印
    try:
        from tabulate import tabulate

        # tablefmt 可选: "fancy_grid", "grid", "pipe", "psql"
        table_str = tabulate(
            summary_df, headers="keys", tablefmt="fancy_grid", floatfmt=".2f"
        )
    except ImportError:
        # 如果没有安装 tabulate，使用 pandas 自带的 markdown 格式或格式化字符串
        try:
            table_str = summary_df.to_markdown(floatfmt=".2f")
        except (ImportError, AttributeError):
            table_str = summary_df.to_string(float_format="{:.2f}".format)

    logger.info(f"\n=== 实验结果汇总 ===\n{table_str}")
    # 可视化 (注意：原分析模块可能需要适配 n_agvs 字段，或者这里仅生成基础图表)
    try:
        generate_makespan_comparison(df, methods, configs, output_dir)
        generate_summary_statistics(df, methods, configs, output_dir)
    except Exception as e:
        logger.warning(f"可视化生成失败 (可能是因为增加了AGV维度): {e}")


if __name__ == "__main__":
    main()
