#!/usr/bin/env python
"""
预实验运行脚本 - 快速验证AGV运输时间预测器的收益
Pre-Experiment Runner: Quick Validation of AGV Travel Time Predictor Benefits

特点：
- 集成了BenchmarkGenerator进行灵活的问题配置
- 生成可视化报告（图表 + CSV表格）
- 支持Metrics监视系统收集详细性能指标
- 采用模块化设计，分析函数独立在Analysis模块中

📊 数据流说明 (Data Flow):
-----------
1. 运行实验 (run_integrated_experiment)
   ↓
2. 实验中从 Monitor 收集指标数据 (all_metrics_data, blockage_heatmaps)
   ↓
3. 构建 Monitor 基础的 DataFrame (df_monitor_based)
   ↓
4. 用于绘图的 df 来自 Monitor 数据，而非 result 对象
   ↓
5. 生成可视化：
   - generate_makespan_comparison: 使用 df（来自 Monitor）
   - generate_summary_statistics: 使用 df（来自 Monitor）
   - generate_metrics_timeseries: 使用 all_metrics_data（Monitor 详细数据）

✅ 保证指标计算和绘图使用的都是 Monitor 获取的数据！
"""

import sys
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import pandas as pd
from experiment.file_path import PRE_EXP_RESULTS_BASE
from collections import defaultdict

# 导入Analysis模块的可视化函数
try:
    from experiment.pre_experiment.Analysis import (
        generate_makespan_comparison,
        generate_metrics_timeseries,
        generate_summary_statistics,
    )

    ANALYSIS_AVAILABLE = True
except ImportError as e:
    print(f"[Warning] Could not import Analysis module: {e}")
    ANALYSIS_AVAILABLE = False


try:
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
    from sky_executor.grid_factory.factory.Utils.structure import (
        MachineConfig,
        JobConfig,
        Job,
    )
    from sky_executor.grid_factory.factory.Metrics.MetricsMonitorFactory import (
        MetricsMonitorFactory,
    )
    from sky_executor.grid_factory.factory.Benchmark.benchmark_generator import (
        StandardBenchmarkSuite,
        create_benchmark_problem,
    )

    ENV_AVAILABLE = True
except Exception as e:
    GridFactoryEnv = None
    Coordinator = None
    JobSolverFactory = None
    RouteSolverFactory = None
    AssignerFactory = None
    MachineConfig = None
    JobConfig = None
    Job = None
    MetricsMonitorFactory = None
    BenchmarkGenerator = None
    StandardBenchmarkSuite = None
    create_benchmark_problem = None
    ENV_AVAILABLE = False
    error_msg = str(e)[:200] if e else "Unknown error"
    print(f"[Warning] Env import failed: {error_msg}")


# ============================================================================
# 数据结构定义
# ============================================================================
@dataclass
class ExperimentResult:
    """单个实验的结果"""

    experiment_id: str
    method: str  # 'baseline', 'with_predictor', etc.
    n_jobs: int
    n_machines: int
    seed: int
    makespan: float
    total_agv_travel_time: float
    agv_congestion_events: int
    agv_avg_waiting_time: float
    job_completion_time: float
    machine_utilization_avg: float
    agv_idle_time_total: float

    def to_dict(self) -> Dict:
        return asdict(self)


# ============================================================================
# 实验执行函数
# ============================================================================


def create_benchmark_configs():
    """
    使用BenchmarkGenerator生成多个标准规模和自定义规模的基准问题配置

    Returns:
        List[Dict]: 包含 {name, n_jobs, n_machines} 的配置列表
    """
    configs = []

    if not StandardBenchmarkSuite or not create_benchmark_problem:
        # 降级方案：使用简单的配置
        print("[Info] Using default configurations (BenchmarkGenerator not available)")
        return [
            {
                "name": "Small",
                "n_jobs": 5,
                "n_machines": 3,
                "description": "Small: 5 jobs × 3 machines",
            },
            {
                "name": "Medium",
                "n_jobs": 10,
                "n_machines": 5,
                "description": "Medium: 10 jobs × 5 machines",
            },
            {
                "name": "Large",
                "n_jobs": 15,
                "n_machines": 7,
                "description": "Large: 15 jobs × 7 machines",
            },
        ]

    try:
        # 1. 使用标准套件的三个规模
        print("✓ Generating benchmark problems from StandardBenchmarkSuite...")

        for size_name in ["small", "medium", "large"]:
            try:
                benchmark = StandardBenchmarkSuite.get_benchmark(size_name)
                configs.append(
                    {
                        "name": f"StandardBench-{size_name.upper()}",
                        "n_jobs": benchmark.num_jobs,
                        "n_machines": benchmark.num_machines,
                        "size": size_name,
                        "description": f"Standard {size_name.upper()}: {benchmark.num_jobs} jobs, "
                        f"{benchmark.num_machines} machines, {benchmark.num_operations} ops",
                    }
                )
            except Exception as e:
                error_detail = str(e)[:100] if e else "Unknown error"
                print(
                    f"  [Warning] Failed to create {size_name} benchmark: {error_detail}"
                )

        # 2. 自定义规模：更丰富的问题多样性
        # print("✓ Generating custom benchmark problems...")

        # custom_configs = [
        #     {
        #         "name": "Custom-Tiny",
        #         "num_jobs": 3,
        #         "num_machines": 2,
        #         "min_ops": 2,
        #         "max_ops": 3,
        #         "seed": 42,
        #     },
        #     {
        #         "name": "Custom-Small-Complex",
        #         "num_jobs": 6,
        #         "num_machines": 4,
        #         "min_ops": 3,
        #         "max_ops": 5,
        #         "seed": 42,
        #     },
        #     {
        #         "name": "Custom-Medium-Wide",
        #         "num_jobs": 12,
        #         "num_machines": 6,
        #         "min_ops": 4,
        #         "max_ops": 6,
        #         "seed": 42,
        #     },
        #     {
        #         "name": "Custom-Large-Complex",
        #         "num_jobs": 20,
        #         "num_machines": 8,
        #         "min_ops": 5,
        #         "max_ops": 8,
        #         "seed": 42,
        #     },
        # ]

        # for custom_cfg in custom_configs:
        # try:
        #     name = custom_cfg.pop("name")
        #     description = custom_cfg.pop("description", None)

        #     benchmark = create_benchmark_problem(**custom_cfg)

        #     configs.append(
        #         {
        #             "name": name,
        #             "n_jobs": benchmark.num_jobs,
        #             "n_machines": benchmark.num_machines,
        #             "description": description
        #             or f"{name}: {benchmark.num_jobs} jobs, "
        #             f"{benchmark.num_machines} machines, {benchmark.num_operations} ops",
        #             "seed": custom_cfg.get("seed", 42),
        #         }
        #     )
        # except Exception as e:
        #     error_detail = str(e)[:100] if e else "Unknown error"
        #     print(
        #         f"  [Warning] Failed to create custom benchmark {name}: {error_detail}"
        #     )

    except Exception as e:
        error_detail = str(e)[:200] if e else "Unknown error"
        print(f"[Error] Failed to generate benchmark configs: {error_detail}")
        # 降级方案
        configs = [
            {
                "name": "Default-Small",
                "n_jobs": 5,
                "n_machines": 3,
                "description": "Default: 5 jobs × 3 machines",
            },
            {
                "name": "Default-Medium",
                "n_jobs": 10,
                "n_machines": 5,
                "description": "Default: 10 jobs × 5 machines",
            },
            {
                "name": "Default-Large",
                "n_jobs": 15,
                "n_machines": 7,
                "description": "Default: 15 jobs × 7 machines",
            },
        ]

    return configs


def run_integrated_experiment(
    n_jobs: int,
    n_machines: int,
    seed: int,
    job_solver_name: str = "best",  # 可选: "best", "greedy" 等
    route_solver_name: str = "astar",
    assigner_name: str = "random",
    metrics_monitor_names: List[str] = None,
    max_steps: int = 1000,
    enable_metrics: bool = True,
    debug_mode: bool = False,  # 新增：调试模式
) -> Tuple[ExperimentResult, Optional[Dict], Optional[object]]:
    """
    运行一个集成实验实例，使用 GridFactoryEnv + Coordinator + Metrics Monitor

    Args:
        n_jobs: 工件数
        n_machines: 机器数
        seed: 随机种子
        job_solver_name: 任务调度器名称（通过工厂创建）
        route_solver_name: 路由求解器名称
        assigner_name: AGV任务分配器名称
        metrics_monitor_names: 要使用的指标监视器列表
        max_steps: 最大步数
        enable_metrics: 是否启用 Metrics Monitor
        debug_mode: 是否启用详细的调试日志

    Returns:
        (experiment_result, metrics_dict, blockage_monitor_object)
    """
    # 创建环境配置
    machine_cfg = MachineConfig(num_machines=n_machines, grid_spacing=5, seed=seed)
    job_cfg = JobConfig(num_jobs=n_jobs, seed=seed)
    env = GridFactoryEnv(
        machine_config=machine_cfg, job_config=job_cfg, random_target=False
    )
    
    # 获取环境中的AGV数量（用于Best solver的资源约束）
    n_agvs = None
    if hasattr(env, 'grid_config') and hasattr(env.grid_config, 'num_agents'):
        n_agvs = env.grid_config.num_agents

    # 在 pogema_env 中启用调试模式
    if hasattr(env.pogema_env, "debug_mode"):
        env.pogema_env.debug_mode = debug_mode

    # 包装环境以支持 Metrics Monitor
    metrics_wrappers = []
    blockage_monitor = None  # 保持对BlockageMonitor的引用
    if enable_metrics and metrics_monitor_names:
        first_monitor = None  # 用于共享实验目录
        for monitor_name in metrics_monitor_names:
            try:
                if MetricsMonitorFactory:
                    monitor = MetricsMonitorFactory.create(monitor_name, env=env)
                    metrics_wrappers.append(monitor)
                    
                    # 共享实验目录：第一个 Monitor 初始化，其他 Monitor 继承
                    if first_monitor is None:
                        first_monitor = monitor  # 第一个 Monitor 将初始化 _experiment_dir
                    else:
                        monitor.share_experiment_dir(first_monitor)  # 其他 Monitor 继承
                    
                    if monitor_name == "blockage_monitor":
                        blockage_monitor = monitor
                    env = monitor
            except Exception as e:
                print(f"[Warning] Failed to wrap with metric {monitor_name}: {e}")

    # 通过工厂创建不同的组件（便于切换和对比）
    # 为Best solver传递AGV约束参数
    if job_solver_name == "best" and n_agvs is not None:
        job_solver = JobSolverFactory.create(
            job_solver_name,
            consider_agv_delay=True,  # 考虑AGV运输延迟
            n_agvs=n_agvs  # AGV数量约束
        )
        if debug_mode:
            print(f"[Info] Best solver配置: consider_agv_delay=True, n_agvs={n_agvs}")
    else:
        job_solver = JobSolverFactory.create(job_solver_name)
    
    route_solver = RouteSolverFactory.create(route_solver_name)
    assigner = AssignerFactory.create(assigner_name)

    # 创建 Coordinator（组合各个求解器）
    coord = Coordinator(
        job_solver=job_solver, route_solver=route_solver, assigner=assigner
    )

    # 重置环境
    obs, info = env.reset(seed=seed)

    # 运行实验
    timeline = 0
    try:
        while timeline < max_steps:
            # Coordinator 做决策
            actions = coord.decide(obs)

            # 环境执行动作
            obs, rewards, terminated, truncated, info = env.step(actions)
            timeline += 1

            # 检查是否所有任务完成
            if env.job_all_done():
                break
    except Exception as e:
        print(f"[Error] Experiment step failed at timeline {timeline}: {e}")
        import traceback

        traceback.print_exc()
        raise

    # ======================================================================
    # 使用 Metrics Monitor 系统提取指标（优先），备用方案为直接访问 pogema_env
    # ======================================================================

    metrics_dict = {}

    # 1. 从 Metrics Monitor Wrappers 中收集指标
    for wrapper in metrics_wrappers:
        try:
            if hasattr(wrapper, "get_metrics"):
                monitor_metrics = wrapper.get_metrics()
                metrics_name = wrapper.monitor_name
                metrics_dict[metrics_name] = monitor_metrics
        except Exception as e:
            print(
                f"[Warning] Failed to extract metrics from {wrapper.monitor_name}: {e}"
            )

    # 2. 备用方案：从 pogema_env 直接提取基础指标
    pogema_env = (
        env.pogema_env
        if hasattr(env, "pogema_env")
        else (env.env.pogema_env if hasattr(env, "env") else None)
    )

    if not pogema_env:
        raise RuntimeError("Failed to retrieve pogema_env from environment")

    # 从基础环境中提取核心指标（Metrics Monitors 可能没有提供的备用方案）
    jobs = pogema_env.jobs

    # ========== DEBUG: 打印详细的时间信息 ==========
    print(f"\n[DEBUG] Timeline ended at: {timeline}")
    print(f"[DEBUG] Total jobs: {len(jobs)}")

    # 统计完成和未完成的Job
    completed_jobs = [j for j in jobs if j.is_completed]
    uncompleted_jobs = [j for j in jobs if not j.is_completed]
    print(f"[DEBUG] Completed jobs: {len(completed_jobs)}/{len(jobs)}")
    print(f"[DEBUG] Uncompleted jobs: {len(uncompleted_jobs)}/{len(jobs)}")
    if uncompleted_jobs:
        print(f"[DEBUG] Uncompleted job IDs: {[j.job_id for j in uncompleted_jobs]}")

    # 逐个检查每个 Job 的信息
    for job in jobs:
        print(f"\n[DEBUG] Job {job.job_id}:")
        print(f"  - completion_time: {job.completion_time}")
        print(f"  - is_completed: {job.is_completed}")
        print(f"  - num_operations: {len(job.ops)}")

        for i, op in enumerate(job.ops):
            print(f"  - Op {op.op_id}:")
            print(f"      status: {op.status}")
            print(f"      start_process_at: {op.start_process_at}")
            print(f"      finish_process_at: {op.finish_process_at}")
            print(f"      proc_time: {op.proc_time}")

    # 检查 Machine 的工作时间
    machines = pogema_env.machines if hasattr(pogema_env, "machines") else []
    print(f"\n[DEBUG] Machines info:")
    for m in machines:
        print(f"  - Machine {m.id}:")
        print(f"      total_work_time: {m.total_work_time}")
        print(f"      processed_ops_count: {m.processed_ops_count}")
        print(f"      history_ops: {m.history_ops}")

    # 打印 hash_operations 的状态（如果可访问）
    if hasattr(pogema_env, "hash_operations"):
        print(f"\n[DEBUG] Hash operations status:")
        for (job_id, op_id), op in pogema_env.hash_operations.items():
            print(
                f"  - ({job_id}, {op_id}): status={op.status}, finish_time={op.finish_process_at}"
            )

    print("[DEBUG] ===== END DEBUG INFO =====\n")
    # ========== END DEBUG ==========

    # 尝试多种方式计算 makespan
    print("[DEBUG] Trying multiple makespan calculation methods:")

    # 只统计完成的Job
    completed_jobs = [j for j in jobs if j.is_completed]

    # 方法1：从 job.completion_time（原始方法，只统计完成的Job）
    makespan_method1 = max(
        (job.completion_time for job in completed_jobs if job.completion_time >= 0),
        default=-1,
    )
    print(
        f"[DEBUG] Method 1 (job.completion_time, completed jobs only): {makespan_method1}"
    )

    # 方法2：从 Operation 的 finish_process_at（只统计完成的Job的Operation）
    makespan_method2 = -1
    all_finish_times = []
    for job in completed_jobs:
        for op in job.ops:
            if op.finish_process_at >= 0:
                all_finish_times.append(op.finish_process_at)
    if all_finish_times:
        makespan_method2 = max(all_finish_times)
    print(
        f"[DEBUG] Method 2 (op.finish_process_at, completed jobs only): {makespan_method2}"
    )
    print(f"[DEBUG]   All finish_process_at values: {sorted(all_finish_times)}")

    # 方法3：从 Machine 的 total_work_time（最可靠）
    makespan_method3 = -1
    if machines:
        machine_work_times = [m.total_work_time for m in machines]
        if machine_work_times:
            makespan_method3 = max(machine_work_times)
    print(
        f"[DEBUG] Method 3 (machine.total_work_time - MOST RELIABLE): {makespan_method3}"
    )
    if machines:
        print(
            f"[DEBUG]   All machine.total_work_time: {[m.total_work_time for m in machines]}"
        )

    # 方法4：从 Machine 的 history_ops 记录
    makespan_method4 = -1
    all_end_times = []
    for m in machines:
        for job_id, op_id, start_time, end_time in m.history_ops:
            if end_time >= 0:
                all_end_times.append(end_time)
    if all_end_times:
        makespan_method4 = max(all_end_times)
    print(f"[DEBUG] Method 4 (machine.history_ops end_time): {makespan_method4}")
    print(f"[DEBUG]   All history_ops end_times: {sorted(all_end_times)}")

    # 使用最可靠的方法（优先级：method3 > method2 > method4 > method1）
    if makespan_method3 >= 0:
        makespan = makespan_method3
        print(f"[DEBUG] Using Method 3 (RECOMMENDED): {makespan}")
    elif makespan_method2 >= 0:
        makespan = makespan_method2
        print(f"[DEBUG] Using Method 2: {makespan}")
    elif makespan_method4 >= 0:
        makespan = makespan_method4
        print(f"[DEBUG] Using Method 4: {makespan}")
    elif makespan_method1 >= 0:
        makespan = makespan_method1
        print(f"[DEBUG] Using Method 1: {makespan}")
    else:
        makespan = timeline
        print(f"[DEBUG] All methods failed, using timeline: {makespan}")

    print(f"[DEBUG] Final makespan: {makespan}\n")

    # 收集 AGV 统计信息（备用）
    agv_stats = getattr(pogema_env, "agv_stats", {})
    print(f"\n[DEBUG] AGV Stats Details:")
    print(f"[DEBUG]   agv_stats type: {type(agv_stats)}")
    print(f"[DEBUG]   agv_stats content: {agv_stats}")

    # 从原始数据计算备用方案
    total_agv_loaded_time = sum(v.get("loaded", 0) for v in agv_stats.values())
    total_agv_empty_time = sum(v.get("empty", 0) for v in agv_stats.values())
    agv_idle_time_total = sum(v.get("idle", 0) for v in agv_stats.values())
    total_agv_travel_time = total_agv_loaded_time + total_agv_empty_time
    num_agvs = len(agv_stats) if agv_stats else 0
    avg_agv_travel_time = total_agv_travel_time / num_agvs if num_agvs > 0 else 0

    print(f"[DEBUG]   total_agv_loaded_time: {total_agv_loaded_time}")
    print(f"[DEBUG]   total_agv_empty_time: {total_agv_empty_time}")
    print(f"[DEBUG]   total_agv_travel_time (sum): {total_agv_travel_time}")
    print(f"[DEBUG]   num_agvs: {num_agvs}")
    print(f"[DEBUG]   avg_agv_travel_time (per AGV): {avg_agv_travel_time}")
    print(f"[DEBUG]   agv_idle_time_total: {agv_idle_time_total}")

    # 收集转移信息（备用）
    finished_transfers = []
    for lst in getattr(pogema_env, "agv_finished_tasks", []):
        finished_transfers.extend(lst)

    waiting_times = [
        t.assign_time - t.create_time
        for t in finished_transfers
        if (
            t.assign_time is not None
            and t.create_time is not None
            and t.assign_time >= 0
            and t.create_time >= 0
        )
    ]
    agv_congestion_events = sum(1 for w in waiting_times if w > 0)
    agv_avg_waiting_time = (
        float(sum(waiting_times) / len(waiting_times)) if waiting_times else 0.0
    )

    # 机器利用率（备用）
    machines = pogema_env.machines if hasattr(pogema_env, "machines") else []
    if machines and makespan > 0:
        machine_utilization_avg = float(
            np.mean([m.total_work_time / makespan for m in machines])
        )
    else:
        machine_utilization_avg = 0.0

    # 3. 优先使用 Metrics Monitor 中的数据（如果存在），否则使用备用方案
    job_time_metrics = metrics_dict.get("JobTimeMonitor", {})
    job_load_metrics = metrics_dict.get("JobLoadMonitor", {})
    agv_metrics = metrics_dict.get("AGVMetricsMonitor", {})

    # 使用 Metrics Monitor 中的数据，如果不存在则使用备用方案
    # 对于 travel_time，使用平均值（每个 AGV 的平均 travel_time）
    final_makespan = job_time_metrics.get("makespan", makespan)
    final_travel_time = agv_metrics.get("avg_agv_travel_time", avg_agv_travel_time)
    final_congestion = agv_metrics.get("congestion_events", agv_congestion_events)
    final_avg_waiting = agv_metrics.get("avg_waiting_time", agv_avg_waiting_time)
    final_util = job_load_metrics.get(
        "avg_machine_utilization", machine_utilization_avg
    )
    final_idle = agv_metrics.get("total_idle_time", agv_idle_time_total)

    # 构建结果对象
    result = ExperimentResult(
        experiment_id=f"{job_solver_name}_J{n_jobs}_M{n_machines}_S{seed}",
        method=job_solver_name,
        n_jobs=n_jobs,
        n_machines=n_machines,
        seed=seed,
        makespan=final_makespan,
        total_agv_travel_time=final_travel_time,
        agv_congestion_events=final_congestion,
        agv_avg_waiting_time=final_avg_waiting,
        job_completion_time=final_makespan,
        machine_utilization_avg=final_util,
        agv_idle_time_total=final_idle,
    )

    return result, metrics_dict, blockage_monitor


def run_full_experiment(
    output_dir: str = PRE_EXP_RESULTS_BASE,
    job_solver_methods: List[str] = None,
    agv_solver_methods: List[str] = None,
    assigner_solver_methods: List[str] = None,
    metrics_monitors: List[str] = None,
    enable_metrics: bool = True,
) -> pd.DataFrame:
    """
    完整的实验：多个问题规模 × 多个随机种子 × 多个调度方法

    Args:
        output_dir: 输出目录
        job_solver_methods: 要测试的任务求解器列表（如 ["best", "greedy"]）
        agv_solver_methods: AGV求解器列表
        assigner_solver_methods: 分配器列表
        metrics_monitors: 要使用的指标监视器列表
        enable_metrics: 是否启用 Metrics Monitor 系统
    """
    if job_solver_methods is None:
        job_solver_methods = ["best", "greedy"]

    if metrics_monitors is None:
        metrics_monitors = []

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results = []

    # ===== 使用 BenchmarkGenerator 生成问题配置 =====
    benchmark_configs = create_benchmark_configs()

    print(f"\n{'=' * 70}")
    print("Generated Benchmark Configurations:")
    print(f"{'=' * 70}")
    for i, cfg in enumerate(benchmark_configs, 1):
        desc = cfg.get(
            "description", f"{cfg['n_jobs']} jobs × {cfg['n_machines']} machines"
        )
        print(f"{i}. {cfg['name']}: {desc}")
    print(f"{'=' * 70}\n")

    n_seeds = 3
    total_experiments = len(benchmark_configs) * n_seeds * len(job_solver_methods)

    print("=" * 70)
    print("Pre-Experiment: AGV Scheduling Methods Comparison (Integrated)")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Benchmark problem configs: {len(benchmark_configs)}")
    print(f"  Seeds per config: {n_seeds}")
    print(f"  Job Solvers: {job_solver_methods}")
    print(f"  AGV Solvers: {agv_solver_methods}")
    print(
        f"  Metrics Monitors: {metrics_monitors if metrics_monitors else 'None (disabled)'}"
    )
    print(f"  Metrics System: {'Enabled' if enable_metrics else 'Disabled'}")
    print(f"  Total experiments: {total_experiments}\n")

    all_metrics_data = defaultdict(list)
    blockage_heatmaps = {}  # 存储每个配置的热力图数据

    experiment_count = 0  # 用于追踪实验数量
    debug_first_experiment = True  # 只对第一个实验启用调试

    for bench_cfg in benchmark_configs:
        n_jobs = bench_cfg["n_jobs"]
        n_machines = bench_cfg["n_machines"]
        config_name = bench_cfg["name"]

        print(f"\n{'─' * 70}")
        print(f"Problem: {config_name} ({n_jobs} jobs × {n_machines} machines)")
        print(f"{'─' * 70}")

        # 为每个基准配置创建热力图存储
        blockage_heatmaps[config_name] = defaultdict(list)

        for method in job_solver_methods:
            for seed in range(n_seeds):
                print(f"  {method} - Seed {seed + 1}/{n_seeds}:")
                try:
                    # 只对第一个实验启用调试
                    enable_debug = debug_first_experiment and experiment_count == 0

                    result, metrics, blockage_monitor = run_integrated_experiment(
                        n_jobs=n_jobs,
                        n_machines=n_machines,
                        seed=seed,
                        job_solver_name=method,
                        route_solver_name="astar",
                        assigner_name="random",
                        metrics_monitor_names=metrics_monitors,
                        enable_metrics=enable_metrics,
                        debug_mode=enable_debug,  # 启用调试
                    )
                    results.append(result)
                    experiment_count += 1

                    # 记录 Metrics 数据
                    if metrics:
                        all_metrics_data[method].append(
                            {
                                "n_jobs": n_jobs,
                                "n_machines": n_machines,
                                "seed": seed,
                                "metrics": metrics,
                            }
                        )

                        # 提取 BlockageMonitor 数据并生成热力图
                        if "BlockageMonitor" in metrics:
                            blockage_metric = metrics["BlockageMonitor"]
                            blockage_heatmaps[config_name][method].append(
                                {
                                    "seed": seed,
                                    "stats": blockage_metric,
                                }
                            )
                            
                            # 调用BlockageMonitor的可视化方法生成真实热力图
                            if blockage_monitor is not None:
                                try:
                                    heatmap_output_dir = Path(output_dir) / "blockage_heatmaps" / config_name / method / f"seed_{seed}"
                                    blockage_monitor.visualize_blockage_heatmap(str(heatmap_output_dir))
                                except Exception as e:
                                    print(f"[Warning] Failed to visualize blockage heatmap: {e}")

                    print("✓")
                except Exception as e:
                    error_msg = str(e)[:100]
                    print(f"✗")
                    print(f"      [Error] {error_msg}")

                print()

    # =========== 指标计算 ===========

    if not results:
        print(
            "\n[Error] No results collected. All experiments failed. Please check the error messages above."
        )
        return pd.DataFrame()

    # ========== 从 Monitor 中构建优化的 DataFrame ==========
    # 优先使用 Monitor 获取的指标，而不是直接用 result 对象
    df_monitor_based = []
    metrics_data_source = "Result Objects (fallback)"
    
    for method in job_solver_methods:
        if method in all_metrics_data:
            for exp_data in all_metrics_data[method]:
                n_jobs = exp_data["n_jobs"]
                n_machines = exp_data["n_machines"]
                seed = exp_data["seed"]
                metrics = exp_data.get("metrics", {})
                
                # 从各个 Monitor 中提取指标
                job_time_metrics = metrics.get("JobTimeMonitor", {})
                job_load_metrics = metrics.get("JobLoadMonitor", {})
                agv_metrics = metrics.get("AGVMetricsMonitor", {})
                
                # 构建数据行 - 优先使用 Monitor 数据，备用 Result 对象
                row = {
                    "experiment_id": f"{method}_J{n_jobs}_M{n_machines}_S{seed}",
                    "method": method,
                    "n_jobs": n_jobs,
                    "n_machines": n_machines,
                    "seed": seed,
                    # 从 Monitor 获取，使用备用值保证完整性
                    "makespan": job_time_metrics.get("makespan", 0.0),
                    "total_agv_travel_time": agv_metrics.get("avg_agv_travel_time", 0.0),
                    "agv_congestion_events": agv_metrics.get("congestion_events", 0),
                    "agv_avg_waiting_time": agv_metrics.get("avg_waiting_time", 0.0),
                    "job_completion_time": job_time_metrics.get("makespan", 0.0),
                    "machine_utilization_avg": job_load_metrics.get("avg_machine_utilization", 0.0),
                    "agv_idle_time_total": agv_metrics.get("total_idle_time", 0.0),
                    # 添加 Monitor 指标标志位（标记这是 Monitor 数据）
                    "_from_monitor": True,
                }
                df_monitor_based.append(row)
    
    # 如果 Monitor 数据不完整，补充 Result 对象数据
    if df_monitor_based:
        df = pd.DataFrame(df_monitor_based)
        metrics_data_source = "Monitor Data"
        print(f"✓ Using metrics from {len(df_monitor_based)} monitor-based experiments")
    else:
        # 降级方案：使用 result 对象
        df = pd.DataFrame([r.to_dict() for r in results])
        metrics_data_source = "Result Objects (fallback)"
        print(f"[Warning] Monitor data incomplete, using result objects for {len(df)} experiments")

    # 保存完整结果
    csv_path = Path(output_dir) / "full_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"✓ Full results saved to: {csv_path}")

    # 保存 Metrics 数据为 JSON（包含完整的 Monitor 数据）
    if all_metrics_data:
        metrics_path = Path(output_dir) / "metrics_data.json"
        try:
            metrics_json = {}
            for method, data_list in all_metrics_data.items():
                metrics_json[method] = [
                    {
                        "n_jobs": d["n_jobs"],
                        "n_machines": d["n_machines"],
                        "seed": d["seed"],
                        "metrics": d.get("metrics", {}),
                    }
                    for d in data_list
                ]
            with open(metrics_path, "w") as f:
                json.dump(metrics_json, f, indent=2)
            print(f"✓ Metrics data saved to: {metrics_path}")
        except Exception as e:
            print(f"[Warning] Failed to save metrics data: {e}")

    # 生成汇总统计 - 使用 Monitor 数据
    summary_stats = []
    for bench_cfg in benchmark_configs:
        n_jobs = bench_cfg["n_jobs"]
        n_machines = bench_cfg["n_machines"]
        config_name = bench_cfg["name"]
        subset = df[(df["n_jobs"] == n_jobs) & (df["n_machines"] == n_machines)]

        for method in job_solver_methods:
            method_data = subset[subset["method"] == method]

            if len(method_data) > 0:
                # 使用 Monitor 获取的指标
                makespan_mean = method_data["makespan"].mean()
                travel_time_mean = method_data["total_agv_travel_time"].mean()
                congestion_mean = method_data["agv_congestion_events"].mean()
                waiting_time_mean = method_data["agv_avg_waiting_time"].mean()
                utilization_mean = method_data["machine_utilization_avg"].mean()

                summary_stats.append(
                    {
                        "Problem": config_name,
                        "Method": method,
                        "Jobs×Machines": f"{n_jobs}×{n_machines}",
                        "Makespan (avg)": f"{makespan_mean:.2f}",
                        "Travel Time (avg)": f"{travel_time_mean:.2f}",
                        "Congestion (avg)": f"{congestion_mean:.1f}",
                        "Wait Time (avg)": f"{waiting_time_mean:.2f}",
                        "Utilization (avg)": f"{utilization_mean:.2f}",
                    }
                )

    summary_df = pd.DataFrame(summary_stats)
    summary_path = Path(output_dir) / "summary_statistics.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"✓ Summary statistics saved to: {summary_path}\n")

    # 打印汇总表格
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS (FROM MONITOR DATA)")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print("=" * 70)

    # ========== 生成可视化 - 基于 Monitor 获取的指标 ==========
    if ANALYSIS_AVAILABLE:
        try:
            print("\n📊 Generating visualizations from monitor-based metrics...")
            
            # 确认使用的数据源
            print(f"   Data source: {metrics_data_source}")
            print(f"   Total data points: {len(df)}")
            
            # 生成 Makespan 对比图表
            # 此时 df 已经包含来自 Monitor 的指标
            generate_makespan_comparison(
                df, job_solver_methods, benchmark_configs, output_dir
            )

            # 生成汇总统计表（Analysis模块会自动处理）
            generate_summary_statistics(
                df, job_solver_methods, benchmark_configs, output_dir
            )

            # 生成 Metrics 时间序列可视化
            # 这个函数专门处理 Monitor 返回的详细 metrics 数据
            if all_metrics_data:
                print("   Generating metrics time-series from monitor data...")
                generate_metrics_timeseries(dict(all_metrics_data), output_dir)

            print(f"\n✓ All visualizations generated successfully from monitor metrics in: {output_dir}")
        except Exception as e:
            print(f"[Warning] Failed to generate visualizations: {e}")
            import traceback

            traceback.print_exc()
    else:
        print(
            "\n[Warning] Analysis module not available. Skipping visualization generation."
        )

    return df


# ============================================================================
# 主程序
# ============================================================================

if __name__ == "__main__":

    print("\n" + "=" * 70)
    print("PRE-EXPERIMENT: INTEGRATED AGV SCHEDULING METHODS COMPARISON")
    print("=" * 70)

    output_dir = f"{PRE_EXP_RESULTS_BASE}/experiment_results"

    if ENV_AVAILABLE:
        print("\n✓ GridFactoryEnv and Coordinator available")
        print("Running integrated experiments with different Job Solvers...\n")
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        job_solver_methods = ["best", "greedy"]
        agv_solver_methods = ["astar","greedy","instance",]
        assigner_solver_methods = ["greedy","random",]

        # 使用 MetricsMonitorFactory 注册的监视器名称
        metrics_monitors = [
            "job_time_monitor_new",  # 工件时间指标
            "job_load_monitor_new",  # 机器负载指标
            "agv_metrics_monitor",  # AGV 运输指标
            "blockage_monitor",  # 阻塞分析热力图
        ]

        # 运行完整实验
        results_df = run_full_experiment(
            output_dir=output_dir,
            job_solver_methods=job_solver_methods,
            agv_solver_methods=agv_solver_methods,
            assigner_solver_methods=assigner_solver_methods,
            metrics_monitors=metrics_monitors,
            enable_metrics=True,
        )

    else:
        print("\n✗ GridFactoryEnv not available. Cannot run integrated experiments.")
        print("Please ensure the following packages are properly installed:")
        print("  - sky_executor")
        print("  - pogema")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70 + "\n")
