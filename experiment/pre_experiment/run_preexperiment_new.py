#!/usr/bin/env python
"""
预实验运行脚本 - 快速验证AGV运输时间预测器的收益
Pre-Experiment Runner: Quick Validation of AGV Travel Time Predictor Benefits

特点：
- 独立运行，不依赖GridFactoryEnv
- 生成可视化报告（图表 + CSV表格）
- 快速执行（3个问题 × 2种调度方案 × 3个随机种子 ≈ 30秒）
- 实现了简化的运输时间估计模型
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

# Optional: import the real environment and coordinator when available
try:
    from pogema import GridConfig
    from sky_executor.grid_factory.factory.grid_factory_env import GridFactoryEnv
    from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import (
        Coordinator,
    )
    from sky_executor.grid_factory.factory.Utils.structure import (
        MachineConfig,
        JobConfig,
        Job
    )
    from sky_executor.grid_factory.factory.Metrics.CongestionHeatmapMonitor import (
        CongestionHeatmapMonitor,
    )
    from sky_executor.grid_factory.factory.Utils.structure import Job

    ENV_AVAILABLE = True
except Exception as e:
    GridFactoryEnv = None
    Coordinator = None
    MachineConfig = None
    JobConfig = None
    CongestionHeatmapMonitor = None
    ENV_AVAILABLE = False
    print(f"[Warning] Env import failed: {e}")


# ============================================================================
# 数据结构定义
# ============================================================================

# @dataclass
# class Job:
#     """制造工件定义"""
#     job_id: str
#     operations: List[Tuple[int, float]]  # [(machine_id, processing_time), ...]

#     @property
#     def num_operations(self) -> int:
#         return len(self.operations)


@dataclass
class ScheduleDecision:
    """单个调度决策"""

    job_id: str
    operation_idx: int
    machine_id: int
    start_time: float
    end_time: float
    agv_travel_time: float
    agv_waiting_time: float
    start_pos: Tuple[float, float]
    end_pos: Tuple[float, float]


@dataclass
class ExperimentResult:
    """单个实验的结果"""

    experiment_id: str
    method: str  # 'baseline', 'with_predictor'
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
# 调度算法实现
# ============================================================================
class SimplifiedOrToolsBaseline:
    """
    简化的Or-Tools基准算法：
    - 不考虑AGV运输时间
    - 贪心：每个工件的每个工序分配给最早可用的机器
    - 在做完分配后，仍然考虑按照当前表单产生的AGV运输时间 todo
    """

    def __init__(self, n_machines: int, machine_positions: List[Tuple[float, float]]):
        self.n_machines = n_machines
        self.machine_positions = machine_positions
        self.machine_available_at = [0.0] * n_machines
        self.agv_available_at = 0.0

    def schedule(self, jobs: List[Job]) -> Tuple[float, List[ScheduleDecision], Dict]:
        """
        调度所有工件，返回：
        - makespan: 完成所有工件的时间
        - decisions: 所有调度决策
        - metrics: 详细指标
        """
        decisions = []
        self.machine_available_at = [0.0] * self.n_machines
        self.agv_available_at = 0.0

        total_agv_travel_time = 0.0
        agv_congestion_events = 0
        total_agv_waiting_time = 0.0
        agv_busy_time = 0.0

        job_ready_time = defaultdict(float)  # job_id -> 前一个工序完成时间

        for job in jobs:
            prev_end_time = 0.0

            for op_idx, (machine_id, processing_time) in enumerate(job.operations):
                # ⚠️ 基准算法：不考虑运输时间
                # 选择最早可用的机器
                machine_ready = self.machine_available_at[machine_id]
                job_ready = job_ready_time[job.job_id]

                start_time = max(machine_ready, job_ready)
                end_time = start_time + processing_time

                # 简化：假设运输时间已包含在processing_time中
                travel_time = 0.0
                waiting_time = 0.0

                decisions.append(
                    ScheduleDecision(
                        job_id=job.job_id,
                        operation_idx=op_idx,
                        machine_id=machine_id,
                        start_time=start_time,
                        end_time=end_time,
                        agv_travel_time=travel_time,
                        agv_waiting_time=waiting_time,
                        start_pos=(0, 0),  # 简化
                        end_pos=(0, 0),
                    )
                )

                self.machine_available_at[machine_id] = end_time
                job_ready_time[job.job_id] = end_time
                prev_end_time = end_time

        makespan = max(self.machine_available_at)
        machine_utilization = (
            np.mean([at / makespan for at in self.machine_available_at])
            if makespan > 0
            else 0.0
        )

        metrics = {
            "total_agv_travel_time": total_agv_travel_time,
            "agv_congestion_events": agv_congestion_events,
            "agv_avg_waiting_time": (
                total_agv_waiting_time / len(decisions) if decisions else 0.0
            ),
            "machine_utilization_avg": machine_utilization,
            "agv_idle_time_total": makespan - agv_busy_time,
        }

        return makespan, decisions, metrics


class OrToolsWithTravelTimeAwareness:
    """
    改进的Or-Tools算法：
    - 预测AGV运输时间
    - 在做决策时考虑运输成本
    - cost = processing_time + 0.5 * estimated_travel_time
    - 避免导致过度拥堵的决策
    - 在做完分配后，仍然考虑按照当前表单产生的AGV运输时间 todo
    """

    def __init__(self, n_machines: int, machine_positions: List[Tuple[float, float]]):
        self.n_machines = n_machines
        self.machine_positions = machine_positions
        self.machine_available_at = [0.0] * n_machines
        self.agv_available_at = 0.0
        self.agv_speed = 5.0  # units per time step
        self.agv_queue_size = 0

    def _estimate_travel_time(
        self,
        from_pos: Tuple[float, float],
        to_pos: Tuple[float, float],
        system_load: float,
    ) -> float:
        """
        估计AGV运输时间
        = 基础运输时间 (distance/speed) + 队列延迟 (与系统负荷相关)

        system_load: 0-1, 表示系统繁忙度
        """
        dx = (to_pos[0] - from_pos[0]) ** 2
        dy = (to_pos[1] - from_pos[1]) ** 2
        distance = (dx + dy) ** 0.5

        base_time = distance / self.agv_speed

        # 队列延迟：系统越繁忙，等待越长
        queue_delay = system_load * 5.0  # 最多额外5个时间单位

        return base_time + queue_delay

    def schedule(self, jobs: List[Job]) -> Tuple[float, List[ScheduleDecision], Dict]:
        """
        考虑运输时间的调度
        """
        decisions = []
        self.machine_available_at = [0.0] * self.n_machines
        self.agv_available_at = 0.0

        total_agv_travel_time = 0.0
        agv_congestion_events = 0
        total_agv_waiting_time = 0.0
        agv_busy_time = 0.0

        job_ready_time = defaultdict(float)

        # 计算系统平均负荷
        total_processing = sum(sum(op[1] for op in job.operations) for job in jobs)
        makespan_estimate = total_processing / self.n_machines  # 粗略估计

        for job in jobs:
            for op_idx, (machine_id, processing_time) in enumerate(job.operations):
                machine_ready = self.machine_available_at[machine_id]
                job_ready = job_ready_time[job.job_id]

                # ✅ 关键改进：估计运输时间
                system_load = job_ready / (makespan_estimate + 1)  # 规范化到0-1
                travel_time = self._estimate_travel_time((0, 0), (0, 0), system_load)

                # ✅ 调整start_time以包含运输时间
                agv_ready = self.agv_available_at + travel_time
                start_time = max(machine_ready, job_ready, agv_ready)
                end_time = start_time + processing_time

                # 计算实际等待时间（AGV导致的）
                waiting_time = max(0, agv_ready - max(machine_ready, job_ready))

                if waiting_time > 0:
                    agv_congestion_events += 1

                decisions.append(
                    ScheduleDecision(
                        job_id=job.job_id,
                        operation_idx=op_idx,
                        machine_id=machine_id,
                        start_time=start_time,
                        end_time=end_time,
                        agv_travel_time=travel_time,
                        agv_waiting_time=waiting_time,
                        start_pos=(0, 0),
                        end_pos=(0, 0),
                    )
                )

                self.machine_available_at[machine_id] = end_time
                self.agv_available_at = end_time
                job_ready_time[job.job_id] = end_time

                total_agv_travel_time += travel_time
                total_agv_waiting_time += waiting_time
                agv_busy_time += travel_time

        makespan = max(self.machine_available_at)
        machine_utilization = (
            np.mean([at / makespan for at in self.machine_available_at])
            if makespan > 0
            else 0.0
        )

        metrics = {
            "total_agv_travel_time": total_agv_travel_time,
            "agv_congestion_events": agv_congestion_events,
            "agv_avg_waiting_time": (
                total_agv_waiting_time / len(decisions) if decisions else 0.0
            ),
            "machine_utilization_avg": machine_utilization,
            "agv_idle_time_total": makespan - agv_busy_time,
        }

        return makespan, decisions, metrics


# ============================================================================
# 问题生成
# ============================================================================
def create_benchmark_problem(n_jobs: int, n_machines: int, seed: int = 42) -> List[Job]:
    """
    生成随机的Job Shop问题

    Args:
        n_jobs: 工件数
        n_machines: 机器数
        seed: 随机种子

    Returns:
        工件列表
    """
    np.random.seed(seed)
    jobs = []

    for job_id in range(n_jobs):
        # 每个工件有1-n_machines个工序
        num_operations = np.random.randint(3, min(n_machines + 1, 6))

        # 工序序列（机器ID为0到n_machines-1的随机排列）
        machines = np.random.permutation(n_machines)[:num_operations]

        # 处理时间：5-15个时间单位
        processing_times = np.random.uniform(5, 15, num_operations)

        operations = list(zip(machines, processing_times))
        jobs.append(Job(job_id=f"J{job_id}", operations=operations))

    return jobs


# ============================================================================
# 主实验框架
# ============================================================================
def run_experiment(
    n_jobs: int, n_machines: int, seed: int
) -> Tuple[ExperimentResult, ExperimentResult]:
    """
    在一个问题实例上运行两种调度方案

    Returns:
        (baseline_result, predictor_result)
    """
    # 生成问题
    jobs = create_benchmark_problem(n_jobs, n_machines, seed=seed)

    # 定义机器位置（简化：网格排列）
    machine_positions = [((i % 3) * 10, (i // 3) * 10) for i in range(n_machines)]

    # 方案1: Baseline (不考虑运输时间)
    baseline_scheduler = SimplifiedOrToolsBaseline(n_machines, machine_positions)
    makespan_baseline, decisions_baseline, metrics_baseline = (
        baseline_scheduler.schedule(jobs)
    )

    result_baseline = ExperimentResult(
        experiment_id=f"baseline_J{n_jobs}_M{n_machines}_S{seed}",
        method="baseline",
        n_jobs=n_jobs,
        n_machines=n_machines,
        seed=seed,
        makespan=makespan_baseline,
        total_agv_travel_time=metrics_baseline["total_agv_travel_time"],
        agv_congestion_events=metrics_baseline["agv_congestion_events"],
        agv_avg_waiting_time=metrics_baseline["agv_avg_waiting_time"],
        job_completion_time=makespan_baseline,
        machine_utilization_avg=metrics_baseline["machine_utilization_avg"],
        agv_idle_time_total=metrics_baseline["agv_idle_time_total"],
    )

    # 方案2: With Predictor (考虑运输时间)
    predictor_scheduler = OrToolsWithTravelTimeAwareness(n_machines, machine_positions)
    makespan_predictor, decisions_predictor, metrics_predictor = (
        predictor_scheduler.schedule(jobs)
    )

    result_predictor = ExperimentResult(
        experiment_id=f"predictor_J{n_jobs}_M{n_machines}_S{seed}",
        method="with_predictor",
        n_jobs=n_jobs,
        n_machines=n_machines,
        seed=seed,
        makespan=makespan_predictor,
        total_agv_travel_time=metrics_predictor["total_agv_travel_time"],
        agv_congestion_events=metrics_predictor["agv_congestion_events"],
        agv_avg_waiting_time=metrics_predictor["agv_avg_waiting_time"],
        job_completion_time=makespan_predictor,
        machine_utilization_avg=metrics_predictor["machine_utilization_avg"],
        agv_idle_time_total=metrics_predictor["agv_idle_time_total"],
    )

    return result_baseline, result_predictor


def run_full_experiment(output_dir: str = "./experiment_results") -> pd.DataFrame:
    """
    完整的实验：多个问题规模 × 多个随机种子
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results = []

    # 实验配置
    problem_configs = [
        (5, 3),  # 5 jobs, 3 machines
        (10, 4),  # 10 jobs, 4 machines
        (15, 5),  # 15 jobs, 5 machines
    ]

    n_seeds = 3  # 每个配置运行3次

    total_experiments = len(problem_configs) * n_seeds * 2
    current = 0

    print("=" * 70)
    print("Pre-Experiment: AGV Travel Time Predictor Benefits Validation")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Problem sizes: {problem_configs}")
    print(f"  Seeds per config: {n_seeds}")
    print(f"  Total experiments: {total_experiments}\n")

    for n_jobs, n_machines in problem_configs:
        print(f"\n{'─' * 70}")
        print(f"Problem: {n_jobs} jobs × {n_machines} machines")
        print(f"{'─' * 70}")

        for seed in range(n_seeds):
            print(f"  Seed {seed + 1}/{n_seeds}...", end=" ", flush=True)

            try:
                result_baseline, result_predictor = run_experiment(
                    n_jobs, n_machines, seed=seed
                )
                results.append(result_baseline)
                results.append(result_predictor)

                improvement = (
                    (result_baseline.makespan - result_predictor.makespan)
                    / result_baseline.makespan
                    * 100
                )
                print(
                    f"✓ Baseline: {result_baseline.makespan:.1f}, Predictor: {result_predictor.makespan:.1f} "
                    + f"(Improvement: {improvement:+.1f}%)"
                )

                current += 2
            except Exception as e:
                print(f"✗ Error: {e}")
                current += 2

    # 创建DataFrame
    df = pd.DataFrame([r.to_dict() for r in results])

    # 保存结果
    csv_path = Path(output_dir) / "full_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Full results saved to: {csv_path}")

    # 生成汇总统计
    summary_stats = []
    for n_jobs, n_machines in problem_configs:
        subset = df[(df["n_jobs"] == n_jobs) & (df["n_machines"] == n_machines)]

        baseline_data = subset[subset["method"] == "baseline"]
        predictor_data = subset[subset["method"] == "with_predictor"]

        if len(baseline_data) > 0 and len(predictor_data) > 0:
            baseline_makespan_mean = baseline_data["makespan"].mean()
            predictor_makespan_mean = predictor_data["makespan"].mean()
            improvement = (
                (baseline_makespan_mean - predictor_makespan_mean)
                / baseline_makespan_mean
                * 100
            )

            summary_stats.append(
                {
                    "Problem": f"{n_jobs}×{n_machines}",
                    "Baseline (avg)": f"{baseline_makespan_mean:.2f}",
                    "Predictor (avg)": f"{predictor_makespan_mean:.2f}",
                    "Improvement": f"{improvement:.1f}%",
                    "Congestion (B)": f"{baseline_data['agv_congestion_events'].mean():.1f}",
                    "Congestion (P)": f"{predictor_data['agv_congestion_events'].mean():.1f}",
                }
            )

    summary_df = pd.DataFrame(summary_stats)
    summary_path = Path(output_dir) / "summary_statistics.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"✓ Summary statistics saved to: {summary_path}\n")

    # 打印汇总表格
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print("=" * 70)

    # 生成图表
    generate_visualizations(df, output_dir)

    return df


def generate_visualizations(df: pd.DataFrame, output_dir: str):
    """
    生成对比图表
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 设置美化风格
    sns.set_style("whitegrid")
    plt.rcParams["figure.figsize"] = (14, 5)

    # 图1: Makespan对比
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    problem_labels = df.apply(
        lambda r: f"{int(r['n_jobs'])}×{int(r['n_machines'])}", axis=1
    ).unique()

    # 柱状图: 平均Makespan
    summary_data = []
    for label in problem_labels:
        parts = label.split("×")
        n_jobs, n_machines = int(parts[0]), int(parts[1])
        subset = df[(df["n_jobs"] == n_jobs) & (df["n_machines"] == n_machines)]

        baseline_makespan = subset[subset["method"] == "baseline"]["makespan"].mean()
        predictor_makespan = subset[subset["method"] == "with_predictor"][
            "makespan"
        ].mean()

        summary_data.append(
            {
                "Problem": label,
                "Baseline": baseline_makespan,
                "With Predictor": predictor_makespan,
            }
        )

    summary_df = pd.DataFrame(summary_data)
    x = np.arange(len(summary_df))
    width = 0.35

    axes[0].bar(
        x - width / 2,
        summary_df["Baseline"],
        width,
        label="Baseline",
        color="#FF6B6B",
        alpha=0.8,
    )
    axes[0].bar(
        x + width / 2,
        summary_df["With Predictor"],
        width,
        label="With Predictor",
        color="#4ECDC4",
        alpha=0.8,
    )
    axes[0].set_xlabel("Problem Size (Jobs × Machines)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Makespan", fontsize=11, fontweight="bold")
    axes[0].set_title("Makespan Comparison", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(summary_df["Problem"])
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # 图2: 改进百分比
    improvements = (
        (summary_df["Baseline"] - summary_df["With Predictor"])
        / summary_df["Baseline"]
        * 100
    )
    colors = ["#2ECC71" if x > 0 else "#E74C3C" for x in improvements]

    axes[1].bar(summary_df["Problem"], improvements, color=colors, alpha=0.8)
    axes[1].set_xlabel("Problem Size (Jobs × Machines)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Improvement (%)", fontsize=11, fontweight="bold")
    axes[1].set_title(
        "Makespan Improvement by Considering Travel Time",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].axhline(y=0, color="black", linestyle="-", linewidth=0.8)
    axes[1].grid(axis="y", alpha=0.3)

    # 在柱上标注数值
    for i, (prob, imp) in enumerate(zip(summary_df["Problem"], improvements)):
        axes[1].text(
            i, imp + 1, f"{imp:.1f}%", ha="center", va="bottom", fontweight="bold"
        )

    plt.tight_layout()
    chart_path = output_path / "comparison_results.png"
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    print(f"\n✓ Visualization saved to: {chart_path}")
    plt.close()


# ============================================================================
# 主程序
# ============================================================================


def run_integrated_instance(
    n_jobs: int,
    n_machines: int,
    seed: int,
    max_steps: int = 2000,
    record_heatmap: bool = True,
):
    """
    Run a single integrated instance using GridFactoryEnv + Coordinator (A* route solver).
    Returns two ExperimentResult-like dicts for baseline and predictor placeholders (currently same behavior).
    Optionally wraps env with CongestionHeatmapMonitor for congestion analysis.
    """
    # Create environment configs

    # 创建Pogema GridConfig（包含map参数）
    grid_cfg = GridConfig(
        num_agents=n_machines,  # 用机器数作为AGV数
        size=16,  # 16x16网格
        density=0.2,  # 20%障碍物
        seed=seed,
        max_episode_steps=max_steps,
        obs_radius=5,
        on_target="restart",
    )

    machine_cfg = MachineConfig(num_machines=n_machines, grid_spacing=5, seed=seed)
    job_cfg = JobConfig(num_jobs=n_jobs, seed=seed)

    env = GridFactoryEnv(
        grid_config=grid_cfg,
        machine_config=machine_cfg,
        job_config=job_cfg,
        random_target=False,
    )

    # Wrap with congestion monitor if available
    heatmap_monitor = None
    if record_heatmap and CongestionHeatmapMonitor is not None:
        heatmap_monitor = CongestionHeatmapMonitor(env)
        env = heatmap_monitor

    coord = (
        Coordinator()
    )  # defaults: greedy job solver + astar route solver + random assigner

    obs, info = env.reset(seed=seed)

    timeline = 0
    while timeline < max_steps:
        actions = coord.decide(obs)
        obs, rewards, terminated, truncated, info = env.step(actions)
        timeline += 1

        jobs = (
            env.pogema_env.jobs
            if hasattr(env, "pogema_env")
            else (env.env.pogema_env if hasattr(env, "env") else None)
        )
        if jobs and all(job.is_completed for job in jobs):
            break

    # Collect metrics
    pogema_env = (
        env.pogema_env
        if hasattr(env, "pogema_env")
        else (env.env.pogema_env if hasattr(env, "env") else None)
    )

    jobs = pogema_env.jobs if pogema_env else []
    makespan = max((job.completion_time for job in jobs), default=timeline)

    agv_stats = getattr(pogema_env, "agv_stats", {}) if pogema_env else {}
    total_agv_travel_time = sum(v.get("dist", 0) for v in agv_stats.values())
    agv_idle_time_total = sum(v.get("idle", 0) for v in agv_stats.values())

    # finished transfers
    finished = []
    if pogema_env:
        for lst in getattr(pogema_env, "agv_finished_tasks", []):
            finished.extend(lst)

    waiting_times = [
        t.assign_time - t.create_time
        for t in finished
        if t.assign_time is not None
        and t.create_time is not None
        and t.assign_time >= 0
        and t.create_time >= 0
    ]
    agv_congestion_events = sum(1 for w in waiting_times if w > 0)
    agv_avg_waiting_time = (
        float(sum(waiting_times) / len(waiting_times)) if waiting_times else 0.0
    )

    # Build ExperimentResult objects (reuse the dataclass defined earlier)
    result = ExperimentResult(
        experiment_id=f"integrated_J{n_jobs}_M{n_machines}_S{seed}",
        method="integrated",
        n_jobs=n_jobs,
        n_machines=n_machines,
        seed=seed,
        makespan=makespan,
        total_agv_travel_time=total_agv_travel_time,
        agv_congestion_events=agv_congestion_events,
        agv_avg_waiting_time=agv_avg_waiting_time,
        job_completion_time=makespan,
        machine_utilization_avg=(
            float(
                np.mean(
                    [
                        m.total_work_time / makespan if makespan > 0 else 0.0
                        for m in (pogema_env.machines if pogema_env else [])
                    ]
                )
            )
            if pogema_env
            else 0.0
        ),
        agv_idle_time_total=agv_idle_time_total,
    )

    # Return heatmap monitor if available
    return result, result, heatmap_monitor


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("PRE-EXPERIMENT: AGV TRAVEL TIME PREDICTOR VALIDATION")
    print("=" * 70)

    output_dir = "./experiment_results"

    if ENV_AVAILABLE:
        print(
            "\nRunning integrated experiments using GridFactoryEnv + Coordinator (A* route solver)"
        )
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        results = []
        problem_configs = [(5, 3), (10, 4), (15, 5)]
        n_seeds = 3
        all_heatmap_monitors = []

        for n_jobs, n_machines in problem_configs:
            for seed in range(n_seeds):
                print(
                    f"  Running: {n_jobs} jobs x {n_machines} machines, seed={seed}...",
                    end=" ",
                    flush=True,
                )
                try:
                    res_baseline, res_predictor, heatmap_monitor = (
                        run_integrated_instance(n_jobs, n_machines, seed)
                    )
                    results.append(res_baseline)
                    results.append(res_predictor)
                    if heatmap_monitor is not None:
                        all_heatmap_monitors.append(heatmap_monitor)
                    print("✓")
                except Exception as e:
                    print(f"✗ Error: {e}")

        df = pd.DataFrame([r.to_dict() for r in results])
        csv_path = Path(output_dir) / "full_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n✓ Full results saved to: {csv_path}")
        generate_visualizations(df, output_dir)

        # 生成拥堵热力图
        if all_heatmap_monitors:
            print("\n" + "-" * 70)
            print("Generating Congestion Heatmaps...")
            print("-" * 70)
            for i, monitor in enumerate(all_heatmap_monitors):
                heatmap_subdir = Path(output_dir) / f"heatmap_instance_{i}"
                monitor.generate_heatmap(str(heatmap_subdir))
                stats = monitor.get_congestion_stats()
                print(f"  Instance {i}: {stats}")

    else:
        print(
            "\nGridFactoryEnv not available. Falling back to the lightweight mock runner."
        )
        results_df = run_full_experiment(output_dir=output_dir)

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70 + "\n")
