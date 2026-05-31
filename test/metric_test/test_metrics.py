#!/usr/bin/env python3
"""
Phase 2: 指标 (Metrics) 正确性验证
=====================================
覆盖 verification_plan 2.1 ~ 2.3

运行方式:
    cd /data1/home/wuhao/project/finalpro/SkyEngine
    python test/metric_test/test_metrics.py

预期输出: 每个检查项打印 PASS/FAIL, 最后汇总
"""

import os
import sys

os.environ.setdefault("DATA_DIR", "./dataset")
os.environ.setdefault("SOLVER_JOB", "greedy")
os.environ.setdefault("SOLVER_ROUTE", "astar")
os.environ.setdefault("SOLVER_ASSIGN", "random")
os.environ.setdefault("NUM_AGV", "4")
os.environ.setdefault("NUM_EPOCH", "256")
os.environ.setdefault("SEED", "42")

sys.path.insert(0, ".")

from run import create_env_from_instance
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

results = []


def check(name: str, condition: bool, detail: str = ""):
    tag = "PASS" if condition else "FAIL"
    msg = f"  [{tag}] {name}"
    if detail:
        msg += f"  -- {detail}"
    print(msg)
    results.append((name, condition))


# ── 运行完整 episode ──
FJSP_INSTANCE = "J10P5M6.json"
MAPF_INSTANCE = "medium-mazes-seed-0000@10-medium-mazes-part1.yaml"

env = create_env_from_instance(FJSP_INSTANCE, MAPF_INSTANCE)
obs, info = env.reset()
coordinator = Coordinator(job_solver="greedy", route_solver="astar", assigner="random")

max_steps = int(os.environ.get("NUM_EPOCH", 256))
all_step_metrics = []

for step in range(max_steps):
    actions = coordinator.decide(obs)
    obs, rewards, terminations, truncations, infos = env.step(actions)

    m = infos.get('metrics', {})
    all_step_metrics.append(dict(m))

    if terminations.get("job_done"):
        print(f"  Episode completed at step {step + 1}")
        break

summary = env.metrics_hub.get_episode_summary()

# ============================================================
# 2.1 Coupling Metrics
# ============================================================
print("=" * 60)
print("Phase 2.1: Coupling Metrics")
print("=" * 60)

# transport_delay_ratio
delay_ratios = [m.get('transport_delay_ratio', 0) for m in all_step_metrics if m.get('transport_delay_ratio', 0) != 0]
avg_delay = sum(delay_ratios) / len(delay_ratios) if delay_ratios else 0
print(f"  transport_delay_ratio: avg={avg_delay:.4f}, samples={len(delay_ratios)}")

check("transport_delay_ratio 非负 (所有步)", all(v >= 0 for v in delay_ratios) if delay_ratios else True,
      f"min={min(delay_ratios) if delay_ratios else 0:.4f}")
check("transport_delay_ratio 有非零值 (episode 有运输)", len(delay_ratios) > 0,
      "如果 FAIL 说明没有完成的 transport，检查 assigner")

# ── BFS vs actual 验证 ──
from sky_executor.grid_factory.factory.Metrics.collectors.coupling import _get_bfs_cache
bfs_cache = _get_bfs_cache(env.pogema_env)

bfs_check_count = 0
bfs_errors = []
for agent_tasks in env.pogema_env.agv_finished_tasks:
    for task in agent_tasks:
        if task.source and task.destination:
            bfs_dist = bfs_cache.get(tuple(task.source), {}).get(tuple(task.destination), 0)
            actual = task.finish_time - task.assign_time if task.finish_time >= 0 and task.assign_time >= 0 else 0
            if bfs_dist > 0:
                bfs_check_count += 1
                if actual < bfs_dist:
                    bfs_errors.append(
                        f"task {task.task_id}: actual({actual}) < bfs({bfs_dist}) "
                        f"src={task.source} dst={task.destination}")

check("actual >= bfs_shortest 对所有完成的 transport", len(bfs_errors) == 0,
      f"checked {bfs_check_count} tasks, {len(bfs_errors)} violations"
      + (f": {bfs_errors[:2]}" if bfs_errors else ""))

# ── BFS 缓存非空 ──
check("BFS cache 非空", len(bfs_cache) > 0, f"entries={len(bfs_cache)}")

# machine_waiting_for_inbound_transfer_ratio
inbound_ratios = [m.get('machine_waiting_for_inbound_transfer_ratio', 0) for m in all_step_metrics]
check("machine_waiting_inbound_ratio ∈ [0, 1]",
      all(0 <= v <= 1.01 for v in inbound_ratios),
      f"range=[{min(inbound_ratios):.3f}, {max(inbound_ratios):.3f}]")

# ── active_destinations 逻辑验证 ──
# 最终步检查：所有 active_transfers 应为空
check("最终步 active_transfers 为空", len(env.pogema_env.active_transfers) == 0,
      f"active_transfers={len(env.pogema_env.active_transfers)}")


# ============================================================
# 2.2 FJSP Metrics
# ============================================================
print("\n" + "=" * 60)
print("Phase 2.2: FJSP Metrics")
print("=" * 60)

# machine_utilization
utilizations = [m.get('machine_utilization', 0) for m in all_step_metrics]
check("machine_utilization ∈ [0, 1]",
      all(0 <= v <= 1.01 for v in utilizations),
      f"final={utilizations[-1]:.4f}")

# 单独验证：手动计算 machine_utilization
machines = env.pogema_env.machines
total_work = sum(m.total_work_time for m in machines)
n_machines = len(machines)
t_final = env.pogema_env.env_timeline
manual_util = total_work / (n_machines * max(t_final, 1))
check(f"machine_utilization 手动验证 ({manual_util:.4f} ≈ {utilizations[-1]:.4f})",
      abs(manual_util - utilizations[-1]) < 0.05,
      f"manual={manual_util:.4f}, reported={utilizations[-1]:.4f}")

# operation_queue_waiting_time_mean
queue_waits = [m.get('operation_queue_waiting_time_mean', 0) for m in all_step_metrics]
check("operation_queue_waiting_time_mean >= 0",
      all(v >= 0 for v in queue_waits),
      f"final={queue_waits[-1]:.2f}")

# 手动验证 queue wait
manual_waits = []
for job in env.pogema_env.jobs:
    for op in job.ops:
        if op.arrive_machine_at >= 0 and op.start_process_at >= 0:
            wait = op.start_process_at - op.arrive_machine_at
            if wait > 0:
                manual_waits.append(wait)
manual_mean = sum(manual_waits) / len(manual_waits) if manual_waits else 0
check(f"queue_wait_mean 手动验证 ({manual_mean:.2f})",
      abs(manual_mean - queue_waits[-1]) < 1.0,
      f"manual={manual_mean:.2f}, reported={queue_waits[-1]:.2f}")

# machine_load_variance
load_vars = [m.get('machine_load_variance', 0) for m in all_step_metrics]
check("machine_load_variance >= 0", all(v >= 0 for v in load_vars),
      f"final={load_vars[-1]:.2f}")

# machine_non_processing_time_mean
non_proc = [m.get('machine_non_processing_time_mean', 0) for m in all_step_metrics]
check("machine_non_processing_time_mean >= 0", all(v >= 0 for v in non_proc),
      f"final={non_proc[-1]:.2f}")


# ============================================================
# 2.3 MAPF Metrics
# ============================================================
print("\n" + "=" * 60)
print("Phase 2.3: MAPF Metrics")
print("=" * 60)

# swap_conflict_count
swap_counts = [m.get('swap_conflict_count', 0) for m in all_step_metrics]
check("swap_conflict_count >= 0", all(v >= 0 for v in swap_counts),
      f"total={sum(swap_counts)}")
total_swaps = sum(swap_counts)
print(f"  Total swap conflicts: {total_swaps}")

# tasked_stationary_count
stationary_counts = [m.get('tasked_stationary_count', 0) for m in all_step_metrics]
check("tasked_stationary_count >= 0", all(v >= 0 for v in stationary_counts),
      f"max_step={max(stationary_counts)}")

# agv_loaded_utilization
loaded_utils = [m.get('agv_loaded_utilization', 0) for m in all_step_metrics]
check("agv_loaded_utilization ∈ [0, 1]",
      all(0 <= v <= 1.01 for v in loaded_utils),
      f"final={loaded_utils[-1]:.4f}")

# 手动验证 loaded_utilization
agv_stats = env.pogema_env.agv_stats
total_loaded = sum(s['loaded'] for s in agv_stats.values())
total_all = sum(s['loaded'] + s['empty'] + s['idle'] for s in agv_stats.values())
manual_loaded_util = total_loaded / max(total_all, 1)
check(f"agv_loaded_util 手动验证 ({manual_loaded_util:.4f} ≈ {loaded_utils[-1]:.4f})",
      abs(manual_loaded_util - loaded_utils[-1]) < 0.05,
      f"manual={manual_loaded_util:.4f}, reported={loaded_utils[-1]:.4f}")

# agv_busy_utilization
busy_utils = [m.get('agv_busy_utilization', 0) for m in all_step_metrics]
check("agv_busy_utilization ∈ [0, 1]",
      all(0 <= v <= 1.01 for v in busy_utils),
      f"final={busy_utils[-1]:.4f}")

# AGV stats 总时间一致
check("loaded + busy 都 ≤ 1",
      all(u <= b + 0.01 for u, b in zip(loaded_utils, busy_utils)))

# travel_time & waiting_time
travel_total = sum(m.get('agv_travel_time_total', 0) for m in all_step_metrics)
waiting_total = sum(m.get('agv_waiting_time_total', 0) for m in all_step_metrics)
print(f"  AGV travel_time_total (final step): {all_step_metrics[-1].get('agv_travel_time_total', 0)}")
print(f"  AGV waiting_time_total (final step): {all_step_metrics[-1].get('agv_waiting_time_total', 0)}")


# ============================================================
# 2.4 Episode Summary 指标
# ============================================================
print("\n" + "=" * 60)
print("Phase 2.4: Episode Summary")
print("=" * 60)

print("  Episode Summary:")
for k, v in summary.items():
    print(f"    {k}: {v}")

check("full_makespan > 0", summary.get('full_makespan', 0) > 0,
      f"full_makespan={summary.get('full_makespan')}")
check("success_rate ∈ [0, 1]", 0 <= summary.get('success_rate', -1) <= 1.01,
      f"success_rate={summary.get('success_rate')}")
check("completed_makespan <= full_makespan",
      summary.get('completed_makespan', 0) <= summary.get('full_makespan', float('inf')))


# ============================================================
# 汇总
# ============================================================
print("\n" + "=" * 60)
total = len(results)
passed = sum(1 for _, ok in results if ok)
failed = total - passed
print(f"Phase 2 Summary: {passed}/{total} PASS, {failed} FAIL")
if failed:
    print("FAILED checks:")
    for name, ok in results:
        if not ok:
            print(f"  - {name}")
print("=" * 60)
