#!/usr/bin/env python3
"""
Phase 1: 系统正确性验证 — Episode 生命周期 & 时序 & 数据流
=============================================================
覆盖 verification_plan 1.1 ~ 1.4

运行方式:
    cd /data1/home/wuhao/project/finalpro/SkyEngine
    python test/env_test/test_lifecycle.py

预期输出: 每个检查项打印 PASS/FAIL, 最后汇总
"""

import os
import sys

# ── 环境变量 ──────────────────────────────────────────────
os.environ.setdefault("DATA_DIR", "./dataset")
os.environ.setdefault("SOLVER_JOB", "greedy")
os.environ.setdefault("SOLVER_ROUTE", "astar")
os.environ.setdefault("SOLVER_ASSIGN", "random")
os.environ.setdefault("NUM_AGV", "4")
os.environ.setdefault("NUM_EPOCH", "500")
os.environ.setdefault("SEED", "42")

sys.path.insert(0, ".")

from run import create_env_from_instance
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

# ── 检查辅助 ─────────────────────────────────────────────
results = []


def check(name: str, condition: bool, detail: str = ""):
    tag = "PASS" if condition else "FAIL"
    msg = f"  [{tag}] {name}"
    if detail:
        msg += f"  -- {detail}"
    print(msg)
    results.append((name, condition))


# ============================================================
# 1.1 Episode 生命周期完整性
# ============================================================
print("=" * 60)
print("Phase 1.1: Episode 生命周期完整性")
print("=" * 60)

FJSP_INSTANCE = "J10P5M6.json"
MAPF_INSTANCE = "medium-mazes-seed-0000@10-medium-mazes-part1.yaml"

env = create_env_from_instance(FJSP_INSTANCE, MAPF_INSTANCE)
obs, info = env.reset()

# 检查 reset 返回
check("obs 包含三个 observation", all(k in obs for k in ["job_observation", "task_observation", "agent_observation"]))
check("job_observation 非空", bool(obs.get("job_observation")))
check("task_observation 非空", bool(obs.get("task_observation")))
check("agent_observation 非空", bool(obs.get("agent_observation")))

# 创建 Coordinator
coordinator = Coordinator(
    job_solver="greedy",
    route_solver="astar",
    assigner="random",
)

# ── 运行完整 episode ──
max_steps = int(os.environ.get("NUM_EPOCH", 500))
last_step = 0
exception_raised = False
job_done = False
stationary_long = 0  # 连续 stationary 计数

try:
    for step in range(max_steps):
        actions = coordinator.decide(obs)
        obs, rewards, terminations, truncations, infos = env.step(actions)
        last_step = step

        # 检查五元组
        check(f"step() 返回五元组 (step={step})",
              obs is not None and rewards is not None
              and terminations is not None and truncations is not None
              and infos is not None,
              f"types: obs={type(obs).__name__}")

        # 检查 AGV 卡死（连续 > 30 步有任务不动）
        m = infos.get('metrics', {})
        stationary = m.get('tasked_stationary_count', 0)
        if stationary > 0 and step > 30:
            stationary_long += 1
        else:
            stationary_long = 0

        if terminations.get("job_done"):
            job_done = True
            print(f"  Episode completed at step {step + 1}")
            break

        if step < 3:  # 只检查前几步
            check(f"step({step}) 不抛异常", True)
except Exception as e:
    exception_raised = True
    check("step() 不抛异常", False, str(e))

check("step() 全程无异常", not exception_raised)
check("Episode 正常终止 (job_done=True)", job_done,
      f"last_step={last_step}, max_steps={max_steps}")

# ── Job 完成检查 ──
all_jobs = env.pogema_env.jobs
completed_jobs = [j for j in all_jobs if j.is_completed]
check(f"所有 Job 完成 ({len(completed_jobs)}/{len(all_jobs)})",
      len(completed_jobs) == len(all_jobs))

# ── 工序顺序检查 ──
op_order_ok = True
for job in all_jobs:
    for op in job.ops:
        if op.status == "FINISHED" and op.finish_process_at < op.start_process_at:
            op_order_ok = False
            print(f"    [WARN] Job {job.job_id} Op {op.op_id}: start={op.start_process_at} > finish={op.finish_process_at}")
check("所有已完成工序 start <= finish", op_order_ok)

# ── 长时间 stationary 警告 ──
if stationary_long > 50:
    check("AGV 无卡死 (>50步连续有任务不动)", False, f"连续 stationary {stationary_long} 步")
else:
    check("AGV 无卡死 (>50步连续有任务不动)", True)

# ── buffered_tasks 不应无限增长 ──
buffered = len(env.pogema_env.buffered_tasks)
check(f"buffered_tasks 无积压", buffered == 0 or buffered < len(all_jobs) * 3,
      f"buffered_tasks={buffered}")


# ============================================================
# 1.2 时序正确性
# ============================================================
print("\n" + "=" * 60)
print("Phase 1.2: 时序正确性")
print("=" * 60)

ts_errors = []

# RoutingTask 时间戳
for agent_idx, agent_tasks in enumerate(env.pogema_env.agv_finished_tasks):
    for task in agent_tasks:
        if task.create_time < 0:
            ts_errors.append(f"AGV {agent_idx} task {task.task_id}: create_time={task.create_time} < 0")
        if task.assign_time >= 0 and task.assign_time < task.create_time:
            ts_errors.append(f"AGV {agent_idx} task {task.task_id}: assign({task.assign_time}) < create({task.create_time})")
        if task.finish_time >= 0 and task.finish_time < task.assign_time:
            ts_errors.append(f"AGV {agent_idx} task {task.task_id}: finish({task.finish_time}) < assign({task.assign_time})")

check("RoutingTask: create_time >= 0", not any("< 0" in e for e in ts_errors))
check("RoutingTask: create <= assign <= finish", len(ts_errors) == 0,
      f"{len(ts_errors)} errors" + (f": {ts_errors[:3]}" if ts_errors else ""))

# Operation 时间戳
op_ts_errors = []
for job in all_jobs:
    for op in job.ops:
        if op.status == "FINISHED":
            if op.finish_process_at < op.start_process_at:
                op_ts_errors.append(f"Job {op.job_id} Op {op.op_id}: finish({op.finish_process_at}) < start({op.start_process_at})")
            if op.arrive_machine_at >= 0 and op.start_process_at < op.arrive_machine_at:
                op_ts_errors.append(f"Job {op.job_id} Op {op.op_id}: start({op.start_process_at}) < arrive({op.arrive_machine_at})")

check("Operation: arrive <= start <= finish", len(op_ts_errors) == 0,
      f"{len(op_ts_errors)} errors" + (f": {op_ts_errors[:3]}" if op_ts_errors else ""))

# env_timeline 单调递增
check("env_timeline 最终值合理", env.env_timeline > 0 and env.env_timeline <= max_steps + 1,
      f"env_timeline={env.env_timeline}")

# 加工时间匹配
# 注意: machine_process 在 process_time==0 时设 start, 在 process_time>=proc_time 时设 finish
# 所以 finish - start = proc_time - 1 (加工了 proc_time 步, 但时间戳差 proc_time-1)
proc_errors = []
for job in all_jobs:
    for op in job.ops:
        if op.status == "FINISHED" and op.start_process_at >= 0 and op.finish_process_at >= 0:
            actual_steps = op.finish_process_at - op.start_process_at + 1  # 加工步数
            if op.proc_time > 0 and actual_steps != op.proc_time:
                proc_errors.append(
                    f"Job {op.job_id} Op {op.op_id}: steps={actual_steps} != proc_time={op.proc_time}")

check("加工步数 = proc_time", len(proc_errors) == 0,
      f"{len(proc_errors)} mismatches" + (f": {proc_errors[:3]}" if proc_errors else ""))

# ── 打印一个 Job 全生命周期时间线示例 ──
print("\n  --- Job lifecycle example (first completed job) ---")
for job in all_jobs:
    if job.is_completed:
        for op in job.ops:
            print(f"    Job {job.job_id} Op {op.op_id}: "
                  f"arrive_machine={op.arrive_machine_at} "
                  f"start_process={op.start_process_at} "
                  f"finish_process={op.finish_process_at} "
                  f"proc_time={op.proc_time}")
        break


# ============================================================
# 1.3 数据流完整性
# ============================================================
print("\n" + "=" * 60)
print("Phase 1.3: 数据流完整性 (三层级联)")
print("=" * 60)

# 重新创建环境做单步检查
env2 = create_env_from_instance(FJSP_INSTANCE, MAPF_INSTANCE)
obs2, info2 = env2.reset()
coordinator2 = Coordinator(job_solver="greedy", route_solver="astar", assigner="random")

actions2 = coordinator2.decide(obs2)
check("coordinator.decide() 返回三个 action key",
      all(k in actions2 for k in ["job_actions", "agent_actions", "assign_actions"]))

job_act = actions2.get("job_actions", {})
assign_act = actions2.get("assign_actions", {})
check("job_actions 包含 transfer_requests", "transfer_requests" in job_act,
      f"keys={list(job_act.keys())}")

transfer_reqs = job_act.get("transfer_requests", [])
check("transfer_requests 数量合理 (>= 1)", len(transfer_reqs) >= 1,
      f"count={len(transfer_reqs)}")

# 检查 assign_actions
assignments = assign_act.get("assignments", {})
pending = assign_act.get("pending_transfers", [])
num_agv = int(os.environ.get("NUM_AGV", 4))
check("assignments 的 agv_id 在合法范围",
      all(0 <= aid < num_agv for aid in assignments.keys()) if assignments else True,
      f"keys={list(assignments.keys())}")
check("pending_transfers 是列表", isinstance(pending, list))


# ============================================================
# 1.4 Machine 加工逻辑
# ============================================================
print("\n" + "=" * 60)
print("Phase 1.4: Machine 加工逻辑")
print("=" * 60)

machines = env.pogema_env.machines
total_ops_processed = sum(m.processed_ops_count for m in machines)
total_ops = sum(len(job.ops) for job in all_jobs)

check(f"Machine 累计加工工序数 = 总工序数 ({total_ops_processed}/{total_ops})",
      total_ops_processed == total_ops if job_done else total_ops_processed <= total_ops,
      f"processed={total_ops_processed}, total={total_ops}")

# 检查 input_queue 最终都清空
queues_ok = all(not getattr(m, 'input_queue', []) for m in machines)
check("所有 Machine input_queue 最终为空", queues_ok)

# 检查 activated_machines
activated = env.pogema_env.activated_machines
check("activated_machines 最终为空或只有未完成任务", len(activated) == 0 if job_done else True,
      f"activated_machines count={len(activated)}")

# 检查 history_ops 完整性
history_ok = True
for m in machines:
    if m.processed_ops_count != len(m.history_ops):
        history_ok = False
        break
check("processed_ops_count == len(history_ops) 对所有机器", history_ok)

# ── 打印 Machine 摘要 ──
print("\n  --- Machine summary ---")
for m in machines:
    work_ratio = m.total_work_time / max(env.env_timeline, 1)
    print(f"    Machine {m.id}: work_time={m.total_work_time} "
          f"util={work_ratio:.2%} "
          f"processed={m.processed_ops_count} "
          f"history={len(m.history_ops)}")


# ============================================================
# 1.5 AGV Stats 一致性
# ============================================================
print("\n" + "=" * 60)
print("Phase 1.5: AGV Stats 一致性")
print("=" * 60)

agv_stats = env.pogema_env.agv_stats
agv_ok = True
for idx in sorted(agv_stats.keys()):
    s = agv_stats[idx]
    total = s['loaded'] + s['empty'] + s['idle']
    # env_timeline 在 pogema_env 层面 +1，在 grid_factory_env 层面也 +1
    # 但 task_step 和 move_agents 都在 step 内，所以 timeline 应该等于总步数
    expected = env.pogema_env.env_timeline
    match = total == expected
    if not match:
        agv_ok = False
    check(f"AGV {idx}: loaded+empty+idle={total} == env_timeline={expected}",
          match,
          f"loaded={s['loaded']} empty={s['empty']} idle={s['idle']}")

check("所有 AGV stats 一致", agv_ok)


# ============================================================
# 汇总
# ============================================================
print("\n" + "=" * 60)
total = len(results)
passed = sum(1 for _, ok in results if ok)
failed = total - passed
print(f"Phase 1 Summary: {passed}/{total} PASS, {failed} FAIL")
if failed:
    print("FAILED checks:")
    for name, ok in results:
        if not ok:
            print(f"  - {name}")
print("=" * 60)
