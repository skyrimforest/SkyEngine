#!/usr/bin/env python3
"""
调试脚本：定位 5/10 Job 未完成的根因
========================================
运行方式:
    docker compose run --rm --no-deps engine python test/env_test/debug_stuck.py
"""

import os, sys
os.environ.setdefault("DATA_DIR", "./dataset")
os.environ.setdefault("SOLVER_JOB", "greedy")
os.environ.setdefault("SOLVER_ROUTE", "astar")
os.environ.setdefault("SOLVER_ASSIGN", "random")
os.environ.setdefault("NUM_AGV", "8")
os.environ.setdefault("NUM_EPOCH", "500")
os.environ.setdefault("SEED", "42")
sys.path.insert(0, ".")

from run import create_env_from_instance
from sky_executor.grid_factory.factory.Component.Coordinator.coordinator import Coordinator

FJSP_INSTANCE = "J10P5M6.json"
MAPF_INSTANCE = "medium-mazes-seed-0000@10-medium-mazes-part1.yaml"

env = create_env_from_instance(FJSP_INSTANCE, MAPF_INSTANCE)
obs, info = env.reset()
coordinator = Coordinator(job_solver="greedy", route_solver="astar", assigner="random")

max_steps = 500
for step in range(max_steps):
    actions = coordinator.decide(obs)
    obs, rewards, terminations, truncations, infos = env.step(actions)
    if terminations.get("job_done"):
        print(f"Episode completed at step {step + 1}")
        break

penv = env.pogema_env

# ============================================================
# 1. 哪些 Job 没完成？
# ============================================================
print("=" * 60)
print("1. Job 完成状态")
print("=" * 60)
for job in penv.jobs:
    status = "DONE" if job.is_completed else "STUCK"
    completion = f"completion_time={job.completion_time}" if job.is_completed else ""
    print(f"  Job {job.job_id}: [{status}] {completion}")
    for op in job.ops:
        print(f"    Op {op.op_id}: status={op.status} "
              f"arrive_machine={op.arrive_machine_at} "
              f"start={op.start_process_at} finish={op.finish_process_at} "
              f"proc_time={op.proc_time} "
              f"assigned_machine={op.assigned_machine}")


# ============================================================
# 2. buffered_tasks 里有什么？
# ============================================================
print("\n" + "=" * 60)
print(f"2. buffered_tasks ({len(penv.buffered_tasks)} tasks)")
print("=" * 60)
for task in penv.buffered_tasks:
    # 检查为什么被 buffer
    job = penv.jobs[task.job_id]
    if task.op_id > 0:
        prev_op = job.ops[task.op_id - 1]
        reason = f"prev_op (Op {task.op_id-1}) status={prev_op.status}"
    else:
        reason = "op_id=0 (should not be buffered!)"
    print(f"  Task {task.task_id}: Job {task.job_id} Op {task.op_id} "
          f"src={task.source} dst={task.destination} "
          f"ready_time={task.ready_time} create_time={task.create_time} "
          f"| {reason}")


# ============================================================
# 3. transfers_to_assign 里有什么？
# ============================================================
print("\n" + "=" * 60)
print(f"3. transfers_to_assign ({len(penv.transfers_to_assign)} tasks)")
print("=" * 60)
for task in penv.transfers_to_assign:
    print(f"  Task {task.task_id}: Job {task.job_id} Op {task.op_id} "
          f"src={task.source} dst={task.destination} "
          f"ready_time={task.ready_time} create_time={task.create_time}")


# ============================================================
# 4. pending_transfers 里有什么？
# ============================================================
print("\n" + "=" * 60)
print(f"4. pending_transfers ({len(penv.pending_transfers)} tasks)")
print("=" * 60)
for task in penv.pending_transfers:
    print(f"  Task {task.task_id}: Job {task.job_id} Op {task.op_id} "
          f"ready_time={task.ready_time}")


# ============================================================
# 5. AGV 当前状态
# ============================================================
print("\n" + "=" * 60)
print("5. AGV 状态")
print("=" * 60)
for idx in range(penv.grid_config.num_agents):
    task = penv.agv_current_task[idx]
    pos = penv.grid.positions_xy[idx]
    if task:
        print(f"  AGV {idx}: pos={pos} CARRYING Task {task.task_id} "
              f"Job {task.job_id} Op {task.op_id} dst={task.destination}")
    else:
        print(f"  AGV {idx}: pos={pos} IDLE")


# ============================================================
# 6. 没完成的 Op 的前序依赖追踪
# ============================================================
print("\n" + "=" * 60)
print("6. 未完成 Job 的依赖链追踪")
print("=" * 60)
for job in penv.jobs:
    if job.is_completed:
        continue
    print(f"\n  --- Job {job.job_id} ---")
    for op in job.ops:
        # 检查是否有对应的 RoutingTask 存在
        in_buffered = any(t.job_id == job.job_id and t.op_id == op.op_id for t in penv.buffered_tasks)
        in_to_assign = any(t.job_id == job.job_id and t.op_id == op.op_id for t in penv.transfers_to_assign)
        in_active = any(t.job_id == job.job_id and t.op_id == op.op_id for t in penv.active_transfers)
        in_finished = any(
            t.job_id == job.job_id and t.op_id == op.op_id
            for agent_tasks in penv.agv_finished_tasks
            for t in agent_tasks
        )
        in_agv = any(
            penv.agv_current_task[i] is not None
            and penv.agv_current_task[i].job_id == job.job_id
            and penv.agv_current_task[i].op_id == op.op_id
            for i in range(penv.grid_config.num_agents)
        )
        # 检查是否在 solver 的 pending 列表中
        solver_pending = []
        if hasattr(coordinator.job_solver, 'transfer_requests'):
            solver_pending = [
                t for t in coordinator.job_solver.transfer_requests
                if t.job_id == job.job_id and t.op_id == op.op_id
            ]

        location = []
        if in_buffered: location.append("BUFFERED")
        if in_to_assign: location.append("TO_ASSIGN")
        if in_active: location.append("ACTIVE")
        if in_finished: location.append("FINISHED(delivered)")
        if in_agv: location.append("IN_AGV")
        if solver_pending: location.append(f"SOLVER_PENDING(ready_time={solver_pending[0].ready_time})")

        print(f"    Op {op.op_id}: status={op.status} "
              f"proc_time={op.proc_time} "
              f"| task_location=[{', '.join(location) if location else 'NOWHERE!'}]")


# ============================================================
# 7. 汇总
# ============================================================
print("\n" + "=" * 60)
print("7. 汇总")
print("=" * 60)
total_ops = sum(len(job.ops) for job in penv.jobs)
finished_ops = sum(1 for job in penv.jobs for op in job.ops if op.status == "FINISHED")
processing_ops = sum(1 for job in penv.jobs for op in job.ops if op.status == "PROCESSING")
pending_ops = sum(1 for job in penv.jobs for op in job.ops if op.status == "PENDING")
print(f"  Total ops: {total_ops}")
print(f"  FINISHED: {finished_ops}")
print(f"  PROCESSING: {processing_ops}")
print(f"  PENDING: {pending_ops}")
print(f"  buffered_tasks: {len(penv.buffered_tasks)}")
print(f"  transfers_to_assign: {len(penv.transfers_to_assign)}")
print(f"  active_transfers: {len(penv.active_transfers)}")
print(f"  pending_transfers: {len(penv.pending_transfers)}")
print(f"  env_timeline: {penv.env_timeline}")
print(f"  solver time_stamp: {coordinator.job_solver.time_stamp}")
print(f"  solver pending transfers: {len(coordinator.job_solver.transfer_requests)}")
print("=" * 60)
