#!/usr/bin/env python3
"""
精确追踪 AGV 交付流程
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

    penv = env.pogema_env

    # 检查是否有 AGV 在目标位置但仍 carrying
    for idx in range(penv.grid_config.num_agents):
        task = penv.agv_current_task[idx]
        if task is not None:
            agv_pos = tuple(penv.grid.positions_xy[idx])
            # 只在 AGV 接近目标或已到目标时打印
            if agv_pos == task.destination:
                print(f"  STEP {step+1}: AGV {idx} AT DEST! pos={agv_pos} dst={task.destination} "
                      f"active={penv.grid.is_active[idx]} "
                      f"finishes_xy={tuple(penv.grid.finishes_xy[idx])}")
                # 检查 hash_machines
                m = penv.hash_machines.get(task.destination, None)
                print(f"    hash_machines lookup: {'FOUND machine ' + str(m.id) if m else 'NOT FOUND!'}")
                print(f"    hash_machines keys: {list(penv.hash_machines.keys())[:5]}...")
                print(f"    task.destination type: {type(task.destination)}, value={task.destination}")
                print(f"    agv_pos type: {type(agv_pos)}, value={agv_pos}")
                print(f"    match: {agv_pos == task.destination}")

    if terminations.get("job_done"):
        print(f"Episode completed at step {step + 1}")
        break

# 最终状态
penv = env.pogema_env
print("\n=== FINAL STATE ===")
for idx in range(penv.grid_config.num_agents):
    task = penv.agv_current_task[idx]
    pos = tuple(penv.grid.positions_xy[idx])
    if task:
        print(f"AGV {idx}: pos={pos} dst={task.destination} match={pos==task.destination}")
    else:
        print(f"AGV {idx}: pos={pos} IDLE")
