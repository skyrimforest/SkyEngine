#!/usr/bin/env python3
"""
追踪 step 200+ 的 AGV 状态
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

    # Step 215-230 详细追踪
    if 215 <= step <= 230:
        print(f"\n--- STEP {step+1} ---")
        for idx in range(penv.grid_config.num_agents):
            task = penv.agv_current_task[idx]
            pos = tuple(penv.grid.positions_xy[idx])
            fin = tuple(penv.grid.finishes_xy[idx])
            active = penv.grid.is_active[idx]
            if task:
                print(f"  AGV {idx}: pos={pos} dst={task.destination} "
                      f"fin={fin} active={active} match={pos==task.destination}")
            else:
                print(f"  AGV {idx}: pos={pos} fin={fin} active={active} IDLE")
        print(f"  buffered_tasks={len(penv.buffered_tasks)} "
              f"transfers_to_assign={len(penv.transfers_to_assign)} "
              f"active_transfers={len(penv.active_transfers)}")

    # Step 495-500 详细追踪
    if 495 <= step:
        print(f"\n--- STEP {step+1} ---")
        for idx in range(penv.grid_config.num_agents):
            task = penv.agv_current_task[idx]
            pos = tuple(penv.grid.positions_xy[idx])
            fin = tuple(penv.grid.finishes_xy[idx])
            active = penv.grid.is_active[idx]
            if task:
                print(f"  AGV {idx}: pos={pos} dst={task.destination} "
                      f"fin={fin} active={active} match={pos==task.destination}")
            else:
                print(f"  AGV {idx}: pos={pos} fin={fin} active={active} IDLE")

    if terminations.get("job_done"):
        print(f"Episode completed at step {step + 1}")
        break
