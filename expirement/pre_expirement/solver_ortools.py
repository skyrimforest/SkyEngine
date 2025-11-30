'''
@Project ：SkyEngine 
@File    ：solver_ortools.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/30 19:17
'''
# 需要使用到我们自己的job_solver模块了,这里先参考一下

from ortools.sat.python import cp_model
import numpy as np

# JOB SHOP的约束：
    # 每个工序（operation）必须依序执行
    # 每个工序只能在指定机器上执行
    # 两个 consecutive operations 之间，你加入了“运输时间”，比如 AGV 运输或机器之间移动的延迟
    # 所有机器不能同时干两个工序
    # 最终目标是 使全部 job 完成的时间（makespan）最小

# ✔ 是的，经典 JSSP 中 machine 固定
# ✔ processing time 固定
# ✔ 整个问题的复杂性 100% 来自资源竞争（machine contention）

def build_and_solve(instance, predicted_transport, time_limit=30, workers=8):
    """
    instance: 从 JSON 读的字典 {"jobs": [...], "num_machines": ...}
    predicted_transport: dict[(j,i)->value] 预测的运输时间
    """
    jobs = instance["jobs"]
    num_machines = instance["num_machines"]

    model = cp_model.CpModel()

    # 定义 interval
    all_tasks = {}
    machine_to_intervals = {m: [] for m in range(num_machines)}
    horizon = sum(op["proc_time"] for job in jobs for op in job) \
              + sum(predicted_transport.values())

    for j, job in enumerate(jobs):
        for i, op in enumerate(job):
            start = model.NewIntVar(0, horizon, f"S_j{j}_o{i}")
            end = model.NewIntVar(0, horizon, f"E_j{j}_o{i}")
            dur = op["proc_time"]
            interval = model.NewIntervalVar(start, dur, end, f"I_j{j}_o{i}")
            all_tasks[(j,i)] = (start, dur, end, interval)
            machine_to_intervals[ op["machine"] ].append(interval)

    # 机器 no-overlap
    for m, intervals in machine_to_intervals.items():
        model.AddNoOverlap(intervals)

    # precedence + transport lag
    for j, job in enumerate(jobs):
        for i in range(len(job)-1):
            print(j, i, predicted_transport.get((j, i), 0))
            _, _, end_i, _ = all_tasks[(j,i)]
            start_next, _, _, _ = all_tasks[(j,i+1)]
            lag = predicted_transport.get((j,i), 0)
            model.Add(end_i + lag <= start_next)

    # makespan
    makespan = model.NewIntVar(0, horizon, "makespan")
    model.AddMaxEquality(makespan, [all_tasks[(j,len(job)-1)][2] for j, job in enumerate(jobs)])
    model.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers

    status = solver.Solve(model)

    return {
        "status": status,
        "makespan": solver.Value(makespan),
        "runtime": solver.WallTime(),
    }

