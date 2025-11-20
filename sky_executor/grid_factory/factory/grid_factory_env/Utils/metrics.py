from collections import defaultdict
import numpy as np


def compute_jss_metrics(operations, job_deadlines=None, job_release=None):
    """
    operations: list of dict with keys:
        job_id, op_id, machine_id, start_time, finish_time, proc_time
    """

    # ====== 数据整理 ======
    job_finish = defaultdict(float)
    job_start = defaultdict(lambda: float("inf"))
    machine_busy = defaultdict(float)

    makespan = 0

    for op in operations:
        j = op["job_id"]
        m = op["machine_id"]
        st = op["start_time"]
        ft = op["finish_time"]

        job_finish[j] = max(job_finish[j], ft)
        job_start[j] = min(job_start[j], st)
        machine_busy[m] += op["proc_time"]
        makespan = max(makespan, ft)

    # ====== FlowTime ======
    total_flow_time = 0
    mean_flow_time = 0
    n_jobs = len(job_finish)

    for j in job_finish:
        r = job_release[j] if job_release else 0
        total_flow_time += job_finish[j] - r

    mean_flow_time = total_flow_time / n_jobs

    # ====== Tardiness ======
    total_tardiness = 0
    max_tardiness = 0

    if job_deadlines:
        for j in job_finish:
            d = job_deadlines[j]
            T = max(0, job_finish[j] - d)
            total_tardiness += T
            max_tardiness = max(max_tardiness, T)

    # ====== Machine Utilization ======
    machine_util = {}
    for m in machine_busy:
        machine_util[m] = machine_busy[m] / makespan

    avg_machine_util = np.mean(list(machine_util.values()))

    # ====== 输出 ======
    return {
        "makespan": makespan,
        "total_flow_time": total_flow_time,
        "mean_flow_time": mean_flow_time,
        "total_tardiness": total_tardiness,
        "max_tardiness": max_tardiness,
        "machine_utilization": machine_util,
        "avg_machine_utilization": float(avg_machine_util),
    }
