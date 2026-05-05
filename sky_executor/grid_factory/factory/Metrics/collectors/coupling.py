"""
耦合指标采集（核心 motivation 指标）：
- transport_delay_ratio: 运输延迟比 = (actual - shortest) / shortest
- transport_blocking_delay_mean: 运输绝对延迟均值（时间步）
- machine_waiting_for_inbound_transfer_ratio: 当前被 AGV 饿住的机器占比（每步快照）

注：operation_queue_waiting_time_mean 已统一由 fjsp.py 采集，此处不再重复。
"""


def _mean(values: list) -> float:
    return sum(values) / len(values) if values else 0.0


def _manhattan(a, b) -> int:
    if a is None or b is None:
        return 0
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def collect(penv, t: int) -> dict:
    """
    Parameters
    ----------
    penv : PogemaLifeLongWithAssign
    t : int — 当前 env_timeline
    """
    # --- Transport Delay ---
    # 注意：shortest 使用曼哈顿距离，在有障碍地图上偏乐观（小于真实最短路），
    # 因此 delay 会被系统性高估。如需更精确，应改用 BFS/A* 在网格上计算无冲突最短路。
    # 此外 actual = finish_time - assign_time 包含 AGV 空驶接货时间，
    # 真正的运输延迟仅是 source → destination 段。
    delay_ratios = []
    delay_absolutes = []
    for agent_tasks in penv.agv_finished_tasks:
        for task in agent_tasks:
            if (task.create_time is not None and task.finish_time is not None
                    and task.assign_time is not None
                    and task.create_time >= 0 and task.finish_time >= 0
                    and task.assign_time >= 0):
                actual = task.finish_time - task.assign_time
                shortest = _manhattan(task.source, task.destination)
                if shortest > 0:
                    delay_ratios.append((actual - shortest) / shortest)
                    delay_absolutes.append(actual - shortest)

    # --- Machine Waiting for Inbound Transfer ---
    # 每步统计：当前空闲 + 无队列 + 有 AGV 正在送往该机器 的机器数 / 总机器数
    # 历史平均值即为累积饥饿比率
    machines = penv.machines
    active_destinations = set()
    for task in penv.active_transfers:
        if task.destination is not None:
            active_destinations.add(tuple(task.destination))

    waiting_count = 0
    for m in machines:
        if (m.current_op is None
                and (not hasattr(m, 'input_queue') or not m.input_queue)
                and tuple(m.location) in active_destinations):
            waiting_count += 1

    return {
        "transport_delay_ratio": _mean(delay_ratios),
        "transport_blocking_delay_mean": _mean(delay_absolutes),
        "machine_waiting_for_inbound_transfer_ratio": waiting_count / max(len(machines), 1),
    }


def episode_summary(penv) -> dict:
    """Episode 结束后的汇总指标"""
    t = getattr(penv, 'env_timeline', 0)
    jobs = penv.jobs
    completed = [j for j in jobs if getattr(j, 'is_completed', False)]
    completion_times = [j.completion_time for j in completed if j.completion_time > 0]

    # completed_makespan: 最后一个完成 job 的完成时间（仅统计已完成的）
    completed_makespan = max(completion_times) if completion_times else 0

    # full_makespan: 所有 job 都完成时等于 completed_makespan，
    # 否则用当前 episode 时间（代表未全部完成时的实际跨度）
    all_completed = len(completed) == len(jobs) and len(jobs) > 0
    full_makespan = completed_makespan if all_completed else t

    success_rate = len(completed) / max(len(jobs), 1)

    return {
        "completed_makespan": completed_makespan,
        "full_makespan": full_makespan,
        "success_rate": success_rate,
        "job_completion_rate": success_rate,
    }
