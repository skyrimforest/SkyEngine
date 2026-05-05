"""
MAPF 侧指标采集：
- swap_conflict_count: AGV 交换位置冲突数（edge swap conflict）
- tasked_stationary_count: 有任务但未移动的 AGV 数（含到达目标、等待等多种原因）
- agv_loaded_utilization: AGV 载货行驶时间占比（有效运输效率）
- agv_busy_utilization: AGV 非空闲时间占比（载货 + 空驶）
- agv_travel_time_total: 总行驶时间（loaded + empty）
- agv_waiting_time_total: 总空闲时间
"""


def collect(penv, t: int, prev_positions) -> dict:
    """
    Parameters
    ----------
    penv : PogemaLifeLongWithAssign
    t : int — 当前 env_timeline
    prev_positions : list[tuple] | None — 上一步各 AGV 的位置
    """
    num_agents = penv.grid_config.num_agents
    positions = [tuple(p) for p in penv.grid.positions_xy]

    swap_conflict_count = 0
    tasked_stationary_count = 0

    if prev_positions is not None:
        for i in range(num_agents):
            for j in range(i + 1, num_agents):
                # 两 AGV 交换位置 = edge swap conflict
                if prev_positions[i] == positions[j] and prev_positions[j] == positions[i]:
                    swap_conflict_count += 1
            # 有任务但没动 — 不严格等于 blocking，
            # 可能已到达目标、等待 pickup/dropoff、被阻塞等
            has_task = penv.agv_current_task[i] is not None
            if has_task and prev_positions[i] == positions[i]:
                tasked_stationary_count += 1

    # AGV 统计
    agv_stats = getattr(penv, 'agv_stats', {})
    if not agv_stats:
        agv_stats = {i: {"loaded": 0, "empty": 0, "idle": 0, "dist": 0}
                     for i in range(num_agents)}

    total_loaded = sum(s.get('loaded', 0) for s in agv_stats.values())
    total_empty = sum(s.get('empty', 0) for s in agv_stats.values())
    total_idle = sum(s.get('idle', 0) for s in agv_stats.values())
    total_time = total_loaded + total_empty + total_idle

    return {
        "swap_conflict_count": swap_conflict_count,
        "tasked_stationary_count": tasked_stationary_count,
        "agv_loaded_utilization": total_loaded / max(total_time, 1),
        "agv_busy_utilization": (total_loaded + total_empty) / max(total_time, 1),
        "agv_travel_time_total": total_loaded + total_empty,
        "agv_waiting_time_total": total_idle,
    }
