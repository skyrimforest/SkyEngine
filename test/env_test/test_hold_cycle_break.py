"""被扣住的 AGV 首尾相接成环时解环（AGV_HOLD_CYCLE）。

复现方式不依赖地图和路径规划：直接调用 PogemaLifeLongWithAssign 的 _break_hold_cycles / task_step。
"""
from types import SimpleNamespace

import numpy as np

from sky_executor.grid_factory.factory.assign_env import PogemaLifeLongWithAssign
from sky_executor.grid_factory.factory.Utils.structure import Machine, RoutingTask


def _loaded(job, op, source, destination):
    """已取料、要送到 destination 的运输任务。"""
    return RoutingTask(task_id=100 * job + op, job_id=job, op_id=op, source=source, destination=destination,
                       ready_time=0, pickup_time=0, pickup_at=source)


def _env(tasks, positions, holds, obstacles=()):
    """tasks[i] 是 AGV i 的当前任务（None 表示空闲）；被扣住的 AGV 站在 holds 里记的位置上。

    返回 (env, holds, occ)，后两个与 task_step 里的同名变量含义相同：被扣住的 AGV 集合、忙碌 AGV -> 有效终点。
    """
    env = object.__new__(PogemaLifeLongWithAssign)
    env.agv_current_task = list(tasks)
    grid = np.zeros((6, 6), dtype=np.int8)
    for r, c in obstacles:
        grid[r][c] = 1
    # 被扣住的 AGV 有效终点是脚下；其余忙碌 AGV 是当前阶段的目标；空闲车是脚下
    finishes = [p if i in holds or t is None else t.current_goal for i, (t, p) in enumerate(zip(tasks, positions))]
    env.grid = SimpleNamespace(finishes_xy=finishes, positions_xy=list(positions), obstacles=grid)
    cells = {t.destination for t in tasks if t is not None and t.destination is not None}
    env.machines = [Machine(i, cell) for i, cell in enumerate(sorted(cells))]
    env.transfers_to_assign = []
    occ = {a: tuple(env.grid.finishes_xy[a]) if a in holds else tuple(t.current_goal)
           for a, t in enumerate(tasks) if t is not None}
    return env, set(holds), occ


def _endpoints(env):
    return [tuple(p) for p in env.grid.finishes_xy]


def test_two_agv_ring_lowest_id_steps_aside_and_stays_held():
    # 0 号在 (2,2) 要送 (3,2)，1 号在 (3,2) 要送 (2,2)
    tasks = [_loaded(0, 0, (2, 2), (3, 2)), _loaded(1, 0, (3, 2), (2, 2))]
    env, holds, occ = _env(tasks, [(2, 2), (3, 2)], {0, 1})

    env._break_hold_cycles(holds, occ)

    assert holds == {0, 1}                       # 仍然被扣住，目的地不变
    assert occ == {0: (2, 3), 1: (3, 2)}         # 0 号的有效终点挪到旁边的空格
    assert _endpoints(env) == [(2, 3), (3, 2)]
    assert tasks[0].destination == (3, 2)
    assert len(set(occ.values())) == len(occ)    # 忙碌 AGV 的有效终点仍然互不相同


def test_three_agv_ring():
    tasks = [_loaded(0, 0, (2, 2), (2, 3)), _loaded(1, 0, (2, 3), (3, 3)), _loaded(2, 0, (3, 3), (2, 2))]
    env, holds, occ = _env(tasks, [(2, 2), (2, 3), (3, 3)], {0, 1, 2})

    env._break_hold_cycles(holds, occ)

    assert holds == {0, 1, 2}
    assert occ == {0: (2, 1), 1: (2, 3), 2: (3, 3)}     # (2,3) 被 1 号占着，挪到另一侧


def test_chain_that_is_not_a_ring_is_untouched():
    # 0 号等 1 号脚下的格子，1 号要送的格子是 2 号（没被扣住、正在赶路）的终点：不是环
    tasks = [_loaded(0, 0, (2, 2), (2, 3)), _loaded(1, 0, (2, 3), (4, 4)), _loaded(2, 0, (5, 5), (4, 4))]
    env, holds, occ = _env(tasks, [(2, 2), (2, 3), (5, 5)], {0, 1})

    env._break_hold_cycles(holds, occ)

    assert holds == {0, 1}
    assert occ == {0: (2, 2), 1: (2, 3), 2: (4, 4)}
    assert _endpoints(env) == [(2, 2), (2, 3), (4, 4)]


def test_tail_into_a_ring_moves_a_ring_member_not_the_tail():
    # 1 号等 2 号脚下；2 号等 3 号脚下；3 号等 2 号脚下。环是 {2, 3}，1 号只是排在环后面
    tasks = [_loaded(1, 0, (1, 1), (2, 2)), _loaded(2, 0, (2, 2), (3, 3)), _loaded(3, 0, (3, 3), (2, 2))]
    env, holds, occ = _env(tasks, [(1, 1), (2, 2), (3, 3)], {0, 1, 2})

    env._break_hold_cycles(holds, occ)

    assert holds == {0, 1, 2}
    assert occ == {0: (1, 1), 1: (2, 3), 2: (3, 3)}     # 让路的是环里编号最小的 1 号，0 号不动


def test_no_free_side_cell_releases_the_lowest_id():
    # 0 号站在角落，两个邻格都是墙，让不开
    tasks = [_loaded(0, 0, (0, 0), (3, 3)), _loaded(1, 0, (3, 3), (0, 0))]
    env, holds, occ = _env(tasks, [(0, 0), (3, 3)], {0, 1}, obstacles=[(0, 1), (1, 0)])

    env._break_hold_cycles(holds, occ)

    assert holds == {1}                           # 0 号被放行
    assert occ == {0: (3, 3), 1: (3, 3)}
    assert _endpoints(env) == [(3, 3), (3, 3)]


def test_side_cell_skips_machine_occupied_and_reserved_cells():
    # (2,3) 是机器格，(2,1) 停着一台空闲车，(3,2) 是待分配任务的目标，只剩 (1,2)
    tasks = [_loaded(0, 0, (2, 2), (5, 5)), _loaded(1, 0, (5, 5), (2, 2)), None]
    env, holds, occ = _env(tasks, [(2, 2), (5, 5), (2, 1)], {0, 1})
    env.machines.append(Machine(9, (2, 3)))
    env.transfers_to_assign = [_loaded(2, 0, (5, 0), (3, 2))]

    env._break_hold_cycles(holds, occ)

    assert holds == {0, 1}
    assert occ[0] == (1, 2)


def test_second_ring_does_not_take_the_first_ones_side_cell():
    # 0 号让到 (2,3)；2 号让路的四个候选里只剩 (2,3)，已被 0 号占了，只能放行
    tasks = [_loaded(0, 0, (2, 2), (3, 2)), _loaded(1, 0, (3, 2), (2, 2)),
             _loaded(2, 0, (3, 3), (4, 4)), _loaded(3, 0, (4, 4), (3, 3))]
    env, holds, occ = _env(tasks, [(2, 2), (3, 2), (3, 3), (4, 4)], {0, 1, 2, 3},
                           obstacles=[(3, 4), (4, 3)])

    env._break_hold_cycles(holds, occ)

    assert holds == {0, 1, 3}                     # 2 号被放行
    assert occ == {0: (2, 3), 1: (3, 2), 2: (4, 4), 3: (4, 4)}


def _step_env():
    """两台车互为对方的目的地，都已被扣住；其余属性够 task_step 走完一步。"""
    tasks = [_loaded(0, 0, (2, 2), (3, 2)), _loaded(1, 0, (3, 2), (2, 2))]
    env, holds, _occ = _env(tasks, [(2, 2), (3, 2)], {0, 1})
    env._delivery_holds = holds
    env.env_timeline, env.debug_mode, env.random_target = 10, False, False
    env.active_transfers, env.buffered_tasks, env.transfers_to_assign = list(tasks), [], []
    env.pending_transfers, env.hash_operations, env.jobs = [], {}, []
    env.activated_machines, env.machine_process_time = [], {}
    env.agv_finished_tasks = [[], []]
    env.agv_status, env.agv_repair_remaining, env.agv_down_reason = ["OK", "OK"], [0, 0], [None, None]
    env.grid.is_active = [True, True]
    env.grid_config = SimpleNamespace(num_agents=2)
    return env


def test_task_step_breaks_the_ring_then_releases_the_other_agv(monkeypatch):
    monkeypatch.setenv("AGV_HOLD_CYCLE", "1")
    env = _step_env()
    step = lambda: PogemaLifeLongWithAssign.task_step(env, {"assignments": {}, "pending_transfers": []})  # noqa: E731

    step()

    assert env._delivery_holds == {0, 1}
    assert _endpoints(env) == [(2, 3), (3, 2)]    # 0 号的目标改成旁边的空格，1 号还在等

    env.grid.positions_xy[0] = (2, 3)             # 路由把 0 号挪过去
    step()

    assert env._delivery_holds == {0}             # (2,2) 不再是任何车的有效终点，1 号放行
    assert _endpoints(env) == [(2, 3), (2, 2)]
    assert env.agv_current_task[0].destination == (3, 2)


def test_switch_off_leaves_the_ring_as_it_was(monkeypatch):
    monkeypatch.setenv("AGV_HOLD_CYCLE", "0")
    env = _step_env()
    step = lambda: PogemaLifeLongWithAssign.task_step(env, {"assignments": {}, "pending_transfers": []})  # noqa: E731

    step()
    env.grid.positions_xy[0] = (2, 3)
    step()

    assert env._delivery_holds == {0, 1}          # 两台车互相等，谁也不放行
    assert _endpoints(env) == [(2, 2), (3, 2)]


def test_switch_is_on_by_default(monkeypatch):
    monkeypatch.delenv("AGV_HOLD_CYCLE", raising=False)
    env = _step_env()

    PogemaLifeLongWithAssign.task_step(env, {"assignments": {}, "pending_transfers": []})

    assert _endpoints(env) == [(2, 3), (3, 2)]
