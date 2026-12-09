"""同格直接入队（前后两道工序排在同一台机器上）要等前一道工序完工（AGV_SAMECELL_WAIT_PREV）。

复现方式不依赖地图和 AGV：直接调用 PogemaLifeLongWithAssign 的 job_step / task_step。
"""
from types import SimpleNamespace

import numpy as np

from sky_executor.grid_factory.factory.assign_env import PogemaLifeLongWithAssign
from sky_executor.grid_factory.factory.Utils.structure import Job, Machine, Operation, RoutingTask

SAME_CELL = (2, 2)      # 机器 0 的位置；机器 1 放在别处
OTHER_CELL = (4, 4)


class _Sampler:
    @staticmethod
    def sample_for_operation(op, machine_id, nominal):
        return nominal, None


def _same_cell_task(priority=0):
    return RoutingTask(task_id=1, job_id=0, op_id=1, source=SAME_CELL, destination=SAME_CELL,
                       candidate_machines=[0], ready_time=0, priority=priority)


def _env(prev_status="PROCESSING"):
    """订单 0 的两道工序都排在机器 0 上；前一道工序处于 prev_status。"""
    op0 = Operation(job_id=0, op_id=0, machine_options_with_time=[(0, 3)], proc_time=3, nominal_proc_time=3,
                    status=prev_status)
    op1 = Operation(job_id=0, op_id=1, machine_options_with_time=[(0, 3)], proc_time=3, nominal_proc_time=3)
    m0, m1 = Machine(0, SAME_CELL), Machine(1, OTHER_CELL)
    env = object.__new__(PogemaLifeLongWithAssign)
    env.env_timeline, env.debug_mode = 10, False
    env.machines, env.hash_machines = [m0, m1], {SAME_CELL: m0, OTHER_CELL: m1}
    env.hash_operations, env.jobs = {(0, 0): op0, (0, 1): op1}, [Job(job_id=0, ops=[op0, op1])]
    env.active_transfers, env.buffered_tasks, env.transfers_to_assign = [], [], []
    env.pending_transfers = []
    env.activated_machines, env.machine_process_time = [m0], {0: 0, 1: 0}
    env.processing_time_sampler = _Sampler()
    env.grid_config = SimpleNamespace(num_agents=0)
    env.grid = SimpleNamespace(positions_xy=[], finishes_xy=[], is_active=[],
                               obstacles=np.zeros((5, 5), dtype=np.int8))
    env.agv_current_task, env.agv_finished_tasks, env.agv_stats = [], [], {}
    env.agv_status, env.agv_repair_remaining, env.agv_down_reason = [], [], []
    return env, m0, op0, op1


def test_same_cell_request_waits_for_predecessor(monkeypatch):
    monkeypatch.setenv("AGV_SAMECELL_WAIT_PREV", "1")
    env, m0, _op0, op1 = _env(prev_status="PROCESSING")
    task = _same_cell_task()

    PogemaLifeLongWithAssign.job_step(env, {"transfer_requests": [task]})

    assert m0.input_queue == []                 # 物料还不存在，不能进机器队列
    assert op1.arrive_machine_at == -1
    assert env.pending_transfers == [task]      # 改走缓冲池


def test_same_cell_request_is_enqueued_once_predecessor_finished(monkeypatch):
    monkeypatch.setenv("AGV_SAMECELL_WAIT_PREV", "1")
    env, m0, _op0, op1 = _env(prev_status="PROCESSING")
    PogemaLifeLongWithAssign.job_step(env, {"transfer_requests": [_same_cell_task()]})
    PogemaLifeLongWithAssign.task_step(env, {"assignments": {}, "pending_transfers": []})
    assert env.buffered_tasks and m0.input_queue == []

    env.hash_operations[(0, 0)].status = "FINISHED"      # 前一道完工后的下一步
    PogemaLifeLongWithAssign.task_step(env, {"assignments": {}, "pending_transfers": []})

    assert op1.arrive_machine_at == env.env_timeline
    assert env.buffered_tasks == [] and env.transfers_to_assign == []
    assert op1.status == "PROCESSING" and op1.start_process_at == env.env_timeline   # 入队后同一步即开工
    assert m0.current_op is op1


def test_switch_off_restores_immediate_enqueue(monkeypatch):
    monkeypatch.setenv("AGV_SAMECELL_WAIT_PREV", "0")
    env, m0, _op0, op1 = _env(prev_status="PROCESSING")

    PogemaLifeLongWithAssign.job_step(env, {"transfer_requests": [_same_cell_task()]})

    assert m0.input_queue == [op1]              # 上游原行为：不等前一道
    assert env.pending_transfers == []


def test_request_after_predecessor_finished_is_enqueued_at_once(monkeypatch):
    monkeypatch.setenv("AGV_SAMECELL_WAIT_PREV", "1")
    env, m0, _op0, op1 = _env(prev_status="FINISHED")

    PogemaLifeLongWithAssign.job_step(env, {"transfer_requests": [_same_cell_task()]})

    assert m0.input_queue == [op1] and env.pending_transfers == []


def test_repeated_request_does_not_enqueue_twice(monkeypatch):
    monkeypatch.setenv("AGV_SAMECELL_WAIT_PREV", "1")
    env, m0, _op0, op1 = _env(prev_status="FINISHED")
    for _ in range(3):                          # 逐步重发计划的派工器会重复发同一张单
        PogemaLifeLongWithAssign.job_step(env, {"transfer_requests": [_same_cell_task()]})

    assert m0.input_queue == [op1]              # 后两张是已送达的重复单，被丢弃
    assert env.pending_transfers == []


def test_transport_request_is_not_affected(monkeypatch):
    monkeypatch.setenv("AGV_SAMECELL_WAIT_PREV", "1")
    env, m0, _op0, op1 = _env(prev_status="PROCESSING")
    task = RoutingTask(task_id=2, job_id=0, op_id=1, source=SAME_CELL, destination=OTHER_CELL,
                       candidate_machines=[1], ready_time=0)

    PogemaLifeLongWithAssign.job_step(env, {"transfer_requests": [task]})
    PogemaLifeLongWithAssign.task_step(env, {"assignments": {}, "pending_transfers": []})

    assert m0.input_queue == [] and env.buffered_tasks == [task]   # 需要运输的请求照旧等前一道完工
