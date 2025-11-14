"""
@Project ：SkyEngine
@File    ：test_priority_solver.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/14 15:11
"""

from sky_executor.grid_factory.factory.grid_factory_env.Component.JobSolver.priority_solver.solver import \
    GreedyJobSolver
from sky_executor.grid_factory.factory.grid_factory_env.Utils.structure import (
    Job, Operation, Machine, RoutingTask
)


# =====================================================================
# 辅助断言
# =====================================================================
def assert_true(condition, msg):
    if not condition:
        raise AssertionError(msg)


# =====================================================================
# 构造真实 Job / Machine
# =====================================================================
def build_simple_job():
    """
    构造一个真实 Job：
    Job 0 有 2 道工序：
        Op0 → 机器 0
        Op1 → 机器 1
    """
    op0 = Operation(
        job_id=0,
        op_id=0,
        machine_options=[0],
        proc_time=2,
        release=0
    )
    op1 = Operation(
        job_id=0,
        op_id=1,
        machine_options=[1],
        proc_time=3,
        release=0
    )
    return Job(job_id=0, ops=[op0, op1])


def build_machines():
    """
    构造两个真实机器节点
    """
    return [
        Machine(machine_id=0, location=(0, 0)),
        Machine(machine_id=1, location=(5, 0)),
    ]


# =====================================================================
# 测试 1：基础功能
# =====================================================================
def test_basic():
    print("\n[TEST-1] 基础功能测试")

    job = build_simple_job()
    machines = build_machines()
    obs = {"jobs": [job], "machines": machines}

    solver = GreedyJobSolver()

    # 第一次 plan：生成 fixed_plan、解析 transfer_requests
    out = solver.plan(obs)

    assert_true(solver.initialized, "第一次 plan 后应标记 initialized=True")
    assert_true("transfer_requests" in out, "plan() 返回必须包含 transfer_requests")

    # transfer_requests 必须都是 RoutingTask
    for req in out["transfer_requests"]:
        assert_true(isinstance(req, RoutingTask), "transfer_requests 内必须是 RoutingTask")

    print("[OK] 基础功能测试通过")


# =====================================================================
# 测试 2：transfer_request 是否逐步触发
# =====================================================================
def test_time_trigger():
    print("\n[TEST-2] 触发调度测试")

    job = build_simple_job()
    machines = build_machines()
    obs = {"jobs": [job], "machines": machines}

    solver = GreedyJobSolver()
    solver.plan(obs)  # 初始化一次

    # 所有 transfer_requests 被解析出来
    remain = len(solver.transfer_requests)
    assert_true(remain > 0, "初始化后 transfer_requests 不应为空")

    # 执行十轮时间推进，必须全部触发完
    triggered_count = 0
    for t in range(10):
        out = solver.plan(obs)
        triggered_count += len(out["transfer_requests"])

    assert_true(len(solver.transfer_requests) == 0,
                "时间足够长时，所有 transfer_request 都应当触发完毕")
    assert_true(triggered_count == remain,
                "触发数量必须等于原全部 transfer_requests 数量")

    print("[OK] transfer_request 触发测试通过")


# =====================================================================
# 测试 3：RoutingTask 字段正确性
# =====================================================================
def test_routing_task_fields():
    print("\n[TEST-3] RoutingTask 字段检查")

    job = build_simple_job()
    machines = build_machines()
    obs = {"jobs": [job], "machines": machines}

    solver = GreedyJobSolver()
    out = solver.plan(obs)

    for task in out["transfer_requests"]:

        # job_id / op_id
        assert_true(task.job_id == 0, "job_id 应为 0")
        assert_true(task.op_id in (0, 1), "op_id 应为 0 或 1")

        # source/destination 格式必须为 (machine_id, 0)
        src = task.source
        assert_true(isinstance(src, tuple) and len(src) == 2,
                    "source 格式必须为 (machine_id, 0)")

        if task.destination is not None:
            dst = task.destination
            assert_true(isinstance(dst, tuple) and len(dst) == 2,
                        "destination 格式必须为 (machine_id, 0)")

        # ready_time 必须是 float 或 int
        assert_true(isinstance(task.ready_time, (int, float)),
                    "ready_time 必须为数字")

    print("[OK] RoutingTask 字段检查通过")


# =====================================================================
# 主入口
# =====================================================================
if __name__ == "__main__":
    print("========== Running GreedyJobSolver Tests ==========")
    test_basic()
    test_time_trigger()
    test_routing_task_fields()
    print("\n========== All Tests Passed Successfully ==========")
