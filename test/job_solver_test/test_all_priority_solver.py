"""
@Project ：SkyEngine
@File    ：test_all_priority_solver.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/26 21:12
"""

import random
from sky_executor.grid_factory.factory.Component.JobSolver.utils.draw_metrics import (
    draw_beautiful_gantt,
)
from sky_executor.grid_factory.factory.Component.JobSolver.utils.PDRScheduler import (
    PDRScheduler,
)
from sky_executor.grid_factory.factory.Component.JobSolver.utils.ORScheduler import (
    OptimalORToolsSolver,
)
from sky_executor.grid_factory.factory.Utils.structure import (
    Operation,
    Machine,
    Job,
    DispatchRule,
)

# =========================================================================
# 4. 运行测试逻辑
# =========================================================================

if __name__ == "__main__":
    print(">>> 正在生成测试数据...")

    # 1. 创建机器 (4台)
    machines = [Machine(i) for i in range(4)]

    # 2. 创建 Job (6个 Job, 每个 Job 3道工序, 这样 MOPNR 才有意义)
    # 为了测试 EDD 和 FDD，我们需要给 Job 分配不同的 Due Date
    jobs = []
    for j in range(6):
        # 随机工序时间
        p1 = random.randint(3, 8)
        p2 = random.randint(4, 9)
        p3 = random.randint(2, 6)

        ops = [
            Operation(j, 0, [0, 1], p1),
            Operation(j, 1, [1, 2], p2),
            Operation(j, 2, [2, 3], p3),
        ]

        # 设定一个相对紧迫或宽松的交期
        # 总工时约为 15左右，设定交期在 20-40 之间
        total_proc = p1 + p2 + p3
        due = random.randint(int(total_proc * 1.2), int(total_proc * 2.5))

        jobs.append(Job(j, ops, due=due))

    print(f">>> 数据生成完毕: 4 Machines, 6 Jobs (每Job含3 Ops)")
    print("-" * 50)

    # 3. 初始化 PDR 求解器
    solver = PDRScheduler(jobs, machines)
    # 3b. 初始化 OR-Tools 最优求解器
    optimal_solver = OptimalORToolsSolver(jobs, machines)

    # 4. 测试不同的规则
    rules_to_test = [
        DispatchRule.SPT.value,
        DispatchRule.LPT.value,
        DispatchRule.EDD.value,
        DispatchRule.FIFO.value,
        DispatchRule.MWKR.value,
        DispatchRule.MOPNR.value,
        DispatchRule.FDD_MWKR.value,
        "ORTOOLS_OPTIMAL",
    ]

    best_makespan = float("inf")
    best_result = None

    all_result = []
    for rule in rules_to_test:
        if rule == "ORTOOLS_OPTIMAL":
            print(">>> 使用 OR-Tools 最优求解器...")
            result = optimal_solver.solve()
        else:
            result = solver.solve(rule=rule)

        mk = result.stats["makespan"]
        print(f"Rule: {rule:10} | Makespan: {mk:.2f}")

        all_result.append(result)
        if mk < best_makespan:
            best_makespan = mk
            best_result = result

    print("-" * 50)
    print(f">>> 最优规则是: {best_result.stats['rule']} (Makespan: {best_makespan})")

    # 5. 画出最优结果
    print(">>> 正在绘制甘特图...")
    draw_beautiful_gantt(
        best_result.machine_schedule,
        machines,
        makespan=best_result.stats["makespan"],
        rule_name=result.stats.get("rule", "Unknown"),
        title="Best Static Schedule",
    )
    for result in all_result:
        draw_beautiful_gantt(
            result.machine_schedule,
            machines,
            makespan=best_result.stats["makespan"],
            rule_name=result.stats.get("rule", "Unknown"),
            title="Best Static Schedule",
        )
