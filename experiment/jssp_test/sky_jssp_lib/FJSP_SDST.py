# 柔性（Flexible）、车间调度（Job Shop）以及序列相关准备时间（SDST）
# 调度员不仅要决定工序的先后顺序（Sequencing），还要决定每道工序分配给哪台机器（Routing）

# 当一台机器从处理“工件 A”转向处理“工件 B”时，所需的准备时间（Setup Time）取决于 A 和 B 的类型
# 同一台机器上，从工序 A 切换到工序 B，需要额外的准备时间，且该时间依赖于 A→B 的顺序

# 理解这个问题，本质上是理解调度系统需要做的三个同时进行的决策：

# 工序分配 (Machine Assignment)： 每一道工序选哪台机器效率最高？

# 工序排序 (Operation Sequencing)： 在同一台机器上的多个任务，谁先谁后？

# 时间安排 (Scheduling)： 考虑准备时间后，各工序确切的开始和结束时间是什么？

# 在实际工厂中，忽略 SDST 会导致调度方案极其不准确。FJSP-SDST 能够解决以下痛点：

# 减少设备闲置： 通过合理的排序，尽量让相似的任务连续生产，减少清洗、换模、调温的时间。

# 降低成本： 准备时间往往意味着能源消耗和人工成本，优化 SDST 就是直接省钱。

# 缩短完工时间 (Makespan)： 尽可能让所有任务在最短的时间内全部完成。


# | 维度    | FJSP    | FJSP-SDST      |
# | ----- | ------- | -------------- |
# | 排序影响  | 只影响等待   | 直接影响加工总时长      |
# | 局部搜索  | 相对平滑    | 极不平滑（强非凸）      |
# | 解空间结构 | 组合但可分层  | 高度耦合           |
# | 求解难度  | NP-hard | **更强 NP-hard** |

from pyjobshop import Model


def solve_fjsp_sdst():
    model = Model()

    # 1. 资源定义：使用列表管理机器，提高索引对应关系的可读性
    machines = [model.add_machine(name=f"Machine_{idx}") for idx in range(2)]
    m1, m2 = machines

    # 2. 工件与工序：将工序放入列表，方便管理先后顺序
    job1 = model.add_job()
    tasks = [model.add_task(job=job1) for _ in range(2)]
    op1, op2 = tasks

    # 顺序约束：op1 完成后才能开始 op2
    model.add_end_before_start(op1, op2)

    # 3. 柔性路由配置 (Modes)：定义每道工序在不同机器上的加工时间
    # 工序 1 的选项
    model.add_mode(op1, m1, duration=10)
    model.add_mode(op1, m2, duration=15)

    # 工序 2 的选项
    model.add_mode(op2, m1, duration=1)
    model.add_mode(op2, m2, duration=8)

    # 4. 序列相关准备时间 (SDST)：定义同一台机器上工序切换的代价
    # m1 上的切换成本
    model.add_setup_time(m1, op1, op2, duration=3)
    # m2 上的切换成本
    model.add_setup_time(m2, op1, op2, duration=5)

    # 5. 求解：仅使用原有的 time_limit 参数
    return model.solve(time_limit=30)


if __name__ == "__main__":
    result = solve_fjsp_sdst()

    # 6. 结果展示：在不增加新函数的前提下，优化打印布局
    print("\n" + "=" * 40)
    print(f"项目完工摘要:\n{result}")
    print("=" * 40)

    print("具体任务分配明细:")
    # 遍历结果中已有的 tasks 属性
    for i, task in enumerate(result.best.tasks):
        print(f"任务顺序 {i}:")
        print(f"  执行详情 -> {task}")
    print("=" * 40)
