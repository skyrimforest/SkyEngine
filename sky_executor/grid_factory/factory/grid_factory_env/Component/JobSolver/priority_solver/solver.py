"""
@Project ：SkyEngine
@File    ：solver.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/10/27 23:02
"""

from sky_executor.grid_factory.factory.grid_factory_env.Component.JobSolver.template_solver.job_solver import (
    JobSolver,
)
from sky_executor.grid_factory.factory.grid_factory_env.Component.JobSolver.utils.op_priority_greedy import (
    priority_greedy,
)
from sky_executor.grid_factory.factory.grid_factory_env.Utils.structure import (
    JobSolverResult, RoutingTask
)
from typing import List

#  在线动态调度 (Online Scheduling) 场景下：
# 环境本身就维护所有状态（机器是否忙、AGV是否空闲、任务是否完成）；
# JobSolver 每步都能从 obs 获取完整信息；
# → 因此可以是 无状态（stateless）决策器。


# 但是我们这里是离线静态调度 (Offline Scheduling) 所以还是需要维护缓存的。
# 暂时不接收新的job

from sky_executor.grid_factory.factory.grid_factory_env.Component.JobSolver.job_solver_factory import JobSolverFactory


@JobSolverFactory.register_solver("greedy")
class GreedyJobSolver(JobSolver):
    """
    离线贪心调度器：
    - 首次调用 plan() 时执行一次全局离线调度；
    - 后续每个时间片，根据当前时间 t 判断：
        - 是否有 operation 到达开始时间；
        - 是否有 transfer_request 到达 ready_time；
    - 只做时间推进，不再动态重新规划。
    """

    def __init__(self):
        super().__init__()
        self.initialized = False
        self.fixed_plan: JobSolverResult | None = None
        self.transfer_requests = []  # 待触发的转运请求
        self.time_stamp = 0

    # ---------------------------------------------------------
    # 核心接口：每个时间步调用一次
    # ---------------------------------------------------------
    def plan(self, obs: dict) -> dict:
        """
        输入:
            obs = {
                "jobs": [Job],
                "machines": [Machine],
            }

        输出:
            {
                "transfer_requests": [RoutingTask]
            }
        """
        self.time_stamp = self.time_stamp + 1
        print(obs)
        jobs = obs["jobs"]
        machines = obs["machines"]

        # === 第一次调用,初始化计划 ===
        if not self.initialized:
            # 调用离线调度算法生成完整计划
            self.fixed_plan = priority_greedy(
                jobs,
                machines,
            )
            self.initialized = True

        # === 检查是否有可启动的 转运任务 ===
        ready_transfers = self._trigger_ready_transfers(self.time_stamp)

        return {
            "transfer_requests": ready_transfers,
        }

    def _trigger_ready_transfers(self, current_time: float) -> List[RoutingTask]:
        """根据时间触发新的 transfer 请求"""
        # todo 修改为正确的类型
        ready_transfers = []
        for req in list(self.transfer_requests):
            if req["ready_time"] <= current_time + 1e-6:
                ready_transfers.append(req)
                self.transfer_requests.remove(req)
        return ready_transfers
