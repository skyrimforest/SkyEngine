"""
@Project ：SkyEngine
@File    ：model.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/10/27 23:02
"""

from sky_executor.grid_factory.factory.Component.JobSolver.template_solver.job_solver import (
    JobSolver,
)
from sky_executor.grid_factory.factory.Component.JobSolver.utils.op_priority_greedy import (
    priority_greedy,
)
from sky_executor.grid_factory.factory.Component.JobSolver.plan_revision import (
    PlanRevisionLedger,
    build_residual_problem,
    next_transport_task_id,
)
from sky_executor.grid_factory.factory.Utils.structure import (
    JobSolverResult,
    RoutingTask,
)
from copy import deepcopy
from typing import List

#  在线动态调度 (Online Scheduling) 场景下：
# 环境本身就维护所有状态（机器是否忙、AGV是否空闲、任务是否完成）；
# JobSolver 每步都能从 obs 获取完整信息；
# → 因此可以是 无状态（stateless）决策器。


# 但是我们这里是离线静态调度 (Offline Scheduling) 所以还是需要维护缓存的。
# 暂时不接收新的job
# 当前使用的字段不对，operation的machine option字段已变更


from sky_executor.grid_factory.factory.Component.JobSolver.job_solver_factory import (
    JobSolverFactory,
)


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

    def __init__(
        self,
        transfer_time_estimator=None,
        priority_rule: str = "SPT",
    ):
        super().__init__()
        self.transfer_time_estimator = transfer_time_estimator
        self.priority_rule = priority_rule
        self.initialized = False
        self.fixed_plan: JobSolverResult | None = None
        self.transfer_requests = []  # 待触发的转运请求
        self.time_stamp = 0
        self.task_idx = 0
        self.plan_revision_ledger = PlanRevisionLedger()
        self._task_context = None

    def set_context(self, task_context: dict) -> None:
        self._task_context = task_context
        self.task_idx = next_transport_task_id(
            task_context,
            minimum=self.task_idx,
        )

    def create_routing_task(self, task_dict: dict) -> RoutingTask:
        """
        将任务字典（包含 job_id、op_id、from_machine、to_machine 等字段）
        转换为 RoutingTask 对象。
        """
        job_id = task_dict.get("job_id")
        op_id = task_dict.get("op_id")
        from_machine = task_dict.get("from_machine")
        to_machine = task_dict.get("to_machine")
        ready_time = task_dict.get("ready_time")
        # 起点为 from_machine（用 tuple 包装成坐标格式）
        source = (from_machine, 0) if isinstance(from_machine, int) else from_machine

        # 若 to_machine 有效，则指定 destination
        destination = (to_machine, 0) if to_machine is not None else None

        # 如果后续希望支持多目标机器，可以自动加入 candidate_machines
        candidate_machines = [to_machine] if to_machine is not None else []

        routing_task = RoutingTask(
            task_id=self.task_idx,
            job_id=job_id,
            op_id=op_id,
            source=source,
            destination=destination,
            candidate_machines=candidate_machines,
            ready_time=ready_time,
        )
        self.task_idx += 1
        return routing_task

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
        jobs = obs["jobs"]
        machines = obs["machines"]

        # === 第一次调用,初始化计划 ===
        if not self.initialized:
            residual_problem = build_residual_problem(
                obs,
                self._task_context,
            )
            print(
                f"\n[JobSolver] Initializing schedule with {len(jobs)} jobs and {len(machines)} machines"
            )
            # 检查所有Job的Operation
            total_ops = sum(len(job.ops) for job in jobs)
            print(f"[JobSolver] Total Operations: {total_ops}")
            for job in jobs:
                for op in job.ops:
                    if not op.machine_options and not op.machine_options_with_time:
                        print(
                            f"[ERROR] Job {job.job_id} Op {op.op_id} has NO machine_options!"
                        )
                    else:
                        print(
                            f"[JobSolver] Job {job.job_id} Op {op.op_id}: "
                            f"machine_options={op.machine_options}, "
                            f"machine_options_with_time={op.machine_options_with_time}"
                        )

            # 调用离线调度算法生成完整计划
            self.fixed_plan = priority_greedy(
                jobs,
                machines,
                priority_rule=self.priority_rule,
                transfer_time_estimator=(
                    self.transfer_time_estimator
                    if self.transfer_time_estimator is not None
                    else (lambda _from, _to: 0.0)
                ),
            )
            print(
                f"[JobSolver] Generated {len(self.fixed_plan.transfer_requests)} transfer requests"
            )
            if len(self.fixed_plan.transfer_requests) < total_ops - len(jobs):
                print(
                    f"[WARNING] Transfer requests ({len(self.fixed_plan.transfer_requests)}) "
                    f"< Expected ({total_ops - len(jobs)})"
                )
                print(f"[WARNING] Some operations may not be scheduled!")

            self.transfer_requests = [
                self.create_routing_task(task)
                for task in self.fixed_plan.transfer_requests
            ]
            self.transfer_requests.sort(key=lambda x: x.ready_time)
            audit = self._fixed_plan_audit()
            self.plan_revision_ledger.append(
                problem=residual_problem,
                output_artifact={
                    "machine_actions": [
                        {
                            "machine_id": int(machine_id),
                            "job_id": int(job_id),
                            "op_id": int(op_id),
                            "start_time": float(start),
                            "expected_end": float(end),
                        }
                        for machine_id, tasks in sorted(
                            self.fixed_plan.machine_schedule.items()
                        )
                        for start, end, job_id, op_id in sorted(tasks)
                    ],
                    "transfer_requests": deepcopy(
                        self.fixed_plan.transfer_requests
                    ),
                    "schedule_audit": audit,
                    "stats": deepcopy(self.fixed_plan.stats),
                },
                solver={
                    "solver_type": "greedy",
                    "priority_rule": self.priority_rule,
                    "transport_aware": (
                        self.transfer_time_estimator is not None
                    ),
                },
                trigger={"type": "initial_schedule"},
                recovery_level=None,
                status="activated",
            )
            self.initialized = True

        # === 检查是否有可启动的 转运任务 ===
        ready_transfers = self._trigger_ready_transfers(self.time_stamp)

        return {
            "transfer_requests": ready_transfers,
        }

    def _fixed_plan_audit(self) -> dict:
        if self.fixed_plan is None:
            return {
                "initialized": False,
                "machine_assignments": {},
                "operation_order": {},
                "planned_makespan": None,
            }
        assignments = {
            f"{job_id}:{op_id}": metadata["assigned_machine"]
            for (job_id, op_id), metadata in sorted(self.fixed_plan.op_meta.items())
        }
        operation_order = {
            str(machine_id): [
                f"{job_id}:{op_id}"
                for _, _, job_id, op_id in sorted(tasks)
            ]
            for machine_id, tasks in sorted(
                self.fixed_plan.machine_schedule.items()
            )
        }
        planned_start_times = {
            f"{job_id}:{op_id}": float(start)
            for tasks in self.fixed_plan.machine_schedule.values()
            for start, _end, job_id, op_id in tasks
        }
        planned_finish_times = {
            f"{job_id}:{op_id}": float(end)
            for tasks in self.fixed_plan.machine_schedule.values()
            for _start, end, job_id, op_id in tasks
        }
        return {
            "initialized": True,
            "priority_rule": self.priority_rule,
            "transport_aware": self.transfer_time_estimator is not None,
            "machine_assignments": assignments,
            "operation_order": operation_order,
            "planned_start_times": planned_start_times,
            "planned_finish_times": planned_finish_times,
            "planned_makespan": self.fixed_plan.stats.get("makespan"),
        }

    def get_schedule_audit(self) -> dict:
        current = self.plan_revision_ledger.current
        if current is not None:
            return current.schedule_audit()
        return self._fixed_plan_audit()

    def get_plan_revisions(self) -> list[dict]:
        return [
            revision.to_dict()
            for revision in self.plan_revision_ledger.revisions
        ]

    def get_state(self) -> dict:
        return {
            "schema_version": "skycausal.greedy-job-solver-state.v1",
            "initialized": self.initialized,
            "fixed_plan": deepcopy(self.fixed_plan),
            "transfer_requests": deepcopy(self.transfer_requests),
            "time_stamp": self.time_stamp,
            "task_idx": self.task_idx,
            "plan_revision_ledger": (
                self.plan_revision_ledger.get_state()
            ),
        }

    def set_state(self, state: dict) -> None:
        if state.get("schema_version") != (
            "skycausal.greedy-job-solver-state.v1"
        ):
            raise ValueError(
                "unsupported greedy job-solver state schema: "
                f"{state.get('schema_version')!r}"
            )
        self.initialized = bool(state.get("initialized", False))
        self.fixed_plan = deepcopy(state.get("fixed_plan"))
        self.transfer_requests = deepcopy(
            state.get("transfer_requests", [])
        )
        self.time_stamp = int(state.get("time_stamp", 0))
        self.task_idx = int(state.get("task_idx", 0))
        self.plan_revision_ledger.set_state(
            state.get("plan_revision_ledger", {})
        )
        self._task_context = None

    def _trigger_ready_transfers(self, current_time: float) -> List[RoutingTask]:
        """根据时间触发新的 transfer 请求"""
        ready_transfers = []
        while (
            self.transfer_requests
            and self.transfer_requests[0].ready_time <= current_time + 1e-6
        ):
            ready_transfers.append(self.transfer_requests.pop(0))
        return ready_transfers
