"""
@Project ：SkyEngine
@File    ：ORScheduler.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/26 21:26
"""

# ORTools-based optimal job-shop solver (CP-SAT)
from typing import List, Callable
from ortools.sat.python import cp_model
from sky_executor.grid_factory.factory.Utils.structure import (
    Job,
    Machine,
    Operation,
    JobSolverResult,
)


class OptimalORToolsSolver:
    """
    使用 OR-Tools CP-SAT 进行最优求解（Minimize Makespan）
    支持：
    - 任意数量的 Job
    - 任意数量的 Machine
    - 每个 Operation 具有多个 machine_options
    - AGV资源限制（可选）
    
    参数：
    - consider_agv_delay: 是否在模型中考虑AGV运输时延（默认False）
    - agv_delay_estimator: AGV运输时延估计函数，输入(from_machine_id, to_machine_id)，输出延迟时间
    - n_agvs: AGV数量限制（默认None表示无限AGV）。当设置时，模型会添加AGV资源约束
    """

    def __init__(
        self, 
        jobs: List[Job], 
        machines: List[Machine],
        consider_agv_delay: bool = False,
        agv_delay_estimator: Callable[[int, int], float] = None,
        n_agvs: int = None
    ):
        self.jobs = jobs
        self.machines = machines
        self.consider_agv_delay = consider_agv_delay
        self.n_agvs = n_agvs  # AGV数量限制
        
        # 如果不提供estimator，使用简单的曼哈顿距离估计
        if agv_delay_estimator is None:
            # 构建机器位置字典
            machine_positions = {m.id: m.location for m in machines}
            
            def default_estimator(from_id: int, to_id: int) -> float:
                """基于曼哈顿距离的简单估计：距离 / 平均AGV速度"""
                if from_id == to_id:
                    return 0.0
                from_pos = machine_positions.get(from_id, (0, 0))
                to_pos = machine_positions.get(to_id, (0, 0))
                # 曼哈顿距离 / 1（假设AGV速度=1）
                distance = abs(from_pos[0] - to_pos[0]) + abs(from_pos[1] - to_pos[1])
                return float(distance)  # 每单位距离花1个时间步
            
            self.agv_delay_estimator = default_estimator
        else:
            self.agv_delay_estimator = agv_delay_estimator

    def solve(self) -> JobSolverResult:
        model = cp_model.CpModel()

        horizon = sum(o.proc_time for j in self.jobs for o in j.ops)

        # ------------------------------
        # 变量存储容器
        # ------------------------------
        start_vars = {}
        end_vars = {}
        interval_vars = {}
        machine_to_intervals = {m.id: [] for m in self.machines}

        # 每个 Operation 选择一个 Machine
        machine_choice = {}

        # ------------------------------
        # 创建变量
        # ------------------------------
        for job in self.jobs:
            for op in job.ops:
                jid, oid = op.job_id, op.op_id

                # 多机可选：为每个 machine 建 interval，最终只激活一个
                all_intervals = []
                choice_literals = []
                machine_choice[(jid, oid)] = {}

                for mid in op.machine_options:
                    s = model.NewIntVar(0, horizon, f"s_{jid}_{oid}_m{mid}")
                    e = model.NewIntVar(0, horizon, f"e_{jid}_{oid}_m{mid}")
                    lit = model.NewBoolVar(f"choose_{jid}_{oid}_m{mid}")

                    interval = model.NewOptionalIntervalVar(
                        s, op.proc_time, e, lit, f"I_{jid}_{oid}_m{mid}"
                    )

                    start_vars[(jid, oid, mid)] = s
                    end_vars[(jid, oid, mid)] = e
                    interval_vars[(jid, oid, mid)] = interval
                    machine_choice[(jid, oid)][mid] = lit
                    all_intervals.append((mid, interval, lit))
                    choice_literals.append(lit)

                # 每个 operation 必须选 exactly one machine
                model.Add(sum(choice_literals) == 1)

        # ------------------------------
        # 前后工序顺序约束 + AGV运输时延
        # ------------------------------
        for job in self.jobs:
            for op in job.ops:
                jid, oid = op.job_id, op.op_id
                if oid == 0:
                    continue

                for mid in op.machine_options:
                    for pmid in job.ops[oid - 1].machine_options:
                        # 计算AGV运输延迟
                        agv_delay = 0
                        if self.consider_agv_delay:
                            agv_delay = int(self.agv_delay_estimator(pmid, mid))
                        
                        # prev_end + agv_delay <= this_start  (If both chosen)
                        model.Add(
                            end_vars[(jid, oid - 1, pmid)] + agv_delay
                            <= start_vars[(jid, oid, mid)]
                        ).OnlyEnforceIf(
                            [
                                machine_choice[(jid, oid - 1)][pmid],
                                machine_choice[(jid, oid)][mid],
                            ]
                        )

        # ------------------------------
        # 机器不重叠
        # ------------------------------
        for (jid, oid, mid), interval in interval_vars.items():
            machine_to_intervals[mid].append(interval)

        for mid, intervals in machine_to_intervals.items():
            model.AddNoOverlap(intervals)

        # ------------------------------
        # AGV资源约束（如果指定了n_agvs）
        # ------------------------------
        transfer_intervals = []
        if self.n_agvs is not None and self.consider_agv_delay:
            # 为每个转运任务创建interval变量
            for job in self.jobs:
                for op in job.ops:
                    jid, oid = op.job_id, op.op_id
                    if oid == 0:
                        continue  # 第一个operation没有前置转运
                    
                    # 对于每对可能的机器选择，创建转运interval
                    for mid in op.machine_options:
                        for pmid in job.ops[oid - 1].machine_options:
                            # 计算转运时间
                            transfer_time = int(self.agv_delay_estimator(pmid, mid))
                            if transfer_time == 0:
                                continue  # 同机器不需要转运
                            
                            # 转运开始时间 = 前一operation结束时间
                            transfer_start = end_vars[(jid, oid - 1, pmid)]
                            transfer_end = model.NewIntVar(0, horizon, 
                                                          f"transfer_end_{jid}_{oid}_m{pmid}_to_m{mid}")
                            
                            # transfer_end = transfer_start + transfer_time
                            model.Add(transfer_end == transfer_start + transfer_time).OnlyEnforceIf([
                                machine_choice[(jid, oid - 1)][pmid],
                                machine_choice[(jid, oid)][mid],
                            ])
                            
                            # 创建可选interval（只有当两个机器都被选中时才激活）
                            both_chosen = model.NewBoolVar(f"both_chosen_{jid}_{oid}_m{pmid}_to_m{mid}")
                            model.AddMultiplicationEquality(both_chosen, [
                                machine_choice[(jid, oid - 1)][pmid],
                                machine_choice[(jid, oid)][mid],
                            ])
                            
                            transfer_interval = model.NewOptionalIntervalVar(
                                transfer_start, transfer_time, transfer_end,
                                both_chosen,
                                f"transfer_{jid}_{oid}_m{pmid}_to_m{mid}"
                            )
                            transfer_intervals.append(transfer_interval)
            
            # 添加cumulative约束：任何时刻使用的AGV不超过n_agvs
            # 使用AddCumulative: sum of demands <= capacity
            if transfer_intervals:
                demands = [1] * len(transfer_intervals)  # 每个转运占用1个AGV
                model.AddCumulative(transfer_intervals, demands, self.n_agvs)

        # ------------------------------
        # 目标：最小化 makespan
        # ------------------------------
        makespan = model.NewIntVar(0, horizon, "makespan")
        model.AddMaxEquality(makespan, [end_vars[k] for k in end_vars])
        model.Minimize(makespan)

        # ------------------------------
        # 求解
        # ------------------------------
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 10.0
        solver.parameters.num_search_workers = 8

        status = solver.Solve(model)

        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError("No feasible solution found by OR-Tools.")

        # ==========================================================
        # 构造 JobSolverResult（与 PDR 完全一致）
        # ==========================================================
        machine_schedule = {m.id: [] for m in self.machines}
        op_meta = {}
        transfers = []

        for job in self.jobs:
            prev_machine = None
            prev_end = 0.0
            for op in job.ops:
                jid, oid = op.job_id, op.op_id

                # 查找被选择的 machine
                chosen_mid = None
                for mid, lit in machine_choice[(jid, oid)].items():
                    if solver.BooleanValue(lit):
                        chosen_mid = mid
                        break

                s = solver.Value(start_vars[(jid, oid, chosen_mid)])
                e = solver.Value(end_vars[(jid, oid, chosen_mid)])

                machine_schedule[chosen_mid].append((s, e, jid, oid))
                op_meta[(jid, oid)] = {
                    "assigned_machine": chosen_mid,
                    "est_start": s,
                    "est_end": e,
                    "prev_machine": prev_machine,
                }

                # 记录所有操作的转移信息（包括同机器操作）
                # 这与 priority_greedy 的行为一致，为 RouteSolver 提供完整的机器分配数据
                if prev_machine is not None:
                    transfers.append(
                        {
                            "job_id": jid,
                            "op_id": oid,
                            "from_machine": prev_machine,
                            "to_machine": chosen_mid,
                            "ready_time": prev_end,
                        }
                    )
                else:
                    # 第一个操作：from_machine 为起始机器（None 或 chosen_mid）
                    transfers.append(
                        {
                            "job_id": jid,
                            "op_id": oid,
                            "from_machine": chosen_mid,
                            "to_machine": chosen_mid,
                            "ready_time": 0.0,
                        }
                    )

                prev_machine = chosen_mid
                prev_end = e

        # 排序（甘特图更美观）
        for mid in machine_schedule:
            machine_schedule[mid].sort(key=lambda x: x[0])

        return JobSolverResult(
            machine_schedule,
            op_meta,
            transfers,
            {
                "makespan": solver.Value(makespan),
                "rule": "ORTOOLS_OPTIMAL",
                "consider_agv_delay": self.consider_agv_delay,
                "n_agvs": self.n_agvs if self.n_agvs is not None else "unlimited",
            },
        )
