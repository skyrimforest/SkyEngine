'''
@Project ：SkyEngine 
@File    ：test_all_priority_solver.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/26 21:12
'''

import random
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Dict, Any, Callable
from enum import Enum


# =========================================================================
# 1. 模拟你的基础数据结构 (实际项目中请替换为 from sky_executor... import ...)
# =========================================================================

from sky_executor.grid_factory.factory.Utils.structure import Operation,Machine,Job,JobSolverResult

# =========================================================================
# 2. 引入 PDR 调度器 (包含 MWKR, MOPNR, FDD等)
# =========================================================================

class DispatchRule(Enum):
    SPT = "SPT"
    LPT = "LPT"
    EDD = "EDD"
    FIFO = "FIFO"
    MWKR = "MWKR"
    MOPNR = "MOPNR"
    FDD_MWKR = "FDD/MWKR"


class PDRScheduler:
    def __init__(self, jobs: List[Job], machines: List[Machine]):
        self.jobs = jobs
        self.machines = machines
        self.job_map = {j.job_id: j for j in jobs}
        self.remaining_work = {}
        self.remaining_ops = {}

    def _reset_state(self):
        self.remaining_work = {j.job_id: sum(o.proc_time for o in j.ops) for j in self.jobs}
        self.remaining_ops = {j.job_id: len(j.ops) for j in self.jobs}

    def solve(self, rule: str = DispatchRule.MWKR.value) -> JobSolverResult:
        self._reset_state()
        m_avail = {m.id: 0.0 for m in self.machines}
        machine_schedule = {m.id: [] for m in self.machines}
        op_meta = {}
        transfer_requests = []

        ready_ops = []
        for job in self.jobs:
            if job.ops: ready_ops.append(job.ops[0])

        total_ops = sum(len(j.ops) for j in self.jobs)
        ops_processed = 0

        while ops_processed < total_ops:
            if not ready_ops: break

            # 根据规则排序 Ready List
            ready_ops.sort(key=lambda op: self._calculate_priority(op, rule, op_meta))

            best_op = ready_ops.pop(0)
            jid = best_op.job_id

            # 前序约束
            prev_finish = 0.0
            prev_machine = None
            if best_op.op_id > 0:
                prev_info = op_meta[(jid, best_op.op_id - 1)]
                prev_finish = prev_info['est_end']
                prev_machine = prev_info['assigned_machine']
            else:
                prev_finish = best_op.release

            # 机器选择 (Greedy)
            best_m, best_s, best_e = None, None, float('inf')
            candidates = best_op.machine_options if best_op.machine_options else [m.id for m in self.machines]

            for mid in candidates:
                start = max(m_avail[mid], prev_finish, best_op.release)
                end = start + best_op.proc_time
                if end < best_e:
                    best_e = end;
                    best_s = start;
                    best_m = mid

            # 更新状态
            machine_schedule[best_m].append((best_s, best_e, jid, best_op.op_id))
            m_avail[best_m] = best_e
            op_meta[(jid, best_op.op_id)] = {'assigned_machine': best_m, 'est_end': best_e,
                                             'prev_machine': prev_machine}

            if prev_machine is not None and prev_machine != best_m:
                transfer_requests.append({'job_id': jid, 'op_id': best_op.op_id,
                                          'from': prev_machine, 'to': best_m, 'time': prev_finish})

            self.remaining_work[jid] -= best_op.proc_time
            self.remaining_ops[jid] -= 1
            ops_processed += 1

            if best_op.op_id + 1 < len(self.jobs[jid].ops):
                ready_ops.append(self.jobs[jid].ops[best_op.op_id + 1])

        makespan = max((t[1] for tasks in machine_schedule.values() for t in tasks), default=0.0)
        return JobSolverResult(machine_schedule, op_meta, transfer_requests, {"makespan": makespan, "rule": rule})

    def _calculate_priority(self, op, rule, op_meta):
        jid = op.job_id
        # 若没有 due_date 属性，默认为无穷大
        due = getattr(self.job_map[jid], 'due', 9999) or 9999

        # 估算当前时刻 t (用于 FDD)
        t_now = op.release
        if op.op_id > 0:
            t_now = op_meta[(jid, op.op_id - 1)]['est_end']

        if rule == "SPT": return op.proc_time
        if rule == "LPT": return -op.proc_time
        if rule == "EDD": return due
        if rule == "FIFO": return op.release
        if rule == "MWKR": return -self.remaining_work[jid]
        if rule == "MOPNR": return -self.remaining_ops[jid]
        if rule == "FDD/MWKR":
            # (交期 - 当前时间) / 剩余工作量
            rem_work = self.remaining_work[jid] if self.remaining_work[jid] > 1e-6 else 1e-6
            return (due - t_now) / rem_work
        return op.release

from ortools.sat.python import cp_model


class OptimalORToolsSolver:
    """
    使用 OR-Tools CP-SAT 进行最优求解（Minimize Makespan）
    支持：
    - 任意数量的 Job
    - 任意数量的 Machine
    - 每个 Operation 具有多个 machine_options
    """

    def __init__(self, jobs: List[Job], machines: List[Machine]):
        self.jobs = jobs
        self.machines = machines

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
        # 前后工序顺序约束
        # ------------------------------
        for job in self.jobs:
            for op in job.ops:
                jid, oid = op.job_id, op.op_id
                if oid == 0:
                    continue

                for mid in op.machine_options:
                    for pmid in job.ops[oid - 1].machine_options:
                        # prev_end <= this_start  (If both chosen)
                        model.Add(
                            end_vars[(jid, oid - 1, pmid)] <= start_vars[(jid, oid, mid)]
                        ).OnlyEnforceIf([
                            machine_choice[(jid, oid - 1)][pmid],
                            machine_choice[(jid, oid)][mid]
                        ])

        # ------------------------------
        # 机器不重叠
        # ------------------------------
        for (jid, oid, mid), interval in interval_vars.items():
            machine_to_intervals[mid].append(interval)

        for mid, intervals in machine_to_intervals.items():
            model.AddNoOverlap(intervals)

        # ------------------------------
        # 目标：最小化 makespan
        # ------------------------------
        makespan = model.NewIntVar(0, horizon, "makespan")
        model.AddMaxEquality(
            makespan,
            [end_vars[k] for k in end_vars]
        )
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
                    "est_end": e,
                    "prev_machine": prev_machine
                }

                if prev_machine is not None and prev_machine != chosen_mid:
                    transfers.append({
                        "job_id": jid,
                        "op_id": oid,
                        "from": prev_machine,
                        "to": chosen_mid,
                        "time": s
                    })

                prev_machine = chosen_mid

        # 排序（甘特图更美观）
        for mid in machine_schedule:
            machine_schedule[mid].sort(key=lambda x: x[0])

        return JobSolverResult(
            machine_schedule,
            op_meta,
            transfers,
            {"makespan": solver.Value(makespan), "rule": "ORTOOLS_OPTIMAL"}
        )

# =========================================================================
# 3. 定制化的高颜值绘图函数 (替代 job_shop_lib)
# =========================================================================

def draw_beautiful_gantt(result: JobSolverResult, machines: List[Machine], title="Job Shop Schedule"):
    """
    使用 Matplotlib 绘制美观的甘特图
    """
    schedule = result.machine_schedule
    makespan = result.stats['makespan']
    rule_name = result.stats.get('rule', 'Unknown')

    fig, ax = plt.subplots(figsize=(12, 6))

    # 颜色映射 (Tab20 适合区分不同的 Job)
    cmap = plt.get_cmap('tab20')

    # 设定 Y 轴
    m_ids = [m.id for m in machines]
    m_ids.sort(reverse=True)  # 机器 0 在最上面不太符合直觉，通常倒序排列

    # 绘制 Bar
    for m_id, tasks in schedule.items():
        for (start, end, job_id, op_id) in tasks:
            duration = end - start
            color = cmap(job_id % 20)

            # 绘制矩形
            # barh(y, width, left=x)
            rect = ax.barh(m_id, duration, left=start, height=0.6, align='center',
                           color=color, edgecolor='black', alpha=0.85)

            # 添加文字标签 (居中)
            # 如果色块太小，就不显示文字
            if duration > (makespan * 0.02):
                ax.text(start + duration / 2, m_id, f"J{job_id}\nO{op_id}",
                        ha='center', va='center', color='white', fontsize=8, fontweight='bold')

    # 美化图表
    ax.set_yticks(m_ids)
    ax.set_yticklabels([f"Machine {i}" for i in m_ids], fontsize=10, fontweight='bold')
    ax.set_xlabel("Time", fontsize=11)
    ax.set_title(f"{title} (Rule: {rule_name}, Makespan: {makespan:.1f})", fontsize=14, fontweight='bold')

    # 设置 X 轴范围
    ax.set_xlim(0, makespan * 1.05)

    # 添加网格线 (垂直)
    ax.grid(axis='x', linestyle='--', alpha=0.5)

    # 创建图例 (只显示 Job)
    # 获取唯一的 job_id
    unique_jobs = set()
    for tasks in schedule.values():
        for t in tasks: unique_jobs.add(t[2])

    patches = [mpatches.Patch(color=cmap(j % 20), label=f'Job {j}') for j in sorted(unique_jobs)]
    ax.legend(handles=patches, bbox_to_anchor=(1.01, 1), loc='upper left', title="Jobs")

    plt.tight_layout()
    plt.show()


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
            Operation(j, 2, [2, 3], p3)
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
        "ORTOOLS_OPTIMAL"
    ]

    best_makespan = float('inf')
    best_result = None

    all_result=[]
    for rule in rules_to_test:
        if rule == "ORTOOLS_OPTIMAL":
            print(">>> 使用 OR-Tools 最优求解器...")
            result = optimal_solver.solve()
        else:
            result = solver.solve(rule=rule)

        mk = result.stats['makespan']
        print(f"Rule: {rule:10} | Makespan: {mk:.2f}")

        all_result.append(result)
        if mk < best_makespan:
            best_makespan = mk
            best_result = result

    print("-" * 50)
    print(f">>> 最优规则是: {best_result.stats['rule']} (Makespan: {best_makespan})")

    # 5. 画出最优结果
    print(">>> 正在绘制甘特图...")
    draw_beautiful_gantt(best_result, machines, title="Best Static Schedule")
    for result in all_result:
        draw_beautiful_gantt(result, machines, title="Best Static Schedule")
