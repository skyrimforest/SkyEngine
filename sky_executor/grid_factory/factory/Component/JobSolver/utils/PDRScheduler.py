'''
@Project ：SkyEngine 
@File    ：PDRScheduler.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/26 21:03
'''
'''
@Class   : PDRScheduler
@Desc    : A unified heuristic solver supporting multiple priority dispatching rules.
@Rules   : SPT, LPT, EDD, FIFO, MWKR, MOPNR, FDD/MWKR
'''

from enum import Enum


class DispatchRule(Enum):
    SPT = "SPT"  # Shortest Processing Time
    LPT = "LPT"  # Longest Processing Time
    EDD = "EDD"  # Earliest Due Date
    FIFO = "FIFO"  # First In First Out (Release Time)
    MWKR = "MWKR"  # Most Work Remaining
    MOPNR = "MOPNR"  # Most Operations Remaining
    FDD_MWKR = "FDD/MWKR"  # Flow Due Date / Most Work Remaining Ratio


class PDRScheduler:
    def __init__(self, jobs: List[Job], machines: List[Machine]):
        self.jobs = jobs
        self.machines = machines
        self.job_map = {j.job_id: j for j in jobs}

        # Dynamic State Tracking
        self.remaining_work = {}
        self.remaining_ops = {}
        self.current_op_index = {}  # Tracks which op is next for each job

        self._reset_state()

    def _reset_state(self):
        self.remaining_work = {j.job_id: sum(o.proc_time for o in j.ops) for j in self.jobs}
        self.remaining_ops = {j.job_id: len(j.ops) for j in self.jobs}
        self.current_op_index = {j.job_id: 0 for j in self.jobs}

    def solve(self, rule: str = DispatchRule.MWKR.value,
              transfer_estimator: Callable[[int, int], float] = lambda a, b: 0.0) -> JobSolverResult:

        self._reset_state()

        # Setup Output Structures
        m_avail = {m.id: 0.0 for m in self.machines}
        machine_schedule = {m.id: [] for m in self.machines}
        op_meta = {}  # Key: (job_id, op_id)
        transfer_requests = []

        # Initialize Ready List with first operation of each job
        ready_ops = []
        for job in self.jobs:
            if job.ops:
                ready_ops.append(job.ops[0])

        total_ops = sum(len(j.ops) for j in self.jobs)
        ops_processed = 0

        while ops_processed < total_ops:
            if not ready_ops:
                break  # Should not happen unless graph is disconnected/done

            # --- KEY: Sort Ready List based on Rule ---
            # We sort every iteration because dynamic rules (MWKR, FDD) change state
            ready_ops.sort(key=lambda op: self._calculate_priority(op, rule, op_meta, m_avail))

            # Pick best op
            best_op = ready_ops.pop(0)
            jid = best_op.job_id

            # --- Routing / Machine Selection (Greedy) ---
            # Determine earliest start time based on predecessor
            prev_finish_time = 0.0
            prev_machine = None

            if best_op.op_id > 0:
                prev_info = op_meta[(jid, best_op.op_id - 1)]
                prev_finish_time = prev_info['est_end']
                prev_machine = prev_info['assigned_machine']
            else:
                prev_finish_time = best_op.release

            # Select Machine
            best_m_id = None
            best_s, best_e = None, float('inf')

            candidates = best_op.machine_options if best_op.machine_options else [m.id for m in self.machines]

            for mid in candidates:
                transfer = 0.0
                if prev_machine is not None and prev_machine != mid:
                    transfer = transfer_estimator(prev_machine, mid)

                # Available time is max of Machine availability OR Job readiness
                start = max(m_avail[mid], prev_finish_time + transfer, best_op.release)
                end = start + best_op.proc_time

                if end < best_e:
                    best_e = end
                    best_s = start
                    best_m_id = mid

            # --- Commit Assignment ---
            machine_schedule[best_m_id].append((best_s, best_e, jid, best_op.op_id))
            m_avail[best_m_id] = best_e

            op_meta[(jid, best_op.op_id)] = {
                'assigned_machine': best_m_id,
                'est_start': best_s,
                'est_end': best_e,
                'prev_machine': prev_machine
            }

            if prev_machine is not None and prev_machine != best_m_id:
                transfer_requests.append({
                    'job_id': jid, 'op_id': best_op.op_id,
                    'from_machine': prev_machine, 'to_machine': best_m_id,
                    'ready_time': prev_finish_time
                })

            # --- Update State for Rules ---
            self.remaining_work[jid] -= best_op.proc_time
            self.remaining_ops[jid] -= 1
            ops_processed += 1

            # Add Successor
            next_idx = best_op.op_id + 1
            if next_idx < len(self.jobs[jid].ops):
                ready_ops.append(self.jobs[jid].ops[next_idx])

        # Stats
        makespan = max((t[1] for tasks in machine_schedule.values() for t in tasks), default=0.0)
        return JobSolverResult(machine_schedule, op_meta, transfer_requests,
                               {"makespan": makespan, "rule": rule})

    def _calculate_priority(self, op: Operation, rule: str, op_meta: dict, m_avail: dict) -> float:
        """
        Returns a value to minimize (Standard Sort).
        """
        jid = op.job_id
        # Get Job Deadline (Assume defined, else infinity)
        # Note: If your Job object doesn't have due_date, we default to huge number
        due_date = getattr(self.job_map[jid], 'due_date', float('inf')) or float('inf')

        # Estimate 'Current Time' for the job (When represents 'Now' for this op)
        # Usually it's when the job becomes available
        if op.op_id > 0:
            t_ready = op_meta[(jid, op.op_id - 1)]['est_end']
        else:
            t_ready = op.release

        # --- Rule Implementations ---

        if rule == DispatchRule.SPT.value:
            return op.proc_time

        elif rule == DispatchRule.LPT.value:
            # We want Max time -> Min negative
            return -op.proc_time

        elif rule == DispatchRule.EDD.value:
            return due_date

        elif rule == DispatchRule.FIFO.value:
            return op.release

        elif rule == DispatchRule.MWKR.value:
            # Most Work Remaining -> Highest Priority -> Lowest Value
            return -self.remaining_work[jid]

        elif rule == DispatchRule.MOPNR.value:
            # Most Ops Remaining -> Highest Priority -> Lowest Value
            return -self.remaining_ops[jid]

        elif rule == DispatchRule.FDD_MWKR.value:
            # Ratio: (Due - t) / Remaining Work
            # Smaller Ratio = Higher Priority (More Urgent relative to work left)
            urgency = due_date - t_ready
            work = self.remaining_work[jid]
            if work <= 1e-6: work = 1e-6  # Avoid div zero
            return urgency / work

        else:
            # Default to FIFO/SPT
            return op.release

if __name__ == '__main__':
    # 假设已经有了 jobs 和 machines 列表
    scheduler = PDRScheduler(jobs, machines)

    # 1. 运行 FDD/MWKR
    result_fdd = scheduler.solve(rule="FDD/MWKR")
    print(f"FDD/MWKR Makespan: {result_fdd.stats['makespan']}")

    # 2. 运行 MOPNR
    result_mopnr = scheduler.solve(rule="MOPNR")
    print(f"MOPNR Makespan: {result_mopnr.stats['makespan']}")

    # 3. 运行经典 SPT
    result_spt = scheduler.solve(rule="SPT")