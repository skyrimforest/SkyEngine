'''
@Project ：SkyEngine 
@File    ：ORScheduler.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/26 21:26
'''
# ORTools-based optimal job-shop solver (CP-SAT)
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from ortools.sat.python import cp_model


# ----------------------------
# Minimal data class templates
# ----------------------------
# Replace these with your project's actual definitions if available.
@dataclass
class Operation:
    job_id: int
    op_id: int
    proc_time: int
    machine_options: Optional[List[int]] = None
    release: float = 0.0  # use int in CP model (seconds / time unit)


@dataclass
class Job:
    job_id: int
    ops: List[Operation]
    due: Optional[float] = None


@dataclass
class Machine:
    id: int


@dataclass
class JobSolverResult:
    machine_schedule: Dict[int, List[Tuple[int, int, int, int]]]
    op_meta: Dict[Tuple[int, int], Dict]
    transfer_requests: List[Dict]
    info: Dict


# ----------------------------
# OR-Tools Scheduler
# ----------------------------
class ORToolsScheduler:
    def __init__(self, jobs: List[Job], machines: List[Machine], max_time_in_seconds: int = 30, time_granularity: int = 1):
        """
        :param jobs: list of Job objects
        :param machines: list of Machine objects
        :param max_time_in_seconds: CP-SAT solver time limit (seconds)
        :param time_granularity: scale factor for converting floats -> ints (default 1)
        """
        self.jobs = jobs
        self.machines = machines
        self.job_map = {j.job_id: j for j in jobs}
        self.max_time_in_seconds = max_time_in_seconds
        self.time_granularity = int(time_granularity)

    def _scale(self, val: float) -> int:
        return int(round(val * self.time_granularity))

    def solve(self) -> JobSolverResult:
        model = cp_model.CpModel()

        # Collect all operations
        ops = []
        for job in self.jobs:
            for op in job.ops:
                ops.append(op)

        # horizon upper bound: sum of all durations (scaled) + max release
        total_proc = sum(self._scale(op.proc_time) for op in ops)
        max_release = max((self._scale(getattr(op, "release", 0.0)) for op in ops), default=0)
        horizon = total_proc + max_release + 1

        # Variables stores
        # op_to_vars[(job_id, op_id)][machine_id] = (start_var, end_var, interval_var, presence_var)
        op_to_vars: Dict[Tuple[int, int], Dict[int, Tuple[cp_model.IntVar, cp_model.IntVar, cp_model.IntervalVar, cp_model.IntVar]]] = {}

        # For each machine, list of interval vars (for AddNoOverlap)
        machine_intervals: Dict[int, List[cp_model.IntervalVar]] = {m.id: [] for m in self.machines}

        # Create vars for each operation and each candidate machine
        for job in self.jobs:
            for op in job.ops:
                key = (op.job_id, op.op_id)
                op_to_vars[key] = {}
                candidates = op.machine_options if op.machine_options else [m.id for m in self.machines]
                duration = self._scale(op.proc_time)
                release = self._scale(getattr(op, "release", 0.0))

                presences = []
                for mid in candidates:
                    s = model.NewIntVar(0, horizon, f"s_j{op.job_id}_o{op.op_id}_m{mid}")
                    e = model.NewIntVar(0, horizon, f"e_j{op.job_id}_o{op.op_id}_m{mid}")
                    p = model.NewBoolVar(f"p_j{op.job_id}_o{op.op_id}_m{mid}")
                    iv = model.NewOptionalIntervalVar(s, duration, e, p, f"iv_j{op.job_id}_o{op.op_id}_m{mid}")

                    # Respect release times: if present, start >= release
                    model.Add(s >= release).OnlyEnforceIf(p)

                    op_to_vars[key][mid] = (s, e, iv, p)
                    machine_intervals[mid].append(iv)
                    presences.append(p)

                # Exactly one machine chosen for this operation
                model.Add(sum(presences) == 1)

        # Machine no-overlap constraints
        for mid, intervals in machine_intervals.items():
            if intervals:
                model.AddNoOverlap(intervals)

        # Precedence constraints: op_k+1 cannot start before op_k ends (for same job)
        for job in self.jobs:
            for idx in range(1, len(job.ops)):
                prev = job.ops[idx - 1]
                cur = job.ops[idx]
                prev_key = (prev.job_id, prev.op_id)
                cur_key = (cur.job_id, cur.op_id)

                # prev end = sum_over_machines (end_m * presence_m)  -- handled with linearization using BigM
                # We can enforce: for every machine assignment combination:
                #    end_prev_on_m <= start_cur_on_n + (1 - p_prev_m)*H + (1 - p_cur_n)*H
                # which is equivalent to: if prev on m and cur on n then e_prev_m <= s_cur_n
                for m_prev, vars_prev in op_to_vars[prev_key].items():
                    s_prev, e_prev, iv_prev, p_prev = vars_prev
                    for m_cur, vars_cur in op_to_vars[cur_key].items():
                        s_cur, e_cur, iv_cur, p_cur = vars_cur
                        # enforce e_prev_m <= s_cur_n when both presence true
                        model.Add(e_prev <= s_cur).OnlyEnforceIf([p_prev, p_cur])

        # Objective: minimize makespan (max end among all chosen intervals)
        makespan = model.NewIntVar(0, horizon, "makespan")

        # For each op, link chosen end to candidate ends:
        all_end_literals = []
        for key, choices in op_to_vars.items():
            # create an end var for the operation (not optional) by using element selection
            op_end = model.NewIntVar(0, horizon, f"end_op_{key[0]}_{key[1]}")
            # For each candidate mid, if presence then op_end == e_mid
            for mid, (s_var, e_var, iv, p_var) in choices.items():
                # If p_var true then op_end == e_var
                model.Add(op_end == e_var).OnlyEnforceIf(p_var)
            # This ensures op_end equals the end of the chosen machine
            all_end_literals.append(op_end)

        # makespan >= each op end
        for e_var in all_end_literals:
            model.Add(makespan >= e_var)
        model.Minimize(makespan)

        # Solve
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.max_time_in_seconds
        solver.parameters.num_search_workers = 8

        result = solver.Solve(model)

        if result not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError(f"OR-Tools solver failed or timed out: status={result}")

        # Parse solution: build machine_schedule and op_meta
        machine_schedule: Dict[int, List[Tuple[int, int, int, int]]] = {m.id: [] for m in self.machines}
        op_meta: Dict[Tuple[int, int], Dict] = {}
        transfer_requests: List[Dict] = []

        # For each op, find chosen machine and its start,end
        for key, choices in op_to_vars.items():
            jid, oid = key
            assigned_mid = None
            assigned_s = None
            assigned_e = None
            for mid, (s_var, e_var, iv, p_var) in choices.items():
                if solver.Value(p_var):
                    assigned_mid = mid
                    assigned_s = solver.Value(s_var)
                    assigned_e = solver.Value(e_var)
                    break
            assert assigned_mid is not None, f"No machine assigned for op {key}"

            machine_schedule[assigned_mid].append((assigned_s, assigned_e, jid, oid))
            op_meta[(jid, oid)] = {
                "assigned_machine": assigned_mid,
                "est_start": assigned_s,
                "est_end": assigned_e,
            }

        # Sort per machine schedule by start time
        for mid in machine_schedule:
            machine_schedule[mid].sort(key=lambda x: x[0])

        # Construct transfer_requests from sequencing in jobs
        for job in self.jobs:
            for idx in range(1, len(job.ops)):
                prev_key = (job.job_id, idx - 1)
                cur_key = (job.job_id, idx)
                prev_m = op_meta[prev_key]['assigned_machine']
                cur_m = op_meta[cur_key]['assigned_machine']
                prev_end = op_meta[prev_key]['est_end']
                if prev_m != cur_m:
                    transfer_requests.append({
                        "job_id": job.job_id,
                        "op_id": idx,
                        "from": prev_m,
                        "to": cur_m,
                        "time": prev_end
                    })

        makespan_val = solver.Value(makespan)
        info = {"makespan": makespan_val, "status": solver.StatusName(result)}

        # Convert scaled times back if time_granularity != 1
        if self.time_granularity != 1:
            # convert machine_schedule times and op_meta times back to floats
            def descale(x): return x / self.time_granularity
            for mid, tasks in machine_schedule.items():
                machine_schedule[mid] = [(descale(s), descale(e), jid, oid) for (s, e, jid, oid) in tasks]
            for k, v in op_meta.items():
                op_meta[k] = {
                    "assigned_machine": v["assigned_machine"],
                    "est_start": v["est_start"] / self.time_granularity,
                    "est_end": v["est_end"] / self.time_granularity
                }
            for tr in transfer_requests:
                tr["time"] = tr["time"] / self.time_granularity
            info["makespan"] = info["makespan"] / self.time_granularity

        return JobSolverResult(machine_schedule, op_meta, transfer_requests, info)
