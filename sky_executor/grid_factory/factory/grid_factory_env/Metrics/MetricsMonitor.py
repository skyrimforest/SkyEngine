from gymnasium import Wrapper
import numpy as np


class MetricsMonitor(Wrapper):

    def __init__(self, env):
        super().__init__(env)

        # --- 所有要记录的指标 ---
        self.metrics = {
            "agv_positions": [],  # 每步 positions
            "agv_idle": [],  # 每步是否 idle
            "op_finish_times": {},  # (job_id, op_id) -> time
            "job_finish_times": {},  # job_id -> time
            "machine_busy": {},  # machine_id -> busy count
            "machine_total_steps": 0,
        }

        self._step_count = 0

    # ----------------------------------------------------------------------
    # 拦截 reset()
    # ----------------------------------------------------------------------
    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)

        # 清理指标
        self.metrics = {
            "agv_positions": [],  # 每步 positions
            "agv_idle": [],  # 每步是否 idle
            "op_finish_times": {},  # (job_id, op_id) -> time
            "job_finish_times": {},  # job_id -> time
            "machine_busy": {},  # machine_id -> busy count
            "machine_total_steps": 0,
        }

        self._step_count = 0

        return obs

    # ----------------------------------------------------------------------
    # 拦截 step()
    # ----------------------------------------------------------------------
    def step(self, action):
        # --- step ---
        obs, reward, terminated, truncated, info = self.env.step(action)

        self._step_count += 1

        # --- 统计 AGV 位置 ---
        positions = [tuple(pos) for pos in self.env.grid.positions_xy]
        self.metrics["agv_positions"].append(positions)

        # --- 统计 AGV idle 状态 ---
        idle_list = []
        for t in self.env.agv_current_task:
            idle_list.append(t is None)
        self.metrics["agv_idle"].append(idle_list)

        # --- 统计 machine 状态 ---
        self.metrics["machine_total_steps"] += 1
        for m in self.env.machines:
            if m.id not in self.metrics["machine_busy"]:
                self.metrics["machine_busy"][m.id] = 0

            if m.current_op is not None:
                self.metrics["machine_busy"][m.id] += 1

        # --- 统计 operation 完成 ---
        if hasattr(self.env, "finish_operations"):
            for op in self.env.finish_operations:
                key = (op.job_id, op.op_id)
                if key not in self.metrics["op_finish_times"]:
                    self.metrics["op_finish_times"][key] = op.release

        return obs, reward, terminated, truncated, info

    # ----------------------------------------------------------------------
    # 计算最终 metrics（你需要手动调用）
    # ----------------------------------------------------------------------
    def compute_metrics(self):

        result = {}

        # === AGV 路径总长度 ===
        pos = self.metrics["agv_positions"]
        if len(pos) > 1:
            total_dist = 0
            for t in range(1, len(pos)):
                for i in range(len(pos[t])):
                    x1, y1 = pos[t][i]
                    x2, y2 = pos[t - 1][i]
                    total_dist += abs(x1 - x2) + abs(y1 - y2)
            result["agv_total_distance"] = total_dist

        # === AGV idle steps ===
        result["agv_idle_steps"] = int(np.sum(np.array(self.metrics["agv_idle"])))

        # === Job 相关指标 ===
        op_finish = self.metrics["op_finish_times"]
        job_last = {}

        for (job_id, op_id), ft in op_finish.items():
            job_last[job_id] = max(job_last.get(job_id, 0), ft)

        if job_last:
            result["makespan"] = max(job_last.values())
            result["mean_job_completion"] = np.mean(list(job_last.values()))
            result["jobs_completed"] = len(job_last)

        # === 机器利用率 ===
        util = {}
        for mid, busy in self.metrics["machine_busy"].items():
            util[mid] = busy / self.metrics["machine_total_steps"]
        result["machine_utilization"] = util

        return result
