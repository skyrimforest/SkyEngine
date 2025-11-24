from gymnasium import Wrapper
import numpy as np


"""
* $n$：作业（Job）的数量。
* $m$：机器（Machine）的数量。
* $C_j$：作业 $j$ 的**完工时间** (Completion Time)，即该作业最后一道工序完成的时间。
* $r_j$：作业 $j$ 的**发布时间** (Release Time/Arrival Time)，通常默认为 0。
* $d_j$：作业 $j$ 的**交货期** (Due Date)，即客户期望的完成时间，可以用来判断是否延迟或者过早。
* $p_{ij}$：作业 $j$ 在机器 $i$ 上的加工时间。
"""


class MetricsTimeMonitor(Wrapper):

    def __init__(self, env):
        super().__init__(env)

        # --- 所有要记录的指标 ---
        """
        make_span: 最大完工时间
        total_flow_time: 所有任务完成所需要的时间
        mean_flow_time: 所有任务完成所需要的时间
        """
        self.metrics = {
            "make_span": 0,
            "total_flow_time": 0,
            "mean_flow_time": 0,
        }

        self._step_count = 0

    # ----------------------------------------------------------------------
    # 拦截 reset()
    # ----------------------------------------------------------------------
    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._step_count = 0
        # 清理指标
        for k in self.metrics:
            self.metrics[k] = 0
        return obs

    # ----------------------------------------------------------------------
    # 拦截 step()
    # ----------------------------------------------------------------------
    def step(self, action):
        """
        **1. 最大完工时间 (Makespan, $C_{\max}$)**
        这是 JSP 中最常用的优化目标。指所有作业全部做完的那一刻。
        $$C_{\max} = \max(C_1, C_2, ..., C_n)$$

        **代码逻辑：** 遍历所有 Job 的结束时间，取最大值。

        **2. 总流程时间 (Total Flow Time, $TFT$)**
        指所有作业在车间内停留的总时间。
        $$TFT = \sum_{j=1}^{n} (C_j - r_j)$$
        *(如果所有 $r_j=0$，则等于所有完工时间之和)*

        **3. 平均流程时间 (Mean Flow Time, $MFT$)**
        $$MFT = \frac{\sum_{j=1}^{n} (C_j - r_j)}{n}$$
        """
        # --- step ---
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1

        # --- 统计 Make Span ---
        positions = [tuple(pos) for pos in self.env.grid.positions_xy]
        self.metrics["agv_positions"].append(positions)
        
        # --- 统计 总流程时间 ---
        positions = [tuple(pos) for pos in self.env.grid.positions_xy]
        self.metrics["agv_positions"].append(positions)

        # --- 统计 总流程时间 ---
        self.metrics["total_flow_time"] += sum([job.finish_time - job.arrival_time for job in self.env.jobs])
        
        return obs, reward, terminated, truncated, info

    # ----------------------------------------------------------------------
    # 计算最终 metrics（你需要手动调用）
    # ----------------------------------------------------------------------
    def compute_metrics(self):
        pass
