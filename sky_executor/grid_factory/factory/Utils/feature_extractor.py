"""
统一特征提取器 — 所有调度器的唯一特征入口

提供两种模式:
1. extract()      — pairwise 模式: [n_idle, n_task, 8] + env_stats [7]
                    供规则式 Assigner (CouplingHungarian) 和 MoE Expert 使用
2. extract_raw()  — 节点特征模式: AGV / Task / Machine / Job / Map 全部原始状态
                    供 MoE-GRPO Encoder / GNN / Cross-Attention 使用
                    不做人为压缩，把全部信息都拿出来

=== Pairwise 特征 (8D) ===
0. distance           1. congestion         2. starvation
3. urgency            4. wait_time          5. competition
6. machine_ready_time 7. agv_workload

=== 节点特征维度 (extract_raw) ===
AGV    [10D]: pos_x, pos_y, is_idle, workload, total_distance,
            total_loaded_time, total_empty_time, total_idle_time,
            finished_task_count, has_task
Task    [9D]: src_x, src_y, dst_x, dst_y, has_dest, wait_time,
            urgency, create_time, n_candidate_machines
Machine [8D]: loc_x, loc_y, is_idle, has_history, total_work_time,
            processed_ops_count, current_op_remaining, current_op_proc_time
Job     [8D]: n_total_ops, n_finished_ops, n_pending_ops, n_processing_ops,
            completion_ratio, release_time, due_time, is_completed
Map     [5D]: grid_height, grid_width, obstacle_density,
            n_connected_components, n_zones_with_machines

=== 全局环境统计量 (env_stats, 7D) ===
0. avg_congestion         1. starvation_ratio      2. avg_wait
3. pending_ratio          4. loaded_utilization     5. episode_progress
6. recent_transport_delay

设计文档: explore/feature_extractor_refactor_plan.md
"""

import numpy as np
from collections import Counter
from typing import Dict, Any, List, Optional, Tuple

from .env_const import MAX_N_IDLE, MAX_N_TASK


def _manhattan(p1, p2):
    if p1 is None or p2 is None:
        return float('inf')
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


# 特征名 → 索引映射，供 compute_cost_matrix 使用
FEATURE_NAMES = [
    "distance",
    "congestion",
    "starvation",
    "urgency",
    "wait_time",
    "competition",
    "machine_ready_time",
    "agv_workload",
]
FEATURE_NAME_TO_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


class FeatureExtractor:
    """
    统一特征提取器 — 所有调度器的唯一特征入口。

    两种模式:
      extract()      — pairwise 特征 (供规则式 Assigner / MoE Expert)
      extract_raw()  — 全部节点原始状态 (供 Encoder / GNN / Cross-Attention)
    """

    # Pairwise 维度
    FEATURE_DIM = 8
    ENV_STATS_DIM = 7

    # 节点特征维度
    AGV_DIM = 10
    TASK_DIM = 9
    MACHINE_DIM = 8
    JOB_DIM = 8
    MAP_DIM = 5

    CONGESTION_RADIUS = 5
    COMPETITION_RADIUS = 8

    def __init__(
        self,
        distance_mode: str = "manhattan",
        bfs_distance_matrix: Optional[Dict[Tuple, float]] = None,
        max_steps: int = 1,
    ):
        """
        Args:
            distance_mode: "manhattan"（默认）或 "bfs"
            bfs_distance_matrix: {(pos1, pos2): distance} 的预计算字典
            max_steps: episode 预计总步数，用于计算 episode_progress
        """
        self.distance_mode = distance_mode
        self.bfs_distance_matrix = bfs_distance_matrix
        self.max_steps = max_steps

    def _distance(self, p1, p2) -> float:
        """计算两点间距离，支持 Manhattan 和 BFS 两种模式。"""
        if self.distance_mode == "bfs" and self.bfs_distance_matrix is not None:
            key = (p1, p2)
            return self.bfs_distance_matrix.get(key, _manhattan(p1, p2))
        return _manhattan(p1, p2)

    def _compute_pairwise(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        计算 pairwise 特征矩阵 [n_idle, n_task, 8]。

        独立于 extract() / extract_raw()，被两者共同调用。

        Returns:
            {
                "raw_features":   np.ndarray [n_idle, n_task, 8],  未归一化
                "pair_features":  np.ndarray [n_idle, n_task, 8],  归一化
                "idle_agents":    List[AGV],
                "transfers":      List[RoutingTask],
                "machines":       List[Machine],
                "idle_indices":   List[int],
            }
        """
        agents: List = obs.get("agents", [])
        machines: List = obs.get("machines", [])
        transfers: List = obs.get("pending_transfers", [])
        env_timeline = obs.get("env_timeline", 0)

        idle_agents = [a for a in agents if a.current_task is None]
        idle_indices = [i for i, a in enumerate(agents) if a.current_task is None]

        n_idle = len(idle_agents)
        n_task = len(transfers)

        empty_pair = np.zeros((0, 0, self.FEATURE_DIM), dtype=np.float32)

        if n_idle == 0 or n_task == 0:
            return {
                "raw_features": empty_pair.copy(),
                "pair_features": empty_pair.copy(),
                "idle_agents": idle_agents,
                "transfers": transfers,
                "machines": machines,
                "idle_indices": idle_indices,
            }

        # ---- 预计算 ----
        all_agv_positions = [(a.id, a.pos) for a in agents]
        machine_at = {m.location: m for m in machines}
        job_pending_count = Counter(t.job_id for t in transfers)

        task_competition = {}
        for j, task in enumerate(transfers):
            if task.destination is None:
                task_competition[j] = 0.0
                continue
            count = 0
            for ag in idle_agents:
                if self._distance(ag.pos, task.destination) < self.COMPETITION_RADIUS:
                    count += 1
            task_competition[j] = float(max(0, count - 1))

        # ---- 逐对计算 8D 特征 ----
        raw = np.zeros((n_idle, n_task, self.FEATURE_DIM), dtype=np.float32)

        for i, agent in enumerate(idle_agents):
            total_loaded = float(getattr(agent, 'total_loaded_time', 0))
            total_all = (
                total_loaded
                + float(getattr(agent, 'total_empty_time', 0))
                + float(getattr(agent, 'total_idle_time', 0))
            )
            agv_workload = total_loaded / max(total_all, 1)

            for j, task in enumerate(transfers):
                # 0. distance
                if task.destination is not None:
                    raw[i, j, 0] = self._distance(agent.pos, task.destination)
                else:
                    raw[i, j, 0] = float('inf')

                # 1. congestion
                congestion = 0
                if task.destination is not None:
                    for other_id, other_pos in all_agv_positions:
                        if other_id != agent.id and _manhattan(other_pos, task.destination) < self.CONGESTION_RADIUS:
                            congestion += 1
                raw[i, j, 1] = float(congestion)

                # 2. starvation
                starvation_score = 0.0
                if task.destination is not None:
                    dest_machine = machine_at.get(task.destination)
                    if dest_machine is not None:
                        if dest_machine.current_op is None:
                            starvation_score += 1.0
                            if not dest_machine.history_ops:
                                starvation_score += 0.5
                raw[i, j, 2] = starvation_score

                # 3. urgency (MWKR)
                raw[i, j, 3] = float(job_pending_count.get(task.job_id, 0))

                # 4. wait_time
                wait_time = max(
                    0,
                    env_timeline - (task.create_time if task.create_time >= 0 else task.ready_time),
                )
                raw[i, j, 4] = float(wait_time)

                # 5. competition
                raw[i, j, 5] = task_competition.get(j, 0.0)

                # 6. machine_ready_time
                machine_ready_penalty = 0.0
                if task.destination is not None:
                    dest_machine = machine_at.get(task.destination)
                    if dest_machine is not None and dest_machine.current_op is not None:
                        cur_op = dest_machine.current_op
                        proc_time = float(getattr(cur_op, 'proc_time', 0))
                        if proc_time > 0:
                            arrive_at = getattr(cur_op, 'arrive_machine_at', -1)
                            if arrive_at >= 0:
                                elapsed = max(0, env_timeline - arrive_at)
                            else:
                                elapsed = 0
                            remaining = max(0, proc_time - elapsed)
                            travel_est = raw[i, j, 0]
                            machine_ready_penalty = max(0, remaining - travel_est)
                raw[i, j, 6] = machine_ready_penalty

                # 7. agv_workload
                raw[i, j, 7] = agv_workload

        pair_features = self._normalize(raw)

        return {
            "raw_features": raw,
            "pair_features": pair_features,
            "idle_agents": idle_agents,
            "transfers": transfers,
            "machines": machines,
            "idle_indices": idle_indices,
        }

    def extract(self, obs: Dict[str, Any], mode: str = "default") -> Dict[str, Any]:
        """
        提取 pairwise 特征矩阵 + 环境统计量。

        Args:
            obs: task_observation dict, 包含 agents, machines, pending_transfers, env_timeline
            mode:
                "default"  — 返回全部字段（pairwise + raw + env_stats）
                "moe"      — MoE-GRPO 模式（pairwise + env_stats，numpy）
                "coupling" — 规则式 Assigner 模式（raw_features 为主）

        Returns:
            {
                "pair_features":  np.ndarray [n_idle, n_task, 8],  归一化
                "raw_features":   np.ndarray [n_idle, n_task, 8],  未归一化
                "env_stats":      np.ndarray [7],
                "idle_agents":    List[AGV],
                "transfers":      List[RoutingTask],
                "machines":       List[Machine],
                "idle_indices":   List[int],
            }
        """
        pw = self._compute_pairwise(obs)

        agents: List = obs.get("agents", [])
        machines: List = obs.get("machines", [])
        transfers: List = obs.get("pending_transfers", [])
        env_timeline = obs.get("env_timeline", 0)
        recent_delay = obs.get("recent_transport_delay", 0.0)

        env_stats = self._compute_env_stats(
            agents, machines, transfers, env_timeline, recent_delay
        )

        return {
            "pair_features": pw["pair_features"],
            "raw_features": pw["raw_features"],
            "env_stats": env_stats,
            "idle_agents": pw["idle_agents"],
            "transfers": pw["transfers"],
            "machines": pw["machines"],
            "idle_indices": pw["idle_indices"],
        }

    @staticmethod
    def compute_cost_matrix(
        raw_features: np.ndarray,
        weights: Dict[str, float],
    ) -> np.ndarray:
        """
        从原始特征 + 权重字典构建代价矩阵。

        Args:
            raw_features: [n_idle, n_task, 8] 未归一化的原始特征
            weights: {"distance": 1.0, "congestion": 2.0, "starvation": -3.0, ...}
                     正值 = 代价（越大越差），负值 = 奖励（越大越优先→减少代价）
                     未指定的维度不参与计算

        Returns:
            cost_matrix: [n_idle, n_task] 加权代价矩阵（归一化后）

        用法:
            # CouplingHungarianAssigner
            weights = {"distance": 1.0, "congestion": 2.0,
                       "starvation": -3.0, "urgency": -2.0, "wait_time": -1.5}
            cost = extractor.compute_cost_matrix(raw_features, weights)
        """
        n_idle, n_task, feat_dim = raw_features.shape

        # 逐维度归一化
        normed = FeatureExtractor._normalize(raw_features)

        cost_matrix = np.zeros((n_idle, n_task), dtype=np.float32)
        for name, w in weights.items():
            idx = FEATURE_NAME_TO_IDX.get(name)
            if idx is not None and idx < feat_dim:
                cost_matrix += w * normed[:, :, idx]

        return cost_matrix

    @staticmethod
    def _normalize(raw: np.ndarray) -> np.ndarray:
        """逐维度 min-max 归一化到 [0, 1]"""
        result = raw.copy()
        for d in range(raw.shape[2]):
            col = raw[:, :, d]
            # 处理 inf: 替换为最大有限值再归一化
            finite_mask = np.isfinite(col)
            if not finite_mask.any():
                result[:, :, d] = 0.0
                continue
            finite_vals = col[finite_mask]
            vmin, vmax = float(finite_vals.min()), float(finite_vals.max())
            if vmax > vmin:
                result[:, :, d] = np.where(
                    finite_mask,
                    (col - vmin) / (vmax - vmin),
                    1.0,  # inf → 归一化为最大值 1.0
                )
            else:
                result[:, :, d] = 0.0
        return result

    def _compute_env_stats(
        self, agents, machines, transfers, env_timeline, recent_delay=0.0
    ) -> np.ndarray:
        """
        计算全局环境统计量 [7]:
          0. avg_congestion:       平均每 AGV 附近的 AGV 数 (归一化)
          1. starvation_ratio:     空闲机器占比
          2. avg_wait:             平均任务等待时间 (归一化)
          3. pending_ratio:        待分配任务 / AGV 数量
          4. loaded_utilization:   AGV 载重利用率
          5. episode_progress:     当前步数 / 预计总步数
          6. recent_transport_delay: 最近 N 步的平均 transport delay (归一化)
        """
        n_agv = len(agents)
        n_machines = len(machines)
        n_tasks = len(transfers)

        # avg_congestion
        if n_agv > 1:
            total_cong = 0.0
            positions = [a.pos for a in agents if a.pos is not None]
            for p in positions:
                for q in positions:
                    if p is not q:
                        total_cong += _manhattan(p, q) < self.CONGESTION_RADIUS
            avg_cong = total_cong / (n_agv * (n_agv - 1))
        else:
            avg_cong = 0.0

        # starvation_ratio
        if n_machines > 0:
            idle_machines = sum(1 for m in machines if m.current_op is None)
            starvation_ratio = idle_machines / n_machines
        else:
            starvation_ratio = 0.0

        # avg_wait
        if n_tasks > 0:
            total_wait = sum(
                max(0, env_timeline - (t.create_time if t.create_time >= 0 else t.ready_time))
                for t in transfers
            )
            avg_wait = total_wait / n_tasks
            if avg_wait > 0:
                avg_wait = min(avg_wait / max(env_timeline, 1), 1.0)
        else:
            avg_wait = 0.0

        # pending_ratio
        pending_ratio = n_tasks / max(n_agv, 1)
        pending_ratio = min(pending_ratio / 4.0, 1.0)

        # loaded_utilization
        total_loaded = 0.0
        total_all = 0.0
        for a in agents:
            total_loaded += getattr(a, 'total_loaded_time', 0)
            total_all += (
                getattr(a, 'total_loaded_time', 0)
                + getattr(a, 'total_empty_time', 0)
                + getattr(a, 'total_idle_time', 0)
            )
        loaded_util = total_loaded / max(total_all, 1)

        # episode_progress
        episode_progress = min(env_timeline / max(self.max_steps, 1), 1.0)

        # recent_transport_delay (已归一化)
        recent_delay_norm = min(float(recent_delay), 1.0)

        return np.array(
            [avg_cong, starvation_ratio, avg_wait, pending_ratio, loaded_util,
             episode_progress, recent_delay_norm],
            dtype=np.float32,
        )

    # ================================================================
    # 节点特征模式 — 输出全部原始状态信息，不做人为压缩
    # ================================================================

    def extract_raw(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        提取全部节点的原始状态特征（不做 pairwise 压缩）。

        把 AGV、Task、Machine、Job、Map 的全部信息都拿出来，
        供 Encoder / GNN / Cross-Attention 等模型使用。

        Args:
            obs: task_observation dict, 包含:
                - agents: List[AGV]
                - machines: List[Machine]
                - pending_transfers: List[RoutingTask]
                - env_timeline: int
                - recent_transport_delay: float (可选)
                - jobs: List[Job] (可选, 有则提取 Job 节点特征)
                - obstacle_grid: np.ndarray (可选, 2D 障碍物矩阵)
                - grid_height: int (可选)
                - grid_width: int (可选)

        Returns:
            {
                # 节点特征 (每个实体独立编码, 不压缩)
                "agv_features":     np.ndarray [n_agv, 10],
                "task_features":    np.ndarray [n_task, 9],
                "machine_features": np.ndarray [n_machine, 8],
                "job_features":     np.ndarray [n_job, 7]   (有 jobs 时)
                "map_features":     np.ndarray [5],

                # 原始对象引用 (供下游构建图/匹配)
                "agents":    List[AGV],
                "transfers": List[RoutingTask],
                "machines":  List[Machine],
                "jobs":      List[Job] | None,
                "idle_agents":    List[AGV],
                "idle_indices":   List[int],

                # 关系信息 (构建图结构的边)
                "task_job_ids":       List[int],   # task[i] 的 job_id
                "task_dest_machines": List[int|None],  # task[i] 目的地对应的 machine index

                # 顺便也带上 pairwise 和 env_stats (方便混合使用)
                "pair_features":  np.ndarray [n_idle, n_task, 8],
                "raw_features":   np.ndarray [n_idle, n_task, 8],
                "env_stats":      np.ndarray [7],
            }
        """
        agents: List = obs.get("agents", [])
        machines: List = obs.get("machines", [])
        transfers: List = obs.get("pending_transfers", [])
        jobs: List = obs.get("jobs", None)
        env_timeline = obs.get("env_timeline", 0)
        recent_delay = obs.get("recent_transport_delay", 0.0)

        idle_agents = [a for a in agents if a.current_task is None]
        idle_indices = [i for i, a in enumerate(agents) if a.current_task is None]

        # ---- 节点特征 ----
        agv_features = self._encode_agvs(agents, env_timeline)
        task_features = self._encode_tasks(transfers, machines, env_timeline)
        machine_features = self._encode_machines(machines, env_timeline)
        job_features = self._encode_jobs(jobs, transfers, env_timeline) if jobs else None
        map_features = self._encode_map(obs)

        # ---- 关系信息 ----
        machine_loc_to_idx = {}
        for idx, m in enumerate(machines):
            machine_loc_to_idx[m.location] = idx

        task_job_ids = [t.job_id for t in transfers]
        task_dest_machines = []
        for t in transfers:
            if t.destination is not None:
                task_dest_machines.append(machine_loc_to_idx.get(t.destination, None))
            else:
                task_dest_machines.append(None)

        # ---- pairwise + env_stats (独立计算，不嵌套调用 extract) ----
        pw = self._compute_pairwise(obs)
        env_stats = self._compute_env_stats(
            agents, machines, transfers, env_timeline, recent_delay
        )

        return {
            "agv_features": agv_features,
            "task_features": task_features,
            "machine_features": machine_features,
            "job_features": job_features,
            "map_features": map_features,
            "agents": agents,
            "transfers": transfers,
            "machines": machines,
            "jobs": jobs,
            "idle_agents": idle_agents,
            "idle_indices": idle_indices,
            "task_job_ids": task_job_ids,
            "task_dest_machines": task_dest_machines,
            "pair_features": pw["pair_features"],
            "raw_features": pw["raw_features"],
            "env_stats": env_stats,
        }

    def _encode_agvs(self, agents: List, env_timeline: int) -> np.ndarray:
        """
        编码 AGV 节点特征 [n_agv, 10]:
          0. pos_x           归一化位置 x
          1. pos_y           归一化位置 y
          2. is_idle         是否空闲 (0/1)
          3. workload        载重利用率 (total_loaded / total_all)
          4. total_distance  累计行驶距离
          5. total_loaded_time   负载行驶时间
          6. total_empty_time    空载行驶时间
          7. total_idle_time     空闲时间
          8. finished_task_count 已完成任务数
          9. has_task        是否正在执行任务 (0/1)
        """
        n = len(agents)
        if n == 0:
            return np.zeros((0, self.AGV_DIM), dtype=np.float32)

        raw = np.zeros((n, self.AGV_DIM), dtype=np.float32)
        for i, a in enumerate(agents):
            pos = a.pos or (0, 0)
            raw[i, 0] = float(pos[0])
            raw[i, 1] = float(pos[1])
            raw[i, 2] = 1.0 if a.current_task is None else 0.0

            total_loaded = float(getattr(a, 'total_loaded_time', 0))
            total_all = (
                total_loaded
                + float(getattr(a, 'total_empty_time', 0))
                + float(getattr(a, 'total_idle_time', 0))
            )
            raw[i, 3] = total_loaded / max(total_all, 1)
            raw[i, 4] = float(getattr(a, 'total_distance', 0))
            raw[i, 5] = total_loaded
            raw[i, 6] = float(getattr(a, 'total_empty_time', 0))
            raw[i, 7] = float(getattr(a, 'total_idle_time', 0))
            raw[i, 8] = float(len(getattr(a, 'finished_tasks', [])))
            raw[i, 9] = 0.0 if a.current_task is None else 1.0

        # 逐列归一化
        return self._normalize_nodes(raw, env_timeline)

    def _encode_tasks(
        self, transfers: List, machines: List, env_timeline: int
    ) -> np.ndarray:
        """
        编码 Task 节点特征 [n_task, 9]:
          0. src_x              起点位置 x
          1. src_y              起点位置 y
          2. dst_x              终点位置 x (-1 if None)
          3. dst_y              终点位置 y (-1 if None)
          4. has_dest           是否有确定目的地 (0/1)
          5. wait_time          等待时间
          6. urgency            同 Job 剩余任务数 (MWKR)
          7. create_time        任务创建时间
          8. n_candidate_machines 候选机器数
        """
        n = len(transfers)
        if n == 0:
            return np.zeros((0, self.TASK_DIM), dtype=np.float32)

        job_pending_count = Counter(t.job_id for t in transfers)

        raw = np.zeros((n, self.TASK_DIM), dtype=np.float32)
        for i, t in enumerate(transfers):
            src = t.source or (0, 0)
            raw[i, 0] = float(src[0])
            raw[i, 1] = float(src[1])

            if t.destination is not None:
                raw[i, 2] = float(t.destination[0])
                raw[i, 3] = float(t.destination[1])
                raw[i, 4] = 1.0
            else:
                raw[i, 2] = -1.0
                raw[i, 3] = -1.0
                raw[i, 4] = 0.0

            create_time = t.create_time if t.create_time >= 0 else t.ready_time
            raw[i, 5] = max(0, float(env_timeline - create_time))
            raw[i, 6] = float(job_pending_count.get(t.job_id, 0))
            raw[i, 7] = float(create_time)
            raw[i, 8] = float(len(getattr(t, 'candidate_machines', [])))

        return self._normalize_nodes(raw, env_timeline)

    def _encode_machines(self, machines: List, env_timeline: int) -> np.ndarray:
        """
        编码 Machine 节点特征 [n_machine, 8]:
          0. loc_x               位置 x
          1. loc_y               位置 y
          2. is_idle             是否空闲 (0/1)
          3. has_history         是否有历史加工记录 (0/1)
          4. total_work_time     累计工作时间
          5. processed_ops_count 已加工工序数
          6. current_op_remaining 当前工序剩余时间 (0 if idle)
          7. current_op_proc_time 当前工序总加工时间 (0 if idle)
        """
        n = len(machines)
        if n == 0:
            return np.zeros((0, self.MACHINE_DIM), dtype=np.float32)

        raw = np.zeros((n, self.MACHINE_DIM), dtype=np.float32)
        for i, m in enumerate(machines):
            loc = m.location or (0, 0)
            raw[i, 0] = float(loc[0])
            raw[i, 1] = float(loc[1])
            raw[i, 2] = 1.0 if m.current_op is None else 0.0
            raw[i, 3] = 1.0 if m.history_ops else 0.0
            raw[i, 4] = float(getattr(m, 'total_work_time', 0))
            raw[i, 5] = float(getattr(m, 'processed_ops_count', 0))

            if m.current_op is not None:
                proc_time = float(getattr(m.current_op, 'proc_time', 0))
                arrive_at = getattr(m.current_op, 'arrive_machine_at', -1)
                raw[i, 7] = proc_time
                if proc_time > 0 and arrive_at >= 0:
                    elapsed = max(0, env_timeline - arrive_at)
                    raw[i, 6] = max(0, proc_time - elapsed)
                else:
                    raw[i, 6] = proc_time

        return self._normalize_nodes(raw, env_timeline)

    def _encode_jobs(
        self, jobs: List, transfers: List, env_timeline: int
    ) -> np.ndarray:
        """
        编码 Job 节点特征 [n_job, 8]:
          0. n_total_ops       总工序数
          1. n_finished_ops    已完成工序数
          2. n_pending_ops     待处理工序数 (含 pending_transfers 中的)
          3. n_processing_ops  正在加工的工序数
          4. completion_ratio  完成比例
          5. release_time      发布时间
          6. due_time          交期 (-1 if None)
          7. is_completed      是否全部完成 (0/1)
        """
        n = len(jobs)
        if n == 0:
            return np.zeros((0, self.JOB_DIM), dtype=np.float32)

        # 统计每个 job 的 pending transfers
        transfer_job_count = Counter(t.job_id for t in transfers)

        raw = np.zeros((n, self.JOB_DIM), dtype=np.float32)
        for i, job in enumerate(jobs):
            ops = getattr(job, 'ops', [])
            n_total = len(ops)
            n_finished = sum(1 for op in ops if getattr(op, 'status', '') == 'FINISHED')
            n_processing = sum(1 for op in ops if getattr(op, 'status', '') == 'PROCESSING')
            n_pending = transfer_job_count.get(getattr(job, 'job_id', i), 0)

            raw[i, 0] = float(n_total)
            raw[i, 1] = float(n_finished)
            raw[i, 2] = float(n_pending)
            raw[i, 3] = float(n_processing)
            raw[i, 4] = n_finished / max(n_total, 1)
            raw[i, 5] = float(getattr(job, 'release', 0))
            raw[i, 6] = float(getattr(job, 'due', -1) or -1)
            raw[i, 7] = 1.0 if getattr(job, 'is_completed', False) else 0.0

        return self._normalize_nodes(raw, env_timeline)

    def _encode_map(self, obs: Dict[str, Any]) -> np.ndarray:
        """
        编码地图全局特征 [5]:
          0. grid_height       地图高度
          1. grid_width        地图宽度
          2. obstacle_density  障碍物密度 (障碍物占比)
          3. n_connected_components  连通分量数
          4. n_zones_with_machines   有机器的区域数

        如果没有 obstacle_grid, 从 agents/machines 的位置推断范围。
        """
        obstacle_grid = obs.get("obstacle_grid", None)
        grid_h = float(obs.get("grid_height", 0))
        grid_w = float(obs.get("grid_width", 0))

        if obstacle_grid is not None:
            grid = np.asarray(obstacle_grid)
            if grid_h == 0:
                grid_h = float(grid.shape[0])
            if grid_w == 0:
                grid_w = float(grid.shape[1])
            total_cells = grid.size
            obstacle_count = int(np.sum(grid > 0))
            obstacle_density = obstacle_count / max(total_cells, 1)

            # 连通分量数 (简单估算: 对 free space 做 flood-fill)
            n_components = self._count_components(grid)
        else:
            # 没有地图, 从 agent/machine 位置推断
            agents = obs.get("agents", [])
            machines = obs.get("machines", [])
            all_positions = []
            for a in agents:
                if a.pos is not None:
                    all_positions.append(a.pos)
            for m in machines:
                if m.location is not None:
                    all_positions.append(m.location)

            if all_positions:
                xs = [p[0] for p in all_positions]
                ys = [p[1] for p in all_positions]
                grid_h = float(max(xs) + 2)
                grid_w = float(max(ys) + 2)
            obstacle_density = 0.0
            n_components = 1.0

        # 有机器的区域数 (简单估算: 机器分布的离散度)
        machines = obs.get("machines", [])
        if len(machines) > 0:
            machine_locs = set()
            for m in machines:
                loc = m.location
                if loc is not None:
                    # 按 5x5 区域分桶
                    zone = (loc[0] // 5, loc[1] // 5)
                    machine_locs.add(zone)
            n_zones = float(len(machine_locs))
        else:
            n_zones = 0.0

        # 归一化
        grid_h_norm = min(grid_h / 50.0, 1.0)
        grid_w_norm = min(grid_w / 50.0, 1.0)
        n_comp_norm = min(n_components / 10.0, 1.0)
        n_zones_norm = min(n_zones / 10.0, 1.0)

        return np.array(
            [grid_h_norm, grid_w_norm, obstacle_density, n_comp_norm, n_zones_norm],
            dtype=np.float32,
        )

    @staticmethod
    def _count_components(grid: np.ndarray) -> int:
        """简单的连通分量计数 (BFS on free space)."""
        visited = np.zeros_like(grid, dtype=bool)
        n_components = 0
        h, w = grid.shape

        for y in range(h):
            for x in range(w):
                if grid[y, x] == 0 and not visited[y, x]:
                    # BFS
                    n_components += 1
                    queue = [(y, x)]
                    visited[y, x] = True
                    while queue:
                        cy, cx = queue.pop(0)
                        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and grid[ny, nx] == 0:
                                visited[ny, nx] = True
                                queue.append((ny, nx))
        return n_components

    @staticmethod
    def _normalize_nodes(raw: np.ndarray, env_timeline: int) -> np.ndarray:
        """
        对节点特征矩阵做逐列归一化。

        Args:
            raw: [n_nodes, d] 原始特征
            env_timeline: 用于时间类特征的归一化分母
        """
        if raw.shape[0] == 0:
            return raw
        result = raw.copy()
        for col in range(raw.shape[1]):
            vals = raw[:, col]
            finite_mask = np.isfinite(vals)
            if not finite_mask.any():
                result[:, col] = 0.0
                continue
            finite_vals = vals[finite_mask]
            vmin, vmax = float(finite_vals.min()), float(finite_vals.max())
            if vmax > vmin:
                result[:, col] = np.where(
                    finite_mask,
                    (vals - vmin) / (vmax - vmin),
                    0.0,
                )
            else:
                # 所有值相同 → 如果 > 0 则设为 1, 否则 0
                result[:, col] = 1.0 if vmin > 0 else 0.0
        return result

    def _prepare_nn_input(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        将提取的节点特征转换为神经网络可用的 tensor 格式。
        自动 padding 到 (MAX_N_IDLE, MAX_N_TASK) 并生成 bool mask。

        Args:
            features: extract_raw() 或手动组装的 dict，包含:
                "agents":             List[AGV]
                "transfers":          List[RoutingTask]
                "idle_agents":        List[AGV]
                "idle_indices":       List[int]
                "agv_features":       np.ndarray [n_agv, 10]
                "task_features":      np.ndarray [n_task, 9]
                "pair_features":      np.ndarray [n_idle, n_task, 8]
                "env_stats":          np.ndarray [7]

        Returns:
            {
                "agv_feat":   torch.Tensor [MAX_N_IDLE, 10],   零填充
                "task_feat":  torch.Tensor [MAX_N_TASK, 9],    零填充
                "pair_feat":  torch.Tensor [MAX_N_IDLE, MAX_N_TASK, 8], 零填充
                "env_stats":  torch.Tensor [7],
                "agv_mask":   torch.Tensor [MAX_N_IDLE],   bool, True=valid
                "task_mask":  torch.Tensor [MAX_N_TASK],   bool, True=valid
                "pair_mask":  torch.Tensor [MAX_N_IDLE, MAX_N_TASK], bool, True=valid
                "idle_agents":    List[AGV],
                "transfers":      List[RoutingTask],
                "n_idle": int,
                "n_task": int,
            }
        """
        import torch

        idle_agents = features.get("idle_agents", [])
        idle_indices = features.get("idle_indices", [])
        transfers = features.get("transfers", [])

        agv_features = features.get("agv_features", np.zeros((0, self.AGV_DIM), dtype=np.float32))
        task_features = features.get("task_features", np.zeros((0, self.TASK_DIM), dtype=np.float32))
        pair_features = features.get("pair_features", np.zeros((0, 0, self.FEATURE_DIM), dtype=np.float32))
        env_stats = features.get("env_stats", np.zeros(self.ENV_STATS_DIM, dtype=np.float32))

        n_idle = len(idle_agents)
        n_task = len(transfers)

        # 只取空闲 AGV 的特征子集
        if n_idle > 0 and agv_features.shape[0] > 0:
            idle_agv_feat = agv_features[idle_indices]
        else:
            idle_agv_feat = np.zeros((0, self.AGV_DIM), dtype=np.float32)

        # 处理 pair_features 维度不匹配的情况
        if pair_features.shape[0] != n_idle or pair_features.shape[1] != n_task:
            pair_features = np.zeros((n_idle, n_task, self.FEATURE_DIM), dtype=np.float32)

        # ── 截断到 cap ──
        cap_idle = min(n_idle, MAX_N_IDLE)
        cap_task = min(n_task, MAX_N_TASK)

        idle_agv_feat = idle_agv_feat[:cap_idle]
        task_features_t = task_features[:cap_task] if task_features.shape[0] > 0 else task_features
        pair_features = pair_features[:cap_idle, :cap_task]

        n_idle_eff = cap_idle
        n_task_eff = cap_task

        # ── Padding + Mask ──
        # AGV: [n_idle_eff, 10] → [MAX_N_IDLE, 10]
        padded_agv = np.zeros((MAX_N_IDLE, self.AGV_DIM), dtype=np.float32)
        padded_agv[:n_idle_eff] = idle_agv_feat
        agv_mask = np.zeros(MAX_N_IDLE, dtype=bool)
        agv_mask[:n_idle_eff] = True

        # Task: [n_task_eff, 9] → [MAX_N_TASK, 9]
        padded_task = np.zeros((MAX_N_TASK, self.TASK_DIM), dtype=np.float32)
        padded_task[:n_task_eff] = task_features_t
        task_mask = np.zeros(MAX_N_TASK, dtype=bool)
        task_mask[:n_task_eff] = True

        # Pair: [n_idle_eff, n_task_eff, 8] → [MAX_N_IDLE, MAX_N_TASK, 8]
        padded_pair = np.zeros((MAX_N_IDLE, MAX_N_TASK, self.FEATURE_DIM), dtype=np.float32)
        padded_pair[:n_idle_eff, :n_task_eff] = pair_features
        pair_mask = np.zeros((MAX_N_IDLE, MAX_N_TASK), dtype=bool)
        pair_mask[:n_idle_eff, :n_task_eff] = True

        # 截断后的 idle_agents / transfers
        idle_agents_capped = idle_agents[:cap_idle]
        transfers_capped = transfers[:cap_task]

        return {
            "agv_feat":   torch.from_numpy(padded_agv).float(),
            "task_feat":  torch.from_numpy(padded_task).float(),
            "pair_feat":  torch.from_numpy(padded_pair).float(),
            "env_stats":  torch.from_numpy(env_stats.copy()).float(),
            "agv_mask":   torch.from_numpy(agv_mask),
            "task_mask":  torch.from_numpy(task_mask),
            "pair_mask":  torch.from_numpy(pair_mask),
            "idle_agents":    idle_agents_capped,
            "transfers":      transfers_capped,
            "n_idle": n_idle_eff,
            "n_task": n_task_eff,
        }

    def _translate_nn_output_to_assignments(
        self,
        nn_output,
        agents: List,
        available_tasks: List,
        assignments: Dict,
    ) -> tuple:
        """
        将神经网络输出的分数矩阵转换为贪心分配结果。

        策略: 对每个空闲 AGV，选分数最高的未分配任务（贪心）。
              如果是 score_matrix [n_idle, n_task]，直接按行贪心；
              如果是 flat [n_idle * n_task, 1]，先 reshape 再贪心。

        Args:
            nn_output: torch.Tensor
                - [n_idle, n_task] 分数矩阵，或
                - [n_idle * n_task, 1] 展平输出
            agents: 全部 AGV 列表
            available_tasks: 待分配任务列表
            assignments: 已有分配 dict {agent_id: task | None}

        Returns:
            (assignments, remaining_tasks): 更新后的分配结果和剩余任务
        """
        import torch

        # 已有任务的 AGV 不参与本轮分配
        idle_agents = [a for a in agents if a.current_task is None]
        n_idle = len(idle_agents)
        n_task = len(available_tasks)

        if n_idle == 0 or n_task == 0:
            for a in agents:
                if a.id not in assignments:
                    assignments[a.id] = None
            return assignments, available_tasks

        # 统一为 [n_idle, n_task] 矩阵
        if isinstance(nn_output, torch.Tensor):
            scores = nn_output.detach().cpu()
            if scores.dim() == 1 or (scores.dim() == 2 and scores.shape[1] == 1):
                scores = scores.reshape(n_idle, n_task)
            elif scores.dim() != 2:
                # 兜底: 尝试 reshape
                scores = scores.reshape(n_idle, n_task)
        else:
            return assignments, available_tasks

        # 贪心分配: 按行遍历，每个 AGV 选当前最优的未分配任务
        assigned_task_indices = set()
        for i, agent in enumerate(idle_agents):
            if i >= scores.shape[0]:
                assignments[agent.id] = None
                continue

            row = scores[i]
            # 将已分配的任务位置 mask 为 -inf
            mask = torch.full_like(row, float('-inf'))
            for j in range(row.shape[0]):
                if j not in assigned_task_indices:
                    mask[j] = row[j]

            best_j = torch.argmax(mask).item()
            if mask[best_j] == float('-inf'):
                # 没有可用任务了
                assignments[agent.id] = None
                continue

            assigned_task_indices.add(best_j)
            assignments[agent.id] = available_tasks[best_j]

        # 剩余任务
        remaining = [t for idx, t in enumerate(available_tasks) if idx not in assigned_task_indices]

        # 确保所有 agent 都有 entry
        for a in agents:
            if a.id not in assignments:
                assignments[a.id] = None

        return assignments, remaining